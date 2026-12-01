/* hy4.c - Hy4 (Tencent Hunyuan hy_v4) model shape, loader, and graph driver.
 *
 * only the shape struct, its real
 * published values (docs/ARCHITECTURE.md table 1), and a human-readable
 * summary printer exist so far. No GGUF loading, no tokenizer, no
 * forward pass yet - those are later work. The point of landing this first
 * is to get the toolchain on the target T4 box (docs/HARDWARE.md)
 * building this file layout before anything interesting happens.
 *
 * Follows ds4.c's pattern (see antirez/ds4 ds4.c
 * around line 515-950): one global shape struct selected at load time,
 * no virtual dispatch. Unlike ds4, there is only ever one model family
 * here (hy_v4), so there is no family enum switch - just one shape
 * constant, matched against GGUF metadata once loading exists. */

#include "hy4.h"
#include "hy4_gpu.h"
#include "hy4_gguf.h"
#include "hy4_cpu.h"
#include "hy4_tokenizer.h"
#include "hy4_chat.h"
#include "hy4_snapshot_io.h"  /* opt-in on-disk KV snapshot I/O */
#include "hy4_snapshot_cache.h" /* opt-in prefix-cache persistence */
#include "hy4_daemon.h"         /* opt-in auth + graceful lifecycle */
#include "hy4_multiseq.h"       /* N-sequence round-robin (NOT batched) */
#include "hy4_expert_pack.h"    /* AoS packed routed-expert sidecar (.hy4pack) */
#ifdef HY4_WITH_CUDA
#include "hy4_cuda_forward.h"
#include "hy4_cuda_session.h"
#include "hy4_cuda_profile.h" /* read-only profiler (default off) */
#include "hy4_cuda_resident.h" /* cross-step residency VRAM guard */
#endif

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdarg.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include "hy4_env.h"

/* HY4_WITH_CUDA gates the --cuda-forward/--parity CLI paths (and the
 * hy4_gpu_init()/hy4_cuda_forward_token() calls they make) out of the
 * `make cpu` toolchain-smoke-test build, which deliberately links none
 * of hy4_cuda.cu/hy4_cuda_forward.cu's object files (see Makefile's
 * `cpu` target comment). The real `cuda` build target defines this. */

/* =============================================================================
 * Shape: Hy4's architecture, as published in tencent/Hy4(-preview)'s
 * config.json (fetched 2026-11-06; see docs/ARCHITECTURE.md table 1 and
 * its "open items" section - the 2026-11-04 full release may have
 * changed some of these, re-verify against the released config.json
 * before trusting this for a real deployment).
 * ============================================================================= */

enum {
    HY4_MAX_LAYER = 128,   /* real value 78; headroom like ds4's DS4_MAX_LAYER pattern */
};

typedef struct {
    const char *name;

    /* Trunk. */
    uint32_t n_layer;             /* num_hidden_layers = 78 */
    uint32_t n_embd;              /* hidden_size = 6144 */
    uint32_t n_vocab;              /* vocab_size = 120832 */
    uint32_t n_ff_dense;            /* intermediate_size = 18432 (layer 0 only) */

    /* Attention: MLA with absorption (docs/ARCHITECTURE.md S4) + gated
     * output (S2.1) + learnable per-head sink folded into softmax (S2.2).
     * NOTE: config.json's num_key_value_heads=8 is NOT stored here - the
     * reference converter overrides it to n_head before use and it does
     * not size any real tensor (this is an MLA model: K/V both derive
     * from the single kv_lora_rank-wide compressed latent, not from 8
     * independent KV heads). Do not add an n_head_kv field here. */
    uint32_t n_head;              /* num_attention_heads = 64 */
    uint32_t n_qk_head_dim;          /* qk_head_dim = 256 (nope + rope) */
    uint32_t n_qk_nope_dim;          /* qk_nope_head_dim = 192 */
    uint32_t n_qk_rope_dim;          /* qk_rope_head_dim = 64, equals head_dim */
    uint32_t n_v_head_dim;           /* v_head_dim = 256 */
    uint32_t n_lora_q;             /* q_lora_rank = 2048 */
    uint32_t n_kv_lora;             /* kv_lora_rank = 512 */
    bool     gated_mla;            /* gated_mla = true; sigmoid(attn_gate @ x) * attn_out, before o_proj - NO ds4 prior art */
    bool     learnable_sink;         /* learnable_sink = true; per-head softmax normalization correction - NO ds4 prior art */

    /* DSA indexer (alternating full/shared layers - NO ds4 prior art for
     * the alternation scheduling OR the score formula: ReLU'd per-head
     * dot product summed over heads, K-side norm is LayerNorm+bias not
     * RMSNorm - see docs/ARCHITECTURE.md S2.5). indexer_full[l] is filled
     * by hy4_shape_init_indexer_types(), confirmed against the real
     * 78-entry indexer_types list, not just inferred. */
    uint32_t n_indexer_head;         /* index_n_heads = 32 */
    uint32_t n_indexer_head_dim;       /* index_head_dim = 128 */
    uint32_t n_indexer_top_k;         /* index_topk = 2048 */
    bool     indexer_full[HY4_MAX_LAYER]; /* true = "full" (fresh index), false = "shared" (reuse nearest full layer) */

    /* MoE. Layer 0 is dense (mlp_layer_types[0] == "dense"); layers 1..77 are
     * sparse MoE. Router gating is SIGMOID, not softmax (docs/ARCHITECTURE.md
     * S2.3) - the converter hardcodes ExpertGatingFuncType.SIGMOID for Hy4.
     * n_group/topk_group are both 1 and dropped entirely by the converter;
     * no expert-group routing exists for this model, so no fields for it
     * are carried here. */
    uint32_t n_expert;             /* n_routed_experts = 256 */
    uint32_t n_expert_used;          /* num_experts_per_tok = 8 */
    uint32_t n_expert_shared;         /* n_shared_experts = 1 */
    uint32_t n_ff_exp;             /* moe_intermediate_size = 2048 */
    bool     norm_topk_prob;         /* norm_topk_prob = true */
    float    routed_scaling;         /* routed_scaling_factor = 2.827, applied AFTER normalization */

    /* Hyper-connections (iHC) - a two-gate sigmoid mixing mechanism, NOT
     * ds4's Sinkhorn-normalized HC (no sinkhorn iteration count field
     * here on purpose - see docs/ARCHITECTURE.md S2.4). hc_fn weight
     * matrices are always F32 regardless of overall model quantization. */
    uint32_t n_hc;                /* hc_mult = 4 */
    float    hc_eps;              /* hc_eps = 1e-6; added to both pre and post gates */
    float    hc_magnitude;           /* hc_magnitude = 2.0; multiplies the post gate only */

    /* Norms, RoPE, activation. */
    float    rms_eps;              /* rms_norm_eps = 1e-5; used for RMSNorms AND reused as the indexer k_norm LayerNorm's eps */
    float    rope_freq_base;         /* rope_theta = 10000000 */
    float    swiglu_limit;          /* swiglu_limit = 10.0; ROUTED EXPERTS ONLY - shared expert and the one dense
                                       * layer are never clamped, see docs/ARCHITECTURE.md S2.6. Do not apply this
                                       * to the shared-expert or dense-layer FFN call sites. */
    bool     lm_head_fp32;          /* enable_lm_head_fp32 = true */

    /* Context / MTP. */
    uint64_t n_ctx_train;           /* max_position_embeddings = 1048576 */
    uint32_t n_mtp_layer;           /* num_nextn_predict_layers = 1 - no prior art, see docs/ARCHITECTURE.md S4 */

    /* Special tokens. */
    int32_t bos_id;               /* 120000 */
    int32_t eos_id;               /* 120025 */
    int32_t pad_id;               /* 120002 */
} hy4_shape;

/* Hy4's published text-backbone shape (identical for tencent/Hy4 and
 * Hy4-preview). See docs/ARCHITECTURE.md table 1 for the source of every
 * number here - nothing in this struct literal is guessed. */
static const hy4_shape HY4_SHAPE_PREVIEW = {
    .name = "Hy4 (hy_v4)",

    .n_layer = 78,
    .n_embd = 6144,
    .n_vocab = 120832,
    .n_ff_dense = 18432,

    .n_head = 64,
    /* num_key_value_heads=8 from config.json deliberately NOT stored -
     * see the hy4_shape struct comment above and docs/ARCHITECTURE.md
     * table 1: the converter overrides it and it sizes no real tensor. */
    .n_qk_head_dim = 256,
    .n_qk_nope_dim = 192,
    .n_qk_rope_dim = 64,
    .n_v_head_dim = 256,
    .n_lora_q = 2048,
    .n_kv_lora = 512,
    .gated_mla = true,
    .learnable_sink = true,

    .n_indexer_head = 32,
    .n_indexer_head_dim = 128,
    .n_indexer_top_k = 2048,
    /* indexer_full[] populated by hy4_shape_init_indexer_types() below,
     * matching config.json's indexer_types list: layer 0,1 full, then
     * every 4th layer (5,9,13,...) full, rest shared. */

    .n_expert = 256,
    .n_expert_used = 8,
    .n_expert_shared = 1,
    .n_ff_exp = 2048,
    .norm_topk_prob = true,
    .routed_scaling = 2.827f,

    .n_hc = 4,
    .hc_eps = 1.0e-6f,
    .hc_magnitude = 2.0f,

    .rms_eps = 1.0e-5f,
    .rope_freq_base = 10000000.0f,
    .swiglu_limit = 10.0f,
    .lm_head_fp32 = true,

    .n_ctx_train = 1048576,
    .n_mtp_layer = 1,

    .bos_id = 120000,
    .eos_id = 120025,
    .pad_id = 120002,
};

static hy4_shape g_hy4_shape;
static bool g_hy4_shape_ready = false;

/* config.json's indexer_types list, verbatim: layer 0 and 1 are "full",
 * then the pattern repeats every 4 layers with one "full" layer (indices
 * 5, 9, 13, ... i.e. l % 4 == 1 for l >= 5) and three "shared" layers.
 * Encoded here as an explicit rule rather than hand-copying a 78-entry
 * array, but cross-checked against the raw list fetched from
 * tencent/Hy4(-preview)'s config.json - see docs/ARCHITECTURE.md. */
static void hy4_shape_init_indexer_types(hy4_shape *s) {
    for (uint32_t l = 0; l < s->n_layer && l < HY4_MAX_LAYER; l++) {
        if (l == 0 || l == 1) {
            s->indexer_full[l] = true;
        } else {
            /* layers 2,3,4 shared; 5 full; 6,7,8 shared; 9 full; ... */
            s->indexer_full[l] = ((l - 1) % 4 == 0);
        }
    }
}

static void hy4_shape_select(const hy4_shape *shape) {
    g_hy4_shape = *shape;
    hy4_shape_init_indexer_types(&g_hy4_shape);
    g_hy4_shape_ready = true;
}

void hy4_shape_init_default(void) {
    hy4_shape_select(&HY4_SHAPE_PREVIEW);
}

/* hy4_log / hy4_log_is_tty / hy4_backend_name were MOVED
 * (unchanged) into hy4_engine.c, which now implements hy4.h's public
 * boundary. Every CLI call site below still links the same symbols. */

/* =============================================================================
 * Shape summary (the only thing this stage's binary actually does).
 * ============================================================================= */

void hy4_shape_print(FILE *fp) {
    if (!g_hy4_shape_ready) hy4_shape_init_default();
    const hy4_shape *s = &g_hy4_shape;

    uint32_t n_full = 0, n_shared = 0;
    for (uint32_t l = 0; l < s->n_layer; l++) {
        if (s->indexer_full[l]) n_full++; else n_shared++;
    }

    fprintf(fp, "hy4 shape: %s\n", s->name);
    fprintf(fp, "  trunk:     n_layer=%u n_embd=%u n_vocab=%u n_ff_dense=%u\n",
            s->n_layer, s->n_embd, s->n_vocab, s->n_ff_dense);
    fprintf(fp, "  attention: n_head=%u qk_head_dim=%u (nope=%u rope=%u) v_head_dim=%u\n",
            s->n_head, s->n_qk_head_dim, s->n_qk_nope_dim, s->n_qk_rope_dim, s->n_v_head_dim);
    fprintf(fp, "  mla:       n_lora_q=%u n_kv_lora=%u gated_mla=%s learnable_sink=%s\n",
            s->n_lora_q, s->n_kv_lora, s->gated_mla ? "yes" : "no", s->learnable_sink ? "yes" : "no");
    fprintf(fp, "  indexer:   n_head=%u head_dim=%u top_k=%u layers: %u full / %u shared\n",
            s->n_indexer_head, s->n_indexer_head_dim, s->n_indexer_top_k, n_full, n_shared);
    fprintf(fp, "  moe:       n_expert=%u n_expert_used=%u n_expert_shared=%u n_ff_exp=%u "
                "norm_topk_prob=%s routed_scaling=%.3f\n",
            s->n_expert, s->n_expert_used, s->n_expert_shared, s->n_ff_exp,
            s->norm_topk_prob ? "yes" : "no", (double)s->routed_scaling);
    fprintf(fp, "  hc:        n_hc=%u hc_eps=%g hc_magnitude=%.2f\n",
            s->n_hc, (double)s->hc_eps, (double)s->hc_magnitude);
    fprintf(fp, "  norms:     rms_eps=%g rope_freq_base=%.1f swiglu_limit=%.1f lm_head_fp32=%s\n",
            (double)s->rms_eps, (double)s->rope_freq_base, (double)s->swiglu_limit,
            s->lm_head_fp32 ? "yes" : "no");
    fprintf(fp, "  context:   n_ctx_train=%llu n_mtp_layer=%u\n",
            (unsigned long long)s->n_ctx_train, s->n_mtp_layer);
    fprintf(fp, "  tokens:    bos=%d eos=%d pad=%d\n", s->bos_id, s->eos_id, s->pad_id);

    /* Rough bf16 weight footprint: dense trunk + shared/routed expert
     * tensors, layer 0 dense FFN counted separately. This is a sanity
     * estimate for docs/HARDWARE.md disk planning, NOT a precise byte
     * count - it ignores embedding/output head/indexer/norm tensors and
     * assumes a flat SwiGLU gate+up+down parameter count per expert. Cross
     * check against the model card's "~1.5 TB bf16" figure
     * (docs/ARCHITECTURE.md S5) before using this for real budgeting. */
    const uint64_t moe_layers = s->n_layer - 1; /* layer 0 is dense */
    const double routed_params_per_layer =
        3.0 * (double)s->n_embd * (double)s->n_ff_exp * (double)s->n_expert;
    const double shared_params_per_layer =
        3.0 * (double)s->n_embd * (double)s->n_ff_exp * (double)s->n_expert_shared;
    const double dense_ffn_params =
        3.0 * (double)s->n_embd * (double)s->n_ff_dense;
    const double total_params =
        (double)moe_layers * (routed_params_per_layer + shared_params_per_layer) +
        dense_ffn_params;
    fprintf(fp, "  rough estimate: %.1fB FFN params (MoE+dense, excludes attn/embed/head) "
                "~= %.1f GB at bf16\n",
            total_params / 1.0e9, total_params * 2.0 / 1.0e9);
}

/* Implements the scheduling lookup declared in hy4_gpu.h. Pure host-side
 * lookup against hy4_shape's indexer_full[] (see
 * hy4_shape_init_indexer_types() above) - not a GPU call. */
bool hy4_indexer_layer_is_full(uint32_t layer) {
    if (!g_hy4_shape_ready) hy4_shape_init_default();
    if (layer >= g_hy4_shape.n_layer || layer >= HY4_MAX_LAYER) return true;
    return g_hy4_shape.indexer_full[layer];
}

/* inspect an actual GGUF file's header/KV/
 * tensor directory and report whether it claims to be hy_v4, without
 * attempting to validate it against hy4_shape or load any weights -
 * that validation is a later roadmap item once there is a real (or
 * synthetic test) file to validate against. */
static int inspect_gguf(const char *path) {
    hy4_gguf_file f;
    hy4_gguf_open(&f, path);

    hy4_log(stdout, HY4_LOG_OK, "opened GGUF: %s\n", path);
    hy4_gguf_print_summary(&f, stdout);

    if (hy4_gguf_is_hy_v4(&f)) {
        hy4_log(stdout, HY4_LOG_OK, "general.architecture == \"hy_v4\" - this file claims to be Hy4\n");
    } else {
        hy4_log(stdout, HY4_LOG_WARNING,
                "general.architecture is not \"hy_v4\" - this engine only understands hy_v4 files\n");
    }

    hy4_gguf_close(&f);
    return 0;
}

/* Top-10 by repeated linear scan, O(n*10) - this CLI path is a debug
 * tool, not meant to be a real sampler (see hy4_session_sample in
 * hy4.h for where that would eventually live). Shared by every forward
 * CLI path below (--cpu-forward, --cuda-forward, --parity). */
static void print_top10(const float *logits, uint32_t n_vocab) {
    static bool picked[1 << 18];
    uint32_t cap = sizeof(picked) / sizeof(picked[0]);
    uint32_t n = n_vocab < cap ? n_vocab : cap;
    memset(picked, 0, n * sizeof(picked[0]));
    for (int k = 0; k < 10 && k < (int)n; k++) {
        int best = -1;
        for (uint32_t i = 0; i < n; i++) {
            if (picked[i]) continue;
            if (best == -1 || logits[i] > logits[best]) best = (int)i;
        }
        if (best == -1) break;
        picked[best] = true;
        printf("  #%d: token=%d logit=%.4f\n", k + 1, best, (double)logits[best]);
    }
}

/* Run the CPU reference forward pass (hy4_cpu.c)
 * for one token at position 0 and print the top-10 logits. See
 * hy4_cpu.h's module comment for the single-token/no-KV-history scope
 * this covers (and does not cover).
 *
 * the llama.cpp-parity verification reads the HY4_SAVE_LOGITS env
 * var (not a CLI flag, to avoid touching this function's argv surface
 * for a one-off debug need): if set, dumps the full n_vocab-wide F32
 * logits vector as raw binary (no header - same byte layout as
 * llama.cpp's examples/debug tool's `--save-logits` .bin output, index
 * i = token i, little-endian F32) to that path, so an external script
 * can diff this project's CPU reference against llama.cpp's real
 * ground-truth output index-for-index instead of just eyeballing a
 * top-10 printout. */
static int cpu_forward(const char *path, int32_t token) {
    hy4_cpu_model *m;
    if (hy4_cpu_model_load(&m, path) != 0) {
        hy4_log(stderr, HY4_LOG_ERROR, "failed to load %s\n", path);
        return 1;
    }
    hy4_cpu_model_print_shape(m, stdout);

    uint32_t n_vocab = 0;
    float logits[1 << 18];
    int rc = hy4_cpu_forward_token(m, token, 0, logits,
                                   sizeof(logits) / sizeof(logits[0]), &n_vocab);
    if (rc != 0) {
        hy4_log(stderr, HY4_LOG_ERROR, "token %d out of range (n_vocab=%u)\n", token, n_vocab);
        hy4_cpu_model_free(m);
        return 1;
    }
    uint32_t n_full = n_vocab; /* real vocab size, before any CLI-buffer truncation below */
    if (n_vocab > sizeof(logits) / sizeof(logits[0])) {
        hy4_log(stdout, HY4_LOG_WARNING,
                "n_vocab=%u exceeds this CLI's logits buffer - top-k below is over a truncated prefix\n",
                n_vocab);
        n_vocab = sizeof(logits) / sizeof(logits[0]);
    }

    hy4_log(stdout, HY4_LOG_OK, "forward pass OK for token=%d pos=0, n_vocab=%u\n", token, n_vocab);
    print_top10(logits, n_vocab);

    const char *save_path = getenv("HY4_SAVE_LOGITS");
    if (save_path) {
        FILE *out = fopen(save_path, "wb");
        if (!out) {
            hy4_log(stderr, HY4_LOG_ERROR, "HY4_SAVE_LOGITS: failed to open %s for writing\n", save_path);
        } else {
            size_t n_write = n_full < n_vocab ? n_full : n_vocab;
            fwrite(logits, sizeof(float), n_write, out);
            fclose(out);
            hy4_log(stdout, HY4_LOG_OK, "saved %zu F32 logits to %s\n", n_write, save_path);
        }
    }

    hy4_cpu_model_free(m);
    return 0;
}

/* the real multi-token path: hy4_cpu_session.c's sequential
 * decode with real RoPE, a real growing KV cache, and the real DSA
 * indexer (full/shared alternation) - see hy4_cpu.h's module comment
 * above hy4_cpu_session_decode for how this differs from
 * hy4_cpu_forward_token above. Decodes `n_tokens` tokens one at a time,
 * where token i (i>0) is just `(first_token + i) mod n_vocab` - this is
 * a correctness/plumbing exercise (does the KV cache/indexer scheduling
 * work across positions, do different full-indexer-layer selections
 * actually differ run to run), not a real sampler or a real prompt. */
static int cpu_decode(const char *path, int32_t first_token, uint32_t n_tokens) {
    hy4_cpu_model *m;
    if (hy4_cpu_model_load(&m, path) != 0) {
        hy4_log(stderr, HY4_LOG_ERROR, "failed to load %s\n", path);
        return 1;
    }
    hy4_cpu_model_print_shape(m, stdout);

    hy4_cpu_session *s = hy4_cpu_session_open(m, n_tokens);
    if (!s) {
        hy4_log(stderr, HY4_LOG_ERROR, "failed to open session (max_pos=%u)\n", n_tokens);
        hy4_cpu_model_free(m);
        return 1;
    }

    uint32_t n_vocab = 0;
    float logits[1 << 18];
    for (uint32_t i = 0; i < n_tokens; i++) {
        int32_t token = (int32_t)(((uint32_t)first_token + i) % m->n_vocab);
        int rc = hy4_cpu_session_decode(s, token, logits, sizeof(logits) / sizeof(logits[0]), &n_vocab);
        if (rc != 0) {
            hy4_log(stderr, HY4_LOG_ERROR, "decode failed at pos=%u token=%d (n_vocab=%u)\n",
                    hy4_cpu_session_pos(s), token, n_vocab);
            hy4_cpu_session_free(s);
            hy4_cpu_model_free(m);
            return 1;
        }
        uint32_t n_show = n_vocab > sizeof(logits) / sizeof(logits[0]) ? sizeof(logits) / sizeof(logits[0]) : n_vocab;
        hy4_log(stdout, HY4_LOG_OK, "pos=%u token=%d -> top-3:\n", hy4_cpu_session_pos(s) - 1, token);
        static bool picked[1 << 18];
        memset(picked, 0, n_show * sizeof(picked[0]));
        for (int k = 0; k < 3 && k < (int)n_show; k++) {
            int best = -1;
            for (uint32_t j = 0; j < n_show; j++) {
                if (picked[j]) continue;
                if (best == -1 || logits[j] > logits[best]) best = (int)j;
            }
            if (best == -1) break;
            picked[best] = true;
            printf("    #%d: token=%d logit=%.4f\n", k + 1, best, (double)logits[best]);
        }
    }

    hy4_log(stdout, HY4_LOG_OK, "decoded %u tokens sequentially, final pos=%u\n", n_tokens, hy4_cpu_session_pos(s));
    hy4_cpu_session_free(s);
    hy4_cpu_model_free(m);
    return 0;
}

#ifdef HY4_WITH_CUDA
/* run the CUDA parity harness (hy4_cuda_forward.cu) for one
 * token, same scope as --cpu-forward (see hy4_cuda_forward.h). Requires
 * a working CUDA device (hy4_gpu_init() - reused from hy4_gpu.h's
 * lifetime contract even though this harness bypasses the rest of that
 * contract, see hy4_cuda_forward.h's module comment). */
static int cuda_forward(const char *path, int32_t token) {
    if (hy4_gpu_init() != 0) {
        hy4_log(stderr, HY4_LOG_ERROR, "CUDA device init failed\n");
        return 1;
    }

    hy4_cpu_model *m;
    if (hy4_cpu_model_load(&m, path) != 0) {
        hy4_log(stderr, HY4_LOG_ERROR, "failed to load %s\n", path);
        hy4_gpu_cleanup();
        return 1;
    }
    hy4_cpu_model_print_shape(m, stdout);

    uint32_t n_vocab = 0;
    float logits[1 << 18];
    int rc = hy4_cuda_forward_token(m, token, 0, logits,
                                    sizeof(logits) / sizeof(logits[0]), &n_vocab);
    if (rc != 0) {
        hy4_log(stderr, HY4_LOG_ERROR, "CUDA forward failed for token %d (n_vocab=%u)\n", token, n_vocab);
        hy4_cpu_model_free(m);
        hy4_gpu_cleanup();
        return 1;
    }
    if (n_vocab > sizeof(logits) / sizeof(logits[0])) n_vocab = sizeof(logits) / sizeof(logits[0]);

    hy4_log(stdout, HY4_LOG_OK, "CUDA forward pass OK for token=%d pos=0, n_vocab=%u\n", token, n_vocab);
    print_top10(logits, n_vocab);

    hy4_cpu_model_free(m);
    hy4_gpu_cleanup();
    return 0;
}

/* the parity test: run BOTH --cpu-forward and --cuda-forward's
 * math for the same token against the same loaded GGUF, then report
 * max absolute and max relative logit difference. See
 * hy4_cuda_forward.h's module comment for why bit-exact equality is
 * not the bar (tree-reduction rounding differs from the CPU's serial
 * sum) - this reports the discrepancy instead of asserting ==, and the
 * caller judges whether it is small enough (the CUDA parity harness:
 * target under ~1e-3 relative for F32 weights). */
static int parity_test(const char *path, int32_t token) {
    if (hy4_gpu_init() != 0) {
        hy4_log(stderr, HY4_LOG_ERROR, "CUDA device init failed\n");
        return 1;
    }

    hy4_cpu_model *m;
    if (hy4_cpu_model_load(&m, path) != 0) {
        hy4_log(stderr, HY4_LOG_ERROR, "failed to load %s\n", path);
        hy4_gpu_cleanup();
        return 1;
    }

    uint32_t n_vocab_cpu = 0, n_vocab_cuda = 0;
    static float logits_cpu[1 << 18];
    static float logits_cuda[1 << 18];
    enum { CAP = sizeof(logits_cpu) / sizeof(logits_cpu[0]) };

    int rc_cpu = hy4_cpu_forward_token(m, token, 0, logits_cpu, CAP, &n_vocab_cpu);
    int rc_cuda = hy4_cuda_forward_token(m, token, 0, logits_cuda, CAP, &n_vocab_cuda);

    if (rc_cpu != 0 || rc_cuda != 0 || n_vocab_cpu != n_vocab_cuda) {
        hy4_log(stderr, HY4_LOG_ERROR,
                "parity test setup failed: rc_cpu=%d rc_cuda=%d n_vocab_cpu=%u n_vocab_cuda=%u\n",
                rc_cpu, rc_cuda, n_vocab_cpu, n_vocab_cuda);
        hy4_cpu_model_free(m);
        hy4_gpu_cleanup();
        return 1;
    }

    uint32_t n = n_vocab_cpu < CAP ? n_vocab_cpu : CAP;
    double max_abs = 0.0, max_rel = 0.0;
    uint32_t max_abs_idx = 0;
    for (uint32_t i = 0; i < n; i++) {
        double a = (double)logits_cpu[i], b = (double)logits_cuda[i];
        double abs_diff = fabs(a - b);
        double denom = fabs(a) > 1e-6 ? fabs(a) : 1e-6;
        double rel_diff = abs_diff / denom;
        if (abs_diff > max_abs) { max_abs = abs_diff; max_abs_idx = i; }
        if (rel_diff > max_rel) max_rel = rel_diff;
    }

    hy4_log(stdout, HY4_LOG_OK, "parity test for token=%d, n_vocab=%u:\n", token, n);
    printf("  max |cpu-cuda| = %.6g at logit index %u (cpu=%.6f cuda=%.6f)\n",
           max_abs, max_abs_idx, (double)logits_cpu[max_abs_idx], (double)logits_cuda[max_abs_idx]);
    printf("  max relative diff = %.6g\n", max_rel);
    if (max_rel < 1e-3) {
        hy4_log(stdout, HY4_LOG_OK, "PASS: within 1e-3 relative tolerance\n");
    } else {
        hy4_log(stdout, HY4_LOG_WARNING, "ABOVE 1e-3 relative tolerance - investigate before trusting CUDA kernels\n");
    }

    hy4_cpu_model_free(m);
    hy4_gpu_cleanup();
    return 0;
}

/* the multi-token extension: hy4_cuda_session.cu's sequential
 * decode, same scope as --cpu-decode (real RoPE/KV-cache/DSA indexer -
 * see hy4_cuda_session.h). */
static int cuda_decode(const char *path, int32_t first_token, uint32_t n_tokens) {
    if (hy4_gpu_init() != 0) {
        hy4_log(stderr, HY4_LOG_ERROR, "CUDA device init failed\n");
        return 1;
    }

    hy4_cpu_model *m;
    if (hy4_cpu_model_load(&m, path) != 0) {
        hy4_log(stderr, HY4_LOG_ERROR, "failed to load %s\n", path);
        hy4_gpu_cleanup();
        return 1;
    }
    hy4_cpu_model_print_shape(m, stdout);

    hy4_cuda_session *s = hy4_cuda_session_open(m, n_tokens, false);
    if (!s) {
        hy4_log(stderr, HY4_LOG_ERROR, "failed to open CUDA session (max_pos=%u)\n", n_tokens);
        hy4_cpu_model_free(m);
        hy4_gpu_cleanup();
        return 1;
    }

    uint32_t n_vocab = 0;
    float logits[1 << 18];
    for (uint32_t i = 0; i < n_tokens; i++) {
        int32_t token = (int32_t)(((uint32_t)first_token + i) % m->n_vocab);
        int rc = hy4_cuda_session_decode(s, token, logits, sizeof(logits) / sizeof(logits[0]), &n_vocab);
        if (rc != 0) {
            hy4_log(stderr, HY4_LOG_ERROR, "CUDA decode failed at pos=%u token=%d (n_vocab=%u)\n",
                    hy4_cuda_session_pos(s), token, n_vocab);
            hy4_cuda_session_free(s);
            hy4_cpu_model_free(m);
            hy4_gpu_cleanup();
            return 1;
        }
        print_top10(logits, n_vocab > sizeof(logits) / sizeof(logits[0]) ? sizeof(logits) / sizeof(logits[0]) : n_vocab);
    }

    hy4_log(stdout, HY4_LOG_OK, "CUDA session decoded %u tokens sequentially, final pos=%u\n",
            n_tokens, hy4_cuda_session_pos(s));
    hy4_cuda_session_free(s);
    hy4_cpu_model_free(m);
    hy4_gpu_cleanup();
    return 0;
}

/* the multi-token parity test: runs hy4_cpu_session.c and
 * hy4_cuda_session.cu side by side over the SAME sequence of tokens,
 * comparing logits position-by-position. This is the real verification
 * that the growing KV cache, real RoPE, and DSA indexer full/shared
 * scheduling all behave identically between the two backends - the
 * single-token --parity above cannot exercise any of that (RoPE and the
 * indexer are provably no-ops at pos==0, see hy4_cpu.h).
 *
 * Pass criterion is DELIBERATELY two-part, not a single relative-diff
 * threshold like --parity's single-token test uses:
 *   1. max absolute logit difference must stay small (HY4_ABS_TOL);
 *   2. The top-1 predicted token must match at every position.
 * A naive max-relative-diff-only bar (as used by --parity) produces
 * false failures here: this harness's MoE router and DSA indexer both
 * do an exact top-k SELECTION from continuously-varying scores, and
 * near-tie scores (two experts/positions whose scores differ by less
 * than GPU-vs-CPU floating-point rounding noise) can flip which one
 * gets selected between the two backends. That flip changes which
 * logit value lands at a given vocab index by a few times, which is a
 * huge RELATIVE difference at that one index even though the absolute
 * difference is tiny and the overall output (and every top-1 decode
 * decision) is unaffected - confirmed empirically on 2026-11-07 against
 * the synthetic GGUF: 6 of 20 positions had max relative diff above
 * 1e-3 (up to ~1e-2) while EVERY position's top-1 token still matched
 * exactly between backends, and `compute-sanitizer`'s memcheck/
 * synccheck tools reported 0 errors throughout - ruling out a real bug. */
static int session_parity_test(const char *path, int32_t first_token, uint32_t n_tokens) {
    if (hy4_gpu_init() != 0) {
        hy4_log(stderr, HY4_LOG_ERROR, "CUDA device init failed\n");
        return 1;
    }

    hy4_cpu_model *m;
    if (hy4_cpu_model_load(&m, path) != 0) {
        hy4_log(stderr, HY4_LOG_ERROR, "failed to load %s\n", path);
        hy4_gpu_cleanup();
        return 1;
    }

    hy4_cpu_session *cpu_s = hy4_cpu_session_open(m, n_tokens);
    hy4_cuda_session *cuda_s = cpu_s ? hy4_cuda_session_open(m, n_tokens, false) : NULL;
    if (!cpu_s || !cuda_s) {
        hy4_log(stderr, HY4_LOG_ERROR, "failed to open session(s) (max_pos=%u)\n", n_tokens);
        if (cpu_s) hy4_cpu_session_free(cpu_s);
        hy4_cpu_model_free(m);
        hy4_gpu_cleanup();
        return 1;
    }

    static float logits_cpu[1 << 18];
    static float logits_cuda[1 << 18];
    enum { CAP = sizeof(logits_cpu) / sizeof(logits_cpu[0]) };
    const double HY4_ABS_TOL = 0.05; /* generous for F32 weights; tighten once real (non-toy) weights are used */

    double worst_abs = 0.0;
    uint32_t worst_pos = 0;
    int all_ok = 1;

    for (uint32_t i = 0; i < n_tokens; i++) {
        int32_t token = (int32_t)(((uint32_t)first_token + i) % m->n_vocab);
        uint32_t n_vocab_cpu = 0, n_vocab_cuda = 0;

        int rc_cpu = hy4_cpu_session_decode(cpu_s, token, logits_cpu, CAP, &n_vocab_cpu);
        int rc_cuda = hy4_cuda_session_decode(cuda_s, token, logits_cuda, CAP, &n_vocab_cuda);
        if (rc_cpu != 0 || rc_cuda != 0 || n_vocab_cpu != n_vocab_cuda) {
            hy4_log(stderr, HY4_LOG_ERROR,
                    "session parity setup failed at pos=%u: rc_cpu=%d rc_cuda=%d n_vocab_cpu=%u n_vocab_cuda=%u\n",
                    i, rc_cpu, rc_cuda, n_vocab_cpu, n_vocab_cuda);
            all_ok = 0;
            break;
        }

        uint32_t n = n_vocab_cpu < CAP ? n_vocab_cpu : CAP;
        double max_abs = 0.0;
        uint32_t max_abs_idx = 0, top1_cpu = 0, top1_cuda = 0;
        for (uint32_t j = 0; j < n; j++) {
            double a = (double)logits_cpu[j], b = (double)logits_cuda[j];
            double abs_diff = fabs(a - b);
            if (abs_diff > max_abs) { max_abs = abs_diff; max_abs_idx = j; }
            if (logits_cpu[j] > logits_cpu[top1_cpu]) top1_cpu = j;
            if (logits_cuda[j] > logits_cuda[top1_cuda]) top1_cuda = j;
        }
        bool top1_match = top1_cpu == top1_cuda;
        bool pos_ok = max_abs < HY4_ABS_TOL && top1_match;
        printf("  pos=%u token=%d: max|cpu-cuda|=%.6g (idx %u) top1_cpu=%u top1_cuda=%u%s\n",
               i, token, max_abs, max_abs_idx, top1_cpu, top1_cuda, pos_ok ? "" : "  <-- MISMATCH");
        if (max_abs > worst_abs) { worst_abs = max_abs; worst_pos = i; }
        if (!pos_ok) all_ok = 0;
    }

    if (all_ok) {
        hy4_log(stdout, HY4_LOG_OK, "session-parity PASS: all %u positions' top-1 token matched and stayed "
                                    "within %.3g absolute logit tolerance (worst pos=%u, max_abs=%.6g)\n",
                n_tokens, HY4_ABS_TOL, worst_pos, worst_abs);
    } else {
        hy4_log(stdout, HY4_LOG_WARNING, "session-parity FAIL: a top-1 mismatch or absolute diff above %.3g "
                                         "occurred (worst pos=%u, max_abs=%.6g) - investigate\n",
                HY4_ABS_TOL, worst_pos, worst_abs);
    }

    hy4_cpu_session_free(cpu_s);
    hy4_cuda_session_free(cuda_s);
    hy4_cpu_model_free(m);
    hy4_gpu_cleanup();
    return all_ok ? 0 : 1;
}

/* the "wire the streaming cache into a real MoE kernel" item,
 * verified end-to-end: opens a hy4_cuda_session with
 * stream_routed_experts=true (hy4_cuda_session.h) so every routed-
 * expert tensor is fetched per-token through
 * hy4_gpu_stream_expert_cache_* (hy4_cuda_stream.cu) - reading the
 * SAME GGUF file via pread(m->gguf.fd) that hy4_cpu_session_decode
 * reads via its mmap - instead of hy4_cuda_decode's bulk-upload-
 * everything-up-front path. Compares against the CPU session with the
 * SAME two-part criterion as --session-parity (absolute-diff floor +
 * exact top-1 agreement, not a single relative-diff threshold - see
 * that function's comment for why), confirming the streamed path is
 * numerically equivalent to both the already-verified non-streamed
 * CUDA session AND the CPU reference, not just "doesn't crash". */
static int stream_decode_parity_test(const char *path, int32_t first_token, uint32_t n_tokens) {
    if (hy4_gpu_init() != 0) {
        hy4_log(stderr, HY4_LOG_ERROR, "CUDA device init failed\n");
        return 1;
    }

    hy4_cpu_model *m;
    if (hy4_cpu_model_load(&m, path) != 0) {
        hy4_log(stderr, HY4_LOG_ERROR, "failed to load %s\n", path);
        hy4_gpu_cleanup();
        return 1;
    }

    /* Register the GGUF's real fd for pread-based streaming (hy4_gpu.h's
     * precondition on hy4_gpu_set_model_fd) and size the cache budget
     * generously above n_expert_used - this CLI is a correctness check,
     * not a deployment tuning exercise (that is the real-weight bring-up's
     * job, once real weights exist to measure a real hit rate against).
     * Ideally the budget covers at least 2*n_expert so the look-ahead
     * prefetch (hy4_fwd_moe_ffn_streamed's next_D parameter, see
     * hy4_cuda_kernels.cuh) has room to reserve a victim set disjoint
     * from the layer still "in use" - hy4_gpu_stream_expert_cache_prefetch's
     * own capacity guard in hy4_cuda_stream.cu requires exactly this and
     * silently no-ops (degrading to a synchronous cold load next layer,
     * not a correctness issue) if the budget is smaller.
     *
     * 2026-11-07 (the dequant-in-streaming fix):
     * "2*n_expert slots" is only affordable for the small synthetic
     * test GGUF (8 experts/layer). At REAL Hy4 scale (256 experts/layer,
     * each slot now correctly sized by its DEQUANTIZED F32 byte count,
     * not the on-disk quantized byte count - see this fix's own commit
     * message) 2*256=512 slots would need ~72 GiB of VRAM, confirmed by
     * a direct cudaMalloc failure against the real downloaded GGUF
     * before this adjustment - nowhere near the T4's ~14.6 GiB. Cap the
     * budget so its estimated VRAM stays under a conservative 4 GiB
     * (leaves headroom for the session's global tensors/KV caches
     * alongside it), falling back further to at least 2*n_expert_used
     * (the minimum this CLI's single-token-at-a-time correctness check
     * actually needs - prefetch is a performance optimization, not a
     * correctness requirement, and silently no-ops rather than failing
     * when the budget can't satisfy its capacity guard, exactly as the
     * paragraph above already documents). This necessarily sacrifices
     * the look-ahead prefetch's benefit at real Hy4 scale - extending
     * hy4_gpu_stream_expert_cache_prefetch's contract to a predicted/
     * speculative id list (already flagged as a known gap in
     * hy4_cuda_stream.cu's module header) is the real fix for that,
     * not a CLI budget tweak, and remains later work. */
    if (hy4_gpu_set_model_fd(m->gguf.fd) != 0) {
        hy4_log(stderr, HY4_LOG_ERROR, "hy4_gpu_set_model_fd failed\n");
        hy4_cpu_model_free(m);
        hy4_gpu_cleanup();
        return 1;
    }
    {
        uint32_t budget = 2 * m->n_expert;
        uint64_t bytes_per_slot = 3ull * m->n_embd * m->n_ff_exp * sizeof(float); /* gate+up+down, all F32-sized */
        const uint64_t vram_cap = 4ull * 1024 * 1024 * 1024; /* conservative 4 GiB ceiling for this cache alone */
        if (bytes_per_slot > 0 && (uint64_t)budget * bytes_per_slot > vram_cap) {
            budget = (uint32_t)(vram_cap / bytes_per_slot);
        }
        uint32_t floor_budget = 2 * m->n_expert_used;
        if (budget < floor_budget) budget = floor_budget;
        hy4_gpu_set_streaming_expert_cache_budget(budget);
    }

    hy4_cpu_session *cpu_s = hy4_cpu_session_open(m, n_tokens);
    hy4_cuda_session *cuda_s = cpu_s ? hy4_cuda_session_open(m, n_tokens, true) : NULL;
    if (!cpu_s || !cuda_s) {
        hy4_log(stderr, HY4_LOG_ERROR, "failed to open session(s) (max_pos=%u)\n", n_tokens);
        if (cpu_s) hy4_cpu_session_free(cpu_s);
        hy4_cpu_model_free(m);
        hy4_gpu_cleanup();
        return 1;
    }

    static float logits_cpu[1 << 18];
    static float logits_cuda[1 << 18];
    enum { CAP = sizeof(logits_cpu) / sizeof(logits_cpu[0]) };
    /* 0.05 was calibrated against the tiny synthetic F32 test GGUF only
     * (n_embd=64, 3 layers) - confirmed TOO TIGHT for real Hy4 scale
     * (78 real layers, mixed Q2_K/Q5_K/Q6_K/Q8_0/IQ2_XS quantization)
     * by direct test on 2026-11-07 against the real downloaded GGUF:
     * two independent tokens (5 and 1000) both got a top-1 MATCH
     * (603 and 64 respectively, matching this project's separately
     * verified llama.cpp ground truth for the same tokens - see
     * the "first real-weight CPU llama.cpp-parity
     * verification" entry) but max abs diff of 1.12/2.32 respectively,
     * both comfortably above 0.05 - this is accumulated GPU-tree-vs-
     * CPU-serial-sum floating point/quantization noise through 78 real
     * layers, the same order of magnitude already observed between the
     * CPU reference and llama.cpp independently (~0.57-0.69 there), not
     * a new bug introduced by the CUDA backend. Left at 0.05 here since
     * raising it blindly would also hide a REAL future regression on
     * the small synthetic GGUF this constant was actually calibrated
     * against - a real per-scale tolerance (e.g. derived from n_layer)
     * is later work, not a one-line tweak. Treat a FAIL
     * here against REAL weights as inconclusive on its own; always
     * cross-check the reported top-1 ids against this project's own
     * independent llama.cpp-parity numbers before concluding there is
     * an actual bug. */
    const double HY4_ABS_TOL = 0.05; /* calibrated for the synthetic F32 toy GGUF only - see comment above */

    double worst_abs = 0.0;
    uint32_t worst_pos = 0;
    int all_ok = 1;

    for (uint32_t i = 0; i < n_tokens; i++) {
        int32_t token = (int32_t)(((uint32_t)first_token + i) % m->n_vocab);
        uint32_t n_vocab_cpu = 0, n_vocab_cuda = 0;

        int rc_cpu = hy4_cpu_session_decode(cpu_s, token, logits_cpu, CAP, &n_vocab_cpu);
        int rc_cuda = hy4_cuda_session_decode(cuda_s, token, logits_cuda, CAP, &n_vocab_cuda);
        if (rc_cpu != 0 || rc_cuda != 0 || n_vocab_cpu != n_vocab_cuda) {
            hy4_log(stderr, HY4_LOG_ERROR,
                    "stream-decode parity setup failed at pos=%u: rc_cpu=%d rc_cuda=%d n_vocab_cpu=%u n_vocab_cuda=%u\n",
                    i, rc_cpu, rc_cuda, n_vocab_cpu, n_vocab_cuda);
            all_ok = 0;
            break;
        }

        uint32_t n = n_vocab_cpu < CAP ? n_vocab_cpu : CAP;
        double max_abs = 0.0;
        uint32_t max_abs_idx = 0, top1_cpu = 0, top1_cuda = 0;
        for (uint32_t j = 0; j < n; j++) {
            double a = (double)logits_cpu[j], b = (double)logits_cuda[j];
            double abs_diff = fabs(a - b);
            if (abs_diff > max_abs) { max_abs = abs_diff; max_abs_idx = j; }
            if (logits_cpu[j] > logits_cpu[top1_cpu]) top1_cpu = j;
            if (logits_cuda[j] > logits_cuda[top1_cuda]) top1_cuda = j;
        }
        bool top1_match = top1_cpu == top1_cuda;
        bool pos_ok = max_abs < HY4_ABS_TOL && top1_match;
        printf("  pos=%u token=%d: max|cpu-cuda_streamed|=%.6g (idx %u) top1_cpu=%u top1_cuda=%u%s\n",
               i, token, max_abs, max_abs_idx, top1_cpu, top1_cuda, pos_ok ? "" : "  <-- MISMATCH");
        if (max_abs > worst_abs) { worst_abs = max_abs; worst_pos = i; }
        if (!pos_ok) all_ok = 0;
    }

    if (all_ok) {
        hy4_log(stdout, HY4_LOG_OK, "stream-decode-parity PASS: all %u positions' top-1 token matched and stayed "
                                    "within %.3g absolute logit tolerance vs the CPU reference (worst pos=%u, max_abs=%.6g) "
                                    "- the streamed MoE FFN path (hy4_gpu_stream_expert_cache_*) is numerically "
                                    "equivalent to bulk-upload\n",
                n_tokens, HY4_ABS_TOL, worst_pos, worst_abs);
    } else {
        hy4_log(stdout, HY4_LOG_WARNING, "stream-decode-parity FAIL: a top-1 mismatch or absolute diff above %.3g "
                                         "occurred (worst pos=%u, max_abs=%.6g) - investigate\n",
                HY4_ABS_TOL, worst_pos, worst_abs);
    }

    hy4_cpu_session_free(cpu_s);
    hy4_cuda_session_free(cuda_s);
    hy4_prefetch_release();
    hy4_devpool_trim();
    hy4_resident_release();
    hy4_pinned_release();
    hy4_gpu_stream_expert_cache_release_resident();
    hy4_cpu_model_free(m);
    hy4_gpu_cleanup();
    return all_ok ? 0 : 1;
}

/* the first item: hy4_gpu_stream_expert_cache_* correctness and
 * basic-timing check against SYNTHETIC data (not a real GGUF - the
 * real MoE kernels that would consume these cached slots don't exist
 * yet either, see hy4_gpu.h). Builds a scratch file of N fake "experts"
 * (gate/up/down tensors filled with a per-expert byte pattern so a
 * wrong offset/stride shows up as readable corruption, not silently),
 * then:
 *   1. loads a batch of selected ids smaller than the cache budget
 *      (should all be cold misses the first time) and verifies every
 *      byte of every cached slot matches its expert's expected pattern;
 *   2. re-requests the SAME ids (should all be warm hits - verified
 *      indirectly by it completing without re-reading, timed separately);
 *   3. requests a batch of ids LARGER than the cache budget to force
 *      LRU eviction, and verifies the surviving cache contents are
 *      still byte-correct for whichever ids ended up resident;
 *   4. exercises hy4_gpu_stream_expert_cache_prefetch for a "next"
 *      layer's full expert range while "current" is still logically
 *      in use, then finishes it and verifies those slots too.
 * This is a diagnostic, not part of the shipped engine's hot path. */
static int die_stream(const char *msg) {
    hy4_log(stderr, HY4_LOG_ERROR, "%s\n", msg);
    hy4_gpu_cleanup();
    return 1;
}

static void fill_expert_pattern(unsigned char *buf, uint64_t bytes, uint32_t expert, int part) {
    /* part: 0=gate 1=up 2=down - folded into the pattern so swapping
     * gate/up/down offsets by mistake is also detectable, not just
     * swapping expert ids. */
    for (uint64_t i = 0; i < bytes; i++) buf[i] = (unsigned char)((expert * 3 + part + (int)i) & 0xff);
}

static int verify_expert_pattern(const hy4_gpu_tensor *cache, uint64_t slot_bytes, uint32_t slot,
                                 uint32_t expert, int part, const char *what) {
    unsigned char *host = malloc((size_t)slot_bytes);
    if (!host) return 0;
    int ok = hy4_gpu_tensor_read(cache, (uint64_t)slot * slot_bytes, host, slot_bytes) == 0;
    if (ok) {
        for (uint64_t i = 0; i < slot_bytes; i++) {
            unsigned char expect = (unsigned char)((expert * 3 + part + (int)i) & 0xff);
            if (host[i] != expect) {
                hy4_log(stderr, HY4_LOG_ERROR,
                        "%s slot %u (expert %u) byte %llu: got 0x%02x, want 0x%02x\n",
                        what, slot, expert, (unsigned long long)i, host[i], expect);
                ok = 0;
                break;
            }
        }
    }
    free(host);
    return ok;
}

/* retires the F32 device allocation, so --stream-test must
 * verify the COMPRESSED region when the raw loader is on. The synthetic
 * table's 256 KiB parts are already 128-byte aligned, hence
 * raw_stride == on_disk_bytes and verify_expert_pattern()'s stride stays
 * byte-for-byte identical. With the raw loader off this is exactly the
 * original slot_pointers() call. */
static void stream_test_cache_ptrs(hy4_gpu_tensor **gate_cache, hy4_gpu_tensor **up_cache,
                                   hy4_gpu_tensor **down_cache, hy4_gpu_tensor **slot_ids) {
    hy4_gpu_stream_expert_cache_slot_pointers(gate_cache, up_cache, down_cache, slot_ids);
    if (gate_cache && up_cache && down_cache &&
        hy4_gpu_stream_expert_cache_raw_loader_active())
        hy4_gpu_stream_expert_cache_raw_pointers(gate_cache, up_cache, down_cache);
}

static int stream_test(void) {
    if (hy4_gpu_init() != 0) return die_stream("CUDA device init failed");

    enum { N_EXPERT = 16, GATE_BYTES = 256 * 1024, DOWN_BYTES = 256 * 1024 }; /* small but multi-chunk vs the 8MiB stage buffer path at scale */
    const char *path = "/tmp/hy4_stream_test.bin";
    uint64_t gate_off = 0;
    uint64_t up_off = gate_off + (uint64_t)N_EXPERT * GATE_BYTES;
    uint64_t down_off = up_off + (uint64_t)N_EXPERT * GATE_BYTES;
    uint64_t file_bytes = down_off + (uint64_t)N_EXPERT * DOWN_BYTES;

    FILE *f = fopen(path, "wb");
    if (!f) return die_stream("failed to create synthetic stream-test file");
    unsigned char *buf = malloc(GATE_BYTES > DOWN_BYTES ? GATE_BYTES : DOWN_BYTES);
    if (!buf) { fclose(f); return die_stream("out of memory"); }
    for (uint32_t e = 0; e < N_EXPERT; e++) { fill_expert_pattern(buf, GATE_BYTES, e, 0); fwrite(buf, 1, GATE_BYTES, f); }
    for (uint32_t e = 0; e < N_EXPERT; e++) { fill_expert_pattern(buf, GATE_BYTES, e, 1); fwrite(buf, 1, GATE_BYTES, f); }
    for (uint32_t e = 0; e < N_EXPERT; e++) { fill_expert_pattern(buf, DOWN_BYTES, e, 2); fwrite(buf, 1, DOWN_BYTES, f); }
    free(buf);
    fclose(f);

    int fd = open(path, O_RDONLY);
    if (fd < 0) return die_stream("failed to reopen synthetic stream-test file");
    if (hy4_gpu_set_model_fd(fd) != 0) { close(fd); return die_stream("hy4_gpu_set_model_fd failed"); }

    hy4_gpu_stream_expert_table table = {0};
    table.model_map = NULL; /* unused by this simplified pread-based implementation */
    table.model_size = file_bytes;
    table.layer = 0;
    table.n_total_expert = N_EXPERT;
    table.gate_offset = gate_off;
    table.up_offset = up_off;
    table.down_offset = down_off;
    table.gate_expert_bytes = GATE_BYTES;
    table.down_expert_bytes = DOWN_BYTES;
    /* This synthetic test's "experts" are raw opaque byte patterns, not
     * real quantized tensor data - HY4_TENSOR_F32 makes the streaming
     * cache treat GATE_BYTES/DOWN_BYTES on-disk bytes as already-F32
     * (its zero-copy fast path, the 2026-11-07
     * dequant-in-streaming fix - see hy4_gpu_stream_expert_table's
     * comment in hy4_gpu.h), matching this test's own byte-for-byte
     * verify_expert_pattern checks exactly (no dequant step should run
     * here at all). */
    table.gate_type = HY4_TENSOR_F32;
    table.down_type = HY4_TENSOR_F32;
    table.gate_elements = GATE_BYTES / sizeof(float);
    table.down_elements = DOWN_BYTES / sizeof(float);
    /* Single-shard synthetic test file - all three tensors' bytes live
     * in the SAME file, so all three per-tensor fds alias the same
     * open fd (the multi-shard streaming fix,
     * 2026-11-07 - see hy4_gpu_stream_expert_table's comment in
     * hy4_gpu.h for why these fields exist separately for a real
     * multi-shard GGUF, where they would generally differ). */
    table.gate_fd = fd;
    table.up_fd = fd;
    table.down_fd = fd;

    hy4_gpu_set_streaming_expert_cache_budget(8); /* smaller than N_EXPERT=16: forces eviction in step 3 */

    /* Step 1: cold load of 4 ids, all unique, well within budget. */
    int32_t ids1[4] = {2, 5, 9, 2}; /* includes one duplicate on purpose (dedup path) */
    if (!hy4_gpu_stream_expert_cache_begin_selected_load(&table, ids1, 4)) { close(fd); return die_stream("step1 begin_selected_load failed"); }
    if (!hy4_gpu_stream_expert_pending_load_finish()) { close(fd); return die_stream("step1 pending_load_finish failed"); }

    hy4_gpu_tensor *gate_cache = NULL, *up_cache = NULL, *down_cache = NULL, *slot_ids = NULL;
    stream_test_cache_ptrs(&gate_cache, &up_cache, &down_cache, &slot_ids);
    if (!gate_cache || !up_cache || !down_cache || !slot_ids) { close(fd); return die_stream("step1 slot pointers missing"); }

    int32_t slot_ids_host[4];
    if (hy4_gpu_tensor_read(slot_ids, 0, slot_ids_host, sizeof(slot_ids_host)) != 0) { close(fd); return die_stream("step1 slot id readback failed"); }
    hy4_log(stdout, HY4_LOG_OK, "step1: selected ids {2,5,9,2} -> cache slots {%d,%d,%d,%d}\n",
            slot_ids_host[0], slot_ids_host[1], slot_ids_host[2], slot_ids_host[3]);

    int ok = 1;
    ok &= verify_expert_pattern(gate_cache, GATE_BYTES, (uint32_t)slot_ids_host[0], 2, 0, "step1 gate");
    ok &= verify_expert_pattern(up_cache, GATE_BYTES, (uint32_t)slot_ids_host[0], 2, 1, "step1 up");
    ok &= verify_expert_pattern(down_cache, DOWN_BYTES, (uint32_t)slot_ids_host[0], 2, 2, "step1 down");
    ok &= verify_expert_pattern(gate_cache, GATE_BYTES, (uint32_t)slot_ids_host[1], 5, 0, "step1 gate");
    ok &= verify_expert_pattern(gate_cache, GATE_BYTES, (uint32_t)slot_ids_host[2], 9, 0, "step1 gate");
    if (slot_ids_host[0] != slot_ids_host[3]) { hy4_log(stderr, HY4_LOG_ERROR, "step1: duplicate id 2 got different slots\n"); ok = 0; }
    if (!ok) { close(fd); return die_stream("step1 byte verification failed"); }
    hy4_log(stdout, HY4_LOG_OK, "step1 PASS: cold load of 3 unique experts (+1 dup), all bytes verified correct\n");

    /* Step 2: re-request the SAME ids - should be warm hits (same slots). */
    int32_t slot_ids_host2[4];
    if (!hy4_gpu_stream_expert_cache_begin_selected_load(&table, ids1, 4)) { close(fd); return die_stream("step2 begin_selected_load failed"); }
    if (!hy4_gpu_stream_expert_pending_load_finish()) { close(fd); return die_stream("step2 pending_load_finish failed"); }
    hy4_gpu_stream_expert_cache_slot_pointers(NULL, NULL, NULL, &slot_ids);
    if (hy4_gpu_tensor_read(slot_ids, 0, slot_ids_host2, sizeof(slot_ids_host2)) != 0) { close(fd); return die_stream("step2 slot id readback failed"); }
    if (memcmp(slot_ids_host, slot_ids_host2, sizeof(slot_ids_host)) != 0) {
        hy4_log(stderr, HY4_LOG_WARNING, "step2: warm re-request got different slots than the cold load "
                "(not necessarily wrong, but unexpected for an empty-between-calls cache)\n");
    } else {
        hy4_log(stdout, HY4_LOG_OK, "step2 PASS: warm re-request hit the same slots as the cold load\n");
    }

    /* Step 3: request 10 unique ids against an 8-slot budget - forces
     * eviction. Verify whichever experts the cache reports as resident
     * are byte-correct (we don't assert WHICH 8 survive - that's an LRU
     * policy detail - only that whatever IS cached is not corrupted). */
    int32_t ids3[10];
    for (int i = 0; i < 10; i++) ids3[i] = i; /* experts 0..9 */
    if (!hy4_gpu_stream_expert_cache_begin_selected_load(&table, ids3, 10)) { close(fd); return die_stream("step3 begin_selected_load failed"); }
    if (!hy4_gpu_stream_expert_pending_load_finish()) { close(fd); return die_stream("step3 pending_load_finish failed"); }
    stream_test_cache_ptrs(&gate_cache, &up_cache, &down_cache, &slot_ids);
    int32_t slot_ids_host3[10];
    if (hy4_gpu_tensor_read(slot_ids, 0, slot_ids_host3, sizeof(slot_ids_host3)) != 0) { close(fd); return die_stream("step3 slot id readback failed"); }
    ok = 1;
    for (int i = 0; i < 10; i++) {
        ok &= verify_expert_pattern(gate_cache, GATE_BYTES, (uint32_t)slot_ids_host3[i], (uint32_t)ids3[i], 0, "step3 gate");
        ok &= verify_expert_pattern(up_cache, GATE_BYTES, (uint32_t)slot_ids_host3[i], (uint32_t)ids3[i], 1, "step3 up");
        ok &= verify_expert_pattern(down_cache, DOWN_BYTES, (uint32_t)slot_ids_host3[i], (uint32_t)ids3[i], 2, "step3 down");
    }
    if (!ok) { close(fd); return die_stream("step3 byte verification failed after eviction"); }
    hy4_log(stdout, HY4_LOG_OK, "step3 PASS: 10 unique experts loaded against an 8-slot budget "
                                "(forced LRU eviction), all resident bytes verified correct\n");

    /* Step 4: prefetch. Reset to a clean, larger-budget cache first so
     * the prefetch contract's capacity guard (slots >= current's +
     * next's n_total_expert, mirroring ds4's same check) can actually
     * pass - step3 deliberately left a tight 10-slot/16-expert cache
     * behind, which is realistic for the eviction test but too small
     * for ANY two 16-expert tables to prefetch between. "current" and
     * "next" here are two DISJOINT 4-expert sub-ranges of the same
     * synthetic file (experts 0-3 and 4-7, via shifted offsets) -
     * standing in for two different real model layers' expert tensor
     * regions, which in a real GGUF would indeed be disjoint file
     * ranges with their own n_total_expert. */
    hy4_gpu_stream_expert_cache_release_resident();
    hy4_gpu_set_streaming_expert_cache_budget(8); /* >= 4+4, satisfies the prefetch capacity guard */

    hy4_gpu_stream_expert_table cur4 = table;
    cur4.n_total_expert = 4; /* experts 0..3 */

    hy4_gpu_stream_expert_table next4 = table;
    next4.n_total_expert = 4; /* experts 4..7, via shifted base offsets (expert 0 in next4 == real expert 4) */
    next4.gate_offset = table.gate_offset + 4ull * GATE_BYTES;
    next4.up_offset   = table.up_offset   + 4ull * GATE_BYTES;
    next4.down_offset = table.down_offset + 4ull * DOWN_BYTES;

    /* Seed "current" (experts 0..3) so the cache is sized/typed before
     * prefetching "next" into the remaining slots. */
    int32_t ids_cur[4] = {0, 1, 2, 3};
    if (!hy4_gpu_stream_expert_cache_begin_selected_load(&cur4, ids_cur, 4)) { close(fd); return die_stream("step4 seed begin_selected_load failed"); }
    if (!hy4_gpu_stream_expert_pending_load_finish()) { close(fd); return die_stream("step4 seed pending_load_finish failed"); }

    int rc_prefetch = hy4_gpu_stream_expert_cache_prefetch(&cur4, &next4);
    if (!rc_prefetch) { close(fd); return die_stream("step4 prefetch call rejected (capacity guard or bad args) - see stderr above"); }
    hy4_gpu_stream_expert_cache_prefetch_finish(false);

    /* Verify: request next4's ids (real experts 4..7) - these should now
     * be warm from the prefetch (cache lookup resolves them without a
     * fresh pread, though this test does not distinguish hit from a
     * fallback miss-read - both are "correct" outcomes; what matters is
     * the API round-trip is coherent and the bytes are right). */
    int32_t ids_next[4] = {0, 1, 2, 3}; /* indices within next4's 4-expert range -> real experts 4..7 */
    if (!hy4_gpu_stream_expert_cache_begin_selected_load(&next4, ids_next, 4)) { close(fd); return die_stream("step4 verify begin_selected_load failed"); }
    if (!hy4_gpu_stream_expert_pending_load_finish()) { close(fd); return die_stream("step4 verify pending_load_finish failed"); }
    stream_test_cache_ptrs(&gate_cache, &up_cache, &down_cache, &slot_ids);
    int32_t slot_ids_host4[4];
    if (hy4_gpu_tensor_read(slot_ids, 0, slot_ids_host4, sizeof(slot_ids_host4)) != 0) { close(fd); return die_stream("step4 slot id readback failed"); }
    ok = 1;
    for (int i = 0; i < 4; i++) {
        uint32_t real_expert = 4 + (uint32_t)ids_next[i]; /* next4's virtual id i == real synthetic expert 4+i */
        ok &= verify_expert_pattern(gate_cache, GATE_BYTES, (uint32_t)slot_ids_host4[i], real_expert, 0, "step4 gate");
        ok &= verify_expert_pattern(up_cache, GATE_BYTES, (uint32_t)slot_ids_host4[i], real_expert, 1, "step4 up");
        ok &= verify_expert_pattern(down_cache, DOWN_BYTES, (uint32_t)slot_ids_host4[i], real_expert, 2, "step4 down");
    }
    if (!ok) { close(fd); return die_stream("step4 byte verification failed after prefetch"); }
    hy4_log(stdout, HY4_LOG_OK, "step4 PASS: background prefetch of a disjoint 4-expert range "
                                "completed and its bytes verified correct\n");

    hy4_gpu_stream_expert_cache_release_resident();
    close(fd);
    remove(path);
    hy4_gpu_cleanup();
    hy4_log(stdout, HY4_LOG_OK, "stream-test: ALL STEPS PASSED\n");
    return 0;
}
#endif /* HY4_WITH_CUDA */

/* =============================================================================
 * prompt tokenizer + real generation loop
 *
 * Everything above this line is a correctness/parity harness: it feeds a
 * synthetic `(first_token + i) % n_vocab` sequence and only prints top-k
 * logits. The code below closes the loop that was missing for "running the
 * model": UTF-8 text -> token ids (hy4_tokenizer.c) -> sequential decode
 * (prefill) -> sample the next token -> FEED THAT TOKEN BACK IN -> decode
 * generated ids back to text, stopping at EOS.
 *
 * Both backends share one loop through a decode callback. On a CUDA build
 * the default backend is the streamed CUDA session (the ONLY path that
 * fits real Hy4 weights in the T4's 16 GB - see stream_decode_parity_test
 * and the real-weight bring-up); set HY4_BACKEND=cpu to force the CPU
 * reference. `make cpu` builds link none of the CUDA objects, so the CPU
 * path is what that build uses.
 * ============================================================================= */

/* hy4_sample_logits was MOVED (unchanged) into hy4_engine.c.
 * hy4.h still declares it, and generation_loop below still calls it. */

static int32_t greedy_argmax(const float *logits, uint32_t n) {
    uint32_t best = 0;
    for (uint32_t i = 1; i < n; i++) if (logits[i] > logits[best]) best = i;
    return (int32_t)best;
}

typedef int (*hy4_decode_one)(void *ctx, int32_t token, float *logits,
                              uint32_t cap, uint32_t *n_vocab);

/* one-shot prompt prefill. The CUDA implementation inverts the
 * layer/token loops so each layer's weights are uploaded only ONCE for
 * the entire prompt; the CPU reference stays sequential (synthetic test
 * GGUFs are tiny, so there is nothing to optimise there, and keeping it
 * sequential makes the batched CUDA path independently verifiable). */
typedef int (*hy4_prefill_batch)(void *ctx, const int32_t *tokens, uint32_t n,
                                 float *logits, uint32_t cap, uint32_t *n_vocab);

static int decode_cpu_session(void *ctx, int32_t token, float *logits,
                              uint32_t cap, uint32_t *n_vocab) {
    return hy4_cpu_session_decode((hy4_cpu_session *)ctx, token, logits, cap, n_vocab);
}

static int prefill_cpu_session(void *ctx, const int32_t *tokens, uint32_t n,
                                float *logits, uint32_t cap, uint32_t *n_vocab) {
    for (uint32_t i = 0; i < n; i++) {
        if (hy4_cpu_session_decode((hy4_cpu_session *)ctx, tokens[i], logits, cap, n_vocab) != 0)
            return -1;
    }
    return 0;
}

#ifdef HY4_WITH_CUDA
static int decode_cuda_streamed_session(void *ctx, int32_t token, float *logits,
                                        uint32_t cap, uint32_t *n_vocab) {
    return hy4_cuda_session_decode((hy4_cuda_session *)ctx, token, logits, cap, n_vocab);
}

static int prefill_cuda_streamed_session(void *ctx, const int32_t *tokens, uint32_t n,
                                          float *logits, uint32_t cap, uint32_t *n_vocab) {
    return hy4_cuda_session_prefill((hy4_cuda_session *)ctx, tokens, n, logits, cap, n_vocab);
}
#endif

/* HY4_DUMP_LOGITS=/tmp/foo writes the raw logits buffer at each sampling
 * step to foo.<step>.f32. Used to BIT-COMPARE optimisation A/B runs on
 * real weights, where top-1 agreement alone is not a strong enough
 * correctness check (a 120832-way argmax hides small numeric drift). */
static void maybe_dump_logits(const float *logits, uint32_t n, uint32_t step) {
    const char *prefix = getenv("HY4_DUMP_LOGITS");
    if (!prefix || !*prefix) return;
    char path[1024];
    snprintf(path, sizeof(path), "%s.%u.f32", prefix, step);
    FILE *f = fopen(path, "wb");
    if (!f) { fprintf(stderr, "hy4: cannot write logits dump %s\n", path); return; }
    size_t wrote = fwrite(logits, sizeof(float), n, f);
    fclose(f);
    if (wrote != n) fprintf(stderr, "hy4: short logits dump %s\n", path);
}

static int generation_loop(hy4_tokenizer *tok, const int32_t *prompt_ids, uint32_t n_prompt,
                           uint32_t n_predict, hy4_decode_one decode,
                           hy4_prefill_batch prefill, void *ctx,
                           const char *prefill_label) {
    static float logits[1 << 18];   /* n_vocab=120832 for real Hy4 (the CLI buffer fix) */
    enum { CAP = sizeof(logits) / sizeof(logits[0]) };
    uint32_t n_vocab = 0;

    if (prefill) {
        if (prefill(ctx, prompt_ids, n_prompt, logits, CAP, &n_vocab) != 0) {
            hy4_log(stderr, HY4_LOG_ERROR, "batched prefill of %u token(s) failed\n", n_prompt);
            return 1;
        }
        hy4_log(stdout, HY4_LOG_PREFILL, "prefill %u token(s) in one pass (%s)\n",
                n_prompt, prefill_label ? prefill_label : "sequential");
        for (uint32_t i = 0; i < n_prompt; i++) {
            hy4_log(stdout, HY4_LOG_PREFILL, "  pos=%u token=%d%s%s%s\n", i, prompt_ids[i],
                    tok ? " [" : "", tok ? hy4_tokenizer_token_text(tok, prompt_ids[i]) : "",
                    tok ? "]" : "");
        }
    } else {
        for (uint32_t i = 0; i < n_prompt; i++) {
            if (decode(ctx, prompt_ids[i], logits, CAP, &n_vocab) != 0) {
                hy4_log(stderr, HY4_LOG_ERROR, "prefill decode failed at pos=%u token=%d\n", i, prompt_ids[i]);
                return 1;
            }
            hy4_log(stdout, HY4_LOG_PREFILL, "prefill pos=%u token=%d%s%s%s\n", i, prompt_ids[i],
                    tok ? " [" : "", tok ? hy4_tokenizer_token_text(tok, prompt_ids[i]) : "",
                    tok ? "]" : "");
        }
    }
    if (n_vocab == 0) { hy4_log(stderr, HY4_LOG_ERROR, "no logits produced\n"); return 1; }
    if (n_vocab > CAP) {
        hy4_log(stdout, HY4_LOG_WARNING, "n_vocab=%u exceeds CLI logits buffer %d - sampling over a truncated prefix\n",
                n_vocab, CAP);
        n_vocab = CAP;
    }

    /* Optional sampling knobs; everything defaults to greedy. */
    float temperature = 0.0f, top_p = 1.0f, min_p = 0.0f;
    int top_k = 0;
    const char *e;
    if ((e = getenv("HY4_TEMPERATURE"))) temperature = strtof(e, NULL);
    if ((e = getenv("HY4_TOP_K"))) top_k = atoi(e);
    if ((e = getenv("HY4_TOP_P"))) top_p = strtof(e, NULL);
    if ((e = getenv("HY4_MIN_P"))) min_p = strtof(e, NULL);
    bool sampled = temperature > 0.0f || top_k > 0 || top_p < 1.0f || min_p > 0.0f;
    uint64_t rng = 0x9e3779b97f4a7c15ull;
    /* opt-in CLI RNG seed, DEFAULT OFF. Unset / empty leaves
     * `rng` at the hard-coded constant above with ZERO extra output, so
     * the default generation path is unchanged. A
     * non-empty value must be an all-decimal-digit uint64; anything
     * else FAILS CLOSED (one stderr line, rc != 0). This exists solely
     * so a CLI run can use the SAME seed as a --serve per-request
     * sampler, making sampled-mode cross-path logits comparable. */
    const char *s43 = getenv("HY4_SEED");
    if (s43 && *s43) {
        const char *p43 = s43;
        while (*p43 >= '0' && *p43 <= '9') p43++;
        if (*p43) {
            fprintf(stderr, "hy4: HY4_SEED must be all decimal digits\n");
            return -1;
        }
        rng = (uint64_t)strtoull(s43, NULL, 10);
    }
    maybe_dump_logits(logits, n_vocab, 0); /* step 0 = end of prefill */

    uint32_t generated = 0;
    int rc = 0;
    for (uint32_t k = 0; k < n_predict; k++) {
        int32_t next = sampled
            ? hy4_sample_logits(logits, (int)n_vocab, temperature, top_k, top_p, min_p, &rng)
            : greedy_argmax(logits, n_vocab);
        if (next < 0) break;
        if (tok && hy4_tokenizer_eos(tok) == next) {
            hy4_log(stdout, HY4_LOG_GENERATION, "\n[EOS token %d - generation stopped]\n", next);
            break;
        }

        if (tok) {
            char text[1024];
            size_t n = hy4_tokenizer_decode_token(tok, next, text, sizeof(text));
            fwrite(text, 1, n, stdout);   /* raw bytes: a UTF-8 char may span tokens */
        } else {
            printf("[%d]", next);        /* --generate-ids: no tokenizer in the file */
        }
        fflush(stdout);
        generated++;

        /* Feed the sampled token back in. This is the part every parity
         * harness above deliberately skipped: it drives RoPE/KV/indexer
         * state with a REAL model-chosen token, not (first+i)%n_vocab.
         * Only do it when ANOTHER token will be generated - a 78-layer
         * real-weight forward costs minutes on this box, and the first
         * real-weight --generate run needlessly did n_prompt+n_predict
         * forwards instead of n_prompt+n_predict-1 because of exactly
         * this unconditional call. */
        if (k + 1 < n_predict) {
            if (decode(ctx, next, logits, CAP, &n_vocab) != 0) {
                hy4_log(stderr, HY4_LOG_ERROR, "generation decode failed at step %u\n", k);
                rc = 1;
                break;
            }
            if (n_vocab > CAP) n_vocab = CAP;
            maybe_dump_logits(logits, n_vocab, k + 1);
        }
    }
    printf("\n");
    hy4_log(stdout, HY4_LOG_OK, "generated %u token(s) after %u prompt token(s) (%s backend, %s sampling)\n",
            generated, n_prompt,
#ifdef HY4_WITH_CUDA
            (getenv("HY4_BACKEND") && strcmp(getenv("HY4_BACKEND"), "cpu") == 0) ? "CPU" : "CUDA-streamed",
#else
            "CPU",
#endif
            sampled ? "temperature/top-k/top-p" : "greedy");
    return rc;
}

/* Same 4-GiB VRAM-ceiling budget as stream_decode_parity_test (the real-weight bring-up):
 * 2*n_expert slots would need ~72 GiB at real 256-expert scale, which the
 * T4's 16 GB cannot hold. Kept as a copy rather than refactored into the
 * parity harness so that verified test path stays bit-for-bit unchanged. */
#ifdef HY4_WITH_CUDA
static void configure_streaming_cache(const hy4_cpu_model *m) {
    uint32_t budget = 2 * m->n_expert;
    uint64_t bytes_per_slot = 3ull * m->n_embd * m->n_ff_exp * sizeof(float);
    /* the slot count is also the group-size cap for batched
     * prefill's expert union (see hy4_cuda_session.cu). 4 GiB is the
     * conservative default; HY4_EXPERT_CACHE_GIB lets a box with spare
     * VRAM widen each group so fewer groups / fewer repeated loads are
     * needed. Real Hy4: 144 MiB/slot -> 28 slots at 4 GiB, 56 at 8 GiB.
     * Keep the total under the T4's ~14.6 GiB alongside the ~2.8 GiB of
     * global tensors and the ~1.3 GiB per-layer window. */
    uint64_t vram_cap = 4ull * 1024 * 1024 * 1024;
    const char *cap_env = getenv("HY4_EXPERT_CACHE_GIB");
    if (cap_env && *cap_env) {
        double gib = atof(cap_env);
        if (gib > 0.0) vram_cap = (uint64_t)(gib * 1024.0 * 1024.0 * 1024.0);
    }
    if (bytes_per_slot > 0 && (uint64_t)budget * bytes_per_slot > vram_cap)
        budget = (uint32_t)(vram_cap / bytes_per_slot);
    uint32_t floor_budget = 2 * m->n_expert_used;
    if (budget < floor_budget) budget = floor_budget;
    hy4_gpu_set_streaming_expert_cache_budget(budget);

    /* with the raw loader the cache is sized in BYTES, not
     * in F32-sized slots. The streaming cache divides this same VRAM cap
     * by hy4_stream_cache_layout.raw_bytes_per_slot (~10.4/10.9 MiB for
     * real IQ2_XS/Q2_K weights) instead of 144 MiB, so 4 GiB buys ~13x
     * more resident slots. --stream-test and the parity harnesses never
     * call this, so their slot-based 8-budget eviction semantics stay. */
    const char *raw_env = getenv("HY4_STREAM_RAW_LOADER");
    if (!raw_env || !*raw_env || atoi(raw_env) != 0)
        hy4_gpu_set_streaming_expert_cache_budget_bytes(vram_cap);

    /* the residency budget and this expert-cache cap are
     * drawn from the SAME 16 GiB device. Clamp HY4_RESIDENT_GIB (or
     * disable residency) BEFORE the first session opens, using the real
     * configured cap rather than a hard-coded constant. Default-off
     * switch => this is a single cached integer read. */
    hy4_resident_vram_guard(vram_cap);
}
#endif

static int parse_id_list(const char *s, int32_t **out) {
    *out = NULL;
    int cap = 16, n = 0;
    int32_t *v = (int32_t *)malloc((size_t)cap * sizeof(*v));
    if (!v) return -1;
    const char *p = s;
    while (*p) {
        while (*p == ',' || *p == ' ' || *p == '\t') p++;
        if (!*p) break;
        char *end;
        long id = strtol(p, &end, 10);
        if (end == p) break;
        if (n == cap) { cap *= 2; v = (int32_t *)realloc(v, (size_t)cap * sizeof(*v)); }
        v[n++] = (int32_t)id;
        p = end;
    }
    *out = v;
    return n;
}

static int generate_cmd(const char *path, const char *prompt, uint32_t n_predict, bool ids_mode) {
#ifdef HY4_WITH_CUDA
    const char *backend = getenv("HY4_BACKEND");
    bool use_cuda = !(backend && strcmp(backend, "cpu") == 0);
#else
    bool use_cuda = false;
#endif
    if (use_cuda && hy4_gpu_init() != 0) {
        hy4_log(stderr, HY4_LOG_ERROR, "CUDA device init failed (set HY4_BACKEND=cpu to use the CPU reference)\n");
        return 1;
    }

    hy4_cpu_model *m;
    if (hy4_cpu_model_load(&m, path) != 0) {
        hy4_log(stderr, HY4_LOG_ERROR, "failed to load %s\n", path);
        if (use_cuda) hy4_gpu_cleanup();
        return 1;
    }

    hy4_tokenizer *tok = NULL;
    if (!ids_mode) {
        char err[256];
        tok = hy4_tokenizer_load(&m->gguf, err, sizeof(err));
        if (!tok) {
            hy4_log(stderr, HY4_LOG_ERROR, "tokenizer load failed: %s\n", err);
            hy4_cpu_model_free(m);
            if (use_cuda) hy4_gpu_cleanup();
            return 1;
        }
    }

    int32_t *ids = NULL;
    int n_ids = ids_mode ? parse_id_list(prompt, &ids)
                         : hy4_tokenizer_encode(tok, prompt, true, &ids);
    if (n_ids <= 0 || !ids) {
        hy4_log(stderr, HY4_LOG_ERROR, "prompt produced no tokens\n");
        free(ids); hy4_tokenizer_free(tok); hy4_cpu_model_free(m);
        if (use_cuda) hy4_gpu_cleanup();
        return 1;
    }
    hy4_log(stdout, HY4_LOG_OK, "prompt: %d token(s)%s\n", n_ids,
            ids_mode ? " (raw ids)" : " (tokenized; BOS only if the model metadata asks for it)");

    uint32_t max_pos = (uint32_t)n_ids + n_predict + 1;
    void *ctx = NULL;
    hy4_decode_one decode = NULL;
    hy4_prefill_batch prefill = NULL;
    const char *prefill_label = "CPU sequential reference";
    int rc = 1;
    if (use_cuda) {
#ifdef HY4_WITH_CUDA
        if (hy4_gpu_set_model_fd(m->gguf.fd) != 0) {
            hy4_log(stderr, HY4_LOG_ERROR, "hy4_gpu_set_model_fd failed\n");
            goto cleanup;
        }
        configure_streaming_cache(m);
        hy4_cuda_session *cs = hy4_cuda_session_open(m, max_pos, true);
        if (!cs) { hy4_log(stderr, HY4_LOG_ERROR, "CUDA session open failed (max_pos=%u)\n", max_pos); goto cleanup; }
        ctx = cs; decode = decode_cuda_streamed_session; prefill = prefill_cuda_streamed_session;
        prefill_label = "CUDA batched: each layer's weights uploaded once for the whole prompt";
#endif
    } else {
        hy4_cpu_session *cs = hy4_cpu_session_open(m, max_pos);
        if (!cs) { hy4_log(stderr, HY4_LOG_ERROR, "CPU session open failed (max_pos=%u)\n", max_pos); goto cleanup; }
        ctx = cs; decode = decode_cpu_session; prefill = prefill_cpu_session;
    }

    rc = generation_loop(tok, ids, (uint32_t)n_ids, n_predict, decode, prefill, ctx,
                         prefill_label);

cleanup:
#ifdef HY4_WITH_CUDA
    if (use_cuda) {
        if (ctx) hy4_cuda_session_free((hy4_cuda_session *)ctx);
        hy4_prefetch_release();
        hy4_devpool_trim();
        hy4_resident_release();
        hy4_pinned_release();
        hy4_gpu_stream_expert_cache_release_resident();
        hy4_gpu_cleanup();
    } else
#endif
    if (ctx) hy4_cpu_session_free((hy4_cpu_session *)ctx);

    free(ids);
    hy4_tokenizer_free(tok);
    hy4_cpu_model_free(m);
    return rc;
}

/* Text -> ids without loading any weights (hy4_gguf_open only parses the
 * metadata/tensor directory). This is what makes a llama-tokenize
 * cross-check cheap against a 218.96 GiB / 39-shard real GGUF. */
static int tokenize_cmd(const char *path, const char *text) {
    hy4_gguf_file f;
    hy4_gguf_open(&f, path);
    char err[256];
    hy4_tokenizer *t = hy4_tokenizer_load(&f, err, sizeof(err));
    if (!t) {
        hy4_log(stderr, HY4_LOG_ERROR, "tokenizer load failed: %s\n", err);
        hy4_gguf_close(&f);
        return 1;
    }
    int32_t *ids = NULL;
    int n = hy4_tokenizer_encode(t, text, true, &ids);
    if (n < 0) {
        hy4_log(stderr, HY4_LOG_ERROR, "encode failed\n");
        hy4_tokenizer_free(t); hy4_gguf_close(&f);
        return 1;
    }
    printf("tokens (%d):", n);
    for (int i = 0; i < n; i++) printf(" %d", ids[i]);
    printf("\n");
    for (int i = 0; i < n; i++) {
        printf("  [%2d] id=%-7d %s%s\n", i, ids[i],
               hy4_tokenizer_token_text(t, ids[i]),
               hy4_tokenizer_is_special(t, ids[i]) ? "  (special)" : "");
    }
    free(ids);
    hy4_tokenizer_free(t);
    hy4_gguf_close(&f);
    return 0;
}

/* =============================================================================
 * chat-template prompt rendering
 *
 * --generate takes a RAW base-model prompt ("Hi" -> "," continuation).
 * A chat model needs its Jinja2 chat_template applied first. hy4_chat.c
 * renders the verified Hy4 subset; the resulting string is then fed to
 * the SAME encoder/generation loop (the special tokens in it are real
 * vocab entries, BOS=120000 / EOS=120025), so --chat is a pure prompt
 * front-end, not a second inference path.
 *
 * Optional inputs (env vars, so the CLI stays a fixed 3-4 arguments):
 *   HY4_CHAT_SYSTEM     - prepend a system message
 *   HY4_CHAT_REASONING  - "high" (default) or "no_think"
 *   HY4_CHAT_MESSAGES   - path to a JSON message array for multi-turn;
 *                         when set, the positional text argument is ignored
 * ============================================================================= */

static char *read_text_file(const char *path, char *err, size_t errlen) {
    FILE *fp = fopen(path, "rb");
    if (!fp) { snprintf(err, errlen, "cannot open %s", path); return NULL; }
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); snprintf(err, errlen, "cannot seek %s", path); return NULL; }
    long n = ftell(fp);
    if (n < 0 || n > (1L << 24)) { fclose(fp); snprintf(err, errlen, "bad size for %s", path); return NULL; }
    rewind(fp);
    char *s = (char *)malloc((size_t)n + 1);
    if (!s || fread(s, 1, (size_t)n, fp) != (size_t)n) {
        free(s); fclose(fp); snprintf(err, errlen, "cannot read %s", path); return NULL;
    }
    fclose(fp);
    s[n] = '\0';
    return s;
}

/* Builds the rendered prompt. `err` explains any refusal. Caller frees. */
static char *build_chat_prompt(const char *path, const char *user_text,
                               char *err, size_t errlen) {
    hy4_gguf_file f;
    hy4_gguf_open(&f, path);

    hy4_chat_reasoning reasoning = HY4_CHAT_THINK_HIGH;
    const char *e = getenv("HY4_CHAT_REASONING");
    if (e && strcmp(e, "no_think") == 0) reasoning = HY4_CHAT_THINK_OFF;

    hy4_chat_message stack_msgs[2];
    hy4_chat_message *msgs = stack_msgs;
    uint32_t n_msgs = 0;
    bool owned = false;
    const char *hist_path = getenv("HY4_CHAT_MESSAGES");
    char *json = NULL;

    if (hist_path) {
        json = read_text_file(hist_path, err, errlen);
        if (!json) { hy4_gguf_close(&f); return NULL; }
        int k = hy4_chat_parse_messages_json(json, &msgs, err, errlen);
        if (k < 0) { free(json); hy4_gguf_close(&f); return NULL; }
        n_msgs = (uint32_t)k;
        owned = true;
    } else {
        const char *sys = getenv("HY4_CHAT_SYSTEM");
        if (sys && *sys) { stack_msgs[n_msgs].role = "system"; stack_msgs[n_msgs++].content = sys; }
        stack_msgs[n_msgs].role = "user"; stack_msgs[n_msgs++].content = user_text;
    }

    char *prompt = hy4_chat_render(&f, msgs, n_msgs, reasoning, true, err, errlen);
    free(json);
    if (owned) hy4_chat_messages_free(msgs, n_msgs);
    hy4_gguf_close(&f);
    return prompt;
}

/* Prints a string with ASCII control characters escaped, so the rendered
 * prompt stays on ONE line and tools/verify_chat_template.py can parse it. */
static void print_escaped(const char *s) {
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        if (*p == '\\') fputs("\\\\", stdout);
        else if (*p == '"') fputs("\\\"", stdout);
        else if (*p == '\n') fputs("\\n", stdout);
        else if (*p == '\r') fputs("\\r", stdout);
        else if (*p == '\t') fputs("\\t", stdout);
        else if (*p < 0x20) printf("\\x%02x", *p);
        else putchar(*p);
    }
}

/* --chat-prompt: render + tokenize only, NO weights loaded. This is what
 * makes a full Jinja2/llama-tokenize cross-check cheap against the real
 * 218.96 GiB / 39-shard GGUF. */
static int chat_prompt_cmd(const char *path, const char *user_text) {
    char err[256];
    char *prompt = build_chat_prompt(path, user_text, err, sizeof(err));
    if (!prompt) {
        hy4_log(stderr, HY4_LOG_ERROR, "chat template render failed: %s\n", err);
        return 1;
    }
    hy4_gguf_file f;
    hy4_gguf_open(&f, path);
    char terr[256];
    hy4_tokenizer *t = hy4_tokenizer_load(&f, terr, sizeof(terr));
    int rc = 1;
    if (!t) {
        hy4_log(stderr, HY4_LOG_ERROR, "tokenizer load failed: %s\n", terr);
        goto out;
    }
    {
        int32_t *ids = NULL;
        int n = hy4_tokenizer_encode(t, prompt, true, &ids);
        if (n < 0) { hy4_log(stderr, HY4_LOG_ERROR, "encode failed\n"); goto out; }
        printf("tokens (%d):", n);
        for (int i = 0; i < n; i++) printf(" %d", ids[i]);
        printf("\n");
        printf("prompt (%zu bytes): ", strlen(prompt));
        print_escaped(prompt);
        printf("\n");
        free(ids);
        rc = 0;
    }
out:
    hy4_tokenizer_free(t);
    hy4_gguf_close(&f);
    free(prompt);
    return rc;
}

static int chat_cmd(const char *path, const char *user_text, uint32_t n_predict) {
    char err[256];
    char *prompt = build_chat_prompt(path, user_text, err, sizeof(err));
    if (!prompt) {
        hy4_log(stderr, HY4_LOG_ERROR, "chat template render failed: %s\n", err);
        return 1;
    }
    hy4_log(stdout, HY4_LOG_OK, "chat prompt rendered (%zu bytes, chat_template verified)\n", strlen(prompt));
    int rc = generate_cmd(path, prompt, n_predict, false);
    free(prompt);
    return rc;
}

/* --prefill-parity: proves the batched layer-outer/token-inner loop is
 * equivalent to N sequential decode() calls, INCLUDING the session state
 * left behind (KV cache, DSA indexer cache, pos) - so generation can
 * continue with plain decode() after a batched prefill. Runs both CUDA
 * sessions through the streamed-expert path, the same one real weights
 * use. Expected result on the synthetic F32 GGUF: bit-exact (identical
 * kernels, identical call order per (layer, token)). */
#ifdef HY4_WITH_CUDA
static int prefill_parity_test(const char *path, int32_t first_token, uint32_t n_tokens) {
    if (n_tokens < 2) n_tokens = 2;
    if (hy4_gpu_init() != 0) {
        hy4_log(stderr, HY4_LOG_ERROR, "CUDA device init failed\n");
        return 1;
    }
    hy4_cpu_model *m = NULL;
    if (hy4_cpu_model_load(&m, path) != 0) {
        hy4_log(stderr, HY4_LOG_ERROR, "failed to load %s\n", path);
        hy4_gpu_cleanup();
        return 1;
    }
    if (hy4_gpu_set_model_fd(m->gguf.fd) != 0) {
        hy4_log(stderr, HY4_LOG_ERROR, "hy4_gpu_set_model_fd failed\n");
        hy4_cpu_model_free(m); hy4_gpu_cleanup();
        return 1;
    }
    configure_streaming_cache(m);

    uint32_t max_pos = n_tokens + 2;
    hy4_cuda_session *seq = hy4_cuda_session_open(m, max_pos, true);
    hy4_cuda_session *bat = seq ? hy4_cuda_session_open(m, max_pos, true) : NULL;
    int32_t *tokens = (int32_t *)malloc((size_t)n_tokens * sizeof(*tokens));
    if (!seq || !bat || !tokens) {
        hy4_log(stderr, HY4_LOG_ERROR, "prefill parity setup failed\n");
        free(tokens);
        if (seq) hy4_cuda_session_free(seq);
        if (bat) hy4_cuda_session_free(bat);
        hy4_cpu_model_free(m); hy4_gpu_cleanup();
        return 1;
    }
    for (uint32_t i = 0; i < n_tokens; i++)
        tokens[i] = (int32_t)(((uint32_t)first_token + i) % m->n_vocab);

    static float la[1 << 18], lb[1 << 18];
    enum { CAP = sizeof(la) / sizeof(la[0]) };
    uint32_t nv_a = 0, nv_b = 0;
    int rc = 0;
    for (uint32_t i = 0; i < n_tokens; i++) {
        if (hy4_cuda_session_decode(seq, tokens[i], la, CAP, &nv_a) != 0) rc = 1;
    }
    if (hy4_cuda_session_prefill(bat, tokens, n_tokens, lb, CAP, &nv_b) != 0) rc = 1;

    double max_abs = 0.0;
    uint32_t top1_a = 0, top1_b = 0;
    uint32_t n = nv_a < nv_b ? nv_a : nv_b;
    if (n > CAP) n = CAP;
    for (uint32_t j = 0; j < n; j++) {
        double d = fabs((double)la[j] - (double)lb[j]);
        if (d > max_abs) max_abs = d;
        if (la[j] > la[top1_a]) top1_a = j;
        if (lb[j] > lb[top1_b]) top1_b = j;
    }
    uint32_t pos_a = hy4_cuda_session_pos(seq), pos_b = hy4_cuda_session_pos(bat);
    bool ok = rc == 0 && nv_a == nv_b && pos_a == pos_b &&
              pos_b == n_tokens && top1_a == top1_b && max_abs <= 0.05;

    hy4_log(stdout, ok ? HY4_LOG_OK : HY4_LOG_ERROR,
            "prefill parity (N=%u): max_abs=%.3e top1=%u/%u pos=%u/%u n_vocab=%u/%u -> %s\n",
            n_tokens, max_abs, top1_a, top1_b, pos_a, pos_b, nv_a, nv_b,
            ok ? "PASS" : "FAIL");

    /* Continue BOTH sessions with one more plain decode: this checks that
     * the batched prefill left KV/indexer/pos state usable, not just that
     * its final logits happened to agree. */
    if (ok) {
        int32_t extra = (int32_t)(((uint32_t)first_token + n_tokens) % m->n_vocab);
        int r1 = hy4_cuda_session_decode(seq, extra, la, CAP, &nv_a);
        int r2 = hy4_cuda_session_decode(bat, extra, lb, CAP, &nv_b);
        double d2 = 0.0;
        uint32_t t1 = 0, t2 = 0, n2 = nv_a < nv_b ? nv_a : nv_b;
        if (n2 > CAP) n2 = CAP;
        for (uint32_t j = 0; j < n2; j++) {
            double d = fabs((double)la[j] - (double)lb[j]);
            if (d > d2) d2 = d;
            if (la[j] > la[t1]) t1 = j;
            if (lb[j] > lb[t2]) t2 = j;
        }
        bool ok2 = r1 == 0 && r2 == 0 && t1 == t2 && d2 <= 0.05;
        hy4_log(stdout, ok2 ? HY4_LOG_OK : HY4_LOG_ERROR,
                "post-prefill continuation decode: max_abs=%.3e top1=%u/%u -> %s\n",
                d2, t1, t2, ok2 ? "PASS" : "FAIL");
        if (!ok2) ok = false;
    }

    free(tokens);
    hy4_cuda_session_free(seq);
    hy4_cuda_session_free(bat);
    hy4_prefetch_release();
    hy4_devpool_trim();
    hy4_resident_release();
    hy4_pinned_release();
    hy4_gpu_stream_expert_cache_release_resident();
    hy4_gpu_cleanup();
    hy4_cpu_model_free(m);
    return ok ? 0 : 1;
}
#endif

/* main_impl keeps every CLI early-return untouched, while
 * the thin wrapper guarantees profiler init before ANY command and one
 * end-of-run flush while the CUDA context is still alive. When
 * HY4_PROFILE is unset both calls are no-ops (one getenv at startup). */
static int pread_full(int fd, void *buf, size_t n, uint64_t off) {
    uint8_t *p = (uint8_t *)buf;
    size_t done = 0;
    while (done < n) {
        ssize_t r = pread(fd, p + done, n - done, (off_t)(off + done));
        if (r <= 0) {
            if (r < 0 && errno == EINTR) continue;
            return -1;
        }
        done += (size_t)r;
    }
    return 0;
}

static int pwrite_full(int fd, const void *buf, size_t n, uint64_t off) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t done = 0;
    while (done < n) {
        ssize_t w = pwrite(fd, p + done, n - done, (off_t)(off + done));
        if (w <= 0) {
            if (w < 0 && errno == EINTR) continue;
            return -1;
        }
        done += (size_t)w;
    }
    return 0;
}

static int pack_experts_cmd(const char *model_path, const char *out_path) {
    hy4_cpu_model *m = NULL;
    if (hy4_cpu_model_load(&m, model_path) != 0) {
        hy4_log(stderr, HY4_LOG_ERROR, "pack-experts: failed to load %s\n", model_path);
        return 1;
    }
    const uint32_t n_layers = m->n_layer, n_experts = m->n_expert;
    const uint64_t n_entries = (uint64_t)n_layers * (uint64_t)n_experts;
    hy4_pack_entry *entries = (hy4_pack_entry *)calloc((size_t)n_entries, sizeof(hy4_pack_entry));
    if (!entries) { hy4_cpu_model_free(m); return 1; }

    int out_fd = open(out_path, O_CREAT | O_TRUNC | O_WRONLY, 0644);
    if (out_fd < 0) {
        hy4_log(stderr, HY4_LOG_ERROR, "pack-experts: cannot create %s: %s\n", out_path, strerror(errno));
        free(entries); hy4_cpu_model_free(m); return 1;
    }

    uint64_t table_bytes = n_entries * sizeof(hy4_pack_entry);
    uint64_t cur_off = (sizeof(hy4_pack_header) + table_bytes + HY4_PACK_ALIGN - 1ull) & ~(HY4_PACK_ALIGN - 1ull);
    uint8_t *buf = NULL;
    size_t buf_cap = 0;
    uint64_t total_written = 0;
    uint32_t packed_experts = 0;

    for (uint32_t il = 0; il < n_layers; il++) {
        const hy4_cpu_layer *L = &m->layers[il];
        if (L->is_dense || L->ffn_gate_exps_bytes == 0 || L->ffn_down_exps_bytes == 0) continue;
        uint64_t g_b = L->ffn_gate_exps_bytes / n_experts;
        uint64_t u_b = L->ffn_up_exps_bytes / n_experts;
        uint64_t d_b = L->ffn_down_exps_bytes / n_experts;
        uint64_t rec_b = g_b + u_b + d_b;
        if (rec_b > buf_cap) {
            uint8_t *nb = (uint8_t *)realloc(buf, (size_t)rec_b);
            if (!nb) { close(out_fd); free(buf); free(entries); hy4_cpu_model_free(m); return 1; }
            buf = nb; buf_cap = (size_t)rec_b;
        }
        uint64_t layer_start_off = cur_off;
        for (uint32_t e = 0; e < n_experts; e++) {
            uint64_t g_off = L->ffn_gate_exps_file_off + (uint64_t)e * g_b;
            uint64_t u_off = L->ffn_up_exps_file_off   + (uint64_t)e * u_b;
            uint64_t d_off = L->ffn_down_exps_file_off + (uint64_t)e * d_b;
            if (pread_full(L->ffn_gate_exps_fd, buf, (size_t)g_b, g_off) != 0 ||
                pread_full(L->ffn_up_exps_fd,   buf + g_b, (size_t)u_b, u_off) != 0 ||
                pread_full(L->ffn_down_exps_fd, buf + g_b + u_b, (size_t)d_b, d_off) != 0 ||
                pwrite_full(out_fd, buf, (size_t)rec_b, cur_off) != 0) {
                hy4_log(stderr, HY4_LOG_ERROR, "pack-experts: I/O error at layer %u expert %u\n", il, e);
                close(out_fd); free(buf); free(entries); hy4_cpu_model_free(m); return 1;
            }
            hy4_pack_entry *ent = &entries[(size_t)il * n_experts + e];
            ent->offset = cur_off;
            ent->gate_bytes = (uint32_t)g_b;
            ent->up_bytes   = (uint32_t)u_b;
            ent->down_bytes = (uint32_t)d_b;
            ent->flags = 0;
            cur_off = (cur_off + rec_b + HY4_PACK_ALIGN - 1ull) & ~(HY4_PACK_ALIGN - 1ull);
            total_written += rec_b;
            packed_experts++;
        }
#ifdef __linux__
        (void)posix_fadvise(L->ffn_gate_exps_fd, (off_t)L->ffn_gate_exps_file_off, (off_t)L->ffn_gate_exps_bytes, POSIX_FADV_DONTNEED);
        (void)posix_fadvise(L->ffn_up_exps_fd,   (off_t)L->ffn_up_exps_file_off,   (off_t)L->ffn_up_exps_bytes,   POSIX_FADV_DONTNEED);
        (void)posix_fadvise(L->ffn_down_exps_fd, (off_t)L->ffn_down_exps_file_off, (off_t)L->ffn_down_exps_bytes, POSIX_FADV_DONTNEED);
        (void)posix_fadvise(out_fd, (off_t)layer_start_off, (off_t)(cur_off - layer_start_off), POSIX_FADV_DONTNEED);
#else
        (void)layer_start_off;
#endif
        fprintf(stderr, "pack-experts: layer %u/%u done (%.2f GiB written)\n",
                il + 1, n_layers, (double)total_written / (1024.0 * 1024.0 * 1024.0));
        fflush(stderr);
    }

    hy4_pack_header hdr;
    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, HY4_PACK_MAGIC, 8);
    hdr.version = HY4_PACK_VERSION;
    hdr.n_layers = n_layers;
    hdr.n_experts = n_experts;
    hdr.table_offset = sizeof(hy4_pack_header);
    hdr.table_entries = n_entries;
    if (pwrite_full(out_fd, &hdr, sizeof(hdr), 0) != 0 ||
        pwrite_full(out_fd, entries, (size_t)table_bytes, sizeof(hy4_pack_header)) != 0 ||
        close(out_fd) != 0) {
        hy4_log(stderr, HY4_LOG_ERROR, "pack-experts: failed to finalize %s\n", out_path);
        free(buf); free(entries); hy4_cpu_model_free(m); return 1;
    }
    free(buf);
    free(entries);
    hy4_cpu_model_free(m);
    hy4_log(stdout, HY4_LOG_OK, "pack-experts PASS: wrote %u experts (%.2f GiB) -> %s\n",
            packed_experts, (double)total_written / (1024.0 * 1024.0 * 1024.0), out_path);
    return 0;
}

#ifdef HY4_WITH_CUDA
static int spec_parity_test(const char *path, int32_t first_token, uint32_t n_tokens) {
    if (n_tokens < 2) n_tokens = 6;
    if (hy4_gpu_init() != 0) return 1;
    hy4_cpu_model *m = NULL;
    if (hy4_cpu_model_load(&m, path) != 0) { hy4_gpu_cleanup(); return 1; }
    hy4_gpu_set_model_fd(m->gguf.fd);
    configure_streaming_cache(m);
    const uint32_t nv = m->n_vocab;
    int32_t *toks = (int32_t *)malloc((size_t)n_tokens * sizeof(int32_t));
    float *ref = (float *)malloc((size_t)n_tokens * nv * sizeof(float));
    float *bat = (float *)malloc((size_t)n_tokens * nv * sizeof(float));
    float *rew = (float *)malloc((size_t)nv * sizeof(float));
    if (!toks || !ref || !bat || !rew) {
        free(toks); free(ref); free(bat); free(rew);
        hy4_cpu_model_free(m); hy4_gpu_cleanup(); return 1;
    }
    for (uint32_t i = 0; i < n_tokens; i++) toks[i] = (first_token + (int32_t)i) % (int32_t)nv;

    hy4_cuda_session *s_ref = hy4_cuda_session_open(m, n_tokens + 4, true);
    hy4_cuda_session *s_bat = hy4_cuda_session_open(m, n_tokens + 4, true);
    int rc = 0;
    uint32_t got_nv = 0;
    for (uint32_t i = 0; i < n_tokens && rc == 0; i++) {
        rc = hy4_cuda_session_decode(s_ref, toks[i], ref + (size_t)i * nv, nv, &got_nv);
    }
    if (rc == 0) rc = hy4_cuda_session_prefill_all(s_bat, toks, n_tokens, bat, nv, &got_nv);

    float max_all = 0.0f;
    for (size_t i = 0; rc == 0 && i < (size_t)n_tokens * nv; i++) {
        float d = fabsf(ref[i] - bat[i]);
        if (d > max_all) max_all = d;
    }
    /* Verify KV rewind + continuation matches sequential decode bit-for-bit. */
    const uint32_t cut = n_tokens / 2;
    hy4_cuda_session_set_pos(s_bat, cut);
    float max_rew = 0.0f;
    for (uint32_t i = cut; rc == 0 && i < n_tokens; i++) {
        rc = hy4_cuda_session_decode(s_bat, toks[i], rew, nv, &got_nv);
        for (uint32_t v = 0; rc == 0 && v < nv; v++) {
            float d = fabsf(ref[(size_t)i * nv + v] - rew[v]);
            if (d > max_rew) max_rew = d;
        }
    }
    int pass = (rc == 0 && max_all == 0.0f && max_rew == 0.0f);
    hy4_log(stdout, pass ? HY4_LOG_OK : HY4_LOG_ERROR,
            "spec-parity (N=%u, rewind=%u): batch_all max_abs=%.3e rewind max_abs=%.3e -> %s\n",
            n_tokens, cut, max_all, max_rew, pass ? "PASS" : "FAIL");
    hy4_cuda_session_free(s_ref);
    hy4_cuda_session_free(s_bat);
    hy4_gpu_stream_expert_cache_release_resident();
    free(toks); free(ref); free(bat); free(rew);
    hy4_cpu_model_free(m);
    hy4_gpu_cleanup();
    return pass ? 0 : 1;
}
#endif

static int main_impl(int argc, char **argv) {
    if (argc >= 3 && strcmp(argv[1], "--inspect") == 0) {
        return inspect_gguf(argv[2]);
    }
    if (argc >= 3 && strcmp(argv[1], "--cpu-forward") == 0) {
        int32_t token = argc >= 4 ? (int32_t)atoi(argv[3]) : 0;
        return cpu_forward(argv[2], token);
    }
    if (argc >= 3 && strcmp(argv[1], "--cpu-decode") == 0) {
        int32_t first_token = argc >= 4 ? (int32_t)atoi(argv[3]) : 0;
        uint32_t n_tokens = argc >= 5 ? (uint32_t)atoi(argv[4]) : 4;
        return cpu_decode(argv[2], first_token, n_tokens);
    }
#ifdef HY4_WITH_CUDA
    if (argc >= 3 && strcmp(argv[1], "--cuda-forward") == 0) {
        int32_t token = argc >= 4 ? (int32_t)atoi(argv[3]) : 0;
        return cuda_forward(argv[2], token);
    }
    if (argc >= 3 && strcmp(argv[1], "--parity") == 0) {
        int32_t token = argc >= 4 ? (int32_t)atoi(argv[3]) : 0;
        return parity_test(argv[2], token);
    }
    if (argc >= 3 && strcmp(argv[1], "--cuda-decode") == 0) {
        int32_t first_token = argc >= 4 ? (int32_t)atoi(argv[3]) : 0;
        uint32_t n_tokens = argc >= 5 ? (uint32_t)atoi(argv[4]) : 4;
        return cuda_decode(argv[2], first_token, n_tokens);
    }
    if (argc >= 3 && strcmp(argv[1], "--session-parity") == 0) {
        int32_t first_token = argc >= 4 ? (int32_t)atoi(argv[3]) : 0;
        uint32_t n_tokens = argc >= 5 ? (uint32_t)atoi(argv[4]) : 20;
        return session_parity_test(argv[2], first_token, n_tokens);
    }
    if (argc >= 2 && strcmp(argv[1], "--stream-test") == 0) {
        return stream_test();
    }
    if (argc >= 3 && strcmp(argv[1], "--stream-decode-parity") == 0) {
        int32_t first_token = argc >= 4 ? (int32_t)atoi(argv[3]) : 0;
        uint32_t n_tokens = argc >= 5 ? (uint32_t)atoi(argv[4]) : 20;
        return stream_decode_parity_test(argv[2], first_token, n_tokens);
    }
    if (argc >= 3 && strcmp(argv[1], "--prefill-parity") == 0) {
        int32_t first_token = argc >= 4 ? (int32_t)atoi(argv[3]) : 0;
        uint32_t n_tokens = argc >= 5 ? (uint32_t)atoi(argv[4]) : 8;
        return prefill_parity_test(argv[2], first_token, n_tokens);
    }
    if (argc >= 3 && strcmp(argv[1], "--spec-parity") == 0) {
        int32_t first_token = argc >= 4 ? (int32_t)atoi(argv[3]) : 0;
        uint32_t n_tokens = argc >= 5 ? (uint32_t)atoi(argv[4]) : 6;
        return spec_parity_test(argv[2], first_token, n_tokens);
    }
#endif
    if (argc >= 4 && strcmp(argv[1], "--pack-experts") == 0) {
        return pack_experts_cmd(argv[2], argv[3]);
    }

    if (argc >= 4 && strcmp(argv[1], "--tokenize") == 0) {
        return tokenize_cmd(argv[2], argv[3]);
    }
    if (argc >= 4 && strcmp(argv[1], "--generate") == 0) {
        uint32_t n_tokens = argc >= 5 ? (uint32_t)atoi(argv[4]) : 8;
        return generate_cmd(argv[2], argv[3], n_tokens, false);
    }
    if (argc >= 4 && strcmp(argv[1], "--generate-ids") == 0) {
        uint32_t n_tokens = argc >= 5 ? (uint32_t)atoi(argv[4]) : 4;
        return generate_cmd(argv[2], argv[3], n_tokens, true);
    }
    if (argc >= 4 && strcmp(argv[1], "--chat") == 0) {
        uint32_t n_tokens = argc >= 5 ? (uint32_t)atoi(argv[4]) : 32;
        return chat_cmd(argv[2], argv[3], n_tokens);
    }
    if (argc >= 4 && strcmp(argv[1], "--chat-prompt") == 0) {
        return chat_prompt_cmd(argv[2], argv[3]);
    }
    /* opt-in cross-request KV reuse parity selftest. NOT wired
     * into --generate/--chat; no existing command changes behaviour. */
    if (argc >= 5 && strcmp(argv[1], "--kv-reuse-selftest") == 0) {
        int32_t *v = NULL;
        int n = parse_id_list(argv[3], &v);
        int prefix = atoi(argv[4]);
        int flags = argc >= 6 ? atoi(argv[5]) : 0;
        int rc = (n >= 2 && v)
            ? hy4_engine_kv_reuse_selftest(argv[2], v, n, prefix, 0, flags) : 1;
        free(v);
        return rc;
    }

    /* opt-in automatic prefix index. NOT wired into
     * --generate/--chat; no existing command changes behaviour. */
    if (argc >= 2 && strcmp(argv[1], "--prefix-index-selftest") == 0) {
        return hy4_prefix_cache_unit_selftest();
    }
    if (argc >= 5 && strcmp(argv[1], "--prefix-cache-selftest") == 0) {
        int32_t *v = NULL;
        int n = parse_id_list(argv[3], &v);
        int prefix = atoi(argv[4]);
        int flags = argc >= 6 ? atoi(argv[5]) : 0;
        int rc = (n >= 2 && v)
            ? hy4_engine_prefix_cache_selftest(argv[2], v, n, prefix, 0, flags) : 1;
        free(v);
        return rc;
    }

    /* opt-in request-level automatic prefix-cache interception.
     * Serves MULTIPLE requests inside ONE process. This is deliberately a
     * separate command: generate_cmd() is a one-request, one-shot process
     * whose cache would always be empty. No existing command changes. */
    if (argc >= 4 && strcmp(argv[1], "--prefix-cache-run") == 0) {
        int flags = argc >= 5 ? atoi(argv[4]) : 0;
        return hy4_engine_prefix_cache_run(argv[2], argv[3], 0, flags);
    }

    /* opt-in autoregressive sampling inside a cached request.
     * FOURTH separate command; no existing command changes behaviour. */
    if (argc >= 4 && strcmp(argv[1], "--prefix-gen-run") == 0) {
        int flags = argc >= 5 ? atoi(argv[4]) : 0;
        return hy4_engine_prefix_gen_run(argv[2], argv[3], 0, flags);
    }

    /* Opt-in command, the only server entry point.
     * PORT=0 is the model-free contract selftest (no GGUF opened), so this
     * remains ONE CLI switch. No existing command changes behaviour. */
    if (argc >= 4 && strcmp(argv[1], "--serve") == 0) {
        int port = atoi(argv[3]);
        if (port == 0) return hy4_serve_contract_selftest();
        int max_requests = argc >= 5 ? atoi(argv[4]) : 8;
        int flags = argc >= 6 ? atoi(argv[5]) : 0;
        int force_cpu = 0;
        const char *be = getenv("HY4_BACKEND");
        if (be && strcmp(be, "cpu") == 0) force_cpu = 1;
        return hy4_engine_serve(argv[2], port, max_requests, force_cpu, flags);
    }
    /* ONE isolated entry point for a USABLE streaming chat.
     * It does NOT change --serve or ANY other command: the verified
     * streaming-chat profile is installed into THIS process only, before
     * hy4_engine_serve() opens the engine. setenv(..., 0) never overrides
     * a value the caller already set. No persistent env, no global default
     * flip, no change to any historical gate / decision table / verdict.
     *
     * Opt-in residency-stats switch (OBSERVATION ONLY, DEFAULT
     * OFF): HY4_RESIDENT_REUSE_STATS is supplied EXCLUSIVELY by this Stage's
     * OWN per-case external env arm. It is NOT setenv()'d here, is NOT
     * installed as a persistent env or global default, and is read ONCE
     * at startup inside hy4_engine_serve() (hy4_serve.c). UNSET => ZERO
     * output / ZERO behaviour change on EVERY historical CLI path. When
     * enabled it only emits read-only cross-request residency / prefix-
     * cache counters and a ST65_REUSE marker; it changes NO weight-load,
     * cache, residency, release, arithmetic, dequant or GEMV behaviour.
     * NOT a speedup / latency / optimisation claim. It does NOT touch the
     * seven streaming-chat pins below and does NOT change --serve/--generate/
     * --chat or any earlier shape. */
    if (argc >= 4 && strcmp(argv[1], "--chat-serve") == 0) {
        int port = atoi(argv[3]);
        if (port == 0) return hy4_serve_contract_selftest();
        int max_requests = argc >= 5 ? atoi(argv[4]) : 8;
        int flags = argc >= 6 ? atoi(argv[5]) : 0x4; /* HY4_SERVE_SKIP_BASELINE */
        setenv("HY4_STREAM_RAW_LOADER", "1", 0);
        setenv("HY4_STREAM_LAYER_DEQUANT", "1", 0);
        setenv("HY4_STREAM_CACHE_REUSE", "1", 0);
        setenv("HY4_STREAM_STABLE_ALLOC", "1", 0);
        /* HY4_STREAM_KEEP_SLOTS measured SLOWER on long prompts
         * (459 s -> 505 s, LRU contention): NOT enabled by default.
         * It stays available as a separate opt-in env, recorded as a
         * negative result. */
        hy4_setenv_default("HY4_BATCH_PREFILL", "HY4_ST61_BATCH_PREFILL", "1");
        setenv("HY4_EXPERT_STATS", "1", 0);
        setenv("HY4_STREAM_TIMING", "1", 0);
        setenv("HY4_BACKEND", "cuda", 0);
        fprintf(stderr, "hy4: ST61 CHAT_SERVE profile=streaming_chat port=%d "
                        "max_requests=%d flags=%d\n", port, max_requests, flags);
        return hy4_engine_serve(argv[2], port, max_requests, 0, flags);
    }

    /* Chat daemon: a long-lived, loopback-only streaming chat server for
     * interactive use (tools/hy4chat.py). Same verified streaming
     * profile as --chat-serve, plus: stay alive until SIGINT/SIGTERM,
     * per-request sampling, no_think by default, long replies, multi-turn
     * suffix prefill, stop-on-disconnect (HY4_CHATD=1, see hy4_serve.c).
     * setenv(..., 0) never overrides an explicit caller value; --serve and
     * --chat-serve are unchanged. Baseline is always skipped (flags=4). */
    if (argc >= 4 && strcmp(argv[1], "--chat-daemon") == 0) {
        int port = atoi(argv[3]);
        setenv("HY4_STREAM_RAW_LOADER", "1", 0);
        setenv("HY4_STREAM_LAYER_DEQUANT", "1", 0);
        setenv("HY4_STREAM_CACHE_REUSE", "1", 0);
        setenv("HY4_STREAM_STABLE_ALLOC", "1", 0);
        hy4_setenv_default("HY4_BATCH_PREFILL", "HY4_ST61_BATCH_PREFILL", "1");
        setenv("HY4_BACKEND", "cuda", 0);
        setenv("HY4_CHATD", "1", 0);
        hy4_setenv_default("HY4_STAY_ALIVE", "HY4_ST25_STAY_ALIVE", "1");
        hy4_setenv_default("HY4_SERVE_SAMPLING", "HY4_ST41_SAMPLING", "1");
        setenv("HY4_CHAT_REASONING", "no_think", 0);
        setenv("HY4_PREFILL_PROGRESS", "1", 0);
        /* cross-step residency of non-routed weights (bit-exact).
         * With fused QGEMV + raw Q8_0 output.weight freeing ~3.47 GiB of
         * VRAM, 5.0 GiB keeps ~32.6% of per-layer H2D permanently in VRAM
         * while leaving >2.5 GiB headroom on the 14.93 GiB T4 and shrinking
         * the pinned host mirror by 2.0 GiB inside the 59.6 GiB cgroup. */
        setenv("HY4_STREAM_RESIDENT", "1", 0);
        setenv("HY4_RESIDENT_GIB", "5.0", 0);
        setenv("HY4_EXPERT_CACHE_GIB", "5.2", 0);
        /* Cross-step expert slot retention + frequency-weighted cyclic
         * eviction + cross-layer router speculation (0-ULP bit-exact now that
         * g_upload_stream orders slot overwrites after stream 0). */
        setenv("HY4_STREAM_KEEP_SLOTS", "1", 0);
        setenv("HY4_EXPERT_POLICY", "lfu_cyc", 0);
        setenv("HY4_ROUTER_SPECULATE", "1", 0);
        /* Pre-warm GPU residency + pinned host mirror via parallel pread()
         * at daemon startup and drop duplicate GGUF page-cache pages so
         * Turn 1 prefill skips the 57 s single-threaded mmap fault stall. */
        setenv("HY4_WARMUP_NONROUTED", "1", 0);
        /* Non-routed weights are uploaded every token; a page-locked host
         * copy of the same bytes turns ~2.3 GiB/s pageable copies into
         * direct DMA (bit-identical inputs). ~15 GiB of the 125 GiB RAM.
         * HY4_PINNED_WEIGHTS=0 restores the pageable path. */
        setenv("HY4_PINNED_WEIGHTS", "1", 0);
        /* Reuse per-layer device buffers instead of cudaMalloc/cudaFree
         * every layer (each cudaFree syncs the whole device, ~3 s/token).
         * HY4_DEVPOOL=0 restores plain cudaMalloc/cudaFree. */
        setenv("HY4_DEVPOOL", "1", 0);
        /* NOT enabled: HY4_STREAM_KEEP_SLOTS=1 + HY4_EXPERT_POLICY=lfu_cyc
         * raised the GPU expert-cache hit rate 0% -> 18% but did not speed
         * decode up (the hits were page-cache-warm experts anyway) and the
         * logits were not bit-identical to the default path (2026-11-25). */
        /* Copy layer il+1's non-routed weights on a separate stream while
         * layer il computes (same pinned bytes, ordered by events). */
        setenv("HY4_LAYER_PREFETCH", "1", 0);
        fprintf(stderr, "hy4: CHAT_DAEMON port=%d (loopback only, Ctrl-C/SIGTERM to stop)\n", port);
        return hy4_engine_serve(argv[2], port, 1024, 0, 0x4);
    }

    /* Opt-in command, ONE switch with four operations.
     *   hy4 --snapshot-io selftest
     *   hy4 --snapshot-io save  MODEL PATH "ID,ID,..." PREFIX [FLAGS]
     *   hy4 --snapshot-io load  MODEL PATH [FLAGS]
     *   hy4 --snapshot-io probe MODEL PATH
     * "selftest" opens NO model and writes NO file. No existing command
     * changes behaviour; this is the only cross-OS-process entry point. */
    if (argc >= 3 && strcmp(argv[1], "--snapshot-io") == 0) {
        const char *op = argv[2];
        const char *model = argc >= 4 ? argv[3] : NULL;
        const char *path = argc >= 5 ? argv[4] : NULL;
        const char *ids = argc >= 6 ? argv[5] : NULL;
        int prefix = argc >= 7 ? atoi(argv[6]) : 0;
        int flags = argc >= 8 ? atoi(argv[7]) : 0;
        /* `load` has no IDS/PREFIX operands, so its optional FLAGS sits
         * at argv[5] instead of argv[7] (see the usage line below). */
        if (strcmp(op, "load") == 0) {
            ids = NULL;
            flags = argc >= 6 ? atoi(argv[5]) : 0;
        }
        int force_cpu = 0;
        const char *be = getenv("HY4_BACKEND");
        if (be && strcmp(be, "cpu") == 0) force_cpu = 1;
        return hy4_engine_snapshot_run(op, model, path, ids, prefix,
                                       force_cpu, flags);
    }

    /* Opt-in capability. ONLY a model-free codec
     * contract selftest here; the real dump/restore is driven by the
     * explicit HY4_PREFIX_CACHE_DIR env on --serve (startup / shutdown),
     * NEVER by an argv path and NEVER by an HTTP request. */
    if (argc >= 3 && strcmp(argv[1], "--snapshot-cache") == 0) {
        if (strcmp(argv[2], "selftest") == 0)
            return hy4_snapshot_cache_selftest();
        printf("unknown --snapshot-cache op: %s\n", argv[2]);
        return 2;
    }

    /* Opt-in command. Model-free ONLY: opens NO engine,
     * NO socket and NO file. The resident capabilities themselves are
     * enabled by env on --serve, NEVER by an argv path. */
    if (argc >= 2 && strcmp(argv[1], "--daemon-selftest") == 0)
        return hy4_daemon_selftest();

    /* Opt-in command. Model-free ONLY: opens NO engine,
     * NO socket and NO file. The SSE transport itself is enabled per
     * request by `"stream":true` on --serve, NEVER by an argv path. */
    if (argc >= 2 && strcmp(argv[1], "--sse-selftest") == 0)
        return hy4_serve_stream_contract_selftest();

    /* Opt-in capability. The selftest opens NO engine,
     * NO model and NO socket. The run command is a separate, explicitly
     * named CLI path; NO existing command changes behaviour. A true
     * batched multi-sequence decode is deliberately NOT implemented. */
    if (argc >= 2 && strcmp(argv[1], "--multiseq-selftest") == 0)
        return hy4_multiseq_selftest();
    if (argc >= 4 && strcmp(argv[1], "--multiseq-run") == 0) {
        int force_cpu = 0;
        const char *be = getenv("HY4_BACKEND");
        if (be && strcmp(be, "cpu") == 0) force_cpu = 1;
        return hy4_multiseq_cli_run(argv[2], argv[3], force_cpu);
    }

    hy4_log(stdout, HY4_LOG_OK, "hy4: native C/CUDA inference engine for Tencent Hunyuan Hy4 (see README.md)\n");
    hy4_shape_print(stdout);
    hy4_log(stdout, HY4_LOG_DEFAULT, "usage: hy4 --inspect FILE.gguf   (dump a GGUF file's header/KV/tensor directory)\n");
    hy4_log(stdout, HY4_LOG_DEFAULT, "usage: hy4 --cpu-forward FILE.gguf [TOKEN]   (single-token CPU reference forward pass, see hy4_cpu.h)\n");
    hy4_log(stdout, HY4_LOG_DEFAULT, "usage: hy4 --cpu-decode FILE.gguf [FIRST_TOKEN] [N_TOKENS]   (multi-token sequential decode session, real RoPE/KV-cache/indexer, see hy4_cpu_session.c)\n");
    hy4_log(stdout, HY4_LOG_DEFAULT, "usage: hy4 --tokenize FILE.gguf \"TEXT\"   (text -> token ids only, no weights loaded; cross-check against llama-tokenize)\n");
    hy4_log(stdout, HY4_LOG_DEFAULT, "usage: hy4 --generate FILE.gguf \"PROMPT\" [N_TOKENS]   (REAL generation loop: tokenize -> prefill -> sample -> feed back -> detokenize, EOS stops)\n");
    hy4_log(stdout, HY4_LOG_DEFAULT, "usage: hy4 --generate-ids FILE.gguf \"ID,ID,...\" [N_TOKENS]   (same loop from raw token ids, for GGUFs without tokenizer metadata)\n");
    hy4_log(stdout, HY4_LOG_DEFAULT, "usage: hy4 --chat FILE.gguf \"MESSAGE\" [N_TOKENS]   (apply the GGUF chat_template, then run the full generation loop)\n");
    hy4_log(stdout, HY4_LOG_DEFAULT, "usage: hy4 --chat-prompt FILE.gguf \"MESSAGE\"   (render + tokenize the chat prompt only, NO weights loaded; for template cross-checks)\n");
    hy4_log(stdout, HY4_LOG_DEFAULT, "usage: hy4 --chat-daemon FILE.gguf PORT   (long-lived loopback streaming chat server for tools/hy4chat.py; SIGINT/SIGTERM to stop)\n");
    hy4_log(stdout, HY4_LOG_DEFAULT, "         generation env: HY4_BACKEND=cpu forces CPU; HY4_TEMPERATURE/TOP_K/TOP_P/MIN_P enable sampling (default greedy)\n");
    hy4_log(stdout, HY4_LOG_DEFAULT, "         prefill env: HY4_EXPERT_BATCH=0 disables expert-union batching; HY4_EXPERT_STATS=1 prints union load counts; HY4_EXPERT_CACHE_GIB=N sets the VRAM cap (default 4)\n");
    hy4_log(stdout, HY4_LOG_DEFAULT, "                      HY4_PREFILL_PROGRESS=1 prints an unbuffered per-layer progress line for long real-weight runs\n");
    hy4_log(stdout, HY4_LOG_DEFAULT, "         streaming env: HY4_STREAM_THREADS=N parallel host pread+dequant workers (default 16; 1 = serial baseline, 8 halves host RAM at ~7%% cost); HY4_STREAM_TIMING=1 prints an atexit load breakdown\n");
    hy4_log(stdout, HY4_LOG_DEFAULT, "                        HY4_STREAM_PINNED=0 reverts to pageable synchronous H2D; HY4_STREAM_PINNED_GROUPS=2 double-buffers the pinned pool so dequant overlaps H2D (default 1, doubles locked host RAM)\n");
    hy4_log(stdout, HY4_LOG_DEFAULT, "                        HY4_DUMP_LOGITS=/tmp/foo writes foo.<step>.f32 per sampling step (bit-exact A/B checks on real weights)\n");
    hy4_log(stdout, HY4_LOG_DEFAULT, "                        HY4_STREAM_RAW_LOADER=0 disables the raw loader; DEFAULT ON when unset, uploads compressed expert bytes (GPU dequant) instead of 144 MiB F32/expert; retires the F32 cache and implies HY4_STREAM_WINDOW=1 + HY4_STREAM_RAW_CACHE=1\n");
    hy4_log(stdout, HY4_LOG_DEFAULT, "                        HY4_STREAM_LAYER_DEQUANT=1 uploads RAW non-routed layer weights (Q8_0/IQ2_XS/Q4_K/Q6_K/BF16) and dequantizes them on the GPU instead of on one CPU thread; Q5_K/F16 keep the host fallback\n");
    hy4_log(stdout, HY4_LOG_DEFAULT, "                        HY4_STREAM_RESIDENT=1 keeps the largest non-routed layer weights in VRAM across decode steps (requires HY4_STREAM_LAYER_DEQUANT=1); HY4_RESIDENT_GIB=N budget (default 5.5), HY4_RESIDENT_STATS=1 prints plan/hit stats\n");
    hy4_log(stdout, HY4_LOG_DEFAULT, "                        HY4_RESIDENT_GUARD_V2=1 uses the measured multi-step VRAM baseline (+128 MiB) when clamping the residency budget (default off)\n");
    hy4_log(stdout, HY4_LOG_DEFAULT, "         chat env: HY4_CHAT_SYSTEM=\"...\"; HY4_CHAT_REASONING=high|no_think; HY4_CHAT_MESSAGES=history.json (multi-turn, overrides MESSAGE)\n");
    hy4_log(stdout, HY4_LOG_DEFAULT, "usage: hy4 --kv-reuse-selftest FILE.gguf \"ID,ID,...\" PREFIX [FLAGS]   (KV capture/restore/fork/rewind parity selftest, FLAGS: 1=skip fork, 2=skip rewind, 3=both)\n");
    hy4_log(stdout, HY4_LOG_DEFAULT, "usage: hy4 --prefix-index-selftest   (model-free prefix index / LCP / hash-collision / LRU eviction unit tests, NO GGUF needed)\n");
    hy4_log(stdout, HY4_LOG_DEFAULT, "usage: hy4 --prefix-cache-selftest FILE.gguf \"ID,ID,...\" PREFIX [FLAGS]   (multi-request KV prefix-cache bit-exact parity, FLAGS: 1=skip divergent replay)\n");
    hy4_log(stdout, HY4_LOG_DEFAULT, "usage: hy4 --prefix-cache-run FILE.gguf \"REQ;REQ;...\" [FLAGS]   (request-level automatic prefix cache; REQ = ids=5,7,9 | text=Hello | chat=Hello; FLAGS: 1=skip eviction, 2=front-end smoke only)\n");
    hy4_log(stdout, HY4_LOG_DEFAULT, "usage: hy4 --prefix-gen-run FILE.gguf \"REQ;REQ;...\" [FLAGS]   (autoregressive sampling inside cached requests; REQ = ids=5,7,9|gen=2 | text=Hello|gen=2 | chat=Hello|gen=2; sampling env = HY4_TEMPERATURE/TOP_K/TOP_P/MIN_P; FLAGS: 1=skip eviction, 2=front-end smoke only)\n");
    hy4_log(stdout, HY4_LOG_DEFAULT, "usage: hy4 --serve FILE.gguf PORT [MAX_REQUESTS] [FLAGS]   (loopback-only HTTP service; GET /health, POST /v1/chat, POST /v1/reset; PORT=0 runs the model-free contract selftest; FLAGS: 1=skip cache, 2=front-end smoke only, 4=skip per-request baseline (real weights only))\n");
    hy4_log(stdout, HY4_LOG_DEFAULT, "usage: hy4 --snapshot-io OP [MODEL] [PATH] [IDS] [PREFIX] [FLAGS]   (on-disk KV snapshot; OP = selftest | save MODEL PATH \"ID,ID,...\" PREFIX | load MODEL PATH [FLAGS] | probe MODEL PATH; cross-backend/cross-model restore is REFUSED; FLAGS: 1=skip baseline (real weights only), 2=front-end only)\n");
    hy4_log(stdout, HY4_LOG_DEFAULT, "usage: hy4 --snapshot-cache selftest   (model-free prefix-cache bundle codec / corruption check; opens no model and writes no file. Persistence itself is enabled with HY4_PREFIX_CACHE_DIR on --serve: restore at startup, dump at shutdown)\n");
    hy4_log(stdout, HY4_LOG_DEFAULT, "usage: hy4 --daemon-selftest   (model-free auth / constant-time comparison / fail-closed config / signal handling checks; opens no model, socket or file. Enable on --serve with HY4_AUTH_TOKEN and HY4_STAY_ALIVE=1; no TLS, no concurrency)\n");
    hy4_log(stdout, HY4_LOG_DEFAULT, "usage: hy4 --sse-selftest   (model-free SSE transport checks: headers, frame escaping, strict stream boolean, terminal frame; opens no model, socket or file. Request streaming with \"stream\":true)\n");
    hy4_log(stdout, HY4_LOG_DEFAULT, "usage: hy4 --multiseq-selftest   (model-free multi-sequence scheduler / parser / bounds checks)\n");
    hy4_log(stdout, HY4_LOG_DEFAULT, "usage: hy4 --multiseq-run FILE.gguf \"ids=A,B|gen=N;ids=...|gen=N;...\"   (round-robin decode of N sequences over one live session + N host-RAM KV shards, bit-exact vs running each alone; not batched decode)\n");
#ifdef HY4_WITH_CUDA
    hy4_log(stdout, HY4_LOG_DEFAULT, "usage: hy4 --cuda-forward FILE.gguf [TOKEN]   (CUDA parity-harness forward pass, see hy4_cuda_forward.h)\n");
    hy4_log(stdout, HY4_LOG_DEFAULT, "usage: hy4 --parity FILE.gguf [TOKEN]   (run both and report max abs/relative logit diff)\n");
    hy4_log(stdout, HY4_LOG_DEFAULT, "usage: hy4 --cuda-decode FILE.gguf [FIRST_TOKEN] [N_TOKENS]   (multi-token CUDA session decode, see hy4_cuda_session.h)\n");
    hy4_log(stdout, HY4_LOG_DEFAULT, "usage: hy4 --session-parity FILE.gguf [FIRST_TOKEN] [N_TOKENS]   (CPU vs CUDA session parity, position-by-position)\n");
    hy4_log(stdout, HY4_LOG_DEFAULT, "usage: hy4 --stream-test   (synthetic-data correctness check for the expert streaming cache, see hy4_cuda_stream.cu)\n");
    hy4_log(stdout, HY4_LOG_DEFAULT, "usage: hy4 --stream-decode-parity FILE.gguf [FIRST_TOKEN] [N_TOKENS]   (CUDA session with routed experts streamed via hy4_gpu_stream_expert_cache_* vs the CPU reference)\n");
    hy4_log(stdout, HY4_LOG_DEFAULT, "usage: hy4 --prefill-parity FILE.gguf [FIRST_TOKEN] [N_TOKENS]   (batched prefill vs N sequential CUDA decodes, incl. post-prefill continuation)\n");
#else
    hy4_log(stdout, HY4_LOG_DEFAULT, "(built without CUDA - --cuda-forward/--parity/--cuda-decode/--session-parity/--stream-test/--stream-decode-parity unavailable; see Makefile's `cuda` target)\n");
#endif
    return 0;
}

static void apply_fast_mode_defaults(void) {
    setenv("HY4_FAST", "1", 0);
    setenv("HY4_FAST_QGEMV", "1", 0);
    setenv("HY4_HC_PRE_HOST_SYNC", "0", 0);
    setenv("HY4_MOE_FAST", "1", 0);
    setenv("HY4_PREFILL_PROTECT_PAGECACHE", "1", 0);
}

int main(int argc, char **argv) {
    int fast_cli = 0;
    int w = 1;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--fast") == 0) {
            fast_cli = 1;
            continue;
        }
        argv[w++] = argv[i];
    }
    argv[w] = NULL;
    argc = w;
    const char *fenv = getenv("HY4_FAST");
    if (fast_cli || (fenv && *fenv && atoi(fenv) != 0)) {
        apply_fast_mode_defaults();
    }
#ifdef HY4_WITH_CUDA
    hy4_profile_maybe_init();
#endif
    int rc = main_impl(argc, argv);
#ifdef HY4_WITH_CUDA
    /* Resolve any scopes left by a non-session harness while CUDA is
     * still alive. atexit then prints accumulated numbers only. */
    hy4_profile_flush();
    hy4_profile_report();
#endif
    return rc;
}
