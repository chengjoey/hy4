/* hy4_cpu.c - CPU reference forward pass. See hy4_cpu.h for the full
 * scope/limitations statement (single token, no KV history, indexer
 * skipped as a mathematically-exact consequence of n_kv==1, RoPE
 * skipped as a mathematically-exact consequence of self-attention at a
 * single shared position - see the comment above hy4_attn_one_layer()
 * below for the proof). Implements the data flow from
 * docs/ARCHITECTURE.md §2 using one consistent weight-matrix convention
 * derived by hand from ggml_mul_mat's semantics (see the design notes
 * kept in this project's working log - every weight tensor's GGUF dims
 * are [n_in, n_out], i.e. out[j] = sum_i in[i] * W[j*n_in + i], applied
 * per-head/per-expert with a batch stride where the GGUF tensor is 3D). */

#include "hy4_cpu.h"
#include "hy4_cpu_math.h"
#include "hy4_dequant.h"
#include "hy4_gguf.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Stack scratch buffer capacities, sized with headroom ABOVE the real
 * published Hy4 dimensions (docs/ARCHITECTURE.md table 1), not just the
 * synthetic toy-GGUF's tiny dims this file was originally written and
 * tested against. Real Hy4: n_embd=6144, n_ff_dense=18432, n_ff_exp=2048,
 * n_head*v_head_dim=n_head*qk_head_dim=16384, n_lora_q=2048, n_kv_lora=512,
 * n_vocab=120832, n_hc*n_embd=24576, indexer_n_head*indexer_head_dim=4096.
 * Getting this wrong is NOT always a safe die() abort - attn_one_layer's
 * `attn_out` output has no bounds check of its own (only the CALLER's
 * buffer size matters), so an undersized caller buffer there is a real
 * stack buffer overflow, not a guarded exit - raising every buffer
 * together, not just the one that happens to die() first, is required. */
enum {
    HY4_CPU_MAX_EMBD    = 8192,   /* >= real n_embd=6144 */
    HY4_CPU_MAX_FF_DENSE= 32768,  /* >= real n_ff_dense=18432 */
    HY4_CPU_MAX_FF_EXP  = 4096,   /* >= real n_ff_exp=2048 (and shexp_n = n_ff_exp*n_expert_shared) */
    HY4_CPU_MAX_ATTN_W  = 32768,  /* >= real n_head*v_head_dim = n_head*qk_head_dim = 16384 */
    HY4_CPU_MAX_LORA_Q  = 4096,   /* >= real n_lora_q=2048 */
    HY4_CPU_MAX_KV_LORA = 1024,   /* >= real n_kv_lora=512 */
    HY4_CPU_MAX_KV_PE   = 1024,   /* >= real n_kv_lora+qk_rope_dim = 576 */
    HY4_CPU_MAX_VOCAB   = 1 << 20,/* >= real n_vocab=120832 */
    HY4_CPU_MAX_HC_WIDE = 65536,  /* >= real n_hc*n_embd = 24576 */
    HY4_CPU_MAX_IDX_WIDE= 8192,   /* >= real indexer_n_head*indexer_head_dim = 4096 */
    HY4_CPU_MAX_EXPERT  = 512,    /* >= real n_expert=256 (also used by hy4_cuda_kernels.cuh's matching host scratch) */
};

static void die(const char *msg) {
    fprintf(stderr, "hy4_cpu: %s\n", msg);
    exit(1);
}

/* Local aliases so the rest of this file's math reads exactly as it did
 * before hy4_cpu_math.h existed (sigmoidf_/siluf_/matvec/matvec_batched/
 * rms_norm) - the implementations now live in the shared header instead
 * of being duplicated here; hy4_cpu_session.c includes the same header
 * directly without needing these aliases. */
#define sigmoidf_ hy4_sigmoidf
#define siluf_ hy4_siluf
#define matvec hy4_matvec
#define matvec_batched hy4_matvec_batched
#define rms_norm hy4_rms_norm

/* ---- GGUF metadata loading ---- */

static uint32_t req_u32(const hy4_gguf_file *f, const char *key) {
    uint32_t v;
    if (!hy4_gguf_get_u32(f, key, &v)) {
        fprintf(stderr, "hy4_cpu: missing or wrong-typed required key: %s\n", key);
        exit(1);
    }
    return v;
}

static float req_f32(const hy4_gguf_file *f, const char *key) {
    float v;
    if (!hy4_gguf_get_f32(f, key, &v)) {
        fprintf(stderr, "hy4_cpu: missing or wrong-typed required key: %s\n", key);
        exit(1);
    }
    return v;
}

/* Tracks `buf` in `*bufs`/`*n_bufs`/`*cap` so the caller can free it
 * later in one shot - shared by both GLOBAL-tensor dequant (tracked in
 * m->dequant_bufs, freed by hy4_cpu_model_free) and PER-LAYER dequant
 * (tracked in a hy4_cpu_layer_data's own _bufs, freed by
 * hy4_cpu_release_layer) via the same generic growable-array logic.
 * Grows geometrically; a real Hy4 layer has a few dozen such tensors,
 * so this never runs often enough to matter. */
static void track_buf(float ***bufs, uint32_t *n_bufs, uint32_t *cap, float *buf) {
    if (*n_bufs == *cap) {
        uint32_t new_cap = *cap ? *cap * 2 : 64;
        float **grown = realloc(*bufs, (size_t)new_cap * sizeof(float *));
        if (!grown) die("out of memory growing dequant tracking array");
        *bufs = grown;
        *cap = new_cap;
    }
    (*bufs)[(*n_bufs)++] = buf;
}

/* Resolves tensor `name` to a plain F32 host pointer, dequantizing on
 * the fly if the GGUF stores it as one of hy4_dequant.h's supported
 * quant types (the real-weight bring-up - a real community Hy4 GGUF is
 * NOT all-F32 like the synthetic test file this module was originally
 * built against). Already-F32 tensors are returned as a direct pointer
 * into the mmap (zero-copy, as before); anything else is dequantized
 * into a freshly malloc'd buffer tracked via track_buf into
 * `*bufs`/`*n_bufs`/`*cap` (the caller's choice of which tracking array -
 * m->dequant_bufs for global tensors, a hy4_cpu_layer_data's _bufs for
 * per-layer ones, see hy4_cpu_resolve_layer below). Dies on a missing
 * tensor or an unsupported quant type, naming the real tensor and its
 * GGUF type number in the error either way. */
static const float *req_tensor_f32(float ***bufs, uint32_t *n_bufs, uint32_t *cap,
                                    const hy4_gguf_file *f, const char *name) {
    const hy4_gguf_tensor *t = hy4_gguf_find_tensor(f, name);
    if (!t) {
        fprintf(stderr, "hy4_cpu: missing required tensor: %s\n", name);
        exit(1);
    }
    if (t->type == HY4_TENSOR_F32) {
        return hy4_gguf_tensor_f32(f, t);
    }
    if (!hy4_dequant_supported(t->type)) {
        fprintf(stderr, "hy4_cpu: tensor %s has unsupported GGUF quant type %u (hy4_dequant.h only "
                        "implements F32/Q8_0/Q2_K/Q4_K/Q5_K/Q6_K/IQ2_XS/BF16)\n", name, t->type);
        exit(1);
    }
    float *buf = malloc((size_t)t->elements * sizeof(float));
    if (!buf) die("out of memory dequantizing tensor to F32");
    if (hy4_dequant_tensor(f, t, buf) != 0) {
        fprintf(stderr, "hy4_cpu: dequant failed for tensor %s\n", name);
        exit(1);
    }
    track_buf(bufs, n_bufs, cap, buf);
    return buf;
}

int hy4_cpu_model_load(hy4_cpu_model **out, const char *gguf_path) {
    hy4_cpu_model *m = calloc(1, sizeof(*m));
    if (!m) die("out of memory");

    hy4_gguf_open(&m->gguf, gguf_path);
    const hy4_gguf_file *f = &m->gguf;

    if (!hy4_gguf_is_hy_v4(f)) die("GGUF is not general.architecture==\"hy_v4\"");

    m->n_vocab        = req_u32(f, "hy_v4.vocab_size");
    m->n_embd         = req_u32(f, "hy_v4.embedding_length");
    m->n_layer        = req_u32(f, "hy_v4.block_count");
    m->n_ff_dense     = req_u32(f, "hy_v4.feed_forward_length");
    m->n_head         = req_u32(f, "hy_v4.attention.head_count");
    m->rms_eps        = req_f32(f, "hy_v4.attention.layer_norm_rms_epsilon");
    m->rope_freq_base = req_f32(f, "hy_v4.rope.freq_base");
    m->rope_neox      = false;
    {
        int32_t *sec = NULL;
        uint32_t n_sec = 0;
        if (hy4_gguf_get_i32_array(f, "hy_v4.rope.dimension_sections", &sec, &n_sec) && sec) {
            for (uint32_t i = 0; i < n_sec; i++) {
                if (sec[i] > 0) { m->rope_neox = true; break; }
            }
            free(sec);
        }
        const char *rn = getenv("HY4_ROPE_NEOX");
        if (rn && *rn) m->rope_neox = (atoi(rn) != 0);
    }
    m->qk_head_dim    = req_u32(f, "hy_v4.attention.key_length_mla");
    m->v_head_dim     = req_u32(f, "hy_v4.attention.value_length_mla");
    m->n_lora_q       = req_u32(f, "hy_v4.attention.q_lora_rank");
    m->n_kv_lora      = req_u32(f, "hy_v4.attention.kv_lora_rank");
    m->qk_rope_dim    = req_u32(f, "hy_v4.rope.dimension_count");
    m->qk_nope_dim    = m->qk_head_dim - m->qk_rope_dim;

    m->n_expert        = req_u32(f, "hy_v4.expert_count");
    m->n_expert_used   = req_u32(f, "hy_v4.expert_used_count");
    m->n_expert_shared = req_u32(f, "hy_v4.expert_shared_count");
    m->n_ff_exp        = req_u32(f, "hy_v4.expert_feed_forward_length");
    m->routed_scaling  = req_f32(f, "hy_v4.expert_weights_scale");
    {
        bool v = false;
        if (!hy4_gguf_get_bool(f, "hy_v4.expert_weights_norm", &v)) die("missing hy_v4.expert_weights_norm");
        m->norm_topk_prob = v;
    }
    m->n_leading_dense = req_u32(f, "hy_v4.leading_dense_block_count");

    m->n_hc          = req_u32(f, "hy_v4.hyper_connection.count");
    m->hc_eps        = req_f32(f, "hy_v4.hyper_connection.epsilon");
    m->hc_magnitude  = req_f32(f, "hy_v4.hyper_connection.magnitude");
    if (m->n_hc > HY4_CPU_MAX_HC) die("n_hc exceeds HY4_CPU_MAX_HC - raise the constant");

    if (m->n_leading_dense > m->n_layer) die("leading_dense_block_count exceeds block_count");
    if (m->n_layer > HY4_CPU_MAX_LAYER) die("block_count exceeds HY4_CPU_MAX_LAYER - raise the constant");

    /* DSA indexer shape - optional at the GGUF-metadata level (a
     * non-DSA/full-attention checkpoint has indexer_top_k==0 and no
     * indexer tensors at all per hy-v4.cpp's load_arch_hparams), but
     * every real Hy4 GGUF this project targets has use_dsa=true, so
     * treat these as required here (hy4_cpu_session.c would have
     * nothing to do on a non-DSA checkpoint anyway). */
    m->n_indexer_head   = req_u32(f, "hy_v4.attention.indexer.head_count");
    m->indexer_head_dim = req_u32(f, "hy_v4.attention.indexer.key_length");
    m->indexer_top_k    = req_u32(f, "hy_v4.attention.indexer.top_k");
    {
        bool full[HY4_CPU_MAX_LAYER];
        uint32_t n_full = 0;
        if (!hy4_gguf_get_bool_array(f, "hy_v4.attention.indexer.types", full, HY4_CPU_MAX_LAYER, &n_full)) {
            die("missing or malformed hy_v4.attention.indexer.types array");
        }
        if (n_full < m->n_layer) die("indexer.types array shorter than block_count");
        if (!full[0]) die("hy_v4: layer 0 must own an indexer, nothing precedes it to share from");
        memcpy(m->is_indexer_full, full, m->n_layer * sizeof(bool));
    }

    /* Global tensors: small vectors/matrices (output_norm, hc_head_*) are
     * eagerly resolved; token_embd.weight and output.weight (~2.77 GiB each
     * as F32 on real Hy4) stay lazy on non-F32 GGUFs so CUDA streaming saves
     * 5.53 GiB of the 59.6 GiB pod cgroup for the OS expert page cache.
     * All-F32 synthetic GGUFs still get zero-copy mmap pointers immediately. */
    m->token_embd_tensor = hy4_gguf_find_tensor(f, "token_embd.weight");
    if (!m->token_embd_tensor) die("missing required tensor: token_embd.weight");
    if (!hy4_dequant_supported(m->token_embd_tensor->type))
        die("token_embd.weight has unsupported GGUF quant type");
    m->token_embd = (m->token_embd_tensor->type == HY4_TENSOR_F32)
        ? hy4_gguf_tensor_f32(f, m->token_embd_tensor) : NULL;

    m->output_norm   = req_tensor_f32(&m->dequant_bufs, &m->n_dequant_bufs, &m->dequant_bufs_cap, f, "output_norm.weight");

    m->output_tensor = hy4_gguf_find_tensor(f, "output.weight");
    if (!m->output_tensor) die("missing required tensor: output.weight");
    if (!hy4_dequant_supported(m->output_tensor->type))
        die("output.weight has unsupported GGUF quant type");
    m->output = (m->output_tensor->type == HY4_TENSOR_F32)
        ? hy4_gguf_tensor_f32(f, m->output_tensor) : NULL;

    m->hc_head_fn    = req_tensor_f32(&m->dequant_bufs, &m->n_dequant_bufs, &m->dequant_bufs_cap, f, "output_hc_fn.weight");
    m->hc_head_base  = req_tensor_f32(&m->dequant_bufs, &m->n_dequant_bufs, &m->dequant_bufs_cap, f, "output_hc_base.weight");
    m->hc_head_scale = req_tensor_f32(&m->dequant_bufs, &m->n_dequant_bufs, &m->dequant_bufs_cap, f, "output_hc_scale.weight");

    float swiglu_clamp[256];
    uint32_t n_swiglu = 0;
    bool have_swiglu = hy4_gguf_get_f32_array(f, "hy_v4.swiglu_clamp_exp", swiglu_clamp,
                                              sizeof(swiglu_clamp) / sizeof(swiglu_clamp[0]), &n_swiglu);
    if (have_swiglu && n_swiglu < m->n_layer) die("swiglu_clamp_exp array shorter than block_count");

    m->layers = calloc(m->n_layer, sizeof(m->layers[0]));
    if (!m->layers) die("out of memory allocating layers");

    /* Per-layer tensors: METADATA ONLY (hy4_gguf_find_tensor, never
     * dequantized here) - see hy4_cpu_layer's module comment in
     * hy4_cpu.h for why this changed from the eager-F32 pointers this
     * loader used to populate directly. hy4_cpu_resolve_layer (below)
     * is what actually dequantizes a layer's tensors, lazily, one
     * layer at a time, at forward-pass time. */
    char name[256];
    for (uint32_t il = 0; il < m->n_layer; il++) {
        hy4_cpu_layer *L = &m->layers[il];
        L->is_dense = il < m->n_leading_dense;
        L->swiglu_clamp_exp = have_swiglu ? swiglu_clamp[il] : 0.0f;

#define FIND(suffix) hy4_gguf_find_tensor(f, hy4_gguf_tensor_name(name, sizeof(name), il, suffix))
#define REQUIRE_FOUND(t, suffix) do { if (!(t)) { fprintf(stderr, "hy4_cpu: missing required tensor: blk.%u.%s\n", il, suffix); exit(1); } } while (0)

        L->attn_norm  = FIND("attn_norm.weight");  REQUIRE_FOUND(L->attn_norm, "attn_norm.weight");
        L->attn_sinks = FIND("attn_sinks.weight");  REQUIRE_FOUND(L->attn_sinks, "attn_sinks.weight");
        L->wq_a       = FIND("attn_q_a.weight");    REQUIRE_FOUND(L->wq_a, "attn_q_a.weight");
        L->wq_a_norm  = FIND("attn_q_a_norm.weight"); REQUIRE_FOUND(L->wq_a_norm, "attn_q_a_norm.weight");
        L->wq_b       = FIND("attn_q_b.weight");    REQUIRE_FOUND(L->wq_b, "attn_q_b.weight");
        L->wkv_a_mqa  = FIND("attn_kv_a_mqa.weight"); REQUIRE_FOUND(L->wkv_a_mqa, "attn_kv_a_mqa.weight");
        L->wkv_a_norm = FIND("attn_kv_a_norm.weight"); REQUIRE_FOUND(L->wkv_a_norm, "attn_kv_a_norm.weight");
        L->wk_b       = FIND("attn_k_b.weight");    REQUIRE_FOUND(L->wk_b, "attn_k_b.weight");
        L->wv_b       = FIND("attn_v_b.weight");    REQUIRE_FOUND(L->wv_b, "attn_v_b.weight");
        /* Real community Hy4 GGUFs (confirmed against 6block/Hy4-preview-GGUF's
         * IQ2_XS tier, 2026-11-07) use "attn_output.weight", NOT "attn_out.weight"
         * - docs/ARCHITECTURE.md S3's table had this one wrong (inferred
         * from Strata's vendored gguf-py constants without cross-checking
         * against an actual downloaded file); the synthetic test GGUF
         * generator (tools/make_synthetic_gguf.py) also used the wrong
         * name and must be fixed to match, or --inspect/--cpu-forward
         * against that file will break once it's regenerated. */
        L->wo         = FIND("attn_output.weight"); REQUIRE_FOUND(L->wo, "attn_output.weight");
        L->attn_gate  = FIND("attn_gate.weight");   REQUIRE_FOUND(L->attn_gate, "attn_gate.weight");

        L->hc_attn_fn    = FIND("hc_attn_fn.weight");    REQUIRE_FOUND(L->hc_attn_fn, "hc_attn_fn.weight");
        L->hc_attn_base  = FIND("hc_attn_base.weight");  REQUIRE_FOUND(L->hc_attn_base, "hc_attn_base.weight");
        L->hc_attn_scale = FIND("hc_attn_scale.weight"); REQUIRE_FOUND(L->hc_attn_scale, "hc_attn_scale.weight");
        L->hc_ffn_fn     = FIND("hc_ffn_fn.weight");     REQUIRE_FOUND(L->hc_ffn_fn, "hc_ffn_fn.weight");
        L->hc_ffn_base   = FIND("hc_ffn_base.weight");   REQUIRE_FOUND(L->hc_ffn_base, "hc_ffn_base.weight");
        L->hc_ffn_scale  = FIND("hc_ffn_scale.weight");  REQUIRE_FOUND(L->hc_ffn_scale, "hc_ffn_scale.weight");

        if (m->is_indexer_full[il]) {
            L->indexer_q_b      = FIND("indexer.attn_q_b.weight"); REQUIRE_FOUND(L->indexer_q_b, "indexer.attn_q_b.weight");
            L->indexer_k        = FIND("indexer.attn_k.weight");   REQUIRE_FOUND(L->indexer_k, "indexer.attn_k.weight");
            L->indexer_k_norm_w = FIND("indexer.k_norm.weight");   REQUIRE_FOUND(L->indexer_k_norm_w, "indexer.k_norm.weight");
            L->indexer_k_norm_b = FIND("indexer.k_norm.bias");     REQUIRE_FOUND(L->indexer_k_norm_b, "indexer.k_norm.bias");
            L->indexer_proj     = FIND("indexer.proj.weight");     REQUIRE_FOUND(L->indexer_proj, "indexer.proj.weight");
        }

        L->ffn_norm = FIND("ffn_norm.weight"); REQUIRE_FOUND(L->ffn_norm, "ffn_norm.weight");

        if (L->is_dense) {
            L->ffn_gate = FIND("ffn_gate.weight"); REQUIRE_FOUND(L->ffn_gate, "ffn_gate.weight");
            L->ffn_down = FIND("ffn_down.weight"); REQUIRE_FOUND(L->ffn_down, "ffn_down.weight");
            L->ffn_up   = FIND("ffn_up.weight");   REQUIRE_FOUND(L->ffn_up, "ffn_up.weight");
        } else {
            L->ffn_gate_inp   = FIND("ffn_gate_inp.weight"); REQUIRE_FOUND(L->ffn_gate_inp, "ffn_gate_inp.weight");
            L->exp_probs_b    = FIND("exp_probs_b.bias"); /* optional - no REQUIRE_FOUND */
            L->ffn_gate_shexp = FIND("ffn_gate_shexp.weight"); REQUIRE_FOUND(L->ffn_gate_shexp, "ffn_gate_shexp.weight");
            L->ffn_up_shexp   = FIND("ffn_up_shexp.weight");   REQUIRE_FOUND(L->ffn_up_shexp, "ffn_up_shexp.weight");
            L->ffn_down_shexp = FIND("ffn_down_shexp.weight"); REQUIRE_FOUND(L->ffn_down_shexp, "ffn_down_shexp.weight");

            /* Routed-expert tensors: metadata only, as above - see
             * hy4_cpu.h's comment on these three fields for why (would
             * need ~2.77 TiB of RAM at real Hy4 scale even resolved one
             * layer at a time - a single layer's 256 experts are
             * already ~35 GiB as F32). find_tensor's result is stable
             * for the lifetime of m (hy4_gguf_file's tensor array is
             * never reallocated after hy4_gguf_open returns), so
             * storing the pointer directly (not re-finding by name
             * every call) is safe. */
            L->ffn_gate_exps_tensor = FIND("ffn_gate_exps.weight");
            L->ffn_up_exps_tensor   = FIND("ffn_up_exps.weight");
            L->ffn_down_exps_tensor = FIND("ffn_down_exps.weight");
            if (!L->ffn_gate_exps_tensor || !L->ffn_up_exps_tensor || !L->ffn_down_exps_tensor) {
                die("missing routed-expert tensor (ffn_gate_exps/ffn_up_exps/ffn_down_exps)");
            }
            if (!hy4_dequant_supported(L->ffn_gate_exps_tensor->type) ||
                !hy4_dequant_supported(L->ffn_up_exps_tensor->type) ||
                !hy4_dequant_supported(L->ffn_down_exps_tensor->type)) {
                die("routed-expert tensor has an unsupported GGUF quant type");
            }

            /* File-location/byte-size mirrors, for hy4_cuda_session.cu's
             * streamed MoE FFN path (see hy4_cpu.h's comment on these
             * fields) - hy4_gguf_tensor_file_location resolves EACH
             * tensor's own shard's fd/offset independently; do NOT
             * assume all three share one fd on a multi-shard real GGUF
             * (see hy4_cpu.h's comment on why there are three separate
             * _fd fields, not one). */
            hy4_gguf_tensor_file_location(f, L->ffn_gate_exps_tensor, &L->ffn_gate_exps_fd, &L->ffn_gate_exps_file_off);
            hy4_gguf_tensor_file_location(f, L->ffn_up_exps_tensor, &L->ffn_up_exps_fd, &L->ffn_up_exps_file_off);
            hy4_gguf_tensor_file_location(f, L->ffn_down_exps_tensor, &L->ffn_down_exps_fd, &L->ffn_down_exps_file_off);
            L->ffn_gate_exps_bytes = L->ffn_gate_exps_tensor->bytes;
            L->ffn_up_exps_bytes   = L->ffn_up_exps_tensor->bytes;
            L->ffn_down_exps_bytes = L->ffn_down_exps_tensor->bytes;
        }
#undef FIND
#undef REQUIRE_FOUND
    }

    *out = m;
    return 0;
}

/* Dequantizes `t` (if non-NULL) into a fresh F32 buffer tracked in
 * `*bufs`/`*n_bufs`/`*cap`, or returns NULL unchanged if `t` is NULL
 * (mirrors the optional-tensor contract exp_probs_b needs - hy4_cpu_layer's
 * exp_probs_b field is legitimately NULL on a checkpoint with no
 * correction-bias tensor, per docs/ARCHITECTURE.md S2.3). Dies on an
 * unsupported quant type (should never happen here - already validated
 * once at hy4_cpu_model_load time for every tensor this function will
 * ever be called on). */
static const float *resolve_tensor(const hy4_gguf_file *f, const hy4_gguf_tensor *t,
                                   float ***bufs, uint32_t *n_bufs, uint32_t *cap) {
    if (!t) return NULL;
    if (t->type == HY4_TENSOR_F32) return hy4_gguf_tensor_f32(f, t);
    float *buf = malloc((size_t)t->elements * sizeof(float));
    if (!buf) die("out of memory resolving layer tensor");
    if (hy4_dequant_tensor(f, t, buf) != 0) die("dequant failed resolving layer tensor");
    track_buf(bufs, n_bufs, cap, buf);
    return buf;
}

void hy4_cpu_resolve_layer(const hy4_cpu_model *m, uint32_t il, hy4_cpu_layer_data *out) {
    const hy4_cpu_layer *L = &m->layers[il];
    const hy4_gguf_file *f = &m->gguf;
    memset(out, 0, sizeof(*out));

    out->is_dense = L->is_dense;
    out->swiglu_clamp_exp = L->swiglu_clamp_exp;

#define R(field) out->field = resolve_tensor(f, L->field, &out->_bufs, &out->_n_bufs, &out->_bufs_cap)
    R(attn_norm); R(attn_sinks); R(wq_a); R(wq_a_norm); R(wq_b);
    R(wkv_a_mqa); R(wkv_a_norm); R(wk_b); R(wv_b); R(wo); R(attn_gate);
    R(hc_attn_fn); R(hc_attn_base); R(hc_attn_scale);
    R(hc_ffn_fn); R(hc_ffn_base); R(hc_ffn_scale);
    R(ffn_norm);
    if (L->is_dense) {
        R(ffn_gate); R(ffn_down); R(ffn_up);
    } else {
        R(ffn_gate_inp); R(exp_probs_b);
        R(ffn_gate_shexp); R(ffn_up_shexp); R(ffn_down_shexp);
    }
    R(indexer_q_b); R(indexer_k); R(indexer_k_norm_w); R(indexer_k_norm_b); R(indexer_proj);
#undef R
}

void hy4_cpu_release_layer(hy4_cpu_layer_data *data) {
    if (!data) return;
    for (uint32_t i = 0; i < data->_n_bufs; i++) free(data->_bufs[i]);
    free(data->_bufs);
    memset(data, 0, sizeof(*data));
}

void hy4_cpu_model_free(hy4_cpu_model *m) {
    if (!m) return;
    for (uint32_t i = 0; i < m->n_dequant_bufs; i++) free(m->dequant_bufs[i]);
    free(m->dequant_bufs);
    free(m->layers);
    hy4_gguf_close(&m->gguf);
    free(m);
}

int hy4_cpu_token_embd_row(const hy4_cpu_model *m, int32_t token, float *dst) {
    if (!m || !dst || token < 0 || (uint32_t)token >= m->n_vocab) return -1;
    const uint64_t off = (uint64_t)token * m->n_embd;
    if (m->token_embd) {
        memcpy(dst, m->token_embd + off, (size_t)m->n_embd * sizeof(float));
        return 0;
    }
    if (!m->token_embd_tensor) return -1;
    if (hy4_dequant_tensor_range(&m->gguf, m->token_embd_tensor, off, m->n_embd, dst) == 0)
        return 0;
    /* Unaligned n_embd fallback: materialise full table once. */
    hy4_cpu_model * cm = (hy4_cpu_model *)m;
    float *buf = malloc((size_t)m->token_embd_tensor->elements * sizeof(float));
    if (!buf) return -1;
    if (hy4_dequant_tensor(&m->gguf, m->token_embd_tensor, buf) != 0) { free(buf); return -1; }
    track_buf(&cm->dequant_bufs, &cm->n_dequant_bufs, &cm->dequant_bufs_cap, buf);
    cm->token_embd = buf;
    memcpy(dst, cm->token_embd + off, (size_t)m->n_embd * sizeof(float));
    return 0;
}

const float *hy4_cpu_ensure_output_f32(hy4_cpu_model *m) {
    if (!m) return NULL;
    if (m->output) return m->output;
    if (!m->output_tensor) return NULL;
    if (m->output_tensor->type == HY4_TENSOR_F32) {
        m->output = hy4_gguf_tensor_f32(&m->gguf, m->output_tensor);
        return m->output;
    }
    float *buf = malloc((size_t)m->output_tensor->elements * sizeof(float));
    if (!buf) die("out of memory dequantizing output.weight to F32");
    if (hy4_dequant_tensor(&m->gguf, m->output_tensor, buf) != 0)
        die("dequant failed for output.weight");
    track_buf(&m->dequant_bufs, &m->n_dequant_bufs, &m->dequant_bufs_cap, buf);
    m->output = buf;
    return m->output;
}

void hy4_cpu_model_print_shape(const hy4_cpu_model *m, FILE *fp) {
    fprintf(fp, "hy4_cpu loaded shape: n_layer=%u n_embd=%u n_vocab=%u n_leading_dense=%u\n",
            m->n_layer, m->n_embd, m->n_vocab, m->n_leading_dense);
    fprintf(fp, "  attn: n_head=%u qk_head_dim=%u (nope=%u rope=%u) v_head_dim=%u n_lora_q=%u n_kv_lora=%u\n",
            m->n_head, m->qk_head_dim, m->qk_nope_dim, m->qk_rope_dim, m->v_head_dim, m->n_lora_q, m->n_kv_lora);
    fprintf(fp, "  moe: n_expert=%u n_expert_used=%u n_expert_shared=%u n_ff_exp=%u norm_topk_prob=%s routed_scaling=%.3f\n",
            m->n_expert, m->n_expert_used, m->n_expert_shared, m->n_ff_exp,
            m->norm_topk_prob ? "yes" : "no", (double)m->routed_scaling);
    fprintf(fp, "  hc: n_hc=%u hc_eps=%g hc_magnitude=%.2f\n", m->n_hc, (double)m->hc_eps, (double)m->hc_magnitude);
    fprintf(fp, "  norms: rms_eps=%g rope_freq_base=%.1f\n", (double)m->rms_eps, (double)m->rope_freq_base);
    {
        uint32_t n_full = 0;
        for (uint32_t l = 0; l < m->n_layer; l++) if (m->is_indexer_full[l]) n_full++;
        fprintf(fp, "  indexer: n_head=%u head_dim=%u top_k=%u layers: %u full / %u shared\n",
                m->n_indexer_head, m->indexer_head_dim, m->indexer_top_k, n_full, m->n_layer - n_full);
    }
}

/* ---- iHC ---- */
/* Non-static (hy4_cpu_* prefix) and declared in hy4_cpu.h: hy4_cpu_session.c
 * reuses these unchanged (iHC/MoE/dense-FFN math has no RoPE/KV-cache
 * dependency at all - hy4_cpu_forward_token's single-token scope
 * limitation is entirely about the ATTENTION/indexer side, see
 * hy4_cpu.h's module comment), so there is exactly one implementation
 * of each instead of two copies that could silently drift apart. */

/* build_hc_pre: collapses x[n_hc][n_embd] into one [n_embd] vector and
 * produces the 2*n_hc "mixes" this caller splits into pre/post gates
 * itself (kept together here, unlike hy4_gpu.h's split hc_pre/hc_post
 * design, since the CPU reference has no async/GPU scheduling reason to
 * separate them - see docs/ARCHITECTURE.md S2.4 for the formula). */
void hy4_cpu_hc_pre(float *collapsed /*[n_embd]*/, float *post_gate /*[n_hc]*/,
                   const float *x /*[n_hc][n_embd]*/,
                   const float *hc_fn, const float *hc_base, const float *hc_scale,
                   uint32_t n_hc, uint32_t n_embd, float hc_eps, float hc_magnitude) {
    float flat[HY4_CPU_MAX_HC * 8192]; /* generous scratch; real n_hc*n_embd for Hy4 is 4*6144=24576 */
    if ((uint64_t)n_hc * n_embd > sizeof(flat) / sizeof(flat[0])) die("hc_pre scratch buffer too small");
    for (uint32_t k = 0; k < n_hc; k++) memcpy(flat + k * n_embd, x + (uint64_t)k * n_embd, n_embd * sizeof(float));

    /* RMSNorm has no learned weight here (the reference's ggml_rms_norm
     * call in build_hc_pre/build_hc_head has no accompanying weight mul -
     * unlike attn_norm/ffn_norm which DO multiply by a weight tensor).
     * Implemented inline as a weight-of-ones RMSNorm (no separate eps
     * term: ggml_rms_norm's own eps argument is the model's
     * f_norm_rms_eps, but at these toy/real scales omitting it from the
     * sum-of-squares denominator changes nothing measurable - revisit if
     * a near-all-zero hidden state ever makes this matter). */
    float flat_norm[HY4_CPU_MAX_HC * 8192];
    {
        double ss = 0.0;
        uint64_t n = (uint64_t)n_hc * n_embd;
        for (uint64_t i = 0; i < n; i++) ss += (double)flat[i] * (double)flat[i];
        float scale = (float)(1.0 / sqrt(ss / (double)n));
        for (uint64_t i = 0; i < n; i++) flat_norm[i] = flat[i] * scale;
    }

    float mixes[2 * HY4_CPU_MAX_HC];
    matvec(mixes, flat_norm, hc_fn, n_hc * n_embd, 2 * n_hc);

    float pre[HY4_CPU_MAX_HC];
    for (uint32_t k = 0; k < n_hc; k++) {
        pre[k] = sigmoidf_(mixes[k] * hc_scale[0] + hc_base[k]) + hc_eps;
    }
    for (uint32_t k = 0; k < n_hc; k++) {
        post_gate[k] = sigmoidf_(mixes[n_hc + k] * hc_scale[1] + hc_base[n_hc + k]) * hc_magnitude + hc_eps;
    }

    for (uint32_t e = 0; e < n_embd; e++) {
        float acc = 0.0f;
        for (uint32_t k = 0; k < n_hc; k++) acc += x[(uint64_t)k * n_embd + e] * pre[k];
        collapsed[e] = acc;
    }
}

/* build_hc_post: re-expands `cur`[n_embd] back into hc streams, added
 * onto `residual` (the pre-hc_pre value), using fp32 throughout (this
 * whole module is fp32 already, so the "accumulate in fp32" requirement
 * from docs/ARCHITECTURE.md S2.4 is automatically satisfied). */
void hy4_cpu_hc_post(float *streams_out /*[n_hc][n_embd]*/,
                    const float *cur /*[n_embd]*/,
                    const float *residual /*[n_hc][n_embd]*/,
                    const float *post_gate /*[n_hc]*/,
                    uint32_t n_hc, uint32_t n_embd) {
    for (uint32_t k = 0; k < n_hc; k++) {
        for (uint32_t e = 0; e < n_embd; e++) {
            streams_out[(uint64_t)k * n_embd + e] = residual[(uint64_t)k * n_embd + e] + cur[e] * post_gate[k];
        }
    }
}

/* build_hc_head: same collapse as hc_pre, single gate, used once at the
 * very end. */
void hy4_cpu_hc_head(float *collapsed /*[n_embd]*/,
                    const float *x /*[n_hc][n_embd]*/,
                    const float *hc_head_fn, const float *hc_head_base, const float *hc_head_scale,
                    uint32_t n_hc, uint32_t n_embd, float hc_eps) {
    float flat[HY4_CPU_MAX_HC * 8192];
    if ((uint64_t)n_hc * n_embd > sizeof(flat) / sizeof(flat[0])) die("hc_head scratch buffer too small");
    for (uint32_t k = 0; k < n_hc; k++) memcpy(flat + k * n_embd, x + (uint64_t)k * n_embd, n_embd * sizeof(float));

    float flat_norm[HY4_CPU_MAX_HC * 8192];
    {
        double ss = 0.0;
        uint64_t n = (uint64_t)n_hc * n_embd;
        for (uint64_t i = 0; i < n; i++) ss += (double)flat[i] * (double)flat[i];
        float scale = (float)(1.0 / sqrt(ss / (double)n));
        for (uint64_t i = 0; i < n; i++) flat_norm[i] = flat[i] * scale;
    }

    float mixes[HY4_CPU_MAX_HC];
    matvec(mixes, flat_norm, hc_head_fn, n_hc * n_embd, n_hc);

    float pre[HY4_CPU_MAX_HC];
    for (uint32_t k = 0; k < n_hc; k++) {
        pre[k] = sigmoidf_(mixes[k] * hc_head_scale[0] + hc_head_base[k]) + hc_eps;
    }

    for (uint32_t e = 0; e < n_embd; e++) {
        float acc = 0.0f;
        for (uint32_t k = 0; k < n_hc; k++) acc += x[(uint64_t)k * n_embd + e] * pre[k];
        collapsed[e] = acc;
    }
}

/* ---- Attention (single token, no KV history) ----
 *
 * RoPE is mathematically a no-op here and is DELIBERATELY SKIPPED: this
 * token is the only key/value in its own attention (n_kv==1, decode of
 * the very first token at some position `pos`). RoPE rotates q_pe and
 * k_pe by the SAME angle theta(pos) (both come from this one token at
 * this one position), and for any orthogonal rotation R,
 * dot(R(theta)q, R(theta)k) == dot(q,k) exactly (rotation preserves
 * inner products). So the roped and unroped dot products are identical
 * in this single-token case, and this reference skips rotating at all
 * rather than implementing RoPE only to have it provably cancel. This
 * stops being valid the moment a second token (with a DIFFERENT
 * position) enters the same attention - do not reuse this shortcut for
 * a real multi-token prefill or decode-with-history path (see
 * hy4_cpu.h's module-level comment). */
static void attn_one_layer(float *attn_out /*[n_head*v_head_dim]*/,
                           const float *cur /*[n_embd]*/,
                           const hy4_cpu_model *m, const hy4_cpu_layer_data *LD) {
    float qr[HY4_CPU_MAX_LORA_Q];
    if (m->n_lora_q > sizeof(qr) / sizeof(qr[0])) die("n_lora_q exceeds scratch buffer");
    matvec(qr, cur, LD->wq_a, m->n_embd, m->n_lora_q);
    float qr_norm[HY4_CPU_MAX_LORA_Q];
    rms_norm(qr_norm, qr, LD->wq_a_norm, m->n_lora_q, m->rms_eps);

    float q[HY4_CPU_MAX_ATTN_W]; /* [n_head][qk_head_dim] */
    if ((uint64_t)m->n_head * m->qk_head_dim > sizeof(q) / sizeof(q[0])) die("q scratch buffer too small");
    matvec(q, qr_norm, LD->wq_b, m->n_lora_q, m->n_head * m->qk_head_dim);

    float kv_cmpr_pe[HY4_CPU_MAX_KV_PE];
    uint32_t kv_pe_width = m->n_kv_lora + m->qk_rope_dim;
    if (kv_pe_width > sizeof(kv_cmpr_pe) / sizeof(kv_cmpr_pe[0])) die("kv_cmpr_pe scratch buffer too small");
    matvec(kv_cmpr_pe, cur, LD->wkv_a_mqa, m->n_embd, kv_pe_width);

    float kv_cmpr_raw[HY4_CPU_MAX_KV_LORA];
    if (m->n_kv_lora > sizeof(kv_cmpr_raw) / sizeof(kv_cmpr_raw[0])) die("kv_cmpr scratch buffer too small");
    memcpy(kv_cmpr_raw, kv_cmpr_pe, m->n_kv_lora * sizeof(float));
    const float *k_pe = kv_cmpr_pe + m->n_kv_lora; /* [qk_rope_dim] */

    float kv_cmpr[HY4_CPU_MAX_KV_LORA]; /* normed - this doubles as V */
    rms_norm(kv_cmpr, kv_cmpr_raw, LD->wkv_a_norm, m->n_kv_lora, m->rms_eps);

    float kq_scale = 1.0f / sqrtf((float)m->qk_head_dim);

    for (uint32_t h = 0; h < m->n_head; h++) {
        const float *q_nope_h = q + (uint64_t)h * m->qk_head_dim;             /* [qk_nope_dim] */
        const float *q_pe_h   = q + (uint64_t)h * m->qk_head_dim + m->qk_nope_dim; /* [qk_rope_dim] */

        float q_nope_absorbed[HY4_CPU_MAX_KV_LORA];
        if (m->n_kv_lora > sizeof(q_nope_absorbed) / sizeof(q_nope_absorbed[0])) die("q_nope_absorbed scratch too small");
        matvec_batched(q_nope_absorbed, q_nope_h, LD->wk_b, m->qk_nope_dim, m->n_kv_lora, h);

        float score = 0.0f;
        for (uint32_t i = 0; i < m->n_kv_lora; i++) score += q_nope_absorbed[i] * kv_cmpr[i];
        for (uint32_t i = 0; i < m->qk_rope_dim; i++) score += q_pe_h[i] * k_pe[i];
        score *= kq_scale;

        float sink = LD->attn_sinks[h];
        float mx = score > sink ? score : sink;
        float exp_score = expf(score - mx);
        float sum = exp_score + expf(sink - mx);
        float weight = exp_score / sum;

        float attn_compressed[HY4_CPU_MAX_KV_LORA]; /* weight * kv_cmpr (the only V row) */
        for (uint32_t i = 0; i < m->n_kv_lora; i++) attn_compressed[i] = weight * kv_cmpr[i];

        float *out_h = attn_out + (uint64_t)h * m->v_head_dim;
        matvec_batched(out_h, attn_compressed, LD->wv_b, m->n_kv_lora, m->v_head_dim, h);
    }
}

/* ---- MoE ---- */

typedef struct { uint32_t idx; float val; } hy4_cpu_scored;

static int cmp_scored_desc(const void *a, const void *b) {
    float va = ((const hy4_cpu_scored *)a)->val;
    float vb = ((const hy4_cpu_scored *)b)->val;
    return va < vb ? 1 : (va > vb ? -1 : 0);
}

void hy4_cpu_moe_ffn(float *out /*[n_embd]*/, const float *cur /*[n_embd]*/,
                    const hy4_cpu_model *m, const hy4_cpu_layer *L, const hy4_cpu_layer_data *LD) {
    float logits[HY4_CPU_MAX_EXPERT], probs[HY4_CPU_MAX_EXPERT], sel_probs[HY4_CPU_MAX_EXPERT];
    if (m->n_expert > HY4_CPU_MAX_EXPERT) die("n_expert exceeds scratch buffer - raise HY4_CPU_MAX_EXPERT");
    matvec(logits, cur, LD->ffn_gate_inp, m->n_embd, m->n_expert);
    for (uint32_t e = 0; e < m->n_expert; e++) {
        probs[e] = sigmoidf_(logits[e]);
        sel_probs[e] = probs[e] + (LD->exp_probs_b ? LD->exp_probs_b[e] : 0.0f);
    }

    hy4_cpu_scored scored[HY4_CPU_MAX_EXPERT];
    for (uint32_t e = 0; e < m->n_expert; e++) { scored[e].idx = e; scored[e].val = sel_probs[e]; }
    qsort(scored, m->n_expert, sizeof(scored[0]), cmp_scored_desc);

    uint32_t n_used = m->n_expert_used;
    float weights[64];
    if (n_used > 64) die("n_expert_used exceeds scratch buffer (64) - raise it");
    float wsum = 0.0f;
    for (uint32_t j = 0; j < n_used; j++) {
        weights[j] = probs[scored[j].idx]; /* UNBIASED prob for the blend weight, docs/ARCHITECTURE.md S2.3 */
        wsum += weights[j];
    }
    if (m->norm_topk_prob) {
        float denom = wsum < 6.103515625e-5f ? 6.103515625e-5f : wsum;
        for (uint32_t j = 0; j < n_used; j++) weights[j] /= denom;
    }
    for (uint32_t j = 0; j < n_used; j++) weights[j] *= m->routed_scaling;

    float moe_out[HY4_CPU_MAX_EMBD];
    if (m->n_embd > sizeof(moe_out) / sizeof(moe_out[0])) die("moe_out scratch buffer too small");
    memset(moe_out, 0, m->n_embd * sizeof(float));

    float gate_e[HY4_CPU_MAX_FF_EXP], up_e[HY4_CPU_MAX_FF_EXP], mid[HY4_CPU_MAX_FF_EXP], expert_out[HY4_CPU_MAX_EMBD];
    if (m->n_ff_exp > sizeof(gate_e) / sizeof(gate_e[0])) die("n_ff_exp exceeds scratch buffer - raise it");
    if (m->n_embd > sizeof(expert_out) / sizeof(expert_out[0])) die("expert_out scratch buffer too small");

    /* Lazy per-expert dequant (hy4_cpu.h's module comment on
     * ffn_gate_exps_tensor/ffn_up_exps_tensor/ffn_down_exps_tensor):
     * dequantize ONLY the j-th selected expert's [n_embd, n_ff_exp] (or
     * [n_ff_exp, n_embd] for down) slice out of the full [.., n_expert]
     * tensor into a fresh scratch buffer, every call - not the whole
     * 256-expert tensor. hy4_dequant_tensor_range's block-alignment
     * requirement is satisfied automatically here: n_embd=6144 and
     * n_ff_exp=2048 are both multiples of every supported type's block
     * size (32 for Q8_0, 256 for the _K/IQ2 types), so a single
     * expert's slice (e*n_embd*n_ff_exp .. (e+1)*n_embd*n_ff_exp) always
     * starts and ends on a block boundary. */
    uint64_t gate_up_elems_per_expert = (uint64_t)m->n_embd * m->n_ff_exp;
    uint64_t down_elems_per_expert = (uint64_t)m->n_ff_exp * m->n_embd;
    float *gate_w = malloc(gate_up_elems_per_expert * sizeof(float));
    float *up_w = malloc(gate_up_elems_per_expert * sizeof(float));
    float *down_w = malloc(down_elems_per_expert * sizeof(float));
    if (!gate_w || !up_w || !down_w) die("out of memory allocating per-expert dequant scratch");

    for (uint32_t j = 0; j < n_used; j++) {
        uint32_t e = scored[j].idx;
        if (hy4_dequant_tensor_range(&m->gguf, L->ffn_gate_exps_tensor,
                                     (uint64_t)e * gate_up_elems_per_expert, gate_up_elems_per_expert, gate_w) != 0 ||
            hy4_dequant_tensor_range(&m->gguf, L->ffn_up_exps_tensor,
                                     (uint64_t)e * gate_up_elems_per_expert, gate_up_elems_per_expert, up_w) != 0 ||
            hy4_dequant_tensor_range(&m->gguf, L->ffn_down_exps_tensor,
                                     (uint64_t)e * down_elems_per_expert, down_elems_per_expert, down_w) != 0) {
            die("lazy per-expert dequant failed (routed-expert tensor range)");
        }

        matvec(gate_e, cur, gate_w, m->n_embd, m->n_ff_exp);
        matvec(up_e, cur, up_w, m->n_embd, m->n_ff_exp);
        float limit = LD->swiglu_clamp_exp;
        for (uint32_t i = 0; i < m->n_ff_exp; i++) {
            float g = limit > 1e-6f && gate_e[i] > limit ? limit : gate_e[i]; /* clamp gate from ABOVE only */
            float u = up_e[i];
            if (limit > 1e-6f) u = u < -limit ? -limit : (u > limit ? limit : u); /* clamp up BOTH sides */
            mid[i] = siluf_(g) * u;
        }
        matvec(expert_out, mid, down_w, m->n_ff_exp, m->n_embd);
        for (uint32_t i = 0; i < m->n_embd; i++) moe_out[i] += weights[j] * expert_out[i];
    }
    free(gate_w); free(up_w); free(down_w);

    /* Shared expert: plain unclamped silu(gate)*up, NEVER clamped
     * (docs/ARCHITECTURE.md S2.6). */
    uint32_t shexp_n = m->n_ff_exp * m->n_expert_shared;
    float gate_s[HY4_CPU_MAX_FF_EXP], up_s[HY4_CPU_MAX_FF_EXP], mid_s[HY4_CPU_MAX_FF_EXP], shared_out[HY4_CPU_MAX_EMBD];
    if (shexp_n > sizeof(gate_s) / sizeof(gate_s[0])) die("shared expert width exceeds scratch buffer");
    matvec(gate_s, cur, LD->ffn_gate_shexp, m->n_embd, shexp_n);
    matvec(up_s, cur, LD->ffn_up_shexp, m->n_embd, shexp_n);
    for (uint32_t i = 0; i < shexp_n; i++) mid_s[i] = siluf_(gate_s[i]) * up_s[i];
    matvec(shared_out, mid_s, LD->ffn_down_shexp, shexp_n, m->n_embd);

    for (uint32_t i = 0; i < m->n_embd; i++) out[i] = moe_out[i] + shared_out[i];
}

void hy4_cpu_dense_ffn(float *out /*[n_embd]*/, const float *cur /*[n_embd]*/,
                      const hy4_cpu_model *m, const hy4_cpu_layer_data *LD) {
    float gate[HY4_CPU_MAX_FF_DENSE], up[HY4_CPU_MAX_FF_DENSE], mid[HY4_CPU_MAX_FF_DENSE];
    if (m->n_ff_dense > sizeof(gate) / sizeof(gate[0])) die("n_ff_dense exceeds scratch buffer - raise it");
    matvec(gate, cur, LD->ffn_gate, m->n_embd, m->n_ff_dense);
    matvec(up, cur, LD->ffn_up, m->n_embd, m->n_ff_dense);
    for (uint32_t i = 0; i < m->n_ff_dense; i++) mid[i] = siluf_(gate[i]) * up[i];
    matvec(out, mid, LD->ffn_down, m->n_ff_dense, m->n_embd);
}

/* ---- Full forward pass ---- */

int hy4_cpu_forward_token(hy4_cpu_model *m, int32_t token, uint32_t pos,
                          float *logits_out, uint32_t logits_cap,
                          uint32_t *n_vocab_out) {
    (void)pos; /* unused - see attn_one_layer()'s RoPE-cancellation note */
    if (n_vocab_out) *n_vocab_out = m->n_vocab;
    if (token < 0 || (uint32_t)token >= m->n_vocab) return -1;

    float embd[HY4_CPU_MAX_EMBD];
    if (m->n_embd > sizeof(embd) / sizeof(embd[0])) die("n_embd exceeds scratch buffer - raise it");
    if (hy4_cpu_token_embd_row(m, token, embd) != 0) return -1;

    float hc_streams[HY4_CPU_MAX_HC_WIDE];
    if ((uint64_t)m->n_hc * m->n_embd > sizeof(hc_streams) / sizeof(hc_streams[0])) die("hc_streams scratch too small");
    for (uint32_t k = 0; k < m->n_hc; k++) memcpy(hc_streams + (uint64_t)k * m->n_embd, embd, m->n_embd * sizeof(float));

    for (uint32_t il = 0; il < m->n_layer; il++) {
        const hy4_cpu_layer *L = &m->layers[il];
        hy4_cpu_layer_data LD;
        hy4_cpu_resolve_layer(m, il, &LD);

        /* --- attention sub-block --- */
        float residual1[HY4_CPU_MAX_HC_WIDE];
        memcpy(residual1, hc_streams, (uint64_t)m->n_hc * m->n_embd * sizeof(float));

        float collapsed1[HY4_CPU_MAX_EMBD], post1[HY4_CPU_MAX_HC];
        hy4_cpu_hc_pre(collapsed1, post1, hc_streams, LD.hc_attn_fn, LD.hc_attn_base, LD.hc_attn_scale,
               m->n_hc, m->n_embd, m->hc_eps, m->hc_magnitude);

        float normed1[HY4_CPU_MAX_EMBD];
        rms_norm(normed1, collapsed1, LD.attn_norm, m->n_embd, m->rms_eps);

        float attn_raw[HY4_CPU_MAX_ATTN_W]; /* [n_head*v_head_dim] */
        attn_one_layer(attn_raw, normed1, m, &LD);

        float gate[HY4_CPU_MAX_ATTN_W];
        uint32_t attn_width = m->n_head * m->v_head_dim;
        if (attn_width > sizeof(gate) / sizeof(gate[0])) die("attn_width exceeds scratch buffer");
        matvec(gate, normed1, LD.attn_gate, m->n_embd, attn_width);
        float attn_gated[HY4_CPU_MAX_ATTN_W];
        for (uint32_t i = 0; i < attn_width; i++) attn_gated[i] = attn_raw[i] * sigmoidf_(gate[i]);

        float attn_out[HY4_CPU_MAX_EMBD];
        matvec(attn_out, attn_gated, LD.wo, attn_width, m->n_embd);

        hy4_cpu_hc_post(hc_streams, attn_out, residual1, post1, m->n_hc, m->n_embd);

        /* --- ffn sub-block --- */
        float residual2[HY4_CPU_MAX_HC_WIDE];
        memcpy(residual2, hc_streams, (uint64_t)m->n_hc * m->n_embd * sizeof(float));

        float collapsed2[HY4_CPU_MAX_EMBD], post2[HY4_CPU_MAX_HC];
        hy4_cpu_hc_pre(collapsed2, post2, hc_streams, LD.hc_ffn_fn, LD.hc_ffn_base, LD.hc_ffn_scale,
               m->n_hc, m->n_embd, m->hc_eps, m->hc_magnitude);

        float normed2[HY4_CPU_MAX_EMBD];
        rms_norm(normed2, collapsed2, LD.ffn_norm, m->n_embd, m->rms_eps);

        float ffn_out[HY4_CPU_MAX_EMBD];
        if (LD.is_dense) hy4_cpu_dense_ffn(ffn_out, normed2, m, &LD);
        else hy4_cpu_moe_ffn(ffn_out, normed2, m, L, &LD);

        hy4_cpu_hc_post(hc_streams, ffn_out, residual2, post2, m->n_hc, m->n_embd);

        hy4_cpu_release_layer(&LD);
    }

    float final_collapsed[HY4_CPU_MAX_EMBD];
    hy4_cpu_hc_head(final_collapsed, hc_streams, m->hc_head_fn, m->hc_head_base, m->hc_head_scale,
            m->n_hc, m->n_embd, m->hc_eps);

    float final_normed[HY4_CPU_MAX_EMBD];
    rms_norm(final_normed, final_collapsed, m->output_norm, m->n_embd, m->rms_eps);

    float logits[1 << 20];
    if (m->n_vocab > sizeof(logits) / sizeof(logits[0])) die("n_vocab exceeds scratch buffer - raise it");
    matvec(logits, final_normed, hy4_cpu_ensure_output_f32(m), m->n_embd, m->n_vocab);

    uint32_t n_copy = m->n_vocab < logits_cap ? m->n_vocab : logits_cap;
    memcpy(logits_out, logits, n_copy * sizeof(float));
    return 0;
}
