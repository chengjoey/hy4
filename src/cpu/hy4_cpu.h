#ifndef HY4_CPU_H
#define HY4_CPU_H

#include "hy4_gguf.h"

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>

#ifdef __cplusplus
extern "C" {
#endif

/* CPU reference forward pass (the last item):
 * correctness-only, deliberately not optimized, meant purely as a
 * ground-truth implementation to diff CUDA kernels against once they
 * exist (AGENT.md: "Do not run multiple huge model processes
 * concurrently" and "CPU backend ... never fast enough for real use" -
 * this is exactly that debug path, nothing more).
 *
 * Implements the FULL hy_v4 per-token data flow from
 * docs/ARCHITECTURE.md §2 (two-gate sigmoid iHC, MLA with absorption,
 * gated attention output, softmax-normalization-constant sink, sigmoid
 * MoE router with asymmetric bias, asymmetric SwiGLU clamp) - not a
 * subset. All shape parameters are read live from the GGUF's metadata
 * (not hardcoded), so this works against the synthetic toy-dimensioned
 * file from tools/make_synthetic_gguf.py AND would work against a real
 * Hy4 GGUF of the real size, modulo performance (this is pure scalar C,
 * O(n_embd^2) per projection - fine for toy dims, not for 6144-wide real
 * ones at interactive speed, but still "correct", just slow).
 *
 * Deliberate simplification: only ever forwards ONE token with
 * NO resident KV history before it (n_kv == 1, this token is its own
 * only key/value). This means the DSA indexer's top-k selection is
 * always trivial (there is only one candidate), so this file does not
 * implement the indexer score/relu/layernorm machinery from
 * docs/ARCHITECTURE.md §2.5 at all - every layer's self-attention
 * degenerates to "attend fully to yourself, mediated by the learnable
 * sink". This is intentionally NOT a multi-token prefill or a real
 * decode-with-history path; implementing those (real KV cache, real
 * indexer top-k over a growing candidate set) is deferred to whichever
 * stage first needs more than one token of context. Treat
 * this module as validating the DENSE-math data flow (projections, HC,
 * gating, sink-aware softmax-of-one, MoE routing/FFN), not the sparse
 * attention/indexer machinery. */

/* Model/layer struct layout is PUBLIC (not opaque) on purpose: the
 * hy4_cuda_forward.cu needs the exact same raw F32 tensor pointers this
 * module resolves from GGUF, to build a device-memory mirror for the
 * CUDA parity test (the CUDA parity harness - "same math, same input
 * pointers, diff the output"). Keeping one loader (hy4_cpu_model_load)
 * shared between the CPU reference and the CUDA path - rather than two
 * copies of the GGUF-to-pointer resolution logic that could silently
 * drift apart - is the whole point of exposing this here instead of
 * hiding it behind hy4_cpu.c's file scope. */

enum { HY4_CPU_MAX_HC = 8 };     /* real value 4; headroom like hy4.c's HY4_MAX_LAYER pattern */
enum { HY4_CPU_MAX_LAYER = 128 }; /* real value 78; same headroom constant as hy4.c's HY4_MAX_LAYER */

/* hy4_cpu_layer: LIGHTWEIGHT per-layer METADATA only (
 * the layer-by-layer lazy dequant rewrite, 2026-11-07) - every
 * field is a raw hy4_gguf_tensor* (still-quantized bytes resolved via
 * hy4_gguf_tensor_raw, NOT a dequantized F32 pointer), populated ONCE
 * at hy4_cpu_model_load time for every layer at negligible cost (a
 * hy4_gguf_find_tensor lookup per tensor, no actual data touched).
 *
 * WHY: this struct used to hold eagerly-dequantized `const float*`
 * pointers for every tensor (as it still does for a synthetic all-F32
 * test GGUF, trivially - F32 tensors cost nothing extra to "dequantize",
 * see hy4_dequant_tensor's F32 fast path). But a real Hy4 GGUF's
 * non-routed-expert tensors alone are ~96 GiB as F32 across all 78
 * layers (measured directly against the real downloaded
 * 6block/Hy4-preview-GGUF IQ2_XS tier) - and this project's actual T4
 * box turned out to be a Kubernetes pod with a memory CGROUP limit of
 * only ~59.6 GiB (confirmed the hard way: an OOM-kill at ~61 GiB RSS,
 * NOT the ~125 GiB `free -h` misleadingly reports - see
 * docs/HARDWARE.md's 2026-11-07 correction), so eagerly dequantizing
 * every layer up front at load time does not fit either.
 *
 * The fix: resolve (dequantize) only ONE layer's tensors at a time,
 * right before that layer is used in the forward pass, into a
 * hy4_cpu_layer_data (see below) via hy4_cpu_resolve_layer(), then
 * free them via hy4_cpu_release_layer() before moving to the next
 * layer - peak RSS for per-layer weights is ~1.3 GiB (one MoE layer's
 * worth), not 96 GiB. hy4_cpu_forward_token/hy4_cpu_session_decode's
 * layer loops do this once per layer, per forward call (re-dequantizing
 * every call - correctness-only, matching AGENT.md's "CPU backend...
 * never fast enough for real use" - this is NOT a caching layer).
 *
 * Routed-expert tensor pointers/fd/offset/bytes stay exactly as before
 * (never dequantized eagerly regardless of layer-by-layer vs whole-
 * model eager dequant - see hy4_cpu_layer_data's module comment on
 * those specific three fields for the ~2.77 TiB reason). */
typedef struct {
    bool is_dense;

    const hy4_gguf_tensor *attn_norm;
    const hy4_gguf_tensor *attn_sinks;      /* [n_head] */
    const hy4_gguf_tensor *wq_a;            /* [n_embd, n_lora_q] */
    const hy4_gguf_tensor *wq_a_norm;       /* [n_lora_q] */
    const hy4_gguf_tensor *wq_b;            /* [n_lora_q, n_head*qk_head_dim] */
    const hy4_gguf_tensor *wkv_a_mqa;       /* [n_embd, n_kv_lora+qk_rope_dim] */
    const hy4_gguf_tensor *wkv_a_norm;      /* [n_kv_lora] */
    const hy4_gguf_tensor *wk_b;            /* [qk_nope_dim, n_kv_lora, n_head] */
    const hy4_gguf_tensor *wv_b;            /* [n_kv_lora, v_head_dim, n_head] */
    const hy4_gguf_tensor *wo;              /* [n_head*v_head_dim, n_embd] */
    const hy4_gguf_tensor *attn_gate;       /* [n_embd, n_head*v_head_dim] */

    const hy4_gguf_tensor *hc_attn_fn;      /* [n_hc*n_embd, 2*n_hc] */
    const hy4_gguf_tensor *hc_attn_base;    /* [2*n_hc] */
    const hy4_gguf_tensor *hc_attn_scale;   /* [2] */
    const hy4_gguf_tensor *hc_ffn_fn;
    const hy4_gguf_tensor *hc_ffn_base;
    const hy4_gguf_tensor *hc_ffn_scale;

    const hy4_gguf_tensor *ffn_norm;

    /* dense (layer < n_leading_dense) */
    const hy4_gguf_tensor *ffn_gate;        /* [n_embd, n_ff_dense] */
    const hy4_gguf_tensor *ffn_down;        /* [n_ff_dense, n_embd] */
    const hy4_gguf_tensor *ffn_up;          /* [n_embd, n_ff_dense] */

    /* MoE */
    const hy4_gguf_tensor *ffn_gate_inp;    /* [n_embd, n_expert] */
    const hy4_gguf_tensor *exp_probs_b;     /* [n_expert], may be NULL */

    /* Routed-expert tensors: NEVER dequantized eagerly, layer-by-layer
     * rewrite or not - see hy4_cpu.c's hy4_cpu_moe_ffn for why (would
     * need ~2.77 TiB of RAM at real Hy4 scale even ONE layer at a time,
     * since all 256 experts of a SINGLE layer are already ~35 GiB as
     * F32 - still too big to eagerly dequantize per-layer, let alone
     * per-model). hy4_cpu_moe_ffn dequantizes only the n_expert_used
     * experts actually selected for THIS token, into a small per-call
     * scratch buffer, every call - the same "load only what's
     * selected" principle hy4_cuda_stream.cu's GPU streaming cache
     * already uses. */
    const hy4_gguf_tensor *ffn_gate_exps_tensor;  /* [n_embd, n_ff_exp, n_expert], any supported quant type */
    const hy4_gguf_tensor *ffn_up_exps_tensor;    /* [n_embd, n_ff_exp, n_expert] */
    const hy4_gguf_tensor *ffn_down_exps_tensor;  /* [n_ff_exp, n_embd, n_expert] */

    const hy4_gguf_tensor *ffn_gate_shexp;  /* [n_embd, n_ff_exp*n_expert_shared] */
    const hy4_gguf_tensor *ffn_up_shexp;
    const hy4_gguf_tensor *ffn_down_shexp;  /* [n_ff_exp*n_expert_shared, n_embd] */

    /* Real file descriptor + absolute byte offset WITHIN THAT FILE (NOT
     * a project-wide concatenated offset) + total byte size (ALL
     * experts, not per-expert) of the three routed-expert tensors above -
     * populated for every non-dense layer regardless of whether the
     * caller actually streams, since it costs nothing (a
     * hy4_gguf_tensor_file_location call already available at load
     * time) and lets hy4_cuda_session.cu's streamed MoE FFN path
     * (the "wire the cache into a real MoE
     * kernel" item) build a hy4_gpu_stream_expert_table directly from
     * these without having to re-open or re-parse the GGUF.
     *
     * IMPORTANT for multi-shard real Hy4 GGUFs (hy4_gguf.h's
     * hy4_gguf_shard support, the real-weight bring-up): a layer's
     * gate/up/down tensors are NOT guaranteed to live in the same shard
     * file as each other, or in the SAME shard hy4_gpu_set_model_fd was
     * last called with - hence three separate _fd fields below, not one
     * layer-wide fd. A caller building a hy4_gpu_stream_expert_table
     * must pass the RIGHT fd for each of gate/up/down, not assume a
     * single global model fd covers every layer (that assumption is
     * only valid for a single-shard file, like the synthetic test
     * GGUF). hy4_gpu_set_model_fd's existing single-fd contract in
     * hy4_gpu.h predates multi-shard support and has NOT yet been
     * extended to take a per-tensor fd - see that header's comment on
     * this gap; a streaming caller against a real multi-shard GGUF must
     * currently re-dup/switch the registered fd per expert load, which
     * hy4_cuda_stream.cu does not do today. This is flagged here
     * explicitly, not silently left broken. */
    int ffn_gate_exps_fd, ffn_up_exps_fd, ffn_down_exps_fd;
    uint64_t ffn_gate_exps_file_off, ffn_up_exps_file_off, ffn_down_exps_file_off;
    uint64_t ffn_gate_exps_bytes, ffn_up_exps_bytes, ffn_down_exps_bytes;

    float swiglu_clamp_exp;       /* this layer's routed-expert clamp limit */

    /* DSA indexer (docs/ARCHITECTURE.md S2.5) - NULL/unused unless this
     * layer is a "full" indexer layer (model->is_indexer_full[il]).
     * "shared" layers reuse the nearest preceding full layer's top-k
     * selection instead - see hy4_cpu_session.c, not this single-token
     * module (hy4_cpu_forward_token's n_kv==1 scope makes top-k trivial
     * and never reads these). */
    const hy4_gguf_tensor *indexer_q_b;      /* indexer.attn_q_b: [n_lora_q, indexer_n_head*indexer_head_size] */
    const hy4_gguf_tensor *indexer_k;        /* indexer.attn_k: [n_embd, indexer_head_size] */
    const hy4_gguf_tensor *indexer_k_norm_w; /* indexer.k_norm.weight: [indexer_head_size] */
    const hy4_gguf_tensor *indexer_k_norm_b; /* indexer.k_norm.bias: [indexer_head_size] - LayerNorm bias, not optional */
    const hy4_gguf_tensor *indexer_proj;     /* indexer.proj: [n_embd, indexer_n_head] */
} hy4_cpu_layer;

/* hy4_cpu_layer_data: the DEQUANTIZED (plain F32) counterpart of
 * hy4_cpu_layer above, for exactly ONE layer at a time - populated by
 * hy4_cpu_resolve_layer() right before that layer is used in a forward
 * pass, freed by hy4_cpu_release_layer() right after. Field names and
 * shapes are IDENTICAL to what hy4_cpu_layer's fields used to be before
 * this struct split (2026-11-07) - hy4_cpu_moe_ffn/hy4_cpu_dense_ffn/
 * attn_one_layer/hy4_fwd_upload_layer (hy4_cuda_kernels.cuh) all still
 * read `L->attn_norm` etc. exactly as before; only the TYPE of `L`
 * changed (hy4_cpu_layer* -> hy4_cpu_layer_data*) and WHEN these
 * pointers get populated (once per layer-per-forward-call now, not
 * once per model-load). Routed-expert tensors are NOT part of this
 * struct - hy4_cpu_moe_ffn reads them from the ORIGINAL hy4_cpu_layer
 * metadata struct directly (ffn_gate_exps_tensor etc., and the
 * fd/offset/bytes fields), since those are never resolved into F32 at
 * all, lazily or otherwise. */
typedef struct {
    bool is_dense;
    const float *attn_norm;
    const float *attn_sinks;
    const float *wq_a;
    const float *wq_a_norm;
    const float *wq_b;
    const float *wkv_a_mqa;
    const float *wkv_a_norm;
    const float *wk_b;
    const float *wv_b;
    const float *wo;
    const float *attn_gate;
    const float *hc_attn_fn;
    const float *hc_attn_base;
    const float *hc_attn_scale;
    const float *hc_ffn_fn;
    const float *hc_ffn_base;
    const float *hc_ffn_scale;
    const float *ffn_norm;
    const float *ffn_gate;        /* dense only */
    const float *ffn_down;
    const float *ffn_up;
    const float *ffn_gate_inp;    /* MoE only */
    const float *exp_probs_b;     /* MoE only, may be NULL */
    const float *ffn_gate_shexp;  /* MoE only */
    const float *ffn_up_shexp;
    const float *ffn_down_shexp;
    float swiglu_clamp_exp;
    const float *indexer_q_b;     /* full-indexer layers only, else NULL */
    const float *indexer_k;
    const float *indexer_k_norm_w;
    const float *indexer_k_norm_b;
    const float *indexer_proj;

    /* Internal: every buffer this resolve allocated, freed in one shot
     * by hy4_cpu_release_layer - callers must not inspect this. */
    float **_bufs;
    uint32_t _n_bufs, _bufs_cap;
} hy4_cpu_layer_data;

struct hy4_cpu_model {
    hy4_gguf_file gguf;

    uint32_t n_layer;
    uint32_t n_embd;
    uint32_t n_vocab;
    uint32_t n_ff_dense;
    uint32_t n_head;
    uint32_t qk_head_dim, qk_nope_dim, qk_rope_dim, v_head_dim;
    uint32_t n_lora_q, n_kv_lora;
    uint32_t n_expert, n_expert_used, n_expert_shared, n_ff_exp;
    bool     norm_topk_prob;
    float    routed_scaling;
    uint32_t n_hc;
    float    hc_eps, hc_magnitude;
    float    rms_eps;
    float    rope_freq_base; /* unused by hy4_cpu_forward_token's single-token path (RoPE-cancellation
                               * note below); USED by hy4_cpu_session's real multi-token RoPE. */
    bool     rope_neox;      /* true when GGUF carries non-zero hy_v4.rope.dimension_sections (IMROPE/NeoX half-split) */
    uint32_t n_leading_dense;

    /* DSA indexer shape (docs/ARCHITECTURE.md S2.5) - read but unused by
     * hy4_cpu_forward_token (n_kv==1 makes top-k trivial); USED by
     * hy4_cpu_session for real multi-token top-k selection. */
    uint32_t n_indexer_head, indexer_head_dim, indexer_top_k;
    bool     is_indexer_full[HY4_CPU_MAX_LAYER];

    const float *token_embd;      /* non-NULL when F32 or lazily resolved */
    const float *output_norm;
    const float *output;          /* non-NULL when F32 or lazily resolved */
    const float *hc_head_fn;
    const float *hc_head_base;
    const float *hc_head_scale;

    /* Raw GGUF metadata for the two ~2.77 GiB-as-F32 global tables. Keeping
     * them lazy avoids eagerly allocating 5.53 GiB of cgroup host RAM at
     * startup when only one 24 KiB embedding row is needed per token and the
     * CUDA backend uploads/retains `output.weight` in its native Q8_0 form. */
    const hy4_gguf_tensor *token_embd_tensor;
    const hy4_gguf_tensor *output_tensor;

    hy4_cpu_layer *layers;   /* metadata only, per hy4_cpu_layer's module comment - see hy4_cpu_resolve_layer below */

    /* Tracks every buffer hy4_cpu_model_load allocated to dequantize a
     * non-F32 GLOBAL tensor (token_embd/output/output_norm/hc_head_* -
     * the real-weight bring-up) - freed in hy4_cpu_model_free. These ARE
     * still eagerly dequantized at load time (unlike every per-layer
     * tensor, now lazily resolved per hy4_cpu_layer's module comment)
     * because they are small (token_embd/output are the two big ones,
     * ~2.76 GiB each as F32 - together with every other global tensor,
     * well within the ~59.6 GiB cgroup budget) AND used on every single
     * token regardless of which layer is active, so re-dequantizing
     * them every layer-resolve would be wasted work for no memory
     * benefit. An already-F32 GGUF (the synthetic test file) allocates
     * none of these; every pointer this struct exposes above still
     * just points directly into the mmap in that case, exactly as
     * before dequant support existed. */
    float **dequant_bufs;
    uint32_t n_dequant_bufs, dequant_bufs_cap;
};
typedef struct hy4_cpu_model hy4_cpu_model;

/* Loads a GGUF file and resolves every GLOBAL tensor eagerly to a plain
 * F32 pointer (dequantizing on the fly if needed - see hy4_dequant.h);
 * every PER-LAYER tensor is resolved to lightweight hy4_gguf_tensor*
 * metadata only (NOT dequantized yet - see hy4_cpu_layer's module
 * comment and hy4_cpu_resolve_layer/hy4_cpu_release_layer below for the
 * lazy layer-by-layer dequant this requires of every caller's forward-
 * pass layer loop). Dies (via hy4_gguf's fail-fast policy) on any
 * malformed/incomplete file or unsupported quant type - this is a debug
 * tool for files this project produced or downloaded, not a hardened
 * loader. Returns 0 on success. */
int hy4_cpu_model_load(hy4_cpu_model **out, const char *gguf_path);
void hy4_cpu_model_free(hy4_cpu_model *m);

/* Materialises one [n_embd] F32 embedding row for `token` into `dst`
 * (24 KiB on real Hy4), using `m->token_embd` directly when F32 or
 * dequantizing just that row's blocks via hy4_dequant_tensor_range().
 * Returns 0 on success, -1 if `token` is out of range or dequant fails. */
int hy4_cpu_token_embd_row(const hy4_cpu_model *m, int32_t token, float *dst);

/* Lazily materialises `m->output` as F32 on the host (only called by the
 * scalar CPU forward/session reference paths; tracked in `m->dequant_bufs`
 * and freed by hy4_cpu_model_free). */
const float *hy4_cpu_ensure_output_f32(hy4_cpu_model *m);

/* Dequantizes layer `il`'s metadata (m->layers[il]) into `out` - must
 * be called before using that layer in a forward pass, and
 * hy4_cpu_release_layer(out) called when done with it (same call,
 * before moving to the next layer - these are NOT meant to be kept
 * resident across layers or across tokens; re-resolving every layer
 * every forward call is the deliberate cost of fitting in this box's
 * memory budget, see hy4_cpu_layer's module comment). Routed-expert
 * tensors are NOT touched here - hy4_cpu_moe_ffn reads
 * m->layers[il].ffn_gate_exps_tensor etc. directly and dequantizes only
 * the selected experts itself. Dies on any dequant failure (matching
 * this whole file's fail-fast policy); never returns NULL/partial. */
void hy4_cpu_resolve_layer(const hy4_cpu_model *m, uint32_t il, hy4_cpu_layer_data *out);
void hy4_cpu_release_layer(hy4_cpu_layer_data *data);

/* Prints the shape parameters this model loaded from GGUF metadata
 * (distinct from hy4_shape_print() in hy4.c, which prints the
 * hardcoded real-Hy4 shape constant - this prints whatever the loaded
 * GGUF actually says, toy-sized or not). */
void hy4_cpu_model_print_shape(const hy4_cpu_model *m, FILE *fp);

/* Runs the full stack (embedding -> every layer's attention+FFN sub-
 * blocks with iHC -> hc_head -> output_norm -> lm_head) for a single
 * token at the given RoPE position, writing n_vocab logits (capped at
 * logits_cap - returns the real n_vocab via *n_vocab_out regardless, so
 * callers can detect truncation). Returns 0 on success, -1 if token is
 * out of vocab range. */
int hy4_cpu_forward_token(hy4_cpu_model *m, int32_t token, uint32_t pos,
                          float *logits_out, uint32_t logits_cap,
                          uint32_t *n_vocab_out);

/* ---------------------------------------------------------------------------
 * Shared sub-block math (implemented in hy4_cpu.c, reused unchanged by
 * hy4_cpu_session.c - see hy4_cpu.c's comment above hy4_cpu_hc_pre for
 * why these have no RoPE/KV-cache dependency and are safe to share
 * as-is between the single-token and multi-token paths).
 * --------------------------------------------------------------------------- */

void hy4_cpu_hc_pre(float *collapsed, float *post_gate, const float *x,
                    const float *hc_fn, const float *hc_base, const float *hc_scale,
                    uint32_t n_hc, uint32_t n_embd, float hc_eps, float hc_magnitude);
void hy4_cpu_hc_post(float *streams_out, const float *cur, const float *residual,
                     const float *post_gate, uint32_t n_hc, uint32_t n_embd);
void hy4_cpu_hc_head(float *collapsed, const float *x,
                     const float *hc_head_fn, const float *hc_head_base, const float *hc_head_scale,
                     uint32_t n_hc, uint32_t n_embd, float hc_eps);
/* `L` is this layer's lightweight metadata (ONLY used here for the
 * three routed-expert tensor pointers + their file-location fields -
 * hy4_cpu_layer's module comment on why those are never dequantized
 * via hy4_cpu_resolve_layer); `LD` is the ALREADY-RESOLVED dequantized
 * data for the same layer (router/shared-expert/dense-FFN weights -
 * caller must have called hy4_cpu_resolve_layer first). */
void hy4_cpu_moe_ffn(float *out, const float *cur, const hy4_cpu_model *m,
                     const hy4_cpu_layer *L, const hy4_cpu_layer_data *LD);
void hy4_cpu_dense_ffn(float *out, const float *cur, const hy4_cpu_model *m, const hy4_cpu_layer_data *LD);

/* ---------------------------------------------------------------------------
 * Multi-token sequential decode session (hy4_cpu_session.c) - the REAL
 * removal of hy4_cpu_forward_token's single-token/no-KV-history/no-RoPE/
 * no-indexer scope limitation. Maintains a growing per-layer KV cache
 * (kv_cmpr + k_pe rows, one per position) and the DSA indexer's
 * per-"full"-layer top-k selection cache, and decodes tokens ONE AT A
 * TIME in increasing position order (no batched prefill - this is still
 * a correctness reference, not a speed path; see AGENT.md's "CPU
 * backend ... never fast enough for real use").
 *
 * This is the module that actually implements real RoPE (hy4_cpu_math.h's
 * hy4_rope_apply, GGML_ROPE_TYPE_NORM consecutive-pair convention) and
 * the real DSA indexer (LayerNorm k_norm, ReLU-sum score, top-k mask,
 * alternating full/shared scheduling via model->is_indexer_full[]) -
 * hy4_cpu_forward_token above deliberately skips both because they are
 * provably no-ops for a single token with no history, not because they
 * were considered unimportant. */
typedef struct hy4_cpu_session hy4_cpu_session;

/* Opens a session against an already-loaded model. The session holds
 * its own position-indexed KV cache allocated up to `max_pos` (not
 * tied to the model's lifetime beyond needing it to stay loaded - does
 * NOT take ownership of `m`, call hy4_cpu_session_free before
 * hy4_cpu_model_free). Returns NULL on allocation failure. */
hy4_cpu_session *hy4_cpu_session_open(hy4_cpu_model *m, uint32_t max_pos);
void hy4_cpu_session_free(hy4_cpu_session *s);

/* Decodes exactly one token at the session's current position (starts
 * at 0, advances by 1 after each successful call - sequential only, no
 * explicit pos parameter: this matches a real decode loop's usage
 * pattern and avoids a caller accidentally skipping/duplicating a KV
 * cache slot). Every "full" indexer layer recomputes its top-k
 * selection against the FULL history up to and including this token;
 * every "shared" layer reuses the nearest preceding full layer's
 * selection from THIS SAME forward call (not a stale one from a
 * previous token - matches hy-v4.cpp's per-forward-pass `last_top_k`
 * variable scope exactly). Returns 0 on success, -1 if token is out of
 * vocab range or the session has reached `max_pos`. */
int hy4_cpu_session_decode(hy4_cpu_session *s, int32_t token,
                           float *logits_out, uint32_t logits_cap,
                           uint32_t *n_vocab_out);

/* Current position (number of tokens decoded so far via this session). */
uint32_t hy4_cpu_session_pos(const hy4_cpu_session *s);

/* cross-request KV reuse primitives (pure memcpy, host side).
 * Exactly the same semantics and host-snapshot byte layout as
 * hy4_cuda_session.h's D2D/D2H/H2D counterparts, so a snapshot produced
 * by one backend can be restored into the other (same model dims).
 * No arithmetic, kernel, RoPE or top-k work is performed; the DSA top-k
 * selection is recomputed on every forward call. */
uint32_t hy4_cpu_session_max_pos(const hy4_cpu_session *s);
uint64_t hy4_cpu_session_kv_bytes(const hy4_cpu_session *s, uint32_t n_pos);
int hy4_cpu_session_copy_prefix(hy4_cpu_session *dst,
                                const hy4_cpu_session *src, uint32_t n_pos);
int hy4_cpu_session_export_kv(const hy4_cpu_session *s, uint32_t n_pos,
                              void *host, uint64_t cap, uint64_t *needed);
int hy4_cpu_session_import_kv(hy4_cpu_session *s, uint32_t n_pos,
                              const void *host, uint64_t bytes);
void hy4_cpu_session_set_pos(hy4_cpu_session *s, uint32_t pos);

#ifdef __cplusplus
}
#endif

#endif
