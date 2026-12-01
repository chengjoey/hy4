#ifndef HY4_GPU_H
#define HY4_GPU_H

#include <stdbool.h>
#include <stdint.h>

/* pure-C description of the routed-expert cache's F32 and
 * compressed (raw quantized-byte) layouts. Included here so callers of
 * hy4_gpu_stream_expert_cache_layout() get the struct definition without
 * reaching into the CUDA translation unit's internals. */
#include "hy4_stream_layout.h"

#ifdef __cplusplus
extern "C" {
#endif

/* =============================================================================
 * Device contract: hy4.c's device-independent graph driver <-> hy4_cuda.cu.
 *
 * This is the single boundary between model/graph logic and the GPU
 * backend, following ds4_gpu.h's design (see docs/ARCHITECTURE.md S2/S3
 * and AGENT.md's "new capability = new function name" rule - never add a
 * silent flag parameter to an existing signature here; add a new
 * function instead). Unlike ds4_gpu.h, there is exactly one backend
 * (CUDA, single Tesla T4 - docs/HARDWARE.md) and exactly one model
 * family, so this header carries none of ds4_gpu.h's Metal/#ifdef
 * __APPLE__/multi-GPU/TP branches.
 *
 * STATUS: declarations only. No hy4_cuda.cu implementation exists yet
 * later work. Signatures below are the SECOND pass,
 * corrected against ground truth read from Strata's vendored hy-v4.cpp
 * (docs/ARCHITECTURE.md's 2026-11-06 revision) - the first pass's
 * assumptions about iHC-as-Sinkhorn, a generic indexer three-stage reuse,
 * and a "virtual sink token" were wrong and have been replaced below.
 * Still expect further shifts once real kernel work starts.
 * ============================================================================= */

#ifndef HY4_GPU_TENSOR_DEFINED
#define HY4_GPU_TENSOR_DEFINED
typedef struct hy4_gpu_tensor hy4_gpu_tensor;
#endif

/* ---------------------------------------------------------------------------
 * Lifetime: device init, tensor alloc/free, host<->device transfer.
 * Shapes reused directly from ds4_gpu.h (ds4_gpu_tensor_alloc family).
 * --------------------------------------------------------------------------- */

int hy4_gpu_init(void);
void hy4_gpu_cleanup(void);

hy4_gpu_tensor *hy4_gpu_tensor_alloc(uint64_t bytes);
hy4_gpu_tensor *hy4_gpu_tensor_view(const hy4_gpu_tensor *base, uint64_t offset, uint64_t bytes);
void hy4_gpu_tensor_free(hy4_gpu_tensor *tensor);
uint64_t hy4_gpu_tensor_bytes(const hy4_gpu_tensor *tensor);
int hy4_gpu_tensor_write(hy4_gpu_tensor *tensor, uint64_t offset, const void *data, uint64_t bytes);
int hy4_gpu_tensor_read(const hy4_gpu_tensor *tensor, uint64_t offset, void *data, uint64_t bytes);
int hy4_gpu_tensor_copy(hy4_gpu_tensor *dst, uint64_t dst_offset,
                        const hy4_gpu_tensor *src, uint64_t src_offset,
                        uint64_t bytes);

/* Raw device-memory pointer accessor - distinct from the byte-copy
 * read/write wrappers above. Needed by a kernel-launching caller (e.g.
 * The streamed-expert MoE FFN path, the "wire
 * the streaming cache into a real MoE kernel" item) that must pass a
 * cached/alloc'd tensor's device memory directly as a kernel argument
 * instead of round-tripping through hy4_gpu_tensor_read/write. Safe to
 * call on ANY hy4_gpu_tensor this project allocates (hy4_cuda.cu's
 * lifetime tensors and hy4_cuda_stream.cu's cache-slot tensors define
 * the identical {dev_ptr, bytes} struct layout - see
 * HY4_GPU_TENSOR_DEFINED above), even though only hy4_cuda.cu defines
 * this one function. Returns NULL for a NULL tensor. */
void *hy4_gpu_tensor_dev_ptr(const hy4_gpu_tensor *tensor);

int hy4_gpu_begin_commands(void);
int hy4_gpu_end_commands(void);
int hy4_gpu_synchronize(void);

int hy4_gpu_set_model_map(const void *model_map, uint64_t model_size);
uint64_t hy4_gpu_recommended_working_set_size(void);

/* HISTORICAL/VESTIGIAL (the multi-shard streaming
 * fix, 2026-11-07 - this declaration's comment used to describe a real
 * precondition the streaming cache enforced; it no longer does).
 * Originally registered a single GGUF file descriptor the streaming
 * expert cache would pread() from (mirroring ds4_gpu_set_model_fd,
 * ds4_cuda.cu:4676), but that design could not be correct for a real
 * multi-shard Hy4 GGUF - a routed-expert tensor's gate/up/down trio can
 * each live in a DIFFERENT shard file than whatever single fd was last
 * registered here (confirmed by a real pread() ERANGE failure against
 * the actual downloaded multi-shard GGUF before this fix). The fix was
 * to carry each tensor's OWN fd through hy4_gpu_stream_expert_table's
 * gate_fd/up_fd/down_fd fields instead (populated from hy4_cpu_layer's
 * already-correct ffn_gate_exps_fd/ffn_up_exps_fd/ffn_down_exps_fd via
 * hy4_gguf_tensor_file_location, see that struct's comment below) -
 * hy4_cuda_stream.cu's begin_selected_load/prefetch paths now use ONLY
 * those per-tensor fds and no longer read this function's stored value
 * at all. This function is kept only so existing callers (hy4.c's
 * stream_decode_parity_test/stream_test) do not need to change their
 * call sequence; it is safe to keep calling but has no effect on
 * correctness any more either way. */
int hy4_gpu_set_model_fd(int fd);

/* ---------------------------------------------------------------------------
 * MLA attention with absorption, gated output, and learnable sink.
 *
 * REVISED per docs/ARCHITECTURE.md S2.1/S2.2/S4 (ground truth read from
 * Strata's vendored hy-v4.cpp, not just the PR description). Key facts
 * that shape these signatures:
 *
 *  - "Absorption": q_nope is permuted and matmul'd against wk_b
 *    ({qk_nope_head_dim, kv_lora_rank, n_head}) to move it INTO the
 *    kv_lora_rank-dim compressed space before scoring; q_pe (roped) is
 *    concatenated on. K is the compressed KV latent (kv_cmpr) concatenated
 *    with its own roped tail; V is the SAME kv_cmpr latent, reused as-is
 *    ("MLA-as-MQA" - one cache row serves as both K-nope and the entirety
 *    of V). wv_b is applied AFTER softmax, as a matmul on the
 *    attention-weighted output (ds4_gpu.h's "kv_lora" family's broad shape
 *    - one shared compact cache, multi-head expansion - still applies,
 *    but the exact placement of wv_b changed from "applied to V before
 *    scoring" to "applied to the output after scoring").
 *  - Gated MLA is NOT folded into these functions: it is one extra
 *    mul_mat+sigmoid+mul the caller applies to attn_out before o_proj,
 *    using the SAME `cur` input that produced q/kv (see
 *    hy4_gpu_mla_gate_apply_tensor below, unchanged in spirit from pass 1,
 *    input clarified).
 *  - The learnable sink is NOT a separate kernel variant: it is a
 *    per-head F32 scalar folded directly into the softmax normalization
 *    constant (see docs/ARCHITECTURE.md S2.2's exact max'/sum' formula).
 *    It is passed as an extra parameter to ONE attention function, not a
 *    "_with_sink" sibling of a sink-less one - every Hy4 layer always has
 *    attn_sinks, so there is no sink-less variant to keep separate.
 *
 * hy4's Q/K/V dims: qk_head_dim=256 (nope=192 + rope=64), v_head_dim=256,
 * n_head=64, n_lora_q=2048, n_kv_lora=512. num_key_value_heads from
 * config.json (8) is NOT used anywhere - do not size anything by it (see
 * docs/ARCHITECTURE.md table 1's note on the converter's override).
 * --------------------------------------------------------------------------- */

/* Project hidden state through the Q low-rank path: x -> q_lora (n_lora_q)
 * -> RMSNorm -> up-projected Q heads (qk_nope + qk_rope per head). Output
 * qr_norm is the POST-RMSNORM, PRE-q_b-projection tensor [n_tokens,
 * n_lora_q] - callers must keep it around and pass it to
 * hy4_gpu_indexer_score_tensor on "full" indexer layers, which reuses it
 * rather than recomputing wq_a+norm (docs/ARCHITECTURE.md S2.5). */
int hy4_gpu_mla_q_lora_proj_tensor(
        hy4_gpu_tensor       *q_out,          /* [n_tokens, n_head, qk_head_dim], nope+rope concatenated per head, UNROPED */
        hy4_gpu_tensor       *qr_norm_out,     /* [n_tokens, n_lora_q], shared with the indexer on full layers */
        const hy4_gpu_tensor *x,              /* [n_tokens, n_embd] */
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              q_a_offset,      /* attn_q_a: x -> q_lora down-projection weight */
        uint64_t              q_a_norm_offset, /* attn_q_a_norm: q_lora RMSNorm weight */
        uint64_t              q_b_offset,      /* attn_q_b: q_lora -> full Q heads up-projection weight */
        uint32_t              n_tokens,
        uint32_t              n_embd,
        uint32_t              n_lora_q,
        uint32_t              n_head,
        uint32_t              qk_head_dim,
        float                 rms_eps);

/* Project hidden state through the joint KV low-rank path into the shared
 * compact latent cache, append at `pos`, and produce the roped K tail
 * separately (kv_cmpr itself is never roped - only its concatenated tail
 * is, per docs/ARCHITECTURE.md S4's absorption note). */
int hy4_gpu_mla_kv_lora_proj_tensor(
        hy4_gpu_tensor       *kv_lora_cache,   /* [n_tokens, n_kv_lora], appended at pos, UNROPED - doubles as V */
        hy4_gpu_tensor       *k_pe_out,        /* [n_tokens, qk_rope_head_dim], the rope tail shared across all heads (MQA) */
        const hy4_gpu_tensor *x,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              kv_a_offset,     /* attn_kv_a_mqa: x -> joint (kv_lora + rope-tail) down-projection weight */
        uint64_t              kv_a_norm_offset,/* attn_kv_a_norm: kv_lora RMSNorm weight (applied to kv_lora_cache only, not k_pe) */
        uint32_t              n_tokens,
        uint32_t              n_embd,
        uint32_t              n_kv_lora,
        uint32_t              qk_rope_head_dim,
        uint32_t              pos,
        float                 rms_eps);

/* Apply RoPE in place to the rope-tail slices (q_pe inside q_out, and
 * k_pe_out) - kept as a separate call so callers can batch/schedule RoPE
 * independently of the projections above, matching ggml_rope_ext's own
 * call-site separation in hy-v4.cpp. */
int hy4_gpu_mla_rope_tensor(
        hy4_gpu_tensor       *q_pe,            /* view into q_out's rope tail, in place */
        hy4_gpu_tensor       *k_pe,            /* k_pe_out, in place */
        const hy4_gpu_tensor *pos,
        uint32_t              n_tokens,
        uint32_t              n_head,          /* q_pe has n_head copies; k_pe has exactly 1 (MQA) */
        uint32_t              qk_rope_head_dim,
        float                 rope_freq_base);

/* Absorb q_nope into the kv_lora_rank compressed space (q_nope @ wk_b),
 * producing the compressed-space query used for scoring against
 * kv_lora_cache directly - this IS the "MLA-as-MQA" trick, not a generic
 * low-rank projection. */
int hy4_gpu_mla_absorb_q_nope_tensor(
        hy4_gpu_tensor       *q_nope_absorbed, /* [n_tokens, n_head, n_kv_lora] */
        const hy4_gpu_tensor *q_nope,          /* view into q_out's nope part */
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              k_b_offset,      /* attn_k_b: {qk_nope_head_dim, kv_lora_rank, n_head} */
        uint32_t              n_tokens,
        uint32_t              n_head,
        uint32_t              qk_nope_head_dim,
        uint32_t              n_kv_lora);

/* Causal attention in the compressed (kv_lora_rank + rope-tail) space,
 * one decode step, with the learnable per-head sink folded into softmax
 * normalization (docs/ARCHITECTURE.md S2.2's exact max'/sum' formula -
 * every Hy4 layer has a sink, so there is no sink-less sibling). Output
 * is the RAW attention output BEFORE wv_b absorption and BEFORE the
 * gated-MLA gate and BEFORE o_proj. */
int hy4_gpu_mla_attention_decode_tensor(
        hy4_gpu_tensor       *attn_compressed, /* [n_head, n_kv_lora] softmax-weighted sum over the compressed cache */
        const hy4_gpu_tensor *q_nope_absorbed,
        const hy4_gpu_tensor *q_pe,
        const hy4_gpu_tensor *kv_lora_cache,
        const hy4_gpu_tensor *k_pe_cache,
        const hy4_gpu_tensor *sinks,           /* attn_sinks: [n_head] F32 */
        uint32_t              n_head,
        uint32_t              qk_rope_head_dim,
        uint32_t              n_kv_lora,
        uint32_t              pos,
        float                 scale);

int hy4_gpu_mla_attention_prefill_tensor(
        hy4_gpu_tensor       *attn_compressed, /* [n_tokens, n_head, n_kv_lora] */
        const hy4_gpu_tensor *q_nope_absorbed,
        const hy4_gpu_tensor *q_pe,
        const hy4_gpu_tensor *kv_lora_cache,
        const hy4_gpu_tensor *k_pe_cache,
        const hy4_gpu_tensor *sinks,
        uint32_t              n_tokens,
        uint32_t              n_head,
        uint32_t              qk_rope_head_dim,
        uint32_t              n_kv_lora,
        uint32_t              pos0,
        float                 scale);

/* Apply wv_b AFTER attention, expanding the compressed per-head output
 * back to v_head_dim - this is the "v_mla" absorption matmul from
 * build_attn_mha, applied on the output side (docs/ARCHITECTURE.md S4). */
int hy4_gpu_mla_absorb_output_tensor(
        hy4_gpu_tensor       *attn_out,        /* [n_tokens, n_head, v_head_dim] */
        const hy4_gpu_tensor *attn_compressed,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              v_b_offset,      /* attn_v_b: {kv_lora_rank, v_head_dim, n_head} */
        uint32_t              n_tokens,
        uint32_t              n_head,
        uint32_t              n_kv_lora,
        uint32_t              v_head_dim);

/* ---------------------------------------------------------------------------
 * Gated MLA output gate - HY4-ONLY, no ds4 prior art (docs/ARCHITECTURE.md
 * S2.1). gate = sigmoid(attn_gate @ x); attn_out *= gate; THEN o_proj. x
 * is the SAME pre-attention normed hidden state that fed Q/KV/indexer,
 * NOT the attention output itself.
 * --------------------------------------------------------------------------- */

int hy4_gpu_mla_gate_apply_tensor(
        hy4_gpu_tensor       *attn_out,        /* in-place: attn_out *= sigmoid(attn_gate @ x) */
        const hy4_gpu_tensor *x,               /* the normed hidden state that also fed wq_a/wkv_a_mqa */
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              gate_offset,     /* attn_gate: {n_embd, n_head*v_head_dim} */
        uint32_t              n_tokens,
        uint32_t              n_embd,
        uint32_t              n_head,
        uint32_t              v_head_dim);

/* ---------------------------------------------------------------------------
 * DSA indexer - REVISED per docs/ARCHITECTURE.md S2.5. The K-side norm is
 * a LayerNorm WITH BIAS (not RMSNorm), and the score is a ReLU'd,
 * per-head-weighted, head-summed dot product - NOT a generic
 * score/topk/mask three-stage reused verbatim from ds4 (ds4's kernel
 * BODIES, not just ds4_gpu.h's signatures, still need to be read before
 * assuming any low-level code is shared - see docs/ARCHITECTURE.md S7).
 * n_indexer_head=32, head_dim=128, top_k=2048.
 * --------------------------------------------------------------------------- */

/* Full indexer layers only (hy4_indexer_layer_is_full(layer) == true).
 * iq is projected from qr_norm (the SHARED q-lora-normed tensor from
 * hy4_gpu_mla_q_lora_proj_tensor above, not recomputed). Produces the
 * top-k selected KV positions directly; "shared" layers skip this call
 * entirely and reuse the previous full layer's `selected` tensor. */
int hy4_gpu_indexer_score_and_topk_tensor(
        hy4_gpu_tensor       *selected,        /* [n_tokens, min(top_k,n_kv)] int32 */
        const hy4_gpu_tensor *qr_norm,         /* [n_tokens, n_lora_q], shared with main Q path */
        const hy4_gpu_tensor *cur,             /* [n_tokens, n_embd], pre-attention normed hidden state */
        const hy4_gpu_tensor *pos,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              indexer_q_b_offset,   /* indexer.attn_q_b: {n_lora_q, indexer_n_head*indexer_head_size} */
        uint64_t              indexer_k_offset,      /* indexer.attn_k: {n_embd, indexer_head_size} */
        uint64_t              indexer_k_norm_w_offset, /* indexer.k_norm.weight */
        uint64_t              indexer_k_norm_b_offset, /* indexer.k_norm.bias - LayerNorm bias, NOT optional */
        uint64_t              indexer_proj_offset,   /* indexer.proj: {n_embd, indexer_n_head} */
        uint32_t              n_tokens,
        uint32_t              n_embd,
        uint32_t              n_lora_q,
        uint32_t              indexer_n_head,
        uint32_t              indexer_head_size,
        uint32_t              qk_rope_head_dim,       /* only the tail of each indexer head rotates */
        uint32_t              n_kv,
        uint32_t              top_k,
        float                 layernorm_eps,
        float                 rope_freq_base);

/* ---------------------------------------------------------------------------
 * Alternating full/shared indexer scheduling - HY4-ONLY, no ds4 prior art
 * (docs/ARCHITECTURE.md S2.5: config.json's indexer_types marks most
 * layers "shared", meaning they reuse the nearest preceding "full"
 * layer's selected KV-position set instead of recomputing it). Pure
 * host-side lookup, not a kernel - decides whether layer l's forward pass
 * calls hy4_gpu_indexer_score_and_topk_tensor above, or reuses the
 * previous full layer's `selected` tensor untouched.
 * --------------------------------------------------------------------------- */

/* True if layer l must compute its own index (config.json indexer_types[l]
 * == "full"); false means the caller should reuse the cached selection
 * from the nearest preceding full layer. Pure host-side lookup, not a GPU
 * call - see hy4.c's indexer_full[] in hy4_shape. */
bool hy4_indexer_layer_is_full(uint32_t layer);

/* ---------------------------------------------------------------------------
 * Hyper-connections (iHC) - REVISED per docs/ARCHITECTURE.md S2.4. This is
 * NOT ds4's Sinkhorn-normalized HC mechanism (no hc_split_sinkhorn, no
 * n_hc_sinkhorn_iter). Hy4's iHC is a much simpler two-gate sigmoid:
 *
 *   flat_norm = rms_norm(reshape(x, hc*n_embd, nt))
 *   mixes     = hc_fn @ flat_norm                      // [2*hc, nt], hc_fn is F32
 *   pre       = sigmoid(mixes[0:hc]   * hc_scale[0] + hc_base[0:hc])   + hc_eps
 *   post      = sigmoid(mixes[hc:2hc] * hc_scale[1] + hc_base[hc:2hc]) * hc_magnitude + hc_eps
 *   collapsed = sum_i( x[:,i,:] * pre[i,:] )            // -> [n_embd, nt], feeds attn/ffn
 *   ... (attn or ffn runs on `collapsed`, producing `cur`) ...
 *   out[:,i,:] = residual[:,i,:] + cur[:,:] * post[i,:]  // fp32 accumulation, cast back after
 *
 * hc_fn/hc_base/hc_scale come in THREE separate sets: attn sub-block
 * (hc_attn_*), ffn sub-block (hc_ffn_*), and one global head set used
 * once at the very end (hc_head_* aka output_hc_*, single-gate only, no
 * "post" - see hy4_gpu_hc_head_tensor below). n_hc=4.
 * --------------------------------------------------------------------------- */

/* build_hc_pre: collapses hc streams into one vector AND produces the
 * "post" gate to be threaded through to hy4_gpu_hc_post_tensor after the
 * attn/ffn sub-block that consumes `collapsed` finishes. hc_fn is always
 * F32 regardless of the model's overall quantization (docs/ARCHITECTURE.md
 * S2.4). */
int hy4_gpu_hc_pre_tensor(
        hy4_gpu_tensor       *collapsed,       /* [n_tokens, n_embd], feeds attn_norm or ffn_norm next */
        hy4_gpu_tensor       *post_gate_out,    /* [n_tokens, n_hc], threaded to hy4_gpu_hc_post_tensor */
        const hy4_gpu_tensor *x,               /* [n_tokens, n_hc, n_embd] */
        const hy4_gpu_tensor *hc_fn,           /* F32, {hc*n_embd, 2*hc} */
        const hy4_gpu_tensor *hc_base,         /* F32, {2*hc} */
        const hy4_gpu_tensor *hc_scale,        /* F32, {2} */
        uint32_t              n_tokens,
        uint32_t              n_embd,
        uint32_t              n_hc,
        float                 hc_eps,
        float                 hc_magnitude);

/* build_hc_post: re-expands the attn/ffn sub-block's output `cur` back
 * into hc parallel streams using the "post" gate from hy4_gpu_hc_pre_tensor,
 * added onto the PRE-hc_pre residual. MUST accumulate in fp32 even if x/
 * cur/residual are bf16/f16 (docs/ARCHITECTURE.md S2.4 - 78-layer bf16
 * rounding accumulation is the explicit reason the reference forces
 * fp32 here). */
int hy4_gpu_hc_post_tensor(
        hy4_gpu_tensor       *streams_out,     /* [n_tokens, n_hc, n_embd] */
        const hy4_gpu_tensor *cur,             /* [n_tokens, n_embd], the attn or ffn sub-block's output */
        const hy4_gpu_tensor *residual,        /* [n_tokens, n_hc, n_embd], pre-hc_pre value of x */
        const hy4_gpu_tensor *post_gate,       /* from hy4_gpu_hc_pre_tensor's post_gate_out */
        uint32_t              n_tokens,
        uint32_t              n_embd,
        uint32_t              n_hc);

/* build_hc_head: same collapse as hc_pre but with only ONE gate (no
 * "post", nothing follows this to re-expand into) - used exactly once,
 * right before output_norm/lm_head, on hc_head_fn/base/scale (global,
 * not per-layer; hc_head_fn shape {hc*n_embd, hc}, not {hc*n_embd,2*hc}). */
int hy4_gpu_hc_head_tensor(
        hy4_gpu_tensor       *collapsed,       /* [n_outputs, n_embd] */
        const hy4_gpu_tensor *x,               /* [n_outputs, n_hc, n_embd] */
        const hy4_gpu_tensor *hc_head_fn,      /* F32, {hc*n_embd, hc} */
        const hy4_gpu_tensor *hc_head_base,    /* F32, {hc} */
        const hy4_gpu_tensor *hc_head_scale,   /* F32, {1} */
        uint32_t              n_outputs,
        uint32_t              n_embd,
        uint32_t              n_hc,
        float                 hc_eps);

/* ---------------------------------------------------------------------------
 * MoE - REVISED per docs/ARCHITECTURE.md S2.3. The router is SIGMOID
 * gating (ExpertGatingFuncType.SIGMOID, hardcoded by the converter - NOT
 * softmax), with an asymmetric bias: a separate correction-bias tensor
 * (exp_probs_b, aka "e_score_correction_bias") steers which experts are
 * SELECTED but the FFN blend weight uses the UNBIASED sigmoid probability:
 *
 *   logits    = gate_inp @ x                             // FFN_GATE_INP
 *   probs     = sigmoid(logits)                           // NOT softmax
 *   sel_probs = probs + exp_probs_b                        // selection only
 *   selected  = top_k(sel_probs, n_expert_used)             // indices from BIASED probs
 *   weights   = gather(probs, selected)                     // magnitudes from UNBIASED probs
 *   if norm_topk_prob: weights /= clamp(sum(weights), 6.103515625e-5, inf)
 *   weights  *= routed_scaling_factor                        // 2.827, applied last
 *
 * n_expert=256, n_expert_used=8, n_expert_shared=1, n_ff_exp=2048,
 * norm_topk_prob=true, routed_scaling=2.827, n_group=topk_group=1 (no
 * expert-group routing - the converter drops this path entirely for Hy4).
 * --------------------------------------------------------------------------- */

int hy4_gpu_moe_router_tensor(
        hy4_gpu_tensor       *selected_ids,    /* [n_tokens, n_expert_used] int32 */
        hy4_gpu_tensor       *selected_weights,/* [n_tokens, n_expert_used] f32: unbiased sigmoid probs, normalized+scaled */
        const hy4_gpu_tensor *x,
        const hy4_gpu_tensor *exp_probs_bias,  /* exp_probs_b: [n_expert], selection-only, may be NULL (TENSOR_NOT_REQUIRED) */
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              router_offset,   /* ffn_gate_inp: {n_embd, n_expert} */
        uint32_t              n_tokens,
        uint32_t              n_embd,
        uint32_t              n_expert,
        uint32_t              n_expert_used,
        bool                  norm_topk_prob,
        float                 routed_scaling);

/* Shared expert FFN (always resident in VRAM - n_expert_shared=1). NEVER
 * clamped (docs/ARCHITECTURE.md S2.6: swiglu_clamp_shexp is always zero
 * for Hy4) - note there is deliberately NO swiglu_limit parameter here,
 * unlike the routed-expert FFN below. Plain silu(gate) * up. */
int hy4_gpu_moe_shared_ffn_tensor(
        hy4_gpu_tensor       *out,
        const hy4_gpu_tensor *x,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              shared_gate_offset,  /* ffn_gate_shexp */
        uint64_t              shared_up_offset,     /* ffn_up_shexp */
        uint64_t              shared_down_offset,   /* ffn_down_shexp */
        uint32_t              n_tokens,
        uint32_t              n_embd,
        uint32_t              n_ff_exp);

/* Routed-expert FFN for the (already streamed-in, see below) selected
 * experts of one decode step or one prefill batch. ALWAYS clamped
 * (docs/ARCHITECTURE.md S2.6, swiglu_limit=10.0 for Hy4): out =
 * silu(min(gate,limit)) * clamp(up,-limit,limit), i.e. gate/(1+exp(-gate))*up
 * with gate pre-clamped from above only and up clamped both sides - exact
 * formula, not a generic unclamped SwiGLU with a limit bolted on. */
int hy4_gpu_moe_routed_ffn_tensor(
        hy4_gpu_tensor       *out,             /* accumulated into, weighted by selected_weights */
        const hy4_gpu_tensor *x,
        const hy4_gpu_tensor *selected_ids,
        const hy4_gpu_tensor *selected_weights,
        uint32_t              n_tokens,
        uint32_t              n_embd,
        uint32_t              n_ff_exp,
        uint32_t              n_expert_used,
        float                 swiglu_limit);   /* always 10.0 for Hy4; plumbed as a parameter only so the
                                                 * kernel body is shareable if a future variant disables it */

/* ---------------------------------------------------------------------------
 * Routed-expert SSD/RAM streaming contract - reused directly from
 * ds4_gpu.h:466-476 (ds4_gpu_stream_expert_table) and the begin/finish
 * two-stage async load pattern (ds4_cuda.cu:29000-29500). This is the
 * single most load-bearing piece of borrowed design in this project -
 * see docs/HARDWARE.md for why (PCIe Gen1, ~100 MB/s disk, 256
 * experts/layer x 77 MoE layers, no realistic alternative to streaming).
 * --------------------------------------------------------------------------- */

typedef struct hy4_gpu_stream_expert_table {
    const void *model_map;
    uint64_t    model_size;
    uint32_t    layer;
    uint32_t    n_total_expert;
    uint64_t    gate_offset;
    uint64_t    up_offset;
    uint64_t    down_offset;
    uint64_t    gate_expert_bytes;   /* ON-DISK bytes per expert (whatever the GGUF quant type's native
                                       * size is - NOT necessarily F32); used only to compute each expert's
                                       * byte offset in the file for pread(), never as a device-buffer
                                       * stride any more (the 2026-11-07 fix - see
                                       * gate_type/gate_elements below for why a separate dequantized-F32
                                       * stride is required for a real quantized GGUF). */
    uint64_t    down_expert_bytes;   /* same, for the down-projection tensor. */

    /* Added 2026-11-07 (the real-weight bring-up): the streaming cache
     * used to allocate device slots sized by gate_expert_bytes/
     * down_expert_bytes directly and pread raw bytes straight into
     * them - silently correct for the synthetic all-F32 test GGUF
     * (on-disk bytes already ARE F32 bytes there) but WRONG for a real
     * quantized GGUF (confirmed by a real GPU MMU fault, Xid 31,
     * running --stream-decode-parity against the real downloaded
     * Hy4-preview IQ2_XS GGUF - the reinterpreted-as-F32 byte count
     * does not match the actual F32 element count, so later GEMVs read
     * out of bounds). `gate_type`/`down_type` (ggml quant type code,
     * HY4_TENSOR_* from hy4_gguf.h) and `gate_elements`/`down_elements`
     * (element count per expert) let the cache (a) size its device
     * slots by the DEQUANTIZED F32 byte count (elements*4), not the
     * on-disk byte count, and (b) dequantize each expert's pread'd
     * bytes into a host-side F32 staging buffer before the H2D copy,
     * instead of H2D-copying the raw quantized bytes directly. F32
     * tensors (type==HY4_TENSOR_F32) still take the original fast path
     * with no extra copy, since on-disk bytes already ARE F32 bytes in
     * that case - gate_expert_bytes/down_expert_bytes end up numerically
     * equal to gate_elements*4/down_elements*4 for type==HY4_TENSOR_F32
     * specifically, by construction, not by coincidence. */
    uint32_t    gate_type;
    uint32_t    down_type;
    uint64_t    gate_elements;       /* F32 element count per expert for gate/up (both share this shape) */
    uint64_t    down_elements;       /* F32 element count per expert for down */

    /* Added 2026-11-07 (the multi-shard streaming
     * fix - this struct's own comment history already flagged this gap
     * before it was fixed): per-tensor file descriptors, REPLACING
     * hy4_gpu_set_model_fd's single global fd as the fd streaming
     * cache actually pread()s from. A real multi-shard Hy4 GGUF's
     * gate/up/down tensors for a given layer are NOT guaranteed to live
     * in the same physical shard file as each other (confirmed the hard
     * way: a real pread() against the wrong shard's fd at an offset
     * beyond that shard's own file size failed with ERANGE/"Numerical
     * result out of range" running --stream-decode-parity against the
     * real downloaded GGUF before this fix) - hy4_cpu_layer's
     * ffn_gate_exps_fd/ffn_up_exps_fd/ffn_down_exps_fd fields
     * (hy4_cpu.h, populated via hy4_gguf_tensor_file_location at
     * hy4_cpu_model_load time) already carry the CORRECT per-tensor fd;
     * this struct now carries them through to the cache instead of the
     * cache falling back to whatever single fd hy4_gpu_set_model_fd
     * last registered. hy4_gpu_set_model_fd/its single g_model_fd are
     * now used ONLY by this file's prefetch path's `dup()` call sites
     * being updated to dup from THESE fds too - see
     * hy4_cuda_stream.cu's module comment for the full before/after. */
    int         gate_fd;
    int         up_fd;
    int         down_fd;
} hy4_gpu_stream_expert_table;

uint32_t hy4_gpu_stream_expert_cache_configured_count(void);
uint32_t hy4_gpu_stream_expert_cache_current_count(void);
/* Effective slot capacity for `table` (in RAW slots when the raw loader +
 * byte budget are active, else hy4_gpu_stream_expert_cache_configured_count).
 * Used by batched prefill's union-grouping so it uses the real 244/376-slot
 * compressed budget instead of the retired 28-slot F32 cap. */
uint32_t hy4_gpu_stream_expert_cache_capacity_for_table(
        const hy4_gpu_stream_expert_table *table);
void hy4_gpu_set_streaming_expert_cache_budget(uint32_t experts);
void hy4_gpu_set_streaming_expert_cache_expert_bytes(uint64_t bytes);

/* set the cache's VRAM cap in BYTES rather than in
 * F32-sized slots. Only the raw loader uses it: it divides the cap by
 * hy4_stream_cache_layout.raw_bytes_per_slot (the COMPRESSED per-slot
 * cost) so the same 4 GiB holds ~13x more slots than the F32 cache did.
 * Callers that size their cache in slots (e.g. --stream-test's eviction
 * test) leave this at 0 and keep the original slot-based budget. */
void hy4_gpu_set_streaming_expert_cache_budget_bytes(uint64_t bytes);

/* Copy the host-side slot remap from the most recent begin_selected_load()
 * without a D2H cudaMemcpy round-trip (which would also implicitly stall on
 * legacy stream 0!). Returns 1 on success, 0 if unavailable or n_out mismatches. */
int hy4_gpu_stream_expert_cache_last_slots(int32_t *out, uint32_t n_out);

/* Non-blocking: kicks off async pread + H2D copy for the selected expert
 * ids, returns immediately. Caller continues encoding unrelated graph ops
 * (attention, HC mixing, etc.) while this runs in the background, then
 * must call hy4_gpu_stream_expert_pending_load_finish() right before the
 * MoE GEMM that actually needs these weights. */
int hy4_gpu_stream_expert_cache_begin_selected_load(
        const hy4_gpu_stream_expert_table *table,
        const int32_t                     *selected_ids,
        uint32_t                            n_selected);

/* Blocks until the async load started above completes, then makes the
 * loaded expert weights visible to subsequent MoE kernels. A no-op if the
 * load already finished in the background. */
int hy4_gpu_stream_expert_pending_load_finish(void);

/* Optional look-ahead for the *next* layer's experts while this layer's
 * GPU work is still executing (mirrors ds4_gpu_stream_expert_cache_prefetch,
 * ds4_cuda.cu:29408's double-buffered pinned staging). current is only
 * used to avoid evicting what this layer still needs. */
int hy4_gpu_stream_expert_cache_prefetch(
        const hy4_gpu_stream_expert_table *current,
        const hy4_gpu_stream_expert_table *next);
void hy4_gpu_stream_expert_cache_prefetch_finish(bool cancel);

void hy4_gpu_stream_expert_cache_reset_route_hotness(void);
void hy4_gpu_stream_expert_cache_release_resident(void);

/* Device-side lookup the real hy4_gpu_moe_routed_ffn_tensor kernel will
 * eventually use: after hy4_gpu_stream_expert_pending_load_finish(),
 * `slot_selected_ids[i]` is the cache slot index actually holding the
 * i-th id passed to hy4_gpu_stream_expert_cache_begin_selected_load
 * (already remapped from expert-id space to slot-index space) - the
 * routed-expert FFN kernel indexes gate/up/down by SLOT, not by the
 * original expert id, exactly like ds4's g_stream_prefill_slots remap
 * (ds4_cuda.cu:29241-29243). Returns NULL for any output the caller
 * does not need. Valid only between a begin_selected_load/finish pair
 * and the next begin_selected_load call. */
void hy4_gpu_stream_expert_cache_slot_pointers(
        hy4_gpu_tensor      **gate_out,
        hy4_gpu_tensor      **up_out,
        hy4_gpu_tensor      **down_out,
        hy4_gpu_tensor      **slot_selected_ids_out);

/* ---------------------------------------------------------------------------
 * READ-ONLY introspection of the new compressed
 * cache layout. This is deliberately a NEW pair of functions, following
 * this header's "new capability = new function name, never a silent flag
 * on an existing signature" rule.
 *
 * hy4_gpu_stream_expert_cache_layout() returns NULL until a cache has
 * been sized for a table whose quant types this layer understands, and
 * NULL again after release. It describes geometry only; it does NOT
 * switch the loader to raw bytes (the raw-loader phase) and does NOT change what
 * hy4_gpu_stream_expert_cache_slot_pointers() returns (still the F32
 * matrices every existing GEMV consumes).
 *
 * hy4_gpu_stream_expert_cache_raw_pointers() returns the three opt-in
 * raw device regions, or NULL for each one that is not currently
 * allocated. The regions are inert in the layout-only phase: nothing writes to or reads
 * from them except the layout's own allocation self-test. Enable with
 * HY4_STREAM_RAW_CACHE=1 and cap their VRAM with
 * HY4_STREAM_RAW_CACHE_GIB=N (default 1).
 * --------------------------------------------------------------------------- */
const hy4_stream_cache_layout *hy4_gpu_stream_expert_cache_layout(void);
void hy4_gpu_stream_expert_cache_raw_pointers(
        hy4_gpu_tensor **gate_out,
        hy4_gpu_tensor **up_out,
        hy4_gpu_tensor **down_out);

/* ---------------------------------------------------------------------------
 * single-expert F32 window.
 *
 * These are NEW functions (this header's "new capability = new function
 * name" rule), implemented in hy4_cuda_window.cu. They are the ONLY
 * engine-side consumers of the read-only raw pointers and the device
 * dequant module. Nothing here changes what
 * hy4_gpu_stream_expert_cache_slot_pointers() returns: the F32 cache is
 * still the sole source of weights when the window is inactive.
 *
 * hy4_gpu_stream_expert_cache_window_active() returns 1 only when
 * HY4_STREAM_WINDOW=1, the raw region is allocated and covers EVERY
 * cache slot, the IQ2_XS constant tables are uploaded and the window
 * buffers are allocated. Otherwise it returns 0 exactly once with a
 * diagnostic and the MoE kernels use the unchanged pinned-staging work F32 path.
 *
 * hy4_gpu_stream_expert_cache_expand_slot() materialises expert_id's
 * three compressed parts into the fixed window and returns the three
 * device pointers. The caller MUST then use batch_offset=0 for its three
 * GEMVs (the window holds exactly ONE expert). The pointers are valid
 * until the next expand call or a cache resize. `table` is the CURRENT
 * layer's table (fds/offsets/types/elements); `slot` is the index from
 * slot_pointers(); expert_id is the router's selected id. Returns 0 on
 * success, negative on any validation/CUDA error - the MoE kernel treats
 * that as a hard failure, never a silent fallback to F32 weights.
 * --------------------------------------------------------------------------- */
int hy4_gpu_stream_expert_cache_window_active(void);
int hy4_gpu_stream_expert_cache_expand_slot(
        const hy4_gpu_stream_expert_table *table,
        uint32_t                            slot,
        int32_t                             expert_id,
        float                             **window_gate_out,
        float                             **window_up_out,
        float                             **window_down_out);
/* Resolve the three compressed device-memory pointers for `slot` after
 * validating the exact same layout bounds and main-thread raw-slot offset
 * key as expand_slot(), WITHOUT allocating or expanding into the 144 MiB
 * F32 window. Requires the raw loader to be active. Returns 0 on success,
 * negative on any validation failure (-1/-2/-7). */
int hy4_gpu_stream_expert_cache_raw_slot_ptrs(
        const hy4_gpu_stream_expert_table *table,
        uint32_t                            slot,
        int32_t                             expert_id,
        const uint8_t                     **gate_raw_out,
        const uint8_t                     **up_raw_out,
        const uint8_t                     **down_raw_out);
void hy4_gpu_stream_expert_cache_window_release(void);

/* ---------------------------------------------------------------------------
 * RAW host loader.
 *
 * hy4_gpu_stream_expert_cache_raw_loader_active() reports whether the
 * loader is actually uploading compressed bytes (HY4_STREAM_RAW_LOADER=1
 * AND a valid raw region was allocated). When it is 0 the engine is
 * byte-for-byte the F32-window phase path. When it is 1:
 *   - the three F32 cache descriptors from slot_pointers() are still
 *     non-NULL (their dev_ptr is NULL, because that allocation is retired)
 *     and MUST NOT be dereferenced; the F32 window is mandatory;
 *   - --stream-test verifies raw_pointers() instead;
 *   - hy4_stream_expert_cache_window_* expand the raw region directly.
 *
 * hy4_gpu_stream_expert_cache_raw_slot_key() is a MAIN-THREAD-ONLY,
 * read-only snapshot of the (gate,up,down) file offsets that the loader
 * committed into a given raw slot. The prefetch pthread mutates g_slots,
 * so the window must never read g_slots: it validates the expert id it
 * was given against this snapshot instead. Returns 0 for an uncommitted
 * slot (a hard error for the window, not a silent wrong-weight read).
 * --------------------------------------------------------------------------- */
int hy4_gpu_stream_expert_cache_raw_loader_active(void);
/* Chat-daemon profiling: print + reset the routed-expert loader counters
 * (requests / misses / bytes / wall) under `label`. No-op unless
 * HY4_STREAM_TIMING is set. Main thread, between forwards. */
void hy4_stream_timing_checkpoint(const char *label);
int hy4_gpu_stream_expert_cache_raw_slot_key(
        uint32_t slot, uint64_t *gate, uint64_t *up, uint64_t *down);

/* Cross-layer router-driven speculative expert prefetch:
 *   - speculate(): reserves free/cold slots for `next`'s `predicted_ids`
 *     (never evicting `current` or `next`) and dispatches asynchronous
 *     background worker-pool `pread()` while the GPU executes `current`'s
 *     MoE GEMVs and `next`'s attention sub-block.
 *   - fadvise(): issues non-blocking `POSIX_FADV_WILLNEED` kernel readahead
 *     for deeper lookahead layers (`il+2`, `il+3`). */
int hy4_gpu_stream_expert_cache_speculate(
        const hy4_gpu_stream_expert_table *current,
        const hy4_gpu_stream_expert_table *next,
        const int32_t                     *predicted_ids,
        uint32_t                           n_predicted);
void hy4_gpu_stream_expert_cache_fadvise(
        const hy4_gpu_stream_expert_table *table,
        const int32_t                     *predicted_ids,
        uint32_t                           n_predicted);

/* Effective ggml tensor type stored in GPU raw `down` slots for `table`:
 * equals `table->down_type` in 0-ULP mode, or `HY4_TENSOR_Q4_K` when
 * `HY4_STREAM_TRANSCODE_Q4K` (`--fast`) transcodes `Q6_K` -> `Q4_K` on upload. */
uint32_t hy4_gpu_stream_expert_cache_slot_down_type(
        const hy4_gpu_stream_expert_table *table);

/* O(1) host-side residency probe for cache-aware adaptive MoE routing: sets
 * `hit_out[i] = 1` if `expert_ids[i]` for `table` is currently resident in
 * the GPU expert cache (including any finished speculative prefetch for
 * `table->layer`), else `0`. Returns the number of hits. */
uint32_t hy4_gpu_stream_expert_cache_has_batch(
        const hy4_gpu_stream_expert_table *table,
        const int32_t                     *expert_ids,
        uint32_t                           n_ids,
        uint8_t                           *hit_out);

/* Marks expert IDs selected by the final prompt token of a batched prefill
 * layer so `HY4_PREFILL_PROTECT_PAGECACHE` keeps their OS page-cache pages
 * while reclaiming cold one-shot early-token expert pages. Pass n_keep=0 to
 * clear after `begin_selected_load`. */
void hy4_gpu_stream_expert_cache_set_prefill_keep_mask(
        const int32_t *keep_ids,
        uint32_t       n_keep);

/* ---------------------------------------------------------------------------
 * Dense projections, norms, activation.
 *
 * hy4_gpu_swiglu_clamped_tensor implements the EXACT formula confirmed in
 * docs/ARCHITECTURE.md S2.6 (ggml_compute_forward_swiglu_clamp_f32):
 * out[k] = silu(min(gate[k],limit)) * clamp(up[k],-limit,limit), i.e.
 * gate is clamped from ABOVE only, up is clamped on BOTH sides. Called
 * with limit=10.0 for routed experts (hy4_gpu_moe_routed_ffn_tensor);
 * NEVER called for the shared expert or the layer-0 dense FFN (those use
 * plain unclamped silu(gate)*up - a different, simpler code path, not
 * this function with limit=infinity).
 *
 * hy4_gpu_layer_norm_tensor (LayerNorm WITH bias) is distinct from
 * hy4_gpu_rms_norm_tensor (RMSNorm, no bias, no mean subtraction) - the
 * indexer's k_norm is the ONLY place in Hy4 that uses the former
 * (docs/ARCHITECTURE.md S2.5); every other norm in the model (attn_norm,
 * ffn_norm, attn_q_a_norm, attn_kv_a_norm, the HC rms_norms, output_norm)
 * is RMSNorm. Do not merge these into one function with an optional bias
 * parameter - they are different ops, not a parameterized variant.
 * --------------------------------------------------------------------------- */

int hy4_gpu_rms_norm_tensor(
        hy4_gpu_tensor       *out,
        const hy4_gpu_tensor *x,
        const hy4_gpu_tensor *weight,
        uint32_t              n_tokens,
        uint32_t              n_embd,
        float                 eps);

int hy4_gpu_layer_norm_tensor(
        hy4_gpu_tensor       *out,
        const hy4_gpu_tensor *x,
        const hy4_gpu_tensor *weight,
        const hy4_gpu_tensor *bias,
        uint32_t              n_tokens,
        uint32_t              n_embd,
        float                 eps);

int hy4_gpu_swiglu_clamped_tensor(
        hy4_gpu_tensor       *out,
        const hy4_gpu_tensor *gate,
        const hy4_gpu_tensor *up,
        uint32_t              n,
        float                 limit);

int hy4_gpu_swiglu_plain_tensor(
        hy4_gpu_tensor       *out,
        const hy4_gpu_tensor *gate,
        const hy4_gpu_tensor *up,
        uint32_t              n);

/* fp32 output head (enable_lm_head_fp32=true, docs/ARCHITECTURE.md table 1). */
int hy4_gpu_lm_head_fp32_tensor(
        hy4_gpu_tensor       *logits,          /* [n_tokens, n_vocab] f32 */
        const hy4_gpu_tensor *x,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              head_offset,
        uint32_t              n_tokens,
        uint32_t              n_embd,
        uint32_t              n_vocab);

int hy4_gpu_argmax_tensor(
        hy4_gpu_tensor       *out_idx,
        const hy4_gpu_tensor *logits,
        uint32_t              n_vocab);

#ifdef __cplusplus
}
#endif

#endif
