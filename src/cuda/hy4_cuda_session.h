#ifndef HY4_CUDA_SESSION_H
#define HY4_CUDA_SESSION_H

#include "hy4_cpu.h"

#ifdef __cplusplus
extern "C" {
#endif

/* hy4_cuda_session.cu - multi-token sequential CUDA decode session,
 * mirroring hy4_cpu_session.c's EXACT scope (real RoPE, a real growing
 * per-layer KV cache, the real DSA indexer with full/shared layer
 * scheduling - see hy4_cpu.h's module comment for the full statement),
 * just executed as CUDA kernels against device-resident weights/caches
 * instead of hy4_cpu_session.c's scalar C.
 *
 * Like hy4_cuda_forward.h's single-token harness, this is explicitly
 * NOT hy4_gpu.h's production device contract (expert streaming is opt-in
 * via `stream_routed_experts`; prefill batches tokens by sharing one
 * uploaded layer, NOT by batched GEMM kernels or multiple CUDA streams).
 * It exists to validate that the REAL multi-token math (RoPE, KV cache,
 * DSA top-k) works correctly on actual CUDA kernels, by parity-testing
 * against hy4_cpu_session.c position-by-position - nothing about the real
 * engine's streaming architecture beyond the expert cache is exercised.
 *
 * Numerically close but NOT bit-exact vs hy4_cpu_session.c, for the same
 * reasons as hy4_cuda_forward.h (tree-reduction vs serial-sum rounding,
 * plus RoPE/indexer floating-point operation ordering differences).
 * Compare with a relative tolerance, not ==. */
typedef struct hy4_cuda_session hy4_cuda_session;

/* Opens a session: uploads only the small GLOBAL tensors
 * (output/output_norm/hc_head_*) to device memory ONCE (long-lived
 * arena) and allocates device-resident KV/indexer caches sized for
 * `max_pos` positions. Per-layer tensors are NOT uploaded here any more
 * (the per-layer VRAM-window rewrite, 2026-11-07 -
 * see hy4_cuda_session.cu's module header comment): at real Hy4 scale,
 * uploading all layers up front would need ~96 GiB of VRAM the T4's
 * ~14.6 GiB does not have (confirmed by direct test - this call used to
 * fail outright against the real downloaded GGUF before this rewrite).
 * hy4_cuda_session_decode's layer loop instead uploads exactly one
 * layer's non-routed tensors at a time, right before using them, and
 * frees them before moving to the next layer - mirrors
 * hy4_cpu_resolve_layer/hy4_cpu_release_layer's lifetime, just on the
 * GPU. Does NOT take ownership of `m` (same contract as
 * hy4_cpu_session_open). Returns NULL on any CUDA allocation failure.
 *
 * `stream_routed_experts`: when true (the "wire
 * the streaming cache into a real MoE kernel" item), every non-dense
 * layer's three big routed-expert tensors (ffn_gate_exps/ffn_up_exps/
 * ffn_down_exps - for a real Hy4 layer, 256 experts' worth) are NOT
 * bulk-uploaded at session-open time at all; instead each decode()
 * call fetches only that token's n_expert_used selected experts
 * through hy4_gpu_stream_expert_cache_* (hy4_cuda_stream.cu),
 * pread()-ing them from the GGUF file directly. The caller MUST have
 * already called hy4_gpu_set_model_fd(m->gguf.fd) and
 * hy4_gpu_set_streaming_expert_cache_budget(budget) (budget >=
 * n_expert_used) before this call when stream_routed_experts is true -
 * this function does not call either itself, since the budget is a
 * deployment-tuning decision this module should not make silently.
 * When false (the harness's original behavior, still the default for
 * every existing caller), every expert is bulk-uploaded once up front
 * exactly as before - unaffected by this parameter.
 *
 * No default value on this parameter (unlike a typical C++ API) - this
 * header is included from hy4.c, a plain C translation unit, where a
 * C++ default argument would not compile; every caller must pass it
 * explicitly. */
hy4_cuda_session *hy4_cuda_session_open(const hy4_cpu_model *m, uint32_t max_pos,
                                        bool stream_routed_experts);
void hy4_cuda_session_free(hy4_cuda_session *s);

/* Decodes exactly one token at the session's current position (same
 * sequential-only contract as hy4_cpu_session_decode - starts at 0,
 * advances by 1 per successful call). Returns 0 on success, -1 if token
 * is out of vocab range or the session has reached `max_pos`. */
int hy4_cuda_session_decode(hy4_cuda_session *s, int32_t token,
                            float *logits_out, uint32_t logits_cap, uint32_t *n_vocab_out);

/* Batched prompt prefill. Consumes `n` tokens in ONE call and
 * returns ONLY THE LAST TOKEN's logits (all a generation loop needs to
 * sample the next token). Advances the session position by `n`.
 *
 * Equivalence: mathematically identical to calling
 * hy4_cuda_session_decode(s, tokens[i], ...) for i = 0..n-1, because the
 * loop is merely inverted to LAYER-OUTER / TOKEN-INNER: each layer's
 * non-routed weights are dequantized + uploaded exactly once for the
 * whole prompt, while tokens still run in ascending order inside that
 * layer so causal KV/indexer visibility is preserved. Every (layer,
 * token) step uses the SAME decode_one_layer math with its own
 * hc_streams buffer, its own DSA top-k slot and pos = base+i. This is
 * what turns a 22-token chat prompt from ~22 forwards into one weight
 * pass; at real Hy4 scale a single forward costs ~6 minutes on the T4.
 *
 * Returns 0 on success, -1 on an out-of-range token, insufficient
 * max_pos headroom, or any CUDA failure. Prefetch look-ahead is
 * disabled inside this path (see hy4_cuda_session.cu's comment). */
int hy4_cuda_session_prefill(hy4_cuda_session *s, const int32_t *tokens, uint32_t n,
                             float *logits_out, uint32_t logits_cap, uint32_t *n_vocab_out);

/* Multi-token batched verification (for speculative decoding): identical to
 * hy4_cuda_session_prefill, except it computes and copies logits for EVERY
 * token i = 0..n-1 into logits_all_out + (size_t)i * logits_stride. */
int hy4_cuda_session_prefill_all(hy4_cuda_session *s, const int32_t *tokens, uint32_t n,
                                 float *logits_all_out, uint32_t logits_stride,
                                 uint32_t *n_vocab_out);

uint32_t hy4_cuda_session_pos(const hy4_cuda_session *s);

/* cross-request KV reuse primitives. These are PURE MEMORY
 * operations on the three persistent caches (kv_cmpr / k_pe / indexer_k)
 * plus `pos`; they never run a kernel, never recompute RoPE or the DSA
 * top-k (layer 0 is a full indexer layer, so every token's forward
 * recomputes its own top-k), and never touch weights or sampling.
 *
 * Host snapshot layout produced by export_kv / consumed by import_kv:
 *   for c in {kv_cmpr, k_pe, indexer_k}:
 *     for il in 0..n_layer-1:
 *       n_pos * dim[c] consecutive floats (position-major, dim-minor)
 * i.e. exactly `hy4_cuda_session_kv_bytes(s, n_pos)` bytes. The CPU
 * backend uses the IDENTICAL layout, so a snapshot is backend-agnostic.
 *
 * All functions validate `n_pos <= source pos` / `<= destination max_pos`
 * and the byte count BEFORE copying; on failure they return -1 and leave
 * the destination unchanged (no partial pos update). */
uint32_t hy4_cuda_session_max_pos(const hy4_cuda_session *s);
uint64_t hy4_cuda_session_kv_bytes(const hy4_cuda_session *s, uint32_t n_pos);
int hy4_cuda_session_copy_prefix(hy4_cuda_session *dst,
                                 const hy4_cuda_session *src, uint32_t n_pos);
int hy4_cuda_session_export_kv(const hy4_cuda_session *s, uint32_t n_pos,
                               void *host, uint64_t cap, uint64_t *needed);
int hy4_cuda_session_import_kv(hy4_cuda_session *s, uint32_t n_pos,
                               const void *host, uint64_t bytes);
void hy4_cuda_session_set_pos(hy4_cuda_session *s, uint32_t pos);

#ifdef __cplusplus
}
#endif

#endif
