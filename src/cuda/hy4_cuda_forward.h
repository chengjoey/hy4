#ifndef HY4_CUDA_FORWARD_H
#define HY4_CUDA_FORWARD_H

#include "hy4_cpu.h"

#ifdef __cplusplus
extern "C" {
#endif

/* CUDA/CPU parity harness (the first real
 * kernel item). Runs the IDENTICAL single-token/no-KV-history/no-RoPE/
 * no-indexer data flow as hy4_cpu_forward_token() (see hy4_cpu.h's
 * module comment for the exact scope and the RoPE-cancellation proof),
 * but on the GPU, launching one CUDA kernel per hy4_cpu.c math step
 * (rms_norm, matvec/gemv, hc gates, per-head attention, swiglu, MoE
 * routing+FFN).
 *
 * Takes the SAME hy4_cpu_model (host F32 tensor pointers already
 * resolved from GGUF by hy4_cpu_model_load) so there is exactly one
 * loader/pointer-resolution path shared between the two backends - this
 * function only uploads what it needs to device memory for the one
 * token being forwarded (per-layer, freed again before the next layer -
 * see hy4_cuda_forward.cu's dev_arena), runs CUDA kernels mirroring
 * hy4_cpu.c's math function-for-function, and downloads the logits back.
 *
 * This is explicitly NOT the production hy4_gpu.h device contract
 * (expert streaming, MLA absorption-as-persistent-cache, multi-token
 * prefill/decode-with-history). It is a smaller, self-contained
 * correctness harness answering "does the GPU compute the same dense
 * math as the CPU reference" for one token - nothing about the real
 * engine's memory/streaming architecture. Uploading a layer's full
 * expert tensors (even just the n_expert_used selected ones) per call is
 * NOT how the real engine will work at Hy4's actual 256-expert/256GB+
 * scale; this only matters for the toy synthetic GGUF used here. See
 * later work for where the real hy4_gpu.h kernels get
 * built next, informed by whatever this harness's parity testing finds.
 *
 * Numerically close but NOT bit-exact vs hy4_cpu_forward_token(): the
 * attention head kernel and the various matvec kernels use tree
 * reductions across threads instead of CPU's serial left-to-right sum,
 * so floating-point rounding differs in the last few ULPs. Compare with
 * a relative tolerance (e.g. 1e-3 to 1e-4 relative, scaled by logit
 * magnitude), not ==. */
int hy4_cuda_forward_token(const hy4_cpu_model *m, int32_t token, uint32_t pos,
                           float *logits_out, uint32_t logits_cap,
                           uint32_t *n_vocab_out);

#ifdef __cplusplus
}
#endif

#endif
