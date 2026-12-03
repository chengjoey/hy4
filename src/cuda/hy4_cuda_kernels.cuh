/* hy4_cuda_kernels.cuh - shared CUDA kernels/host-wrappers for the
 * correctness-harness family (hy4_cuda_forward.cu's single-token path
 * AND hy4_cuda_session.cu's multi-token path). Factored out of
 * hy4_cuda_forward.cu so a correction to one GEMV/RMSNorm/SwiGLU/HC/MoE
 * kernel applies to both harnesses instead of risking two copies
 * drifting apart - the same motivation as hy4_cpu_math.h on the CPU
 * side. This is a header-with-bodies (like hy4_cpu_math.h), included
 * by exactly the two .cu files above; every symbol is `static` so
 * including it twice in the same link unit set is safe.
 *
 * Kernel design mirrors ds4_cuda.cu's established patterns (one block
 * per output row with a 256-thread tree reduction for GEMV/RMSNorm -
 * see ds4_cuda.cu:5655 matmul_f32_kernel and ds4_cuda.cu:7239
 * rms_norm_plain_kernel), not reinvented from scratch. */

#ifndef HY4_CUDA_KERNELS_CUH
#define HY4_CUDA_KERNELS_CUH

#include "hy4_cpu.h" /* hy4_cpu_model / hy4_cpu_layer, referenced by the layer-upload helpers below */
#include "hy4_dequant.h" /* hy4_dequant_tensor, used by hy4_fwd_upload_layer's upload_routed_experts=true path */
#include "hy4_gpu.h" /* hy4_gpu_stream_expert_* contract, used by hy4_fwd_moe_ffn_streamed below */
#include "hy4_cuda_profile.h" /* read-only phase probes (default off) */
#include "hy4_cuda_dequant.cuh" /* device dequant for non-routed layer tensors */
#include "hy4_cuda_resident.h" /* cross-step weight residency (default off) */

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <unordered_map>
#include <vector>

#define HY4_CUDA_BLOCK 256

#define HY4_FWD_CHECK(call) \
    do { \
        cudaError_t _err = (call); \
        if (_err != cudaSuccess) { \
            fprintf(stderr, "hy4_cuda: CUDA error at %s:%d: %s\n", \
                    __FILE__, __LINE__, cudaGetErrorString(_err)); \
            return -1; \
        } \
    } while (0)

/* ---------------------------------------------------------------------------
 * Tiny device-memory arena: every tensor allocated/uploaded through it is
 * tracked and freed in one shot. hy4_cuda_forward.cu uses a fresh arena
 * per token (uploads+frees every call - a correctness harness, not the
 * real streaming engine); hy4_cuda_session.cu uses one LONG-LIVED arena
 * for the session's persistent layer weights/KV caches, plus a second
 * SHORT-LIVED arena per decode() call for that call's scratch tensors -
 * see hy4_cuda_session.cu for the split.
 * --------------------------------------------------------------------------- */

struct hy4_fwd_arena {
    std::vector<void *> ptrs;

    /* (MEASUREMENT ONLY). When `tracked` is non-zero each
     * cudaMalloc / cudaMemcpy gets its OWN flat profiler scope, so
     * upl_h2d can be split into allocation vs transfer. The caller turns
     * OFF its coarse upl_h2d scope in that mode (see
     * hy4_fwd_upload_tensor), so no cpu_ms is double-counted. Passing 0
     * (the default at every other call site) reproduces the exact non-routed-dequant phase
     * behaviour: one integer read and a branch that is never taken. */
    void *malloc_tracked(size_t bytes, int tracked) {
        void *dev = NULL;
        /* HY4_DEVPOOL=1: reuse a cached same-size block instead of a
         * fresh cudaMalloc (hy4_cuda_resident.h). Off: plain cudaMalloc. */
        if (tracked) {
            HY4_PROF_SCOPE(HY4_PROF_UPLOAD_MALLOC);
            dev = hy4_devpool_alloc(bytes);
        } else {
            dev = hy4_devpool_alloc(bytes);
        }
        return dev;
    }

    int memcpy_tracked(void *dev, const void *host, size_t bytes, int tracked) {
        if (tracked) {
            HY4_PROF_SCOPE(HY4_PROF_UPLOAD_MEMCPY);
            return cudaMemcpy(dev, host, bytes, cudaMemcpyHostToDevice) == cudaSuccess ? 0 : -1;
        }
        return cudaMemcpy(dev, host, bytes, cudaMemcpyHostToDevice) == cudaSuccess ? 0 : -1;
    }

    float *upload(const float *host, uint64_t n, int tracked = 0) {
        if (!host || n == 0) return NULL;
        void *dev = malloc_tracked(n * sizeof(float), tracked);
        if (!dev) return NULL;
        if (memcpy_tracked(dev, host, n * sizeof(float), tracked) != 0) {
            hy4_devpool_free(dev);
            return NULL;
        }
        ptrs.push_back(dev);
        return (float *)dev;
    }

    float *alloc(uint64_t n, int tracked = 0) {
        void *dev = malloc_tracked(n * sizeof(float), tracked);
        if (!dev) return NULL;
        ptrs.push_back(dev);
        return (float *)dev;
    }

    /* raw compressed bytes (NOT floats). Registered in the
     * same arena so the buffer stays alive until the layer is done: the
     * expand kernel is async on stream 0 and must still be able to read
     * d_raw after upload_raw() returns. */
    uint8_t *upload_raw(const void *host, uint64_t n_bytes, int tracked = 0) {
        if (!host || n_bytes == 0) return NULL;
        void *dev = malloc_tracked((size_t)n_bytes, tracked);
        if (!dev) return NULL;
        if (memcpy_tracked(dev, host, (size_t)n_bytes, tracked) != 0) {
            hy4_devpool_free(dev);
            return NULL;
        }
        ptrs.push_back(dev);
        return (uint8_t *)dev;
    }

    /* int32 counterpart of alloc() above - needed by
     * hy4_gpu_moe_router_tensor's selected_ids output (hy4_cuda_kernels.cuh). */
    int32_t *alloc_i32(uint64_t n) {
        void *dev = hy4_devpool_alloc(n * sizeof(int32_t));
        if (!dev) return NULL;
        ptrs.push_back(dev);
        return (int32_t *)dev;
    }

    /* hand ONE device buffer's ownership out of this arena.
     * hy4_fwd_upload_tensor() uses this when the static admission plan
     * selects a tensor for cross-step residency: without the detach
     * per-layer arena's free_all() (which runs right after this layer's
     * math) would cudaFree a buffer the NEXT decode step still reads.
     * cudaMalloc addresses are unique while all buffers are live, so the
     * first match is the only match. Returns 1 on success. */
    int detach(void *p) {
        if (!p) return 0;
        for (size_t i = 0; i < ptrs.size(); i++) {
            if (ptrs[i] == p) {
                ptrs[i] = ptrs.back();
                ptrs.pop_back();
                /* New owner (residency registry) cudaFree's it later. */
                hy4_devpool_forget(p);
                return 1;
            }
        }
        return 0;
    }

    void free_all() {
        for (size_t i = 0; i < ptrs.size(); i++) hy4_devpool_free(ptrs[i]);
        ptrs.clear();
    }
};

/* ---------------------------------------------------------------------------
 * Block reduction helper: sums `val` across all threads in the block,
 * result valid in every thread after the call. `buf` must point to at
 * least blockDim.x floats of shared memory.
 * --------------------------------------------------------------------------- */
__device__ static float hy4_block_reduce_sum(float val, float *buf) {
    buf[threadIdx.x] = val;
    __syncthreads();
    for (uint32_t stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) buf[threadIdx.x] += buf[threadIdx.x + stride];
        __syncthreads();
    }
    float result = buf[0];
    __syncthreads();
    return result;
}

static __device__ float hy4_sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }
static __device__ float hy4_siluf(float x) { return x * hy4_sigmoidf(x); }

/* ---- GEMV: out[j] = sum_i in[i] * w[j*n_in + i], one block per output row.
 * Matches hy4_cpu_math.h's hy4_matvec() convention exactly (GGUF weight
 * dims [n_in, n_out]). `batch_offset` selects a byte-offset slice of a
 * 3D [n_in, n_out, n_batch] tensor (mirrors hy4_matvec_batched()); pass
 * 0 for a plain 2D weight. ---- */
__global__ static void hy4_gemv_kernel(float *out, const float *in, const float *w,
                                        uint32_t n_in, uint32_t n_out, uint64_t batch_offset) {
    uint32_t j = blockIdx.x;
    if (j >= n_out) return;
    const float *row = w + batch_offset + (uint64_t)j * n_in;
    float sum = 0.0f;
    for (uint32_t i = threadIdx.x; i < n_in; i += blockDim.x) sum += in[i] * row[i];
    __shared__ float buf[HY4_CUDA_BLOCK];
    float total = hy4_block_reduce_sum(sum, buf);
    if (threadIdx.x == 0) out[j] = total;
}

static int hy4_fwd_gemv(float *out, const float *in, const float *w,
                         uint32_t n_in, uint32_t n_out, uint64_t batch_offset) {
    hy4_gemv_kernel<<<n_out, HY4_CUDA_BLOCK>>>(out, in, w, n_in, n_out, batch_offset);
    HY4_FWD_CHECK(cudaGetLastError());
    return 0;
}

/* ---- RMSNorm: single row, one block, stride-loop over n. `weight` may
 * be NULL for the iHC module's unweighted RMSNorm (hy4_cpu.c's
 * hc_pre/hc_head). ---- */
__global__ static void hy4_rms_norm_kernel(float *out, const float *in, const float *weight,
                                            uint32_t n, float eps) {
    float sum = 0.0f;
    for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) { float v = in[i]; sum += v * v; }
    __shared__ float buf[HY4_CUDA_BLOCK];
    float total = hy4_block_reduce_sum(sum, buf);
    float scale = rsqrtf(total / (float)n + eps);
    for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
        out[i] = weight ? in[i] * scale * weight[i] : in[i] * scale;
    }
}

static int hy4_fwd_rms_norm(float *out, const float *in, const float *weight, uint32_t n, float eps) {
    hy4_rms_norm_kernel<<<1, HY4_CUDA_BLOCK>>>(out, in, weight, n, eps);
    HY4_FWD_CHECK(cudaGetLastError());
    return 0;
}

/* ---- Batched RMSNorm: `n_rows` contiguous rows of width `n`. ---- */
__global__ static void hy4_rms_norm_batched_kernel(float *out, const float *in, const float *weight,
                                                   uint32_t n, float eps) {
    const uint32_t r = blockIdx.x;
    const float *in_r = in + (uint64_t)r * n;
    float *out_r = out + (uint64_t)r * n;
    float sum = 0.0f;
    for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) { float v = in_r[i]; sum += v * v; }
    __shared__ float buf[HY4_CUDA_BLOCK];
    float total = hy4_block_reduce_sum(sum, buf);
    float scale = rsqrtf(total / (float)n + eps);
    for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
        out_r[i] = weight ? in_r[i] * scale * weight[i] : in_r[i] * scale;
    }
}

static int hy4_fwd_rms_norm_batched(float *out, const float *in, const float *weight,
                                    uint32_t n_rows, uint32_t n, float eps) {
    if (n_rows == 0) return 0;
    if (n_rows == 1) return hy4_fwd_rms_norm(out, in, weight, n, eps);
    hy4_rms_norm_batched_kernel<<<n_rows, HY4_CUDA_BLOCK>>>(out, in, weight, n, eps);
    HY4_FWD_CHECK(cudaGetLastError());
    return 0;
}

/* ---- In-place scalar multiply: x[i] *= scale (0-ULP IEEE multiply). ---- */
__global__ static void hy4_scale_inplace_kernel(float *x, float scale, uint32_t n) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = __fmul_rn(x[i], scale);
}

static int hy4_fwd_scale_inplace(float *x, float scale, uint32_t n) {
    if (n == 0) return 0;
    uint32_t blocks = (n + HY4_CUDA_BLOCK - 1) / HY4_CUDA_BLOCK;
    hy4_scale_inplace_kernel<<<blocks, HY4_CUDA_BLOCK>>>(x, scale, n);
    HY4_FWD_CHECK(cudaGetLastError());
    return 0;
}

/* ---- Batched RoPE over `n_tok` tokens x `n_heads` heads:
 * token `t` is at `x + t * tok_stride`, head `h` at `h * head_stride + rope_off`,
 * position `base_pos + t`. Identical consecutive-pair rotation per head. ---- */
__global__ static void hy4_rope_batched_kernel(float *x, uint64_t tok_stride, uint32_t head_stride,
                                               uint32_t rope_off, uint32_t n_rot,
                                               uint32_t base_pos, float freq_base, bool neox) {
    if (threadIdx.x != 0) return;
    const uint32_t h = blockIdx.x;
    const uint32_t t = blockIdx.y;
    float *xh = x + (uint64_t)t * tok_stride + (uint64_t)h * head_stride + rope_off;
    float theta_scale = powf(freq_base, -2.0f / (float)n_rot);
    float theta = (float)(base_pos + t);
    if (neox) {
        const uint32_t half = n_rot >> 1;
        for (uint32_t ic = 0; ic < half; ic++) {
            float cos_theta = cosf(theta);
            float sin_theta = sinf(theta);
            float x0 = xh[ic];
            float x1 = xh[half + ic];
            xh[ic]        = x0 * cos_theta - x1 * sin_theta;
            xh[half + ic] = x0 * sin_theta + x1 * cos_theta;
            theta *= theta_scale;
        }
        return;
    }
    for (uint32_t i0 = 0; i0 < n_rot; i0 += 2) {
        float cos_theta = cosf(theta);
        float sin_theta = sinf(theta);
        float x0 = xh[i0];
        float x1 = xh[i0 + 1];
        xh[i0]     = x0 * cos_theta - x1 * sin_theta;
        xh[i0 + 1] = x0 * sin_theta + x1 * cos_theta;
        theta *= theta_scale;
    }
}

static int hy4_fwd_rope_batched(float *x, uint32_t n_tok, uint64_t tok_stride,
                                uint32_t n_heads, uint32_t head_stride,
                                uint32_t rope_off, uint32_t n_rot,
                                uint32_t base_pos, float freq_base, bool neox = false) {
    if (n_tok == 0 || n_heads == 0) return 0;
    dim3 grid(n_heads, n_tok);
    hy4_rope_batched_kernel<<<grid, 1>>>(x, tok_stride, head_stride, rope_off, n_rot, base_pos, freq_base, neox);
    HY4_FWD_CHECK(cudaGetLastError());
    return 0;
}

/* ---- Batched iHC collapse & post over `n_tok` tokens. ---- */
__global__ static void hy4_hc_collapse_batched_kernel(float *collapsed, const float *x, const float *gate,
                                                      uint32_t n_hc, uint32_t n_embd) {
    uint32_t e = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t t = blockIdx.y;
    if (e >= n_embd) return;
    const float *xt = x + (uint64_t)t * n_hc * n_embd;
    const float *gt = gate + (uint64_t)t * n_hc;
    float acc = 0.0f;
    for (uint32_t k = 0; k < n_hc; k++) acc += xt[(uint64_t)k * n_embd + e] * gt[k];
    collapsed[(uint64_t)t * n_embd + e] = acc;
}

static int hy4_fwd_hc_collapse_batched(float *collapsed, const float *x, const float *gate,
                                       uint32_t n_tok, uint32_t n_hc, uint32_t n_embd) {
    if (n_tok == 0) return 0;
    uint32_t bx = (n_embd + HY4_CUDA_BLOCK - 1) / HY4_CUDA_BLOCK;
    dim3 grid(bx, n_tok);
    hy4_hc_collapse_batched_kernel<<<grid, HY4_CUDA_BLOCK>>>(collapsed, x, gate, n_hc, n_embd);
    HY4_FWD_CHECK(cudaGetLastError());
    return 0;
}

__global__ static void hy4_hc_post_batched_kernel(float *streams_out, const float *cur, const float *residual,
                                                  const float *post_gate, uint32_t n_hc, uint32_t n_embd) {
    uint32_t k = blockIdx.x;
    uint32_t e = blockIdx.y * blockDim.x + threadIdx.x;
    uint32_t t = blockIdx.z;
    if (e >= n_embd) return;
    uint64_t idx = ((uint64_t)t * n_hc + k) * n_embd + e;
    streams_out[idx] = residual[idx] + cur[(uint64_t)t * n_embd + e] * post_gate[(uint64_t)t * n_hc + k];
}

static int hy4_fwd_hc_post_batched(float *streams_out, const float *cur, const float *residual,
                                   const float *post_gate, uint32_t n_tok, uint32_t n_hc, uint32_t n_embd) {
    if (n_tok == 0) return 0;
    uint32_t by = (n_embd + HY4_CUDA_BLOCK - 1) / HY4_CUDA_BLOCK;
    dim3 grid(n_hc, by, n_tok);
    hy4_hc_post_batched_kernel<<<grid, HY4_CUDA_BLOCK>>>(streams_out, cur, residual, post_gate, n_hc, n_embd);
    HY4_FWD_CHECK(cudaGetLastError());
    return 0;
}

/* ---- Deterministic sequential MoE weighted sum over E<=64 routed experts:
 * reproduces `out = 0; for j in 0..n_used-1: out += weights[j] * exp_out[j]`
 * in exact j=0..n_used-1 floating-point addition order (0-ULP vs 8 axpy launches). ---- */
struct hy4_moe_weights64 { float w[64]; };

__global__ static void hy4_moe_weighted_sum_kernel(float *__restrict__ out,
                                                   const float *__restrict__ exp_out_all,
                                                   hy4_moe_weights64 weights,
                                                   uint32_t n_used, uint32_t n_embd) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_embd) return;
    float acc = 0.0f;
    for (uint32_t j = 0; j < n_used; j++) {
        acc += weights.w[j] * exp_out_all[(uint64_t)j * n_embd + i];
    }
    out[i] = acc;
}

static int hy4_fwd_moe_weighted_sum(float *out, const float *exp_out_all,
                                    const float *weights_host, uint32_t n_used, uint32_t n_embd) {
    if (n_used > 64) return -1;
    hy4_moe_weights64 wb;
    for (uint32_t j = 0; j < n_used; j++) wb.w[j] = weights_host[j];
    uint32_t blocks = (n_embd + HY4_CUDA_BLOCK - 1) / HY4_CUDA_BLOCK;
    hy4_moe_weighted_sum_kernel<<<blocks, HY4_CUDA_BLOCK>>>(out, exp_out_all, wb, n_used, n_embd);
    HY4_FWD_CHECK(cudaGetLastError());
    return 0;
}

/* ---- LayerNorm WITH bias (hy4_cpu_math.h's hy4_layer_norm) - the ONLY
 * place Hy4 uses this is the DSA indexer's k_norm (docs/ARCHITECTURE.md
 * S2.5); needed by hy4_cuda_session.cu's real indexer, not by the
 * single-token harness (which never implements the indexer at all). ---- */
__global__ static void hy4_layer_norm_kernel(float *out, const float *in, const float *weight,
                                              const float *bias, uint32_t n, float eps) {
    float sum = 0.0f;
    for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) sum += in[i];
    __shared__ float buf[HY4_CUDA_BLOCK];
    float total = hy4_block_reduce_sum(sum, buf);
    float mean = total / (float)n;

    float var_sum = 0.0f;
    for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) { float d = in[i] - mean; var_sum += d * d; }
    float var_total = hy4_block_reduce_sum(var_sum, buf);
    float scale = rsqrtf(var_total / (float)n + eps);

    for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
        out[i] = (in[i] - mean) * scale * weight[i] + bias[i];
    }
}

static int hy4_fwd_layer_norm(float *out, const float *in, const float *weight, const float *bias,
                               uint32_t n, float eps) {
    hy4_layer_norm_kernel<<<1, HY4_CUDA_BLOCK>>>(out, in, weight, bias, n, eps);
    HY4_FWD_CHECK(cudaGetLastError());
    return 0;
}

/* ---- Real RoPE, GGML_ROPE_TYPE_NORM convention (same formula as
 * hy4_cpu_math.h's hy4_rope_apply - consecutive-pair rotation, NOT
 * NEOX half-split; see that function's comment for the ground-truth
 * citation). Single-threaded (n_rot is tiny - 64 for Hy4's main Q/K
 * path, even smaller for the indexer) but launched as its own kernel
 * so it can operate in-place on a device tensor without a host
 * round-trip. Needed by hy4_cuda_session.cu only - the single-token
 * harness skips RoPE entirely (see hy4_cuda_forward.cu's header). ---- */
__global__ static void hy4_rope_kernel(float *x, uint32_t offset, uint32_t n_rot, uint32_t pos,
                                       float freq_base, bool neox) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return; /* single-thread kernel, see comment above */
    float theta_scale = powf(freq_base, -2.0f / (float)n_rot);
    float theta = (float)pos;
    if (neox) {
        const uint32_t half = n_rot >> 1;
        for (uint32_t ic = 0; ic < half; ic++) {
            float cos_theta = cosf(theta);
            float sin_theta = sinf(theta);
            float x0 = x[offset + ic];
            float x1 = x[offset + half + ic];
            x[offset + ic]        = x0 * cos_theta - x1 * sin_theta;
            x[offset + half + ic] = x0 * sin_theta + x1 * cos_theta;
            theta *= theta_scale;
        }
        return;
    }
    for (uint32_t i0 = 0; i0 < n_rot; i0 += 2) {
        float cos_theta = cosf(theta);
        float sin_theta = sinf(theta);
        float x0 = x[offset + i0];
        float x1 = x[offset + i0 + 1];
        x[offset + i0]     = x0 * cos_theta - x1 * sin_theta;
        x[offset + i0 + 1] = x0 * sin_theta + x1 * cos_theta;
        theta *= theta_scale;
    }
}

static int hy4_fwd_rope(float *x, uint32_t offset, uint32_t n_rot, uint32_t pos,
                        float freq_base, bool neox = false) {
    hy4_rope_kernel<<<1, 1>>>(x, offset, n_rot, pos, freq_base, neox);
    HY4_FWD_CHECK(cudaGetLastError());
    return 0;
}

/* ---- iHC collapse: collapsed[e] = sum_k x[k*n_embd+e] * gate[k]. ---- */
__global__ static void hy4_hc_collapse_kernel(float *collapsed, const float *x, const float *gate,
                                               uint32_t n_hc, uint32_t n_embd) {
    uint32_t e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n_embd) return;
    float acc = 0.0f;
    for (uint32_t k = 0; k < n_hc; k++) acc += x[(uint64_t)k * n_embd + e] * gate[k];
    collapsed[e] = acc;
}

static int hy4_fwd_hc_collapse(float *collapsed, const float *x, const float *gate,
                                uint32_t n_hc, uint32_t n_embd) {
    uint32_t blocks = (n_embd + HY4_CUDA_BLOCK - 1) / HY4_CUDA_BLOCK;
    hy4_hc_collapse_kernel<<<blocks, HY4_CUDA_BLOCK>>>(collapsed, x, gate, n_hc, n_embd);
    HY4_FWD_CHECK(cudaGetLastError());
    return 0;
}

/* ---- iHC re-expand: streams_out[k*n_embd+e] = residual[k*n_embd+e] +
 * cur[e]*post_gate[k]. ---- */
__global__ static void hy4_hc_post_kernel(float *streams_out, const float *cur, const float *residual,
                                           const float *post_gate, uint32_t n_embd) {
    uint32_t k = blockIdx.x;
    uint32_t e = blockIdx.y * blockDim.x + threadIdx.x;
    if (e >= n_embd) return;
    uint64_t idx = (uint64_t)k * n_embd + e;
    streams_out[idx] = residual[idx] + cur[e] * post_gate[k];
}

static int hy4_fwd_hc_post(float *streams_out, const float *cur, const float *residual,
                            const float *post_gate, uint32_t n_hc, uint32_t n_embd) {
    uint32_t by = (n_embd + HY4_CUDA_BLOCK - 1) / HY4_CUDA_BLOCK;
    dim3 grid(n_hc, by);
    hy4_hc_post_kernel<<<grid, HY4_CUDA_BLOCK>>>(streams_out, cur, residual, post_gate, n_embd);
    HY4_FWD_CHECK(cudaGetLastError());
    return 0;
}

/* ---- Gated-MLA elementwise gate: x[i] *= sigmoid(gate[i]). ---- */
__global__ static void hy4_sigmoid_mul_kernel(float *x, const float *gate, uint32_t n) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    x[i] = x[i] * hy4_sigmoidf(gate[i]);
}

static int hy4_fwd_sigmoid_mul(float *x, const float *gate, uint32_t n) {
    uint32_t blocks = (n + HY4_CUDA_BLOCK - 1) / HY4_CUDA_BLOCK;
    hy4_sigmoid_mul_kernel<<<blocks, HY4_CUDA_BLOCK>>>(x, gate, n);
    HY4_FWD_CHECK(cudaGetLastError());
    return 0;
}

/* ---- SwiGLU, plain and clamped (docs/ARCHITECTURE.md S2.6's exact
 * clamp formula: gate clamped from ABOVE only, up clamped on BOTH
 * sides, limit<=0 means unclamped). ---- */
__global__ static void hy4_swiglu_kernel(float *out, const float *gate, const float *up,
                                          uint32_t n, float limit) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = gate[i];
    float u = up[i];
    if (limit > 1e-6f) {
        if (g > limit) g = limit;
        u = u < -limit ? -limit : (u > limit ? limit : u);
    }
    out[i] = hy4_siluf(g) * u;
}

static int hy4_fwd_swiglu(float *out, const float *gate, const float *up, uint32_t n, float limit) {
    uint32_t blocks = (n + HY4_CUDA_BLOCK - 1) / HY4_CUDA_BLOCK;
    hy4_swiglu_kernel<<<blocks, HY4_CUDA_BLOCK>>>(out, gate, up, n, limit);
    HY4_FWD_CHECK(cudaGetLastError());
    return 0;
}

/* ---- out[i] += weight * add[i]. ---- */
__global__ static void hy4_axpy_kernel(float *out, const float *add, float weight, uint32_t n) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] += weight * add[i];
}

static int hy4_fwd_axpy(float *out, const float *add, float weight, uint32_t n) {
    uint32_t blocks = (n + HY4_CUDA_BLOCK - 1) / HY4_CUDA_BLOCK;
    hy4_axpy_kernel<<<blocks, HY4_CUDA_BLOCK>>>(out, add, weight, n);
    HY4_FWD_CHECK(cudaGetLastError());
    return 0;
}

__global__ static void hy4_add_kernel(float *out, const float *a, const float *b, uint32_t n) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = a[i] + b[i];
}

static int hy4_fwd_add(float *out, const float *a, const float *b, uint32_t n) {
    uint32_t blocks = (n + HY4_CUDA_BLOCK - 1) / HY4_CUDA_BLOCK;
    hy4_add_kernel<<<blocks, HY4_CUDA_BLOCK>>>(out, a, b, n);
    HY4_FWD_CHECK(cudaGetLastError());
    return 0;
}

/* ---------------------------------------------------------------------------
 * Per-head MLA attention. TWO variants:
 *
 *  - hy4_attn_head_kernel (single-token harness): single KV position,
 *    no real cache, used by hy4_cuda_forward.cu's n_kv==1 scope.
 *  - hy4_sess_attn_head_kernel (multi-token session): iterates a growing
 *    device-resident KV cache restricted to a caller-provided list of
 *    selected positions (the DSA indexer's top-k output, or literally
 *    "every position so far" when the caller has no sparse selection to
 *    apply), used by hy4_cuda_session.cu.
 *
 * Both fold the learnable per-head sink into softmax normalization
 * identically (docs/ARCHITECTURE.md S2.2). wk_b/wv_b are always the
 * FULL per-layer 3D tensors; the kernel itself computes each head's
 * batch offset from blockIdx.x (see the single-token kernel's comment
 * for the real bug this convention was hardened against: a pre-offset
 * pointer silently serves head 0's weights to every head).
 * --------------------------------------------------------------------------- */
__device__ __forceinline__ float hy4_mla_elem(const float *__restrict__ f32,
                                              const uint8_t *__restrict__ bf16,
                                              uint64_t idx) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 350
    if (bf16) {
        const uint16_t h = __ldg(reinterpret_cast<const uint16_t *>(bf16) + idx);
        return __uint_as_float(((uint32_t)h) << 16);
    }
    return __ldg(f32 + idx);
#else
    if (bf16) {
        const uint32_t bits = ((uint32_t)bf16[2 * idx] | ((uint32_t)bf16[2 * idx + 1] << 8)) << 16;
        return __uint_as_float(bits);
    }
    return f32[idx];
#endif
}

/* Coalesced 32x32 shared-memory tiled matvec y[0..rows-1] = W[rows, cols] * x[0..cols-1]
 * inside an attention head CTA (blockDim.x == 256): all 8 warps load 32 contiguous
 * columns along `c` per memory transaction (fixing the former stride-768B / stride-2048B
 * uncoalesced loads and supporting direct BF16 without F32 expansion), while Warp 0
 * accumulates `c = 0..cols-1` in exact sequential order (0-ULP bit-identical). */
__device__ __forceinline__ void hy4_mla_tiled_matvec(
        float *y, const float *x,
        const float *__restrict__ w_f32, const uint8_t *__restrict__ w_bf16,
        uint64_t head_base, uint32_t rows, uint32_t cols,
        float s_tile[32][33]) {
    const uint32_t tid = threadIdx.x;
    const uint32_t c_lane = tid & 31u;
    const uint32_t r_warp = tid >> 5;
    for (uint32_t r0 = 0; r0 < rows; r0 += 32u) {
        float acc = 0.0f;
        for (uint32_t c0 = 0; c0 < cols; c0 += 32u) {
            #pragma unroll
            for (uint32_t rr = 0; rr < 32u; rr += 8u) {
                const uint32_t r = rr + r_warp;
                float v = 0.0f;
                if (r0 + r < rows && c0 + c_lane < cols) {
                    v = hy4_mla_elem(w_f32, w_bf16,
                                     head_base + (uint64_t)(r0 + r) * cols + (c0 + c_lane));
                }
                s_tile[r][c_lane] = v;
            }
            __syncthreads();
            if (tid < 32u && r0 + tid < rows) {
                const uint32_t clim = (c0 + 32u <= cols) ? 32u : (cols - c0);
                for (uint32_t cc = 0; cc < clim; cc++) {
                    acc += x[c0 + cc] * s_tile[tid][cc];
                }
            }
            __syncthreads();
        }
        if (tid < 32u && r0 + tid < rows) {
            y[r0 + tid] = acc;
        }
    }
}

__global__ static void hy4_attn_head_kernel(
        float *attn_out, const float *q, const float *kv_cmpr, const float *k_pe,
        const float *__restrict__ wk_b_f32, const uint8_t *__restrict__ wk_b_bf16,
        const float *__restrict__ wv_b_f32, const uint8_t *__restrict__ wv_b_bf16,
        const float *sinks,
        uint32_t qk_head_dim, uint32_t qk_nope_dim, uint32_t qk_rope_dim,
        uint32_t n_kv_lora, uint32_t v_head_dim, float scale) {
    uint32_t h = blockIdx.x;
    extern __shared__ float smem[];
    __shared__ float s_tile[32][33];
    float *q_nope_absorbed = smem;
    float *attn_compressed = smem + n_kv_lora;
    float *reduce_buf = smem + 2 * n_kv_lora;

    const uint64_t wk_base = (uint64_t)h * qk_nope_dim * n_kv_lora;
    const uint64_t wv_base = (uint64_t)h * n_kv_lora * v_head_dim;

    const float *q_nope_h = q + (uint64_t)h * qk_head_dim;
    const float *q_pe_h = q + (uint64_t)h * qk_head_dim + qk_nope_dim;

    hy4_mla_tiled_matvec(q_nope_absorbed, q_nope_h, wk_b_f32, wk_b_bf16,
                         wk_base, n_kv_lora, qk_nope_dim, s_tile);
    __syncthreads();

    float partial = 0.0f;
    for (uint32_t j = threadIdx.x; j < n_kv_lora; j += blockDim.x) partial += q_nope_absorbed[j] * kv_cmpr[j];
    for (uint32_t i = threadIdx.x; i < qk_rope_dim; i += blockDim.x) partial += q_pe_h[i] * k_pe[i];
    float score = hy4_block_reduce_sum(partial, reduce_buf);

    __shared__ float weight_s;
    if (threadIdx.x == 0) {
        score *= scale;
        float sink = sinks[h];
        float mx = score > sink ? score : sink;
        float exp_score = expf(score - mx);
        float sum = exp_score + expf(sink - mx);
        weight_s = exp_score / sum;
    }
    __syncthreads();
    float weight = weight_s;

    for (uint32_t j = threadIdx.x; j < n_kv_lora; j += blockDim.x) attn_compressed[j] = weight * kv_cmpr[j];
    __syncthreads();

    float *out_h = attn_out + (uint64_t)h * v_head_dim;
    hy4_mla_tiled_matvec(out_h, attn_compressed, wv_b_f32, wv_b_bf16,
                         wv_base, v_head_dim, n_kv_lora, s_tile);
}

/* Multi-position variant: kv_cache/k_pe_cache are [max_pos][dim] device
 * arrays for ONE layer (caller passes the layer-th slice); selected[0..
 * n_selected) are position indices into that cache. */
__global__ static void hy4_sess_attn_head_kernel(
        float *attn_out, const float *q,
        const float *kv_cache, const float *k_pe_cache, /* [max_pos][dim], this layer's slice */
        const int32_t *selected, uint32_t n_selected,
        const float *__restrict__ wk_b_f32, const uint8_t *__restrict__ wk_b_bf16,
        const float *__restrict__ wv_b_f32, const uint8_t *__restrict__ wv_b_bf16,
        const float *sinks,
        uint32_t qk_head_dim, uint32_t qk_nope_dim, uint32_t qk_rope_dim,
        uint32_t n_kv_lora, uint32_t v_head_dim, float scale) {
    uint32_t h = blockIdx.x;
    extern __shared__ float smem[];
    __shared__ float s_tile[32][33];
    float *q_nope_absorbed = smem;                       /* [n_kv_lora] */
    float *scores = smem + n_kv_lora;                     /* [n_selected] */
    float *attn_compressed = smem + n_kv_lora + n_selected; /* [n_kv_lora] */

    const uint64_t wk_base = (uint64_t)h * qk_nope_dim * n_kv_lora;
    const uint64_t wv_base = (uint64_t)h * n_kv_lora * v_head_dim;

    const float *q_nope_h = q + (uint64_t)h * qk_head_dim;
    const float *q_pe_h = q + (uint64_t)h * qk_head_dim + qk_nope_dim;

    hy4_mla_tiled_matvec(q_nope_absorbed, q_nope_h, wk_b_f32, wk_b_bf16,
                         wk_base, n_kv_lora, qk_nope_dim, s_tile);
    __syncthreads();

    /* One thread per selected position computes that position's score. */
    for (uint32_t t = threadIdx.x; t < n_selected; t += blockDim.x) {
        int32_t pos = selected[t];
        const float *kv_j = kv_cache + (uint64_t)pos * n_kv_lora;
        const float *kpe_j = k_pe_cache + (uint64_t)pos * qk_rope_dim;
        float s = 0.0f;
        for (uint32_t i = 0; i < n_kv_lora; i++) s += q_nope_absorbed[i] * kv_j[i];
        for (uint32_t i = 0; i < qk_rope_dim; i++) s += q_pe_h[i] * kpe_j[i];
        scores[t] = s * scale;
    }
    __syncthreads();

    __shared__ float mx_s, sum_s;
    if (threadIdx.x == 0) {
        float sink = sinks[h];
        float mx = sink;
        for (uint32_t t = 0; t < n_selected; t++) if (scores[t] > mx) mx = scores[t];
        float sum = expf(sink - mx);
        for (uint32_t t = 0; t < n_selected; t++) sum += expf(scores[t] - mx);
        mx_s = mx;
        sum_s = sum;
    }
    __syncthreads();
    float mx = mx_s, sum = sum_s;

    for (uint32_t j = threadIdx.x; j < n_kv_lora; j += blockDim.x) attn_compressed[j] = 0.0f;
    __syncthreads();
    for (uint32_t t = 0; t < n_selected; t++) {
        int32_t pos = selected[t];
        float w = expf(scores[t] - mx) / sum;
        const float *kv_j = kv_cache + (uint64_t)pos * n_kv_lora;
        for (uint32_t j = threadIdx.x; j < n_kv_lora; j += blockDim.x) attn_compressed[j] += w * kv_j[j];
    }
    __syncthreads();

    float *out_h = attn_out + (uint64_t)h * v_head_dim;
    hy4_mla_tiled_matvec(out_h, attn_compressed, wv_b_f32, wv_b_bf16,
                         wv_base, v_head_dim, n_kv_lora, s_tile);
}

/* Device weight handle for GEMV/GEMM/MLA projections: holds either a compressed
 * RAW device buffer (consumed directly by hy4_cuda_dequant_gemv/gemm or the
 * BF16 MLA kernel with zero F32 intermediate VRAM/bandwidth) or an F32 device
 * buffer (F32 GGUF, host fallback, or HY4_FUSED_QGEMV=0 A/B baseline). */
struct hy4_dev_weight {
    const float   *f32;
    const uint8_t *raw;
    uint32_t       type;
};

static inline bool hy4_dev_weight_present(const hy4_dev_weight &w) {
    return w.f32 != NULL || w.raw != NULL;
}

static int hy4_fwd_attn(float *attn_out, const float *q, const float *kv_cmpr, const float *k_pe,
                        const hy4_dev_weight &wk_b, const hy4_dev_weight &wv_b, const float *sinks,
                        uint32_t n_head, uint32_t qk_head_dim, uint32_t qk_nope_dim, uint32_t qk_rope_dim,
                        uint32_t n_kv_lora, uint32_t v_head_dim, float scale) {
    const uint8_t *kb_bf16 = (wk_b.raw && wk_b.type == HY4_TENSOR_BF16) ? wk_b.raw : NULL;
    const uint8_t *vb_bf16 = (wv_b.raw && wv_b.type == HY4_TENSOR_BF16) ? wv_b.raw : NULL;
    const float *kb_f32 = kb_bf16 ? NULL : wk_b.f32;
    const float *vb_f32 = vb_bf16 ? NULL : wv_b.f32;
    if ((!kb_bf16 && !kb_f32) || (!vb_bf16 && !vb_f32)) return -1;
    size_t smem_bytes = (2 * (size_t)n_kv_lora + HY4_CUDA_BLOCK) * sizeof(float);
    hy4_attn_head_kernel<<<n_head, HY4_CUDA_BLOCK, smem_bytes>>>(
            attn_out, q, kv_cmpr, k_pe, kb_f32, kb_bf16, vb_f32, vb_bf16, sinks,
            qk_head_dim, qk_nope_dim, qk_rope_dim, n_kv_lora, v_head_dim, scale);
    HY4_FWD_CHECK(cudaGetLastError());
    return 0;
}

static int hy4_fwd_sess_attn(float *attn_out, const float *q,
                             const float *kv_cache, const float *k_pe_cache,
                             const int32_t *selected, uint32_t n_selected,
                             const hy4_dev_weight &wk_b, const hy4_dev_weight &wv_b, const float *sinks,
                             uint32_t n_head, uint32_t qk_head_dim, uint32_t qk_nope_dim, uint32_t qk_rope_dim,
                             uint32_t n_kv_lora, uint32_t v_head_dim, float scale) {
    const uint8_t *kb_bf16 = (wk_b.raw && wk_b.type == HY4_TENSOR_BF16) ? wk_b.raw : NULL;
    const uint8_t *vb_bf16 = (wv_b.raw && wv_b.type == HY4_TENSOR_BF16) ? wv_b.raw : NULL;
    const float *kb_f32 = kb_bf16 ? NULL : wk_b.f32;
    const float *vb_f32 = vb_bf16 ? NULL : wv_b.f32;
    if ((!kb_bf16 && !kb_f32) || (!vb_bf16 && !vb_f32)) return -1;
    size_t smem_bytes = (2 * (size_t)n_kv_lora + n_selected + HY4_CUDA_BLOCK) * sizeof(float);
    hy4_sess_attn_head_kernel<<<n_head, HY4_CUDA_BLOCK, smem_bytes>>>(
            attn_out, q, kv_cache, k_pe_cache, selected, n_selected,
            kb_f32, kb_bf16, vb_f32, vb_bf16, sinks,
            qk_head_dim, qk_nope_dim, qk_rope_dim, n_kv_lora, v_head_dim, scale);
    HY4_FWD_CHECK(cudaGetLastError());
    return 0;
}

/* ---------------------------------------------------------------------------
 * Per-layer device weight bundle + its loader, and the HC/MoE/dense-FFN
 * host orchestration built on the kernels above. Shared verbatim between
 * hy4_cuda_forward.cu (fresh arena, uploads every call) and
 * hy4_cuda_session.cu (long-lived arena, uploads once per layer at
 * session-open time) - the UPLOAD mechanism differs (per-call vs
 * once-ever) but the math and the struct shape do not, so this lives
 * here rather than being duplicated.
 * --------------------------------------------------------------------------- */

/* Resolves+uploads one GGUF tensor `t` to a device F32 buffer in one
 * step - the CUDA-side counterpart of hy4_cpu.c's resolve_tensor(),
 * needed because hy4_cpu_layer's fields are now hy4_gguf_tensor*
 * METADATA (the layer-by-layer lazy dequant
 * rewrite, 2026-11-07 - see hy4_cpu.h's hy4_cpu_layer module comment),
 * not plain `const float*` the way hy4_fwd_upload_layer used to read
 * them directly. `t == NULL` is a legitimate "optional tensor absent"
 * case (exp_probs_b, non-full-indexer-layer indexer tensors) and
 * returns 0 with `*out = NULL`, matching arena.upload(NULL, n)'s
 * existing convention; an actual dequant failure returns -1 (the
 * caller's HY4_FWD_CHECK-style early-return-on-error convention). An
 * already-F32 tensor is uploaded directly from the mmap with no extra
 * host buffer (mirrors hy4_gguf_tensor_f32's zero-copy fast path);
 * anything else is dequantized into a temporary host std::vector first
 * (freed automatically on return) and that is uploaded instead. */
static int hy4_fwd_upload_tensor(hy4_fwd_arena &arena, const hy4_cpu_model *m,
                                  const hy4_gguf_tensor *t, float **out) {
    if (!t) { *out = NULL; return 0; }

    /* opt-in raw-upload + device dequant. The profiling phase measured
     * 125.8 s (82.2% of a forward) in the host dequant below; the non-routed-dequant phase's
     * GGUF scan (a one-off scan of the tensor types) proved 819/822 of
     * those tensors are Q8_0 or IQ2_XS, both with device kernels here.
     * Q6_K (3 tensors, layer 0's dense FFN) and anything else without a
     * device kernel keeps the EXACT profiling phase host path - never guess a type.
     *
     * The eligibility check also verifies t->bytes against the 256-element
     * superblock geometry, so a future GGUF with a different layout can
     * never make expand() read past the uploaded raw buffer. */
    const int layer_dequant = hy4_cuda_dequant_layer_upload_enabled();
    /* split upl_h2d into malloc / memcpy when requested. With the
     * flag off this is 0 and the coarse upl_h2d scope below is active,
     * exactly as in the profiling phase / the non-routed-dequant phase. */
    const int h2d_split = hy4_profile_split_h2d_flag;
    int device_ok = 0;
    if (layer_dequant && t->type != HY4_TENSOR_F32) {
        const int bb = hy4_cuda_dequant_block_bytes(t->type);
        device_ok = (bb > 0 && t->bytes > 0 &&
                     t->elements % HY4_CUDA_DEQUANT_QK_K == 0 &&
                     t->bytes == (t->elements / HY4_CUDA_DEQUANT_QK_K) *
                                 (uint64_t)bb);
    }

    /* the residency FORM follows the upload form. A
     * device-dequant tensor keeps its COMPRESSED RAW bytes resident (the
     * expand kernel still runs every step into a fresh per-layer F32
     * buffer, so no arithmetic, launch order or accumulation changes); a
     * host-fallback / F32 tensor keeps its F32 buffer resident. Identity
     * is the hy4_gguf_tensor* itself, never abs_offset alone (the raw-loader phase lesson). */
    const int want_raw = device_ok ? 1 : 0;
    const int resident_on = hy4_resident_enabled();

    if (resident_on) {
        void *rdev = NULL;
        const int hit = hy4_resident_lookup((const void *)t, want_raw, &rdev);
        if (hit) {
            /* FLAT bookkeeping probe: it counts the hit and encloses NO
             * other profiler scope, so cpu_ms is never double-counted. */
            { HY4_PROF_SCOPE(HY4_PROF_RESIDENT_HIT); }
            if (!want_raw) {
                *out = (float *)rdev;   /* F32 resident: nothing to upload */
                return 0;
            }
            float *d_f32 = arena.alloc(t->elements, h2d_split);
            if (!d_f32) return -1;
            {
                HY4_PROF_SCOPE(HY4_PROF_UPLOAD_EXPAND);
                if (hy4_cuda_dequant_expand(t->type, (const uint8_t *)rdev,
                                            d_f32, t->elements, 0) != 0) {
                    fprintf(stderr, "hy4_cuda: layer dequant: expand failed "
                                    "(type %s, %llu elements)\n",
                            hy4_cuda_dequant_type_name(t->type),
                            (unsigned long long)t->elements);
                    return -1;
                }
            }
            *out = d_f32;
            return 0;
        }
    }

    /* Device buffer that MAY be handed to the registry after the upload:
     * d_raw for the device-dequant form, *out for the F32 form. */
    void *keep_dev = NULL;
    uint64_t keep_bytes = 0;

    /* HY4_PINNED_WEIGHTS=1: upload from a page-locked host copy of the
     * SAME bytes (see hy4_cuda_resident.h). Tensors the GPU-resident plan
     * keeps are uploaded once and never again, so they are not mirrored. */
    const int pin_on = hy4_pinned_enabled() &&
                       !(resident_on && hy4_resident_should_keep((const void *)t));

    if (t->type == HY4_TENSOR_F32) {
        /* zero-copy mmap -> H2D, no host dequant. */
        HY4_PROF_SCOPE_IF(HY4_PROF_UPLOAD_H2D, !h2d_split);
        const float *src = hy4_gguf_tensor_f32(&m->gguf, t);
        if (pin_on && src)
            src = (const float *)hy4_pinned_mirror_tensor((const void *)m, (const void *)t, src,
                                                          (uint64_t)t->elements * sizeof(float));
        void *pf = pin_on ? hy4_prefetch_take((const void *)t,
                                              (uint64_t)t->elements * sizeof(float)) : NULL;
        if (pf) { arena.ptrs.push_back(pf); *out = (float *)pf; }
        else *out = arena.upload(src, t->elements, h2d_split);
        keep_dev = *out;
        keep_bytes = (uint64_t)t->elements * sizeof(float);
    } else if (device_ok) {
        const void *raw = hy4_gguf_tensor_raw(&m->gguf, t);
        if (!raw) return -1;
        if (pin_on) raw = hy4_pinned_mirror_tensor((const void *)m, (const void *)t, raw, t->bytes);
        uint8_t *d_raw = NULL;
        float *d_f32 = NULL;
        {
            /* raw H2D + the SAME F32 device buffer the kernels see. */
            HY4_PROF_SCOPE_IF(HY4_PROF_UPLOAD_H2D, !h2d_split);
            void *pf = pin_on ? hy4_prefetch_take((const void *)t, t->bytes) : NULL;
            if (pf) { arena.ptrs.push_back(pf); d_raw = (uint8_t *)pf; }
            else d_raw = arena.upload_raw(raw, t->bytes, h2d_split);
            if (d_raw) d_f32 = arena.alloc(t->elements, h2d_split);
        }
        if (!d_raw || !d_f32) {
            fprintf(stderr, "hy4_cuda: layer dequant: raw upload/alloc failed "
                            "(type %s, %llu bytes)\n",
                    hy4_cuda_dequant_type_name(t->type),
                    (unsigned long long)t->bytes);
            return -1;
        }
        {
            /* FLAT (never nested with upl_h2d): async launch on stream 0.
             * Same-stream GEMVs below are ordered implicitly; d_raw stays
             * in the per-layer arena until layer_arena.free_all(). */
            HY4_PROF_SCOPE(HY4_PROF_UPLOAD_EXPAND);
            if (hy4_cuda_dequant_expand(t->type, d_raw, d_f32,
                                        t->elements, 0) != 0) {
                fprintf(stderr, "hy4_cuda: layer dequant: expand failed "
                                "(type %s, %llu elements)\n",
                        hy4_cuda_dequant_type_name(t->type),
                        (unsigned long long)t->elements);
                return -1;
            }
        }
        *out = d_f32;
        keep_dev = d_raw;
        keep_bytes = t->bytes;
        hy4_cuda_dequant_layer_upload_note(t->type, 1, t->bytes,
                                           (uint64_t)t->elements * sizeof(float));
    } else {
        std::vector<float> host;
        {
            /* host-side dequant + its F32 staging buffer. */
            HY4_PROF_SCOPE(HY4_PROF_UPLOAD_DEQUANT);
            host.resize(t->elements);
            if (hy4_dequant_tensor(&m->gguf, t, host.data()) != 0) {
                fprintf(stderr, "hy4_cuda: dequant failed uploading layer tensor\n");
                return -1;
            }
        }
        {
            HY4_PROF_SCOPE_IF(HY4_PROF_UPLOAD_H2D, !h2d_split);
            *out = arena.upload(host.data(), t->elements, h2d_split);
        }
        keep_dev = *out;
        keep_bytes = (uint64_t)t->elements * sizeof(float);
        if (layer_dequant)
            hy4_cuda_dequant_layer_upload_note(
                    t->type, 0, t->bytes,
                    (uint64_t)t->elements * sizeof(float));
    }
    if (!*out && t->elements != 0) return -1;

    /* on the FIRST visit, hand the uploaded buffer to the
     * registry if the static admission table selected this tensor.
     * detach() is MANDATORY: layer_arena.free_all() runs right after this
     * layer's math and would otherwise cudaFree a buffer the next decode
     * step still reads. If admit() refuses (outside the set / budget),
     * re-attach so the arena reclaims it - no leak either way. */
    if (resident_on && keep_dev && keep_bytes &&
        hy4_resident_should_keep((const void *)t)) {
        if (arena.detach(keep_dev)) {
            int took = 0;
            {
                HY4_PROF_SCOPE(HY4_PROF_RESIDENT_FILL);
                took = hy4_resident_admit((const void *)t, want_raw,
                                          keep_dev, keep_bytes);
            }
            if (took && hy4_resident_persists())
                hy4_tensor_drop_page_cache((const void *)m, (const void *)t);
            if (!took) arena.ptrs.push_back(keep_dev);
        }
    }
    return 0;
}

static int hy4_fwd_gemv_weight(float *out, const float *in, const hy4_dev_weight &w,
                               uint32_t n_in, uint32_t n_out) {
    if (w.raw) {
        if (hy4_cuda_dequant_gemv(w.type, out, in, w.raw, n_in, n_out, 0) != 0) {
            fprintf(stderr, "hy4_cuda: fused dequant gemv failed (type %s, %ux%u)\n",
                    hy4_cuda_dequant_type_name(w.type), n_in, n_out);
            return -1;
        }
        return 0;
    }
    return hy4_fwd_gemv(out, in, w.f32, n_in, n_out, 0);
}

static int hy4_fwd_gemm_weight_ptrs(float *const *out_ptrs, const float *const *in_ptrs,
                                    const hy4_dev_weight &w, uint32_t n_in, uint32_t n_out,
                                    uint32_t n_tok) {
    if (n_tok == 0) return 0;
    if (w.raw) {
        if (hy4_cuda_dequant_gemm_ptrs(w.type, out_ptrs, in_ptrs, w.raw,
                                       n_in, n_out, n_tok, 0) != 0) {
            fprintf(stderr, "hy4_cuda: fused dequant gemm failed (type %s, %ux%ux%u)\n",
                    hy4_cuda_dequant_type_name(w.type), n_in, n_out, n_tok);
            return -1;
        }
        return 0;
    }
    if (hy4_cuda_fused_qgemv_enabled() && w.f32) {
        if (hy4_cuda_dequant_gemm_ptrs(HY4_TENSOR_F32, out_ptrs, in_ptrs,
                                       (const uint8_t *)w.f32, n_in, n_out, n_tok, 0) != 0) {
            return -1;
        }
        return 0;
    }
    for (uint32_t m = 0; m < n_tok; m++) {
        if (hy4_fwd_gemv(out_ptrs[m], in_ptrs[m], w.f32, n_in, n_out, 0) != 0) return -1;
    }
    return 0;
}

static int hy4_fwd_gemm_weight_strided(float *out, uint64_t out_stride,
                                       const float *in, uint64_t in_stride,
                                       const hy4_dev_weight &w,
                                       uint32_t n_in, uint32_t n_out, uint32_t n_tok) {
    if (n_tok == 0) return 0;
    if (n_tok == 1) return hy4_fwd_gemv_weight(out, in, w, n_in, n_out);
    if (w.raw) {
        if (hy4_cuda_dequant_gemm_strided(w.type, out, out_stride, in, in_stride,
                                          w.raw, n_in, n_out, n_tok, 0) != 0) {
            fprintf(stderr, "hy4_cuda: fused dequant gemm_strided failed (type %s, %ux%ux%u)\n",
                    hy4_cuda_dequant_type_name(w.type), n_in, n_out, n_tok);
            return -1;
        }
        return 0;
    }
    if (hy4_cuda_fused_qgemv_enabled() && w.f32) {
        if (hy4_cuda_dequant_gemm_strided(HY4_TENSOR_F32, out, out_stride, in, in_stride,
                                          (const uint8_t *)w.f32, n_in, n_out, n_tok, 0) != 0) {
            return -1;
        }
        return 0;
    }
    for (uint32_t m = 0; m < n_tok; m++) {
        if (hy4_fwd_gemv(out + m * out_stride, in + m * in_stride, w.f32, n_in, n_out, 0) != 0) return -1;
    }
    return 0;
}

static int hy4_fwd_upload_weight(hy4_fwd_arena &arena, const hy4_cpu_model *m,
                                 const hy4_gguf_tensor *t, uint32_t n_in,
                                 hy4_dev_weight *out);

/* Upload helper for 3D MLA wk_b / wv_b: keeps BF16 raw on device (consumed
 * directly by hy4_mla_tiled_matvec with zero F32 expansion), and falls back to
 * hy4_fwd_upload_tensor (F32) for block-quantized preview weights (IQ2_XS). */
static int hy4_fwd_upload_mla_b(hy4_fwd_arena &arena, const hy4_cpu_model *m,
                                const hy4_gguf_tensor *t, hy4_dev_weight *out) {
    *out = hy4_dev_weight{NULL, NULL, 0};
    if (!t) return 0;
    if (t->type == HY4_TENSOR_BF16 && hy4_cuda_dequant_layer_upload_enabled() &&
        hy4_cuda_fused_qgemv_enabled() && t->elements > 0 &&
        t->elements % HY4_CUDA_DEQUANT_QK_K == 0 &&
        t->bytes == t->elements * 2ull) {
        return hy4_fwd_upload_weight(arena, m, t, HY4_CUDA_DEQUANT_QK_K, out);
    }
    float *f = NULL;
    if (hy4_fwd_upload_tensor(arena, m, t, &f) != 0) return -1;
    out->f32 = f;
    out->type = HY4_TENSOR_F32;
    return 0;
}

static int hy4_fwd_upload_weight(hy4_fwd_arena &arena, const hy4_cpu_model *m,
                                 const hy4_gguf_tensor *t, uint32_t n_in,
                                 hy4_dev_weight *out) {
    *out = hy4_dev_weight{NULL, NULL, 0};
    if (!t) return 0;

    const int layer_dequant = hy4_cuda_dequant_layer_upload_enabled();
    int fused_ok = 0;
    if (layer_dequant && t->type != HY4_TENSOR_F32 &&
        hy4_cuda_fused_qgemv_enabled() &&
        hy4_cuda_dequant_gemv_supported(t->type, n_in)) {
        const int bb = hy4_cuda_dequant_block_bytes(t->type);
        fused_ok = (bb > 0 && t->bytes > 0 &&
                    t->elements % HY4_CUDA_DEQUANT_QK_K == 0 &&
                    t->bytes == (t->elements / HY4_CUDA_DEQUANT_QK_K) * (uint64_t)bb);
    }

    /* When fused QGEMV is disabled or ineligible, execute the exact legacy
     * hy4_fwd_upload_tensor() path (raw H2D + expand, F32, or host fallback). */
    if (!fused_ok) {
        float *f = NULL;
        if (hy4_fwd_upload_tensor(arena, m, t, &f) != 0) return -1;
        out->f32 = f;
        out->type = HY4_TENSOR_F32;
        return 0;
    }

    const int h2d_split = hy4_profile_split_h2d_flag;
    const int resident_on = hy4_resident_enabled();
    if (resident_on) {
        void *rdev = NULL;
        if (hy4_resident_lookup((const void *)t, 1, &rdev)) {
            { HY4_PROF_SCOPE(HY4_PROF_RESIDENT_HIT); }
            out->raw = (const uint8_t *)rdev;
            out->type = t->type;
            return 0;
        }
    }

    const int pin_on = hy4_pinned_enabled() &&
                       !(resident_on && hy4_resident_should_keep((const void *)t));
    const void *raw = hy4_gguf_tensor_raw(&m->gguf, t);
    if (!raw) return -1;
    if (pin_on) raw = hy4_pinned_mirror_tensor((const void *)m, (const void *)t, raw, t->bytes);

    uint8_t *d_raw = NULL;
    {
        HY4_PROF_SCOPE_IF(HY4_PROF_UPLOAD_H2D, !h2d_split);
        void *pf = pin_on ? hy4_prefetch_take((const void *)t, t->bytes) : NULL;
        if (pf) { arena.ptrs.push_back(pf); d_raw = (uint8_t *)pf; }
        else d_raw = arena.upload_raw(raw, t->bytes, h2d_split);
    }
    if (!d_raw) {
        fprintf(stderr, "hy4_cuda: fused weight raw upload failed (type %s, %llu bytes)\n",
                hy4_cuda_dequant_type_name(t->type), (unsigned long long)t->bytes);
        return -1;
    }
    hy4_cuda_dequant_layer_upload_note(t->type, 1, t->bytes,
                                       (uint64_t)t->elements * sizeof(float));

    if (resident_on && hy4_resident_should_keep((const void *)t)) {
        if (arena.detach(d_raw)) {
            int took = 0;
            {
                HY4_PROF_SCOPE(HY4_PROF_RESIDENT_FILL);
                took = hy4_resident_admit((const void *)t, 1, d_raw, t->bytes);
            }
            if (took && hy4_resident_persists())
                hy4_tensor_drop_page_cache((const void *)m, (const void *)t);
            if (!took) arena.ptrs.push_back(d_raw);
        }
    }
    out->raw = d_raw;
    out->type = t->type;
    return 0;
}

/* Global session weight uploader (used for `output.weight` at session open):
 * checks cross-session global residency first so multi-turn chat sessions
 * reuse `output.weight` in VRAM without re-uploading 752 MiB per turn. */
static inline int hy4_fwd_upload_global_weight(hy4_fwd_arena &arena, const hy4_cpu_model *m,
                                        const hy4_gguf_tensor *t, uint32_t n_in,
                                        hy4_dev_weight *out) {
    *out = hy4_dev_weight{NULL, NULL, 0};
    if (!t) return -1;

    const int layer_dequant = hy4_cuda_dequant_layer_upload_enabled();
    int fused_ok = 0;
    if (layer_dequant && t->type != HY4_TENSOR_F32 &&
        hy4_cuda_fused_qgemv_enabled() &&
        hy4_cuda_dequant_gemv_supported(t->type, n_in)) {
        const int bb = hy4_cuda_dequant_block_bytes(t->type);
        fused_ok = (bb > 0 && t->bytes > 0 &&
                    t->elements % HY4_CUDA_DEQUANT_QK_K == 0 &&
                    t->bytes == (t->elements / HY4_CUDA_DEQUANT_QK_K) * (uint64_t)bb);
    }

    const int want_raw = fused_ok ? 1 : 0;
    void *gdev = NULL;
    if (hy4_resident_global_lookup((const void *)t, want_raw, &gdev)) {
        if (want_raw) { out->raw = (const uint8_t *)gdev; out->type = t->type; }
        else          { out->f32 = (const float *)gdev;   out->type = HY4_TENSOR_F32; }
        return 0;
    }

    if (!fused_ok) {
        float *f = NULL;
        if (hy4_fwd_upload_tensor(arena, m, t, &f) != 0) return -1;
        out->f32 = f;
        out->type = HY4_TENSOR_F32;
        if (f && hy4_resident_persists() && t->type == HY4_TENSOR_F32) {
            const uint64_t bytes = (uint64_t)t->elements * sizeof(float);
            if (arena.detach(f) && !hy4_resident_global_admit((const void *)t, 0, f, bytes))
                arena.ptrs.push_back(f);
        }
        return 0;
    }

    const void *raw = hy4_gguf_tensor_raw(&m->gguf, t);
    if (!raw) return -1;
    uint8_t *d_raw = arena.upload_raw(raw, t->bytes, 0);
    if (!d_raw) return -1;
    if (hy4_resident_persists() && arena.detach(d_raw)) {
        if (hy4_resident_global_admit((const void *)t, 1, d_raw, t->bytes)) {
            hy4_tensor_drop_page_cache((const void *)m, (const void *)t);
        } else {
            arena.ptrs.push_back(d_raw);
        }
    }
    out->raw = d_raw;
    out->type = t->type;
    return 0;
}
/* HY4_LAYER_PREFETCH: enqueue the async H2D of ONE tensor of the NEXT
 * layer, using exactly the source bytes hy4_fwd_upload_tensor() would
 * copy for it (pinned F32 or pinned raw). Tensors that take any other
 * path (GPU-resident hit/fill, host dequant, no pinned mirror) are
 * skipped and keep their synchronous upload. Never fails the forward. */
static void hy4_fwd_prefetch_tensor(const hy4_cpu_model *m, const hy4_gguf_tensor *t) {
    if (!t || t->elements == 0) return;
    if (hy4_resident_enabled()) {
        /* resident (or about to be admitted): uploaded once, never again */
        if (hy4_resident_should_keep((const void *)t)) return;
        if (hy4_resident_is_resident((const void *)t)) return;
    }
    if (t->type == HY4_TENSOR_F32) {
        const float *src = hy4_gguf_tensor_f32(&m->gguf, t);
        if (!src) return;
        const uint64_t bytes = (uint64_t)t->elements * sizeof(float);
        const void *pin = hy4_pinned_mirror_tensor((const void *)m, (const void *)t, src, bytes);
        if (pin != (const void *)src) hy4_prefetch_begin((const void *)t, pin, bytes);
        return;
    }
    if (!hy4_cuda_dequant_layer_upload_enabled()) return;
    const int bb = hy4_cuda_dequant_block_bytes(t->type);
    if (!(bb > 0 && t->bytes > 0 && t->elements % HY4_CUDA_DEQUANT_QK_K == 0 &&
          t->bytes == (t->elements / HY4_CUDA_DEQUANT_QK_K) * (uint64_t)bb)) return;
    const void *raw = hy4_gguf_tensor_raw(&m->gguf, t);
    if (!raw) return;
    const void *pin = hy4_pinned_mirror_tensor((const void *)m, (const void *)t, raw, t->bytes);
    if (pin != raw) hy4_prefetch_begin((const void *)t, pin, t->bytes);
}

/* Same tensor list, same order as hy4_fwd_upload_layer() (streamed mode:
 * routed experts are never bulk-uploaded). */
static void hy4_fwd_prefetch_layer(const hy4_cpu_model *m, const hy4_cpu_layer *L) {
    if (!hy4_prefetch_enabled() || !hy4_pinned_enabled() || !L) return;
    hy4_prefetch_fence();
    const hy4_gguf_tensor *ts[] = {
        L->attn_norm, L->attn_sinks, L->wq_a, L->wq_a_norm, L->wq_b,
        L->wkv_a_mqa, L->wkv_a_norm, L->wk_b, L->wv_b, L->wo, L->attn_gate,
        L->hc_attn_fn, L->hc_attn_base, L->hc_attn_scale,
        L->hc_ffn_fn, L->hc_ffn_base, L->hc_ffn_scale, L->ffn_norm,
        L->indexer_q_b, L->indexer_k, L->indexer_k_norm_w, L->indexer_k_norm_b,
        L->indexer_proj,
    };
    for (const hy4_gguf_tensor *t : ts) hy4_fwd_prefetch_tensor(m, t);
    if (L->is_dense) {
        hy4_fwd_prefetch_tensor(m, L->ffn_gate);
        hy4_fwd_prefetch_tensor(m, L->ffn_down);
        hy4_fwd_prefetch_tensor(m, L->ffn_up);
    } else {
        hy4_fwd_prefetch_tensor(m, L->ffn_gate_inp);
        hy4_fwd_prefetch_tensor(m, L->exp_probs_b);
        hy4_fwd_prefetch_tensor(m, L->ffn_gate_shexp);
        hy4_fwd_prefetch_tensor(m, L->ffn_up_shexp);
        hy4_fwd_prefetch_tensor(m, L->ffn_down_shexp);
    }
}

#define HY4_FWD_UPLOAD(dst_field, tensor_ptr) \
    do { if (hy4_fwd_upload_tensor(arena, m, (tensor_ptr), &(dst_field)) != 0) return -1; } while (0)

#define HY4_FWD_UPLOAD_W(dst_field, tensor_ptr, n_in_expr) \
    do { if (hy4_fwd_upload_weight(arena, m, (tensor_ptr), (uint32_t)(n_in_expr), &(dst_field)) != 0) return -1; } while (0)

#define HY4_FWD_UPLOAD_MLA(dst_field, tensor_ptr) \
    do { if (hy4_fwd_upload_mla_b(arena, m, (tensor_ptr), &(dst_field)) != 0) return -1; } while (0)

struct hy4_fwd_dev_layer {
    bool is_dense;
    float *attn_norm, *attn_sinks;
    hy4_dev_weight wq_a, wq_b;
    float *wq_a_norm;
    hy4_dev_weight wkv_a_mqa;
    float *wkv_a_norm;
    hy4_dev_weight wk_b, wv_b;
    hy4_dev_weight wo, attn_gate;
    float *hc_attn_fn, *hc_attn_base, *hc_attn_scale;
    float *hc_ffn_fn, *hc_ffn_base, *hc_ffn_scale;
    const float *hc_attn_base_h, *hc_attn_scale_h;
    const float *hc_ffn_base_h, *hc_ffn_scale_h;
    float *ffn_norm;
    hy4_dev_weight ffn_gate, ffn_down, ffn_up;
    const hy4_gguf_tensor *ffn_gate_t, *ffn_down_t, *ffn_up_t;
    float *ffn_gate_inp, *exp_probs_b;
    float *ffn_gate_exps, *ffn_up_exps, *ffn_down_exps;
    hy4_dev_weight ffn_gate_shexp, ffn_up_shexp, ffn_down_shexp;
    hy4_dev_weight indexer_q_b, indexer_k, indexer_proj;
    float *indexer_k_norm_w, *indexer_k_norm_b;
    float swiglu_clamp_exp;

    uint64_t ffn_gate_exps_file_off, ffn_up_exps_file_off, ffn_down_exps_file_off;
    uint64_t ffn_gate_exps_bytes, ffn_up_exps_bytes, ffn_down_exps_bytes;
};

static int hy4_fwd_upload_layer(hy4_fwd_arena &arena, const hy4_cpu_model *m, const hy4_cpu_layer *L,
                                 hy4_fwd_dev_layer *D, bool upload_routed_experts = true,
                                 bool defer_dense_ffn = false) {
    memset(D, 0, sizeof(*D));
    D->is_dense = L->is_dense;
    HY4_FWD_UPLOAD(D->attn_norm, L->attn_norm);
    HY4_FWD_UPLOAD(D->attn_sinks, L->attn_sinks);
    HY4_FWD_UPLOAD_W(D->wq_a, L->wq_a, m->n_embd);
    HY4_FWD_UPLOAD(D->wq_a_norm, L->wq_a_norm);
    HY4_FWD_UPLOAD_W(D->wq_b, L->wq_b, m->n_lora_q);
    HY4_FWD_UPLOAD_W(D->wkv_a_mqa, L->wkv_a_mqa, m->n_embd);
    HY4_FWD_UPLOAD(D->wkv_a_norm, L->wkv_a_norm);
    HY4_FWD_UPLOAD_MLA(D->wk_b, L->wk_b);
    HY4_FWD_UPLOAD_MLA(D->wv_b, L->wv_b);
    HY4_FWD_UPLOAD_W(D->wo, L->wo, (uint64_t)m->n_head * m->v_head_dim);
    HY4_FWD_UPLOAD_W(D->attn_gate, L->attn_gate, m->n_embd);

    HY4_FWD_UPLOAD(D->hc_attn_fn, L->hc_attn_fn);
    HY4_FWD_UPLOAD(D->hc_attn_base, L->hc_attn_base);
    HY4_FWD_UPLOAD(D->hc_attn_scale, L->hc_attn_scale);
    HY4_FWD_UPLOAD(D->hc_ffn_fn, L->hc_ffn_fn);
    HY4_FWD_UPLOAD(D->hc_ffn_base, L->hc_ffn_base);
    HY4_FWD_UPLOAD(D->hc_ffn_scale, L->hc_ffn_scale);
    if (L->hc_attn_base && L->hc_attn_base->type == HY4_TENSOR_F32)
        D->hc_attn_base_h = hy4_gguf_tensor_f32(&m->gguf, L->hc_attn_base);
    if (L->hc_attn_scale && L->hc_attn_scale->type == HY4_TENSOR_F32)
        D->hc_attn_scale_h = hy4_gguf_tensor_f32(&m->gguf, L->hc_attn_scale);
    if (L->hc_ffn_base && L->hc_ffn_base->type == HY4_TENSOR_F32)
        D->hc_ffn_base_h = hy4_gguf_tensor_f32(&m->gguf, L->hc_ffn_base);
    if (L->hc_ffn_scale && L->hc_ffn_scale->type == HY4_TENSOR_F32)
        D->hc_ffn_scale_h = hy4_gguf_tensor_f32(&m->gguf, L->hc_ffn_scale);

    HY4_FWD_UPLOAD(D->ffn_norm, L->ffn_norm);
    D->swiglu_clamp_exp = L->swiglu_clamp_exp;

    if (L->indexer_q_b) {
        HY4_FWD_UPLOAD_W(D->indexer_q_b, L->indexer_q_b, m->n_lora_q);
        HY4_FWD_UPLOAD_W(D->indexer_k, L->indexer_k, m->n_embd);
        HY4_FWD_UPLOAD(D->indexer_k_norm_w, L->indexer_k_norm_w);
        HY4_FWD_UPLOAD(D->indexer_k_norm_b, L->indexer_k_norm_b);
        HY4_FWD_UPLOAD_W(D->indexer_proj, L->indexer_proj, m->n_embd);
    }

    D->ffn_gate_exps_file_off = L->ffn_gate_exps_file_off;
    D->ffn_up_exps_file_off = L->ffn_up_exps_file_off;
    D->ffn_down_exps_file_off = L->ffn_down_exps_file_off;
    D->ffn_gate_exps_bytes = L->ffn_gate_exps_bytes;
    D->ffn_up_exps_bytes = L->ffn_up_exps_bytes;
    D->ffn_down_exps_bytes = L->ffn_down_exps_bytes;

    if (L->is_dense) {
        D->ffn_gate_t = L->ffn_gate;
        D->ffn_down_t = L->ffn_down;
        D->ffn_up_t   = L->ffn_up;
        const char *df = getenv("HY4_DEFER_DENSE_FFN");
        const bool defer_dense = defer_dense_ffn &&
                                 !(df && *df && atoi(df) == 0);
        if (!defer_dense) {
            HY4_FWD_UPLOAD_W(D->ffn_gate, L->ffn_gate, m->n_embd);
            HY4_FWD_UPLOAD_W(D->ffn_down, L->ffn_down, m->n_ff_dense);
            HY4_FWD_UPLOAD_W(D->ffn_up, L->ffn_up, m->n_embd);
        }
    } else {
        HY4_FWD_UPLOAD(D->ffn_gate_inp, L->ffn_gate_inp);
        HY4_FWD_UPLOAD(D->exp_probs_b, L->exp_probs_b);
        if (upload_routed_experts) {
            HY4_FWD_UPLOAD(D->ffn_gate_exps, L->ffn_gate_exps_tensor);
            HY4_FWD_UPLOAD(D->ffn_up_exps, L->ffn_up_exps_tensor);
            HY4_FWD_UPLOAD(D->ffn_down_exps, L->ffn_down_exps_tensor);
        }
        HY4_FWD_UPLOAD_W(D->ffn_gate_shexp, L->ffn_gate_shexp, m->n_embd);
        HY4_FWD_UPLOAD_W(D->ffn_up_shexp, L->ffn_up_shexp, m->n_embd);
        HY4_FWD_UPLOAD_W(D->ffn_down_shexp, L->ffn_down_shexp, (uint64_t)m->n_ff_exp * m->n_expert_shared);
    }
    return 0;
}

/* Device-side HC gate calculation: replaces the 5 synchronous small-vector
 * cudaMemcpy round-trips in hy4_fwd_hc_pre (which forced stream 0 to drain
 * the previous layer's entire GPU queue on every attention + FFN sub-block,
 * ~156 full host/GPU syncs per decode token). The formula mirrors the host
 * loop, but device expf differs from libm expf by ~1 ulp, so this path is
 * opt-in only: it is NOT bit-exact and changes logits by ~2e-5. */
__global__ static void hy4_hc_pre_gates_kernel(
        float *pre_out, float *post_out,
        const float *mixes, const float *base, const float *scale2,
        uint32_t n_hc, float hc_eps, float hc_magnitude) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    const float s0 = scale2[0], s1 = scale2[1];
    for (uint32_t k = 0; k < n_hc; k++) {
        pre_out[k] = __fadd_rn(1.0f / __fadd_rn(1.0f, expf(-__fadd_rn(__fmul_rn(mixes[k], s0), base[k]))), hc_eps);
    }
    for (uint32_t k = 0; k < n_hc; k++) {
        float sig = 1.0f / __fadd_rn(1.0f, expf(-__fadd_rn(__fmul_rn(mixes[n_hc + k], s1), base[n_hc + k])));
        post_out[k] = __fadd_rn(__fmul_rn(sig, hc_magnitude), hc_eps);
    }
}

__global__ static void hy4_hc_pre_gates_batched_kernel(
        float *pre_all, float *post_all,
        const float *mixes_all, const float *base, const float *scale2,
        uint32_t n_tok, uint32_t n_hc, float hc_eps, float hc_magnitude) {
    const uint32_t t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n_tok) return;
    const float s0 = scale2[0], s1 = scale2[1];
    const float *mt = mixes_all + (uint64_t)t * 2u * n_hc;
    float *prt = pre_all + (uint64_t)t * n_hc;
    float *pst = post_all + (uint64_t)t * n_hc;
    for (uint32_t k = 0; k < n_hc; k++) {
        prt[k] = __fadd_rn(1.0f / __fadd_rn(1.0f, expf(-__fadd_rn(__fmul_rn(mt[k], s0), base[k]))), hc_eps);
    }
    for (uint32_t k = 0; k < n_hc; k++) {
        float sig = 1.0f / __fadd_rn(1.0f, expf(-__fadd_rn(__fmul_rn(mt[n_hc + k], s1), base[n_hc + k])));
        pst[k] = __fadd_rn(__fmul_rn(sig, hc_magnitude), hc_eps);
    }
}

__global__ static void hy4_hc_head_gates_kernel(
        float *pre_out, const float *mixes, const float *base, const float *scale1,
        uint32_t n_hc, float hc_eps) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    const float s0 = scale1[0];
    for (uint32_t k = 0; k < n_hc; k++) {
        pre_out[k] = __fadd_rn(1.0f / __fadd_rn(1.0f, expf(-__fadd_rn(__fmul_rn(mixes[k], s0), base[k]))), hc_eps);
    }
}

static inline bool hy4_hc_host_sync_enabled(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *hc_host = getenv("HY4_HC_PRE_HOST_SYNC");
        if (hc_host && *hc_host) cached = (atoi(hc_host) != 0) ? 1 : 0;
        else {
            const char *f = getenv("HY4_FAST");
            cached = (f && *f && atoi(f) != 0) ? 0 : 1;
        }
    }
    return cached != 0;
}

/* hc_pre: computes "collapsed" (feeds attn_norm/ffn_norm next) and
 * "post_gate" (threaded to hy4_fwd_hc_post after the sub-block).
 * Optional host pointers `hc_base_h` / `hc_scale_h` avoid 2 redundant D2H
 * round-trips per sub-block on static F32 weights. */
static int hy4_fwd_hc_pre(hy4_fwd_arena &arena, float *collapsed, float *post_gate_dev /* [n_hc] device */,
                          const float *hc_streams, const float *hc_fn, const float *hc_base, const float *hc_scale,
                          uint32_t n_hc, uint32_t n_embd, float hc_eps, float hc_magnitude,
                          const float *hc_base_h = NULL, const float *hc_scale_h = NULL) {
    float *flat_norm = arena.alloc((uint64_t)n_hc * n_embd);
    if (hy4_fwd_rms_norm(flat_norm, hc_streams, NULL, n_hc * n_embd, 0.0f) != 0) return -1;

    float *mixes_dev = arena.alloc(2 * n_hc);
    hy4_dev_weight fn_w = {hc_fn, NULL, HY4_TENSOR_F32};
    if (hy4_fwd_gemv_weight(mixes_dev, flat_norm, fn_w, n_hc * n_embd, 2 * n_hc) != 0) return -1;

    float *pre_dev = arena.alloc(n_hc);
    if (!pre_dev) return -1;
    if (hy4_hc_host_sync_enabled()) {
        float mixes[64], base_buf[64], scale_buf[2];
        if (2 * n_hc > 64) { fprintf(stderr, "hy4_cuda: n_hc too large for scratch\n"); return -1; }
        HY4_FWD_CHECK(cudaMemcpy(mixes, mixes_dev, 2 * n_hc * sizeof(float), cudaMemcpyDeviceToHost));
        const float *base = hc_base_h;
        const float *scale2 = hc_scale_h;
        if (!base) {
            HY4_FWD_CHECK(cudaMemcpy(base_buf, hc_base, 2 * n_hc * sizeof(float), cudaMemcpyDeviceToHost));
            base = base_buf;
        }
        if (!scale2) {
            HY4_FWD_CHECK(cudaMemcpy(scale_buf, hc_scale, 2 * sizeof(float), cudaMemcpyDeviceToHost));
            scale2 = scale_buf;
        }

        float pre[32], post[32];
        for (uint32_t k = 0; k < n_hc; k++) pre[k] = 1.0f / (1.0f + expf(-(mixes[k] * scale2[0] + base[k]))) + hc_eps;
        for (uint32_t k = 0; k < n_hc; k++) {
            post[k] = (1.0f / (1.0f + expf(-(mixes[n_hc + k] * scale2[1] + base[n_hc + k])))) * hc_magnitude + hc_eps;
        }
        HY4_FWD_CHECK(cudaMemcpy(pre_dev, pre, n_hc * sizeof(float), cudaMemcpyHostToDevice));
        HY4_FWD_CHECK(cudaMemcpy(post_gate_dev, post, n_hc * sizeof(float), cudaMemcpyHostToDevice));
    } else {
        hy4_hc_pre_gates_kernel<<<1, 1>>>(pre_dev, post_gate_dev, mixes_dev,
                                          hc_base, hc_scale, n_hc, hc_eps, hc_magnitude);
        HY4_FWD_CHECK(cudaGetLastError());
    }

    if (hy4_fwd_hc_collapse(collapsed, hc_streams, pre_dev, n_hc, n_embd) != 0) return -1;
    return 0;
}

/* Batched hc_pre across `n_tok` tokens: collapses 5*n_tok synchronous PCIe
 * round-trips down to ONE mixes D2H + two batched H2Ds, while computing the
 * exact host libm expf gates bit for bit. */
static int hy4_fwd_hc_pre_batched(hy4_fwd_arena &arena,
                                  float *collapsed_all /* [n_tok, n_embd] */,
                                  float *post_gate_all /* [n_tok, n_hc] */,
                                  const float *hc_streams_all /* [n_tok, n_hc*n_embd] */,
                                  const float *hc_fn, const float *hc_base, const float *hc_scale,
                                  const float *hc_base_h, const float *hc_scale_h,
                                  uint32_t n_tok, uint32_t n_hc, uint32_t n_embd,
                                  float hc_eps, float hc_magnitude) {
    if (n_tok == 0) return 0;
    if (n_tok == 1) {
        return hy4_fwd_hc_pre(arena, collapsed_all, post_gate_all, hc_streams_all,
                              hc_fn, hc_base, hc_scale, n_hc, n_embd, hc_eps, hc_magnitude,
                              hc_base_h, hc_scale_h);
    }
    const uint32_t width = n_hc * n_embd;
    float *flat_norm = arena.alloc((uint64_t)n_tok * width);
    float *mixes_dev = arena.alloc((uint64_t)n_tok * 2 * n_hc);
    float *pre_dev   = arena.alloc((uint64_t)n_tok * n_hc);
    if (!flat_norm || !mixes_dev || !pre_dev) return -1;
    if (hy4_fwd_rms_norm_batched(flat_norm, hc_streams_all, NULL, n_tok, width, 0.0f) != 0) return -1;
    hy4_dev_weight fn_w = {hc_fn, NULL, HY4_TENSOR_F32};
    if (hy4_fwd_gemm_weight_strided(mixes_dev, 2 * n_hc, flat_norm, width, fn_w, width, 2 * n_hc, n_tok) != 0)
        return -1;

    if (!hy4_hc_host_sync_enabled()) {
        hy4_hc_pre_gates_batched_kernel<<<(n_tok + 63u) / 64u, 64>>>(
                pre_dev, post_gate_all, mixes_dev, hc_base, hc_scale,
                n_tok, n_hc, hc_eps, hc_magnitude);
        HY4_FWD_CHECK(cudaGetLastError());
        return hy4_fwd_hc_collapse_batched(collapsed_all, hc_streams_all, pre_dev, n_tok, n_hc, n_embd);
    }

    float base_buf[64], scale_buf[2];
    if (2 * n_hc > 64) return -1;
    const float *base = hc_base_h;
    const float *scale2 = hc_scale_h;
    if (!base) {
        HY4_FWD_CHECK(cudaMemcpy(base_buf, hc_base, 2 * n_hc * sizeof(float), cudaMemcpyDeviceToHost));
        base = base_buf;
    }
    if (!scale2) {
        HY4_FWD_CHECK(cudaMemcpy(scale_buf, hc_scale, 2 * sizeof(float), cudaMemcpyDeviceToHost));
        scale2 = scale_buf;
    }
    std::vector<float> mixes((size_t)n_tok * 2 * n_hc);
    std::vector<float> pre((size_t)n_tok * n_hc);
    std::vector<float> post((size_t)n_tok * n_hc);
    HY4_FWD_CHECK(cudaMemcpy(mixes.data(), mixes_dev, mixes.size() * sizeof(float), cudaMemcpyDeviceToHost));
    for (uint32_t t = 0; t < n_tok; t++) {
        const float *mt = &mixes[(size_t)t * 2 * n_hc];
        float *prt = &pre[(size_t)t * n_hc];
        float *pst = &post[(size_t)t * n_hc];
        for (uint32_t k = 0; k < n_hc; k++) prt[k] = 1.0f / (1.0f + expf(-(mt[k] * scale2[0] + base[k]))) + hc_eps;
        for (uint32_t k = 0; k < n_hc; k++) {
            pst[k] = (1.0f / (1.0f + expf(-(mt[n_hc + k] * scale2[1] + base[n_hc + k])))) * hc_magnitude + hc_eps;
        }
    }
    HY4_FWD_CHECK(cudaMemcpy(pre_dev, pre.data(), pre.size() * sizeof(float), cudaMemcpyHostToDevice));
    HY4_FWD_CHECK(cudaMemcpy(post_gate_all, post.data(), post.size() * sizeof(float), cudaMemcpyHostToDevice));
    return hy4_fwd_hc_collapse_batched(collapsed_all, hc_streams_all, pre_dev, n_tok, n_hc, n_embd);
}

static int hy4_fwd_hc_head(hy4_fwd_arena &arena, float *collapsed, const float *hc_streams,
                           const float *hc_head_fn, const float *hc_head_base, const float *hc_head_scale,
                           uint32_t n_hc, uint32_t n_embd, float hc_eps,
                           const float *hc_head_base_h = NULL, const float *hc_head_scale_h = NULL) {
    float *flat_norm = arena.alloc((uint64_t)n_hc * n_embd);
    if (hy4_fwd_rms_norm(flat_norm, hc_streams, NULL, n_hc * n_embd, 0.0f) != 0) return -1;

    float *mixes_dev = arena.alloc(n_hc);
    hy4_dev_weight fn_w = {hc_head_fn, NULL, HY4_TENSOR_F32};
    if (hy4_fwd_gemv_weight(mixes_dev, flat_norm, fn_w, n_hc * n_embd, n_hc) != 0) return -1;

    float *pre_dev = arena.alloc(n_hc);
    if (!pre_dev) return -1;
    if (!hy4_hc_host_sync_enabled()) {
        hy4_hc_head_gates_kernel<<<1, 1>>>(pre_dev, mixes_dev, hc_head_base, hc_head_scale, n_hc, hc_eps);
        HY4_FWD_CHECK(cudaGetLastError());
        return hy4_fwd_hc_collapse(collapsed, hc_streams, pre_dev, n_hc, n_embd);
    }

    float mixes[32], base_buf[32], scale1 = 0.0f;
    HY4_FWD_CHECK(cudaMemcpy(mixes, mixes_dev, n_hc * sizeof(float), cudaMemcpyDeviceToHost));
    const float *base = hc_head_base_h;
    if (!base) {
        HY4_FWD_CHECK(cudaMemcpy(base_buf, hc_head_base, n_hc * sizeof(float), cudaMemcpyDeviceToHost));
        base = base_buf;
    }
    if (hc_head_scale_h) scale1 = hc_head_scale_h[0];
    else HY4_FWD_CHECK(cudaMemcpy(&scale1, hc_head_scale, sizeof(float), cudaMemcpyDeviceToHost));

    float pre[32];
    for (uint32_t k = 0; k < n_hc; k++) pre[k] = 1.0f / (1.0f + expf(-(mixes[k] * scale1 + base[k]))) + hc_eps;

    HY4_FWD_CHECK(cudaMemcpy(pre_dev, pre, n_hc * sizeof(float), cudaMemcpyHostToDevice));

    if (hy4_fwd_hc_collapse(collapsed, hc_streams, pre_dev, n_hc, n_embd) != 0) return -1;
    return 0;
}

/* ---------------------------------------------------------------------------
 * MoE router kernel - the "standalone router
 * kernel" follow-up item. Previously (see git history before
 * 2026-11-07) hy4_fwd_moe_ffn/hy4_fwd_moe_ffn_streamed each downloaded
 * ALL n_expert logits+bias values to host and ran the exact top-k
 * selection as a serial qsort there - correct, but not actually a GPU
 * router and O(n_expert) host<->device traffic per call. This kernel
 * moves that computation (sigmoid, asymmetric-bias selection, exact
 * top-k, norm_topk_prob normalization, routed_scaling) entirely
 * on-device, in a single block, leaving only O(n_expert_used) ints/
 * floats to cross back to host (still needed there: the streamed path
 * passes selected_ids to hy4_gpu_stream_expert_cache_begin_selected_load,
 * whose signature takes a host int32 array per hy4_gpu.h's contract;
 * the bulk-upload path needs them as host-side GEMV batch-offset
 * multipliers). Formula is IDENTICAL to the removed host-side version -
 * see docs/ARCHITECTURE.md S2.3 - this is a relocation, not a rewrite,
 * and is parity-tested against it by construction (hy4_fwd_moe_ffn and
 * hy4_fwd_moe_ffn_streamed both now call this, and both still pass
 * --parity/--session-parity/--stream-decode-parity against the CPU
 * reference's independent qsort-based implementation - see
 * hy4_cpu.c's hy4_cpu_moe_ffn).
 *
 * Exact top-k via n_used sequential block-wide argmax reductions
 * (select max, mask it to -INFINITY, repeat) rather than a sort -
 * O(n_used * n_expert) comparisons, trivial at Hy4's real scale
 * (8 * 256 = 2048) and simpler to implement correctly in one block
 * than a parallel sort. Dynamic shared memory layout: probs[n_expert]
 * (unbiased sigmoid probs, kept for the final per-selected-expert
 * weight - the "unbiased magnitude, biased selection" split from
 * docs/ARCHITECTURE.md S2.3), sel_probs[n_expert] (destructively
 * masked during the top-k loop), val[blockDim.x]+idx[blockDim.x]
 * (per-iteration argmax reduction scratch). */
__global__ static void hy4_moe_router_kernel(
        int32_t *selected_ids, float *selected_weights,
        const float *logits, const float *bias,
        uint32_t n_expert, uint32_t n_used, bool norm_topk_prob, float routed_scaling) {
    const uint32_t t = blockIdx.x;
    selected_ids     += (uint64_t)t * n_used;
    selected_weights += (uint64_t)t * n_used;
    logits           += (uint64_t)t * n_expert;
    extern __shared__ unsigned char smem_raw[];
    float *probs = (float *)smem_raw;
    float *sel_probs = probs + n_expert;
    float *val = sel_probs + n_expert;
    uint32_t *idx = (uint32_t *)(val + blockDim.x);

    for (uint32_t e = threadIdx.x; e < n_expert; e += blockDim.x) {
        float p = hy4_sigmoidf(logits[e]);
        probs[e] = p;
        sel_probs[e] = p + (bias ? bias[e] : 0.0f);
    }
    __syncthreads();

    __shared__ float wsum;
    if (threadIdx.x == 0) wsum = 0.0f;
    __syncthreads();

    for (uint32_t j = 0; j < n_used; j++) {
        float best_val = -INFINITY;
        uint32_t best_idx = 0;
        for (uint32_t e = threadIdx.x; e < n_expert; e += blockDim.x) {
            if (sel_probs[e] > best_val) { best_val = sel_probs[e]; best_idx = e; }
        }
        val[threadIdx.x] = best_val;
        idx[threadIdx.x] = best_idx;
        __syncthreads();
        for (uint32_t stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
            if (threadIdx.x < stride && val[threadIdx.x + stride] > val[threadIdx.x]) {
                val[threadIdx.x] = val[threadIdx.x + stride];
                idx[threadIdx.x] = idx[threadIdx.x + stride];
            }
            __syncthreads();
        }
        if (threadIdx.x == 0) {
            uint32_t e = idx[0];
            selected_ids[j] = (int32_t)e;
            selected_weights[j] = probs[e]; /* unbiased magnitude, not yet normalized/scaled */
            wsum += probs[e];
            sel_probs[e] = -INFINITY; /* consumed - excluded from the next iteration's argmax */
        }
        __syncthreads();
    }

    if (threadIdx.x == 0 && norm_topk_prob) {
        float denom = wsum < 6.103515625e-5f ? 6.103515625e-5f : wsum;
        for (uint32_t j = 0; j < n_used; j++) selected_weights[j] /= denom;
    }
    __syncthreads();
    for (uint32_t j = threadIdx.x; j < n_used; j += blockDim.x) selected_weights[j] *= routed_scaling;
}

/* Host wrapper: `selected_ids_dev`/`selected_weights_dev` must each have
 * capacity >= n_used (device memory, caller-allocated - typically via
 * hy4_fwd_arena::alloc_i32/alloc). Launches with blockDim=HY4_CUDA_BLOCK
 * regardless of n_expert (the kernel's stride loops handle n_expert <
 * or > blockDim.x identically, matching every other hy4_fwd_* kernel's
 * convention in this file). */
static int hy4_fwd_moe_router(int32_t *selected_ids_dev, float *selected_weights_dev,
                              const float *logits_dev, const float *bias_dev,
                              uint32_t n_expert, uint32_t n_used, bool norm_topk_prob, float routed_scaling,
                              uint32_t n_tok = 1) {
    if (n_tok == 0) return 0;
    size_t smem_bytes = (size_t)2 * n_expert * sizeof(float) + (size_t)HY4_CUDA_BLOCK * (sizeof(float) + sizeof(uint32_t));
    hy4_moe_router_kernel<<<n_tok, HY4_CUDA_BLOCK, smem_bytes>>>(
            selected_ids_dev, selected_weights_dev, logits_dev, bias_dev,
            n_expert, n_used, norm_topk_prob, routed_scaling);
    HY4_FWD_CHECK(cudaGetLastError());
    return 0;
}

static int hy4_fwd_moe_router_host_batched(hy4_fwd_arena &arena, const float *cur_all /* [n_tok, n_embd] */,
                                           uint32_t n_tok, const hy4_cpu_model *m,
                                           const hy4_fwd_dev_layer *D,
                                           int32_t *ids_host /* [n_tok * n_used] */,
                                           float *weights_host /* [n_tok * n_used] */) {
    if (n_tok == 0) return 0;
    uint32_t n_embd = m->n_embd, n_expert = m->n_expert, n_used = m->n_expert_used;
    if (n_used > 64 || !ids_host || !weights_host) return -1;
    float *logits_dev = arena.alloc((uint64_t)n_tok * n_expert);
    int32_t *ids_dev = arena.alloc_i32((uint64_t)n_tok * n_used);
    float *weights_dev = arena.alloc((uint64_t)n_tok * n_used);
    if (!logits_dev || !ids_dev || !weights_dev) return -1;
    hy4_dev_weight router_w = {D->ffn_gate_inp, NULL, HY4_TENSOR_F32};
    if (hy4_fwd_gemm_weight_strided(logits_dev, n_expert, cur_all, n_embd,
                                    router_w, n_embd, n_expert, n_tok) != 0) return -1;
    if (hy4_fwd_moe_router(ids_dev, weights_dev, logits_dev, D->exp_probs_b,
                           n_expert, n_used, m->norm_topk_prob, m->routed_scaling, n_tok) != 0) return -1;
    HY4_FWD_CHECK(cudaMemcpy(ids_host, ids_dev, (size_t)n_tok * n_used * sizeof(int32_t), cudaMemcpyDeviceToHost));
    HY4_FWD_CHECK(cudaMemcpy(weights_host, weights_dev, (size_t)n_tok * n_used * sizeof(float), cudaMemcpyDeviceToHost));
    return 0;
}

static int hy4_fwd_moe_ffn(hy4_fwd_arena &arena, float *out /* device [n_embd] */, const float *cur,
                           const hy4_cpu_model *m, const hy4_fwd_dev_layer *D) {
    uint32_t n_embd = m->n_embd, n_expert = m->n_expert, n_used = m->n_expert_used;
    if (n_used > 64) { fprintf(stderr, "hy4_cuda: n_expert_used exceeds host scratch\n"); return -1; }

    float *logits_dev = arena.alloc(n_expert);
    if (hy4_fwd_gemv(logits_dev, cur, D->ffn_gate_inp, n_embd, n_expert, 0) != 0) return -1;

    int32_t *selected_ids_dev = arena.alloc_i32(n_used);
    float *selected_weights_dev = arena.alloc(n_used);
    if (hy4_fwd_moe_router(selected_ids_dev, selected_weights_dev, logits_dev, D->exp_probs_b,
                          n_expert, n_used, m->norm_topk_prob, m->routed_scaling) != 0) return -1;

    int32_t selected_ids[64];
    float weights[64];
    HY4_FWD_CHECK(cudaMemcpy(selected_ids, selected_ids_dev, n_used * sizeof(int32_t), cudaMemcpyDeviceToHost));
    HY4_FWD_CHECK(cudaMemcpy(weights, selected_weights_dev, n_used * sizeof(float), cudaMemcpyDeviceToHost));

    HY4_FWD_CHECK(cudaMemset(out, 0, n_embd * sizeof(float)));

    float *gate_e = arena.alloc(m->n_ff_exp);
    float *up_e = arena.alloc(m->n_ff_exp);
    float *mid = arena.alloc(m->n_ff_exp);
    float *expert_out = arena.alloc(n_embd);

    for (uint32_t j = 0; j < n_used; j++) {
        uint32_t e = (uint32_t)selected_ids[j];
        uint64_t off_gu = (uint64_t)e * n_embd * m->n_ff_exp;
        uint64_t off_down = (uint64_t)e * m->n_ff_exp * n_embd;
        if (hy4_fwd_gemv(gate_e, cur, D->ffn_gate_exps, n_embd, m->n_ff_exp, off_gu) != 0) return -1;
        if (hy4_fwd_gemv(up_e, cur, D->ffn_up_exps, n_embd, m->n_ff_exp, off_gu) != 0) return -1;
        if (hy4_fwd_swiglu(mid, gate_e, up_e, m->n_ff_exp, D->swiglu_clamp_exp) != 0) return -1;
        if (hy4_fwd_gemv(expert_out, mid, D->ffn_down_exps, m->n_ff_exp, n_embd, off_down) != 0) return -1;
        if (hy4_fwd_axpy(out, expert_out, weights[j], n_embd) != 0) return -1;
    }

    /* Shared expert: plain unclamped silu(gate)*up, never clamped
     * (docs/ARCHITECTURE.md S2.6). */
    uint32_t shexp_n = m->n_ff_exp * m->n_expert_shared;
    float *gate_s = arena.alloc(shexp_n);
    float *up_s = arena.alloc(shexp_n);
    float *mid_s = arena.alloc(shexp_n);
    float *shared_out = arena.alloc(n_embd);
    if (hy4_fwd_gemv_weight(gate_s, cur, D->ffn_gate_shexp, n_embd, shexp_n) != 0) return -1;
    if (hy4_fwd_gemv_weight(up_s, cur, D->ffn_up_shexp, n_embd, shexp_n) != 0) return -1;
    if (hy4_fwd_swiglu(mid_s, gate_s, up_s, shexp_n, 0.0f) != 0) return -1;
    if (hy4_fwd_gemv_weight(shared_out, mid_s, D->ffn_down_shexp, shexp_n, n_embd) != 0) return -1;

    if (hy4_fwd_add(out, out, shared_out, n_embd) != 0) return -1;
    return 0;
}

/* Builds the hy4_gpu_stream_expert_table describing layer `layer`'s
 * routed-expert tensors in the GGUF file - shared by
 * hy4_fwd_moe_ffn_streamed's own synchronous load and the look-ahead
 * prefetch call at the bottom of that function. Factored out so the
 * "current" and "next" tables passed to hy4_gpu_stream_expert_cache_prefetch
 * are built identically (a mismatched gate_expert_bytes/down_expert_bytes
 * between the two calling conventions would silently fail that
 * function's shape-match guard - see hy4_cuda_stream.cu).
 *
 * Takes `D` (the CURRENT layer's already-uploaded device bundle) because
 * hy4_fwd_dev_layer mirrors the needed file-offset/byte-size fields
 * unconditionally (set by hy4_fwd_upload_layer regardless of
 * upload_routed_experts) and D is guaranteed to already be uploaded for
 * whichever layer is actually executing right now - see the metadata-
 * only overload below for the NEXT layer's table, which must NOT
 * require an upload at all (the per-layer VRAM-
 * window rewrite, 2026-11-07 - the whole point is that no layer but the
 * one currently executing is ever uploaded). */
static hy4_gpu_stream_expert_table hy4_fwd_build_expert_table(const hy4_cpu_model *m,
                                                               const hy4_fwd_dev_layer *D, uint32_t layer) {
    const hy4_cpu_layer *L = &m->layers[layer];
    hy4_gpu_stream_expert_table table;
    table.model_map = NULL; /* unused by hy4_cuda_stream.cu - it streams via g_model_fd, not model_map */
    table.model_size = 0;
    table.layer = layer;
    table.n_total_expert = m->n_expert;
    table.gate_offset = D->ffn_gate_exps_file_off;
    table.up_offset = D->ffn_up_exps_file_off;
    table.down_offset = D->ffn_down_exps_file_off;
    table.gate_expert_bytes = D->ffn_gate_exps_bytes / m->n_expert;
    table.down_expert_bytes = D->ffn_down_exps_bytes / m->n_expert;
    /* Added 2026-11-07 (the dequant-in-streaming
     * fix) - see hy4_gpu_stream_expert_table's own comment in hy4_gpu.h
     * for why these four fields exist separately from the on-disk byte
     * fields above. L->ffn_gate_exps_tensor's type/elements describe
     * ALL n_total_expert experts at once (the tensor's full [n_embd,
     * n_ff_exp, n_expert] shape), so dividing by n_expert gives the
     * per-expert F32 element count - gate and up always share this
     * same shape (docs/ARCHITECTURE.md), down's is tracked separately
     * since its [n_ff_exp, n_embd] layout has the same element COUNT
     * but is kept distinct for clarity/future-proofing, same reasoning
     * as the existing down_expert_bytes field above. */
    table.gate_type = L->ffn_gate_exps_tensor->type;
    table.down_type = L->ffn_down_exps_tensor->type;
    table.gate_elements = L->ffn_gate_exps_tensor->elements / m->n_expert;
    table.down_elements = L->ffn_down_exps_tensor->elements / m->n_expert;
    /* Per-tensor fds (the multi-shard streaming
     * fix, 2026-11-07) - see hy4_gpu_stream_expert_table's comment in
     * hy4_gpu.h. L's three _fd fields already resolve to the CORRECT
     * owning shard's fd per hy4_gguf_tensor_file_location, independent
     * of each other. */
    table.gate_fd = L->ffn_gate_exps_fd;
    table.up_fd = L->ffn_up_exps_fd;
    table.down_fd = L->ffn_down_exps_fd;
    return table;
}

/* Metadata-only counterpart of the above, for a layer that is NOT
 * (and, under the per-layer VRAM-window scheme, must not be) uploaded -
 * reads the identical file-offset/byte-size fields directly from
 * hy4_cpu_layer (host metadata, populated once at hy4_cpu_model_load
 * time, see hy4_cpu.h's module comment) instead of a hy4_fwd_dev_layer.
 * Used for the look-ahead prefetch's "next" table in
 * hy4_fwd_moe_ffn_streamed below - the prefetch only ever needs to know
 * WHERE the next layer's routed-expert bytes live in the file, never
 * any of its actual (uploaded) weight data, so there was never a real
 * reason to require next_D to be a hy4_fwd_dev_layer in the first
 * place. */
static hy4_gpu_stream_expert_table hy4_fwd_build_expert_table_from_meta(const hy4_cpu_model *m,
                                                                         const hy4_cpu_layer *L, uint32_t layer) {
    hy4_gpu_stream_expert_table table;
    table.model_map = NULL;
    table.model_size = 0;
    table.layer = layer;
    table.n_total_expert = m->n_expert;
    table.gate_offset = L->ffn_gate_exps_file_off;
    table.up_offset = L->ffn_up_exps_file_off;
    table.down_offset = L->ffn_down_exps_file_off;
    table.gate_expert_bytes = L->ffn_gate_exps_bytes / m->n_expert;
    table.down_expert_bytes = L->ffn_down_exps_bytes / m->n_expert;
    /* See hy4_fwd_build_expert_table's identical fields above and
     * hy4_gpu_stream_expert_table's own comment in hy4_gpu.h - this
     * metadata-only sibling needs the exact same four fields, read
     * from the same tensor metadata, just without requiring an
     * upload. */
    table.gate_type = L->ffn_gate_exps_tensor->type;
    table.down_type = L->ffn_down_exps_tensor->type;
    table.gate_elements = L->ffn_gate_exps_tensor->elements / m->n_expert;
    table.down_elements = L->ffn_down_exps_tensor->elements / m->n_expert;
    table.gate_fd = L->ffn_gate_exps_fd;
    table.up_fd = L->ffn_up_exps_fd;
    table.down_fd = L->ffn_down_exps_fd;
    return table;
}

/* ---------------------------------------------------------------------------
 * Streamed routed-expert MoE FFN - routes the SAME router math as
 * hy4_fwd_moe_ffn above through hy4_cuda_stream.cu's
 * hy4_gpu_stream_expert_cache_* contract (the expert-streaming work's
 * "wire the streaming cache into a real MoE kernel" item - the cache
 * itself was validated end-to-end against synthetic data in
 * hy4_cuda_stream.cu/--stream-test, but nothing called it from an
 * actual forward pass until this function). ONLY the n_expert_used ids
 * this token's router selects get pread+H2D'd per call, instead of
 * hy4_fwd_moe_ffn's precondition that the caller already bulk-uploaded
 * every one of n_expert experts for this layer - this is the entire
 * point of streaming (docs/HARDWARE.md: a real Hy4 layer has 256
 * experts, of which only 8 are ever used per token).
 *
 * Requires the caller to have already called hy4_gpu_set_model_fd with
 * the GGUF's real fd (hy4_cpu_model's m->gguf.fd - this function reads
 * from the file via pread, bypassing the mmap) and
 * hy4_gpu_set_streaming_expert_cache_budget with a budget >=
 * n_expert_used (otherwise hy4_gpu_stream_expert_cache_begin_selected_load
 * fails with "cache exhausted" - see hy4_cuda_stream.cu). D's
 * ffn_gate_exps/ffn_up_exps/ffn_down_exps device pointers are expected
 * to be NULL here (hy4_fwd_upload_layer's upload_routed_experts=false
 * mode) - this function never touches them, only D's
 * ffn_gate_exps_file_off/_bytes trio and the shared-expert/router
 * tensors (which ARE still bulk-uploaded; only the routed experts are
 * streamed). `layer` is this layer's index, threaded through only for
 * hy4_gpu_stream_expert_table's `layer` field (currently informational -
 * see that struct's own comment in hy4_gpu.h).
 *
 * Look-ahead prefetch (the "thread the prefetch
 * path through the decode loop" follow-up item): `next_L`/`next_layer`
 * describe the NEXT MoE layer the caller's decode loop will reach after
 * this one (next_L == NULL if this is the last MoE layer this forward
 * pass touches). `next_L` is deliberately `hy4_cpu_layer*` METADATA
 * (file offsets only, see hy4_cpu.h), NOT a `hy4_fwd_dev_layer*` -
 * the per-layer VRAM-window rewrite (2026-11-07)
 * means the next layer is never uploaded to device memory ahead of
 * time any more, and this prefetch call only needs to know WHERE in
 * the file next layer's routed-expert bytes live, never any of its
 * actual (uploaded) weight data - hy4_fwd_build_expert_table_from_meta
 * reads exactly the same fields hy4_fwd_build_expert_table would have,
 * just from the host-side struct instead of requiring an upload first.
 * At the TOP of this call, any prefetch kicked off by the PREVIOUS
 * streamed MoE layer's call is published into the main cache
 * (hy4_gpu_stream_expert_cache_prefetch_finish(false) - a fast no-op if
 * nothing was prefetched) BEFORE this layer's own begin_selected_load,
 * so a previously-prefetched id shows up as a warm hit instead of a
 * cold miss. At the BOTTOM of this call, once this layer's own
 * synchronous load has finished (so this layer's reserved slots are no
 * longer "in use" from the cache's perspective), a new background
 * prefetch for next_L's FULL expert table is kicked off, overlapping
 * with whatever this forward pass does next (this layer's hc_post, the
 * next layer's attention sub-block, etc.) until that next layer's own
 * streamed MoE call publishes it.
 *
 * NOTE on what this prefetch call preloads: hy4_gpu_stream_expert_cache_prefetch's
 * contract (inherited from ds4_gpu.h, see hy4_gpu.h's own comment on
 * it) preloads ALL of next_layer's n_total_expert experts, not just the
 * few ids next_layer's router will actually select - the router cannot
 * run until next_layer's OWN input is computed, which requires this
 * layer's hc_post and the KV/attention work in between, all of which
 * happens AFTER this prefetch call returns. This is fine at this
 * harness's synthetic scale (n_expert=8) but is a real limitation for
 * a production 256-expert/layer deployment, where preloading all 256
 * defeats streaming's VRAM-saving purpose - already flagged as a known
 * gap in hy4_cuda_stream.cu's module header; extending the contract to
 * accept a predicted/speculative id list is later work once a real
 * engine driver and real routing statistics exist to predict from. */

/* resolve the three GEMV weight pointers
 * for ONE routed expert. With the window path OFF this is exactly the
 * pinned-staging path (F32 cache + slot-stride batch_offset). With it ON, the
 * window module has already dequantized THIS expert into a fixed
 * single-expert F32 window, so batch_offset becomes 0. hy4_gemv_kernel
 * itself is untouched - only its base pointer and offset change, which
 * is why the numerical result is structurally bit-identical. */
static int hy4_fwd_moe_expert_weights(
        const hy4_gpu_stream_expert_table *table,
        uint32_t slot, int32_t expert_id,
        float *gate_cache, float *up_cache, float *down_cache,
        uint32_t n_embd, uint32_t n_ff_exp,
        float **w_gate_out, float **w_up_out, float **w_down_out,
        uint64_t *off_gu_out, uint64_t *off_down_out) {
    /* exactly the three device dequant launches into the 144 MiB
     * window. When the window is OFF this is just a few pointer
     * assignments and the scope is ~0 ms. */
    HY4_PROF_SCOPE(HY4_PROF_MOE_EXPAND);
    const int window_on = hy4_gpu_stream_expert_cache_window_active();
    /* retires the F32 device cache: its descriptors stay
     * non-NULL for slot_pointers()' contract but their dev_ptr is NULL.
     * Feeding those to hy4_fwd_gemv would be a silent NULL dereference,
     * so a missing window is a HARD failure in raw-loader mode. */
    if (hy4_gpu_stream_expert_cache_raw_loader_active() && !window_on) {
        fprintf(stderr, "hy4_cuda: raw loader active but the F32 window is unavailable; "
                        "refusing to fall back to a retired F32 cache\n");
        return -1;
    }
    if (window_on) {
        if (hy4_gpu_stream_expert_cache_expand_slot(table, slot, expert_id,
                w_gate_out, w_up_out, w_down_out) != 0) {
            fprintf(stderr, "hy4_cuda: streamed MoE: F32 window expand failed "
                            "(slot %u, expert %d, layer %u)\n",
                    slot, expert_id, table->layer);
            return -1; /* hard failure: never silently mix F32 and window weights */
        }
        *off_gu_out   = 0;
        *off_down_out = 0;
    } else {
        *w_gate_out  = gate_cache;
        *w_up_out    = up_cache;
        *w_down_out  = down_cache;
        *off_gu_out   = (uint64_t)slot * n_embd * n_ff_exp;
        *off_down_out = (uint64_t)slot * n_ff_exp * n_embd;
    }
    return 0;
}

/* Cross-layer router speculation (`HY4_ROUTER_SPECULATE`, default 1;
 * `HY4_ROUTER_SPECULATE_TOPK`, default 2): evaluates the GPU-resident router
 * of the immediate next MoE layer (`il+1`) against `hc_streams` (~0.04 ms GPU)
 * and prefetches only its top-K highest-confidence miss experts in the
 * background while the GPU executes `moe_gemv(il)` + `attn_router(il+1)`
 * (~14 ms compute window), avoiding page-cache or hot-slot thrashing while
 * keeping model outputs 100% 0-ULP bit-identical. */
static void hy4_fwd_speculate_next_layers(hy4_fwd_arena &arena, const float *hc_streams,
                                          const hy4_cpu_model *m,
                                          const hy4_gpu_stream_expert_table *cur_table,
                                          uint32_t il) {
    if (!hc_streams || !m || !cur_table || !hy4_resident_enabled()) return;
    static int spec_cfg = -1;
    static int spec_topk = 2;
    if (spec_cfg < 0) {
        const char *e = getenv("HY4_ROUTER_SPECULATE");
        spec_cfg = (e && *e) ? (atoi(e) != 0 ? 1 : 0) : 1;
        const char *tk = getenv("HY4_ROUTER_SPECULATE_TOPK");
        if (tk && *tk) {
            int v = atoi(tk);
            spec_topk = v < 0 ? 0 : (v > 64 ? 64 : v);
        }
    }
    if (!spec_cfg || spec_topk <= 0) return;

    const uint32_t n_embd = m->n_embd, n_hc = m->n_hc;
    const uint32_t n_expert = m->n_expert, n_used = m->n_expert_used;
    const uint32_t k_take = (uint32_t)spec_topk < n_used ? (uint32_t)spec_topk : n_used;
    if (k_take == 0 || n_used > 64) return;

    uint32_t jl_next = UINT32_MAX;
    const float *fn_d = NULL, *base_d = NULL, *scale_d = NULL;
    const float *norm_d = NULL, *gate_d = NULL, *bias_d = NULL;
    for (uint32_t jl = il + 1; jl < m->n_layer; jl++) {
        const hy4_cpu_layer *Lj = &m->layers[jl];
        if (Lj->is_dense) continue;
        void *p_fn = NULL, *p_base = NULL, *p_sc = NULL, *p_nm = NULL, *p_gt = NULL, *p_bi = NULL;
        if (!hy4_resident_lookup((const void *)Lj->hc_ffn_fn,    0, &p_fn) ||
            !hy4_resident_lookup((const void *)Lj->hc_ffn_base,  0, &p_base) ||
            !hy4_resident_lookup((const void *)Lj->hc_ffn_scale, 0, &p_sc) ||
            !hy4_resident_lookup((const void *)Lj->ffn_norm,     0, &p_nm) ||
            !hy4_resident_lookup((const void *)Lj->ffn_gate_inp, 0, &p_gt)) {
            return;
        }
        if (Lj->exp_probs_b && !hy4_resident_lookup((const void *)Lj->exp_probs_b, 0, &p_bi)) {
            return;
        }
        jl_next = jl;
        fn_d    = (const float *)p_fn;
        base_d  = (const float *)p_base;
        scale_d = (const float *)p_sc;
        norm_d  = (const float *)p_nm;
        gate_d  = (const float *)p_gt;
        bias_d  = (const float *)p_bi;
        break;
    }
    if (jl_next == UINT32_MAX) return;

    float *flat_norm = arena.alloc((uint64_t)n_hc * n_embd);
    float *mixes_dev = arena.alloc(2 * n_hc);
    float *pre_dev   = arena.alloc(n_hc);
    float *post_ign  = arena.alloc(n_hc);
    float *collapsed = arena.alloc(n_embd);
    float *normed    = arena.alloc(n_embd);
    float *logits    = arena.alloc(n_expert);
    int32_t *ids_dev = arena.alloc_i32(k_take);
    float *w_ign     = arena.alloc(k_take);
    if (!flat_norm || !mixes_dev || !pre_dev || !post_ign || !collapsed ||
        !normed || !logits || !ids_dev || !w_ign) return;

    hy4_dev_weight fn_w = {fn_d, NULL, HY4_TENSOR_F32};
    hy4_dev_weight gt_w = {gate_d, NULL, HY4_TENSOR_F32};
    if (hy4_fwd_rms_norm(flat_norm, hc_streams, NULL, n_hc * n_embd, 0.0f) != 0) return;
    if (hy4_fwd_gemv_weight(mixes_dev, flat_norm, fn_w, n_hc * n_embd, 2 * n_hc) != 0) return;
    hy4_hc_pre_gates_kernel<<<1, 1>>>(pre_dev, post_ign, mixes_dev,
                                      base_d, scale_d, n_hc, m->hc_eps, m->hc_magnitude);
    if (cudaGetLastError() != cudaSuccess) return;
    if (hy4_fwd_hc_collapse(collapsed, hc_streams, pre_dev, n_hc, n_embd) != 0) return;
    if (hy4_fwd_rms_norm(normed, collapsed, norm_d, n_embd, m->rms_eps) != 0) return;
    if (hy4_fwd_gemv_weight(logits, normed, gt_w, n_embd, n_expert) != 0) return;
    if (hy4_fwd_moe_router(ids_dev, w_ign, logits, bias_d,
                           n_expert, k_take, false, 1.0f) != 0) return;

    int32_t host_ids[64];
    if (cudaMemcpy(host_ids, ids_dev, (size_t)k_take * sizeof(int32_t),
                   cudaMemcpyDeviceToHost) != cudaSuccess) return;

    hy4_gpu_stream_expert_table next0 =
        hy4_fwd_build_expert_table_from_meta(m, &m->layers[jl_next], jl_next);
    (void)hy4_gpu_stream_expert_cache_speculate(cur_table, &next0, host_ids, k_take);
}

static int hy4_fwd_moe_ffn_streamed(hy4_fwd_arena &arena, float *out /* device [n_embd] */, const float *cur,
                                    const hy4_cpu_model *m, const hy4_fwd_dev_layer *D, uint32_t layer,
                                    const hy4_cpu_layer *next_L, uint32_t next_layer,
                                    const float *hc_streams = NULL) {
    /* Publish whatever the PREVIOUS streamed MoE layer's call prefetched
     * for THIS layer - a no-op (returns immediately) if nothing is
     * in-flight, so this is safe to call unconditionally including on
     * the very first streamed MoE layer of a forward pass. */
    hy4_gpu_stream_expert_cache_prefetch_finish(false);

    uint32_t n_embd = m->n_embd, n_expert = m->n_expert, n_used = m->n_expert_used;
    if (n_used > 64) { fprintf(stderr, "hy4_cuda: n_expert_used exceeds host scratch\n"); return -1; }

    int32_t selected_ids[64];
    float weights[64];
    {
        /* router GEMV + D2H top-k (single-token streamed path). */
        HY4_PROF_SCOPE(HY4_PROF_ATTN_ROUTER);
        float *logits_dev = arena.alloc(n_expert);
        if (hy4_fwd_gemv(logits_dev, cur, D->ffn_gate_inp, n_embd, n_expert, 0) != 0) return -1;

        int32_t *selected_ids_dev = arena.alloc_i32(n_used);
        float *selected_weights_dev = arena.alloc(n_used);
        if (hy4_fwd_moe_router(selected_ids_dev, selected_weights_dev, logits_dev, D->exp_probs_b,
                              n_expert, n_used, m->norm_topk_prob, m->routed_scaling) != 0) return -1;

        HY4_FWD_CHECK(cudaMemcpy(selected_ids, selected_ids_dev, n_used * sizeof(int32_t), cudaMemcpyDeviceToHost));
        HY4_FWD_CHECK(cudaMemcpy(weights, selected_weights_dev, n_used * sizeof(float), cudaMemcpyDeviceToHost));
    }
    {
        /* HY4_EXPERT_TRACE=PATH: append "layer id id ..." per streamed
         * (single-token decode) MoE call, for offline cache-policy study.
         * Read-only: never changes routing or any arithmetic. */
        static int trace_init = 0;
        static FILE *trace_f = NULL;
        if (!trace_init) {
            trace_init = 1;
            const char *tp = getenv("HY4_EXPERT_TRACE");
            if (tp && *tp) trace_f = fopen(tp, "a");
        }
        if (trace_f) {
            fprintf(trace_f, "%u", layer);
            for (uint32_t j = 0; j < n_used; j++) fprintf(trace_f, " %d", selected_ids[j]);
            fputc('\n', trace_f);
            fflush(trace_f);
        }
    }

    /* gate/up share one byte-width per expert (both are [n_embd,
     * n_ff_exp]); down's is generally different ([n_ff_exp, n_embd], same
     * ELEMENT count but kept as its own field for clarity and in case a
     * future quantized format gives them different byte widths). */
    hy4_gpu_stream_expert_table table = hy4_fwd_build_expert_table(m, D, layer);

    /* Cache-aware adaptive expert pruning (`HY4_MOE_FAST` or `HY4_FAST`, default OFF):
     *   1. Unconditionally keeps every expert already resident in GPU VRAM (0 I/O cost).
     *   2. Keeps highest-weight miss experts until `kept >= min_k` AND cumulative
     *      probability reaches `top_p * wsum` (or relative weight >= `min_rel_w`).
     *   3. Renormalizes kept weights to preserve exact `routed_scaling` sum. */
    static int moe_fast_cfg = -1;
    static uint32_t moe_min_k = 4;
    static float moe_top_p = 0.80f, moe_min_rel_w = 0.08f;
    if (moe_fast_cfg < 0) {
        const char *mf = getenv("HY4_MOE_FAST");
        if (mf && *mf) moe_fast_cfg = atoi(mf) != 0 ? 1 : 0;
        else {
            const char *f = getenv("HY4_FAST");
            moe_fast_cfg = (f && *f && atoi(f) != 0) ? 1 : 0;
        }
        const char *mk = getenv("HY4_MOE_MIN_K");
        if (mk && *mk) { int v = atoi(mk); if (v >= 1 && v <= 64) moe_min_k = (uint32_t)v; }
        const char *tp = getenv("HY4_MOE_TOP_P");
        if (tp && *tp) { float v = (float)atof(tp); if (v > 0.0f && v <= 1.0f) moe_top_p = v; }
        const char *mr = getenv("HY4_MOE_MIN_REL_W");
        if (mr && *mr) { float v = (float)atof(mr); if (v >= 0.0f && v <= 1.0f) moe_min_rel_w = v; }
        if (moe_fast_cfg) {
            fprintf(stderr, "hy4: cache-aware adaptive MoE routing: enabled (min_k=%u top_p=%.2f min_rel_w=%.2f)\n",
                    moe_min_k, (double)moe_top_p, (double)moe_min_rel_w);
        }
    }

    uint32_t n_active = n_used;
    if (moe_fast_cfg && n_used > 1) {
        uint8_t hits[64] = {0};
        (void)hy4_gpu_stream_expert_cache_has_batch(&table, selected_ids, n_used, hits);
        float orig_sum = 0.0f;
        for (uint32_t j = 0; j < n_used; j++) orig_sum += weights[j];

        /* 1. Sort all selected experts by unbiased router weight descending.
         *    Admit the top-weight quality core FIRST (completely independent of
         *    cache state) so cached low-rank experts can never starve Top-K
         *    experts or induce LFU positive-feedback lock-in on long replies. */
        uint32_t ord[64];
        for (uint32_t j = 0; j < n_used; j++) ord[j] = j;
        for (uint32_t a = 0; a < n_used; a++) {
            for (uint32_t b = a + 1; b < n_used; b++) {
                if (weights[ord[b]] > weights[ord[a]]) {
                    uint32_t tmp = ord[a]; ord[a] = ord[b]; ord[b] = tmp;
                }
            }
        }
        bool keep[64] = {false};
        uint32_t kept_cnt = 0;
        float kept_sum = 0.0f;
        const uint32_t k_floor = moe_min_k < n_used ? moe_min_k : n_used;
        for (uint32_t r = 0; r < n_used; r++) {
            const uint32_t j = ord[r];
            if (kept_cnt < k_floor ||
                (kept_sum < moe_top_p * orig_sum &&
                 weights[j] >= moe_min_rel_w * orig_sum)) {
                keep[j] = true;
                kept_cnt++;
                kept_sum += weights[j];
            }
        }
        /* 2. Zero-I/O cache bonus: include any remaining tail experts already
         *    resident in GPU VRAM for free (0 disk pread, 0 PCIe H2D). */
        for (uint32_t j = 0; j < n_used; j++) {
            if (!keep[j] && hits[j]) {
                keep[j] = true;
                kept_cnt++;
                kept_sum += weights[j];
            }
        }
        if (kept_cnt > 0 && kept_cnt < n_used) {
            const float renorm = (kept_sum > 1e-8f) ? (orig_sum / kept_sum) : 1.0f;
            uint32_t w_i = 0;
            for (uint32_t j = 0; j < n_used; j++) {
                if (!keep[j]) continue;
                selected_ids[w_i] = selected_ids[j];
                weights[w_i] = weights[j] * renorm;
                w_i++;
            }
            n_active = w_i;
        }
    }

    {
        /* expert IO + H2D (single-token streamed path). */
        HY4_PROF_SCOPE(HY4_PROF_MOE_LOAD);
        if (!hy4_gpu_stream_expert_cache_begin_selected_load(&table, selected_ids, n_active)) {
            fprintf(stderr, "hy4_cuda: streamed MoE FFN: begin_selected_load failed at layer %u\n", layer);
            return -1;
        }
        if (!hy4_gpu_stream_expert_pending_load_finish()) {
            fprintf(stderr, "hy4_cuda: streamed MoE FFN: pending_load_finish failed at layer %u\n", layer);
            return -1;
        }
    }

    if (next_L) {
        hy4_gpu_stream_expert_table next_table = hy4_fwd_build_expert_table_from_meta(m, next_L, next_layer);
        if (!hy4_gpu_stream_expert_cache_prefetch(&table, &next_table) && hc_streams) {
            HY4_PROF_SCOPE(HY4_PROF_ATTN_ROUTER);
            hy4_fwd_speculate_next_layers(arena, hc_streams, m, &table, layer);
        }
    }

    hy4_gpu_tensor *gate_cache = NULL, *up_cache = NULL, *down_cache = NULL, *slot_ids_tensor = NULL;
    hy4_gpu_stream_expert_cache_slot_pointers(&gate_cache, &up_cache, &down_cache, &slot_ids_tensor);
    if (!gate_cache || !up_cache || !down_cache || !slot_ids_tensor) {
        fprintf(stderr, "hy4_cuda: streamed MoE FFN: slot_pointers returned NULL at layer %u\n", layer);
        return -1;
    }
    float *gate_cache_dev = (float *)hy4_gpu_tensor_dev_ptr(gate_cache);
    float *up_cache_dev = (float *)hy4_gpu_tensor_dev_ptr(up_cache);
    float *down_cache_dev = (float *)hy4_gpu_tensor_dev_ptr(down_cache);

    int32_t slot_ids_host[64];
    if (!hy4_gpu_stream_expert_cache_last_slots(slot_ids_host, n_active)) {
        HY4_FWD_CHECK(cudaMemcpy(slot_ids_host, hy4_gpu_tensor_dev_ptr(slot_ids_tensor),
                                n_active * sizeof(int32_t), cudaMemcpyDeviceToHost));
    }

    const uint32_t eff_down_type = hy4_gpu_stream_expert_cache_slot_down_type(&table);
    const bool fused_moe = hy4_cuda_fused_qgemv_enabled() &&
                           hy4_gpu_stream_expert_cache_raw_loader_active() != 0 &&
                           hy4_cuda_dequant_gemv_supported(table.gate_type, n_embd) &&
                           hy4_cuda_dequant_gemv_supported(eff_down_type, m->n_ff_exp);

    if (fused_moe && n_active > 0) {
        const uint8_t *g_raws[64], *u_raws[64], *d_raws[64];
        for (uint32_t j = 0; j < n_active; j++) {
            uint32_t slot = (uint32_t)slot_ids_host[j];
            if (hy4_gpu_stream_expert_cache_raw_slot_ptrs(&table, slot, selected_ids[j],
                                                          &g_raws[j], &u_raws[j], &d_raws[j]) != 0) {
                fprintf(stderr, "hy4_cuda: streamed MoE: raw slot ptrs failed (slot %u, expert %d, layer %u)\n",
                        slot, selected_ids[j], layer);
                return -1;
            }
        }
        float *gate_all = arena.alloc((uint64_t)n_active * m->n_ff_exp);
        float *up_all   = arena.alloc((uint64_t)n_active * m->n_ff_exp);
        float *mid_all  = arena.alloc((uint64_t)n_active * m->n_ff_exp);
        float *exp_all  = arena.alloc((uint64_t)n_active * n_embd);
        if (!gate_all || !up_all || !mid_all || !exp_all) return -1;
        {
            HY4_PROF_SCOPE(HY4_PROF_MOE_GEMV);
            if (hy4_cuda_dequant_moe_gate_up_multi(table.gate_type, gate_all, up_all, cur,
                                                   g_raws, u_raws, n_embd, m->n_ff_exp, n_active, 0) != 0) return -1;
            if (hy4_fwd_swiglu(mid_all, gate_all, up_all, n_active * m->n_ff_exp, D->swiglu_clamp_exp) != 0) return -1;
            if (hy4_cuda_dequant_moe_down_multi(eff_down_type, exp_all, mid_all,
                                                d_raws, m->n_ff_exp, n_embd, n_active, 0) != 0) return -1;
            if (hy4_fwd_moe_weighted_sum(out, exp_all, weights, n_active, n_embd) != 0) return -1;
        }
    } else {
        HY4_FWD_CHECK(cudaMemset(out, 0, n_embd * sizeof(float)));
        float *gate_e = arena.alloc(m->n_ff_exp);
        float *up_e = arena.alloc(m->n_ff_exp);
        float *mid = arena.alloc(m->n_ff_exp);
        float *expert_out = arena.alloc(n_embd);
        for (uint32_t j = 0; j < n_active; j++) {
            uint32_t slot = (uint32_t)slot_ids_host[j];
            float *w_gate = NULL, *w_up = NULL, *w_down = NULL;
            uint64_t off_gu = 0, off_down = 0;
            if (hy4_fwd_moe_expert_weights(&table, slot, selected_ids[j],
                                           gate_cache_dev, up_cache_dev, down_cache_dev,
                                           n_embd, m->n_ff_exp,
                                           &w_gate, &w_up, &w_down,
                                           &off_gu, &off_down) != 0) return -1;
            {
                HY4_PROF_SCOPE(HY4_PROF_MOE_GEMV);
                if (hy4_fwd_gemv(gate_e, cur, w_gate, n_embd, m->n_ff_exp, off_gu) != 0) return -1;
                if (hy4_fwd_gemv(up_e, cur, w_up, n_embd, m->n_ff_exp, off_gu) != 0) return -1;
                if (hy4_fwd_swiglu(mid, gate_e, up_e, m->n_ff_exp, D->swiglu_clamp_exp) != 0) return -1;
                if (hy4_fwd_gemv(expert_out, mid, w_down, m->n_ff_exp, n_embd, off_down) != 0) return -1;
                if (hy4_fwd_axpy(out, expert_out, weights[j], n_embd) != 0) return -1;
            }
        }
    }

    /* Shared expert: plain unclamped silu(gate)*up, never clamped, never
     * streamed (always resident, docs/ARCHITECTURE.md S2.6/S2.3 - the
     * one shared expert is cheap to keep in VRAM permanently). */
    uint32_t shexp_n = m->n_ff_exp * m->n_expert_shared;
    float *gate_s = arena.alloc(shexp_n);
    float *up_s = arena.alloc(shexp_n);
    float *mid_s = arena.alloc(shexp_n);
    float *shared_out = arena.alloc(n_embd);
    {
        HY4_PROF_SCOPE(HY4_PROF_MOE_GEMV);
        if (hy4_fwd_gemv_weight(gate_s, cur, D->ffn_gate_shexp, n_embd, shexp_n) != 0) return -1;
        if (hy4_fwd_gemv_weight(up_s, cur, D->ffn_up_shexp, n_embd, shexp_n) != 0) return -1;
        if (hy4_fwd_swiglu(mid_s, gate_s, up_s, shexp_n, 0.0f) != 0) return -1;
        if (hy4_fwd_gemv_weight(shared_out, mid_s, D->ffn_down_shexp, shexp_n, n_embd) != 0) return -1;
        if (hy4_fwd_add(out, out, shared_out, n_embd) != 0) return -1;
    }
    return 0;
}

/* ---------------------------------------------------------------------------
 * batched routed-expert MoE FFN.
 *
 * hy4_fwd_moe_ffn_streamed above runs the router and then immediately
 * loads THAT ONE TOKEN's n_expert_used experts. In hy4_cuda_session.cu's
 * layer-outer/token-inner prefill loop that means N independent
 * pread+dequant+H2D sequences per layer, even though several tokens at
 * the SAME layer frequently select overlapping experts (and even when
 * they do not, one begin_selected_load call covering the whole group is
 * cheaper than N of them). hy4_gpu_stream_expert_cache_begin_selected_load
 * already deduplicates its input id array and returns a per-position slot
 * remap, so passing the CONCATENATED ids of a whole token group gives us
 * the union load + shared device slots for free.
 *
 * Two functions below split the old monolithic FFN into (a) a router-only
 * host helper so the session can collect every token's selection BEFORE
 * any expert is loaded, and (b) a batched consumer that loads the union
 * once and runs each token's GEMVs against the shared slots.
 *
 * Bit-exactness: token i still accumulates its n_used experts in the
 * router's original top-k order (slot ids are sliced from the remap
 * array at [i*n_used, (i+1)*n_used)), so the float addition order is
 * IDENTICAL to N sequential hy4_fwd_moe_ffn_streamed calls. Verified by
 * --prefill-parity (max_abs=0 on the synthetic GGUF).
 * --------------------------------------------------------------------------- */

/* Router-only helper: identical math to the first half of
 * hy4_fwd_moe_ffn_streamed, returning the selected ids/weights on the
 * HOST (the session needs them to plan the batch). `ids_host` and
 * `weights_host` must each have capacity >= m->n_expert_used. */
static int hy4_fwd_moe_router_host(hy4_fwd_arena &arena, const float *cur,
                                   const hy4_cpu_model *m, const hy4_fwd_dev_layer *D,
                                   int32_t *ids_host, float *weights_host) {
    uint32_t n_embd = m->n_embd, n_expert = m->n_expert, n_used = m->n_expert_used;
    if (n_used > 64) { fprintf(stderr, "hy4_cuda: n_expert_used exceeds host scratch\n"); return -1; }
    if (!ids_host || !weights_host) return -1;

    float *logits_dev = arena.alloc(n_expert);
    if (!logits_dev) return -1;
    if (hy4_fwd_gemv(logits_dev, cur, D->ffn_gate_inp, n_embd, n_expert, 0) != 0) return -1;

    int32_t *ids_dev = arena.alloc_i32(n_used);
    float *weights_dev = arena.alloc(n_used);
    if (!ids_dev || !weights_dev) return -1;
    if (hy4_fwd_moe_router(ids_dev, weights_dev, logits_dev, D->exp_probs_b,
                           n_expert, n_used, m->norm_topk_prob, m->routed_scaling) != 0) return -1;

    HY4_FWD_CHECK(cudaMemcpy(ids_host, ids_dev, n_used * sizeof(int32_t), cudaMemcpyDeviceToHost));
    HY4_FWD_CHECK(cudaMemcpy(weights_host, weights_dev, n_used * sizeof(float), cudaMemcpyDeviceToHost));
    return 0;
}

/* Batched streamed MoE FFN for `n` tokens at ONE uploaded layer.
 *   cur[i]      device [n_embd]  - this token's rms-normed FFN input
 *   out[i]      device [n_embd]  - written (zeroed inside)
 *   ids         HOST [n * n_used], concatenated in token order
 *   weights     HOST [n * n_used], matching ids
 * All n tokens' experts are loaded with ONE begin_selected_load, which
 * deduplicates the union internally; every token then consumes its own
 * slice of the returned slot remap. The caller must keep the union small
 * enough to fit the cache's configured slot count (see hy4_cuda_session.cu's
 * greedy grouping) - otherwise stream_ensure_cache_sized would try to
 * cudaMalloc more device slots than the T4 has VRAM for.
 *
 * Prefetch is intentionally NOT issued here: batched prefill's next
 * consumer is the same layer's next token group, not the next MoE layer,
 * and hy4_gpu_stream_expert_cache_prefetch's contract cannot express
 * that. Single-token decode() keeps its original behaviour unchanged. */
static int hy4_fwd_moe_ffn_streamed_batched(hy4_fwd_arena &arena,
                                            const float *const *cur, float *const *out,
                                            const int32_t *ids, const float *weights, uint32_t n,
                                            const hy4_cpu_model *m, const hy4_fwd_dev_layer *D,
                                            uint32_t layer, bool verify_mode = false) {
    hy4_gpu_stream_expert_cache_prefetch_finish(false);

    uint32_t n_embd = m->n_embd, n_used = m->n_expert_used;
    if (n_used > 64 || n == 0) { fprintf(stderr, "hy4_cuda: bad batched MoE shape\n"); return -1; }
    uint32_t n_sel = n * n_used;

    hy4_gpu_stream_expert_table table = hy4_fwd_build_expert_table(m, D, layer);

    /* Union-aware adaptive expert pruning for batched prefill (`HY4_MOE_FAST` /
     * `HY4_FAST`, default OFF -> packed arrays alias `ids`/`weights` untouched):
     *   1. Admits all GPU-cache hits + all experts shared by >= 2 prompt tokens
     *      + the final prompt token's conservative top-p set (`min_k=6, top_p=0.90`).
     *   2. Gives every earlier prompt token ALL of its selected experts that
     *      landed in that shared union for FREE (0 marginal I/O), adding
     *      singleton miss experts only until `prefill_min_k` (4) and `prefill_top_p`
     *      (0.78) are met, then renormalizes each token's kept weights. */
    static int pf_moe_fast = -1;
    static uint32_t pf_min_k = 4;
    static float pf_top_p = 0.78f;
    if (pf_moe_fast < 0) {
        const char *mf = getenv("HY4_MOE_FAST");
        if (mf && *mf) pf_moe_fast = atoi(mf) != 0 ? 1 : 0;
        else {
            const char *f = getenv("HY4_FAST");
            pf_moe_fast = (f && *f && atoi(f) != 0) ? 1 : 0;
        }
        const char *mk = getenv("HY4_MOE_PREFILL_MIN_K");
        if (mk && *mk) { int v = atoi(mk); if (v >= 1 && v <= 64) pf_min_k = (uint32_t)v; }
        const char *tp = getenv("HY4_MOE_PREFILL_TOP_P");
        if (tp && *tp) { float v = (float)atof(tp); if (v > 0.0f && v <= 1.0f) pf_top_p = v; }
    }

    std::vector<int32_t>  packed_ids;
    std::vector<float>    packed_weights;
    std::vector<uint32_t> sel_tok;
    std::vector<size_t>   tok_off(n + 1, 0);

    if (pf_moe_fast && n_used > 1) {
        std::vector<uint8_t> hits(n_sel, 0);
        (void)hy4_gpu_stream_expert_cache_has_batch(&table, ids, n_sel, hits.data());
        const uint32_t n_exp = m->n_expert;
        std::vector<uint32_t> tok_freq(n_exp, 0);
        std::vector<uint8_t>  admitted(n_exp, 0);
        std::vector<uint8_t>  in_last_tok(n_exp, 0);
        for (uint32_t t = 0; t < n; t++) {
            for (uint32_t j = 0; j < n_used; j++) {
                const size_t s = (size_t)t * n_used + j;
                const int32_t e = ids[s];
                if (e >= 0 && (uint32_t)e < n_exp) {
                    tok_freq[e]++;
                    if (hits[s]) admitted[e] = 1;
                    if (t + 1u == n) {
                        in_last_tok[e] = 1;
                        /* Final token seeds first-token generation: keep all n_used experts exact. */
                        admitted[e] = 1;
                    }
                }
            }
        }
        for (uint32_t e = 0; e < n_exp; e++) {
            if (tok_freq[e] >= 2u) admitted[e] = 1;
        }
        /* First pass on tokens 0..n-2: admit any extra singleton misses needed to satisfy floor.
         * In speculative verify mode (`verify_mode=true`), use decode-grade thresholds
         * (`min_k=5, top_p=0.85`) so multi-token verification stays aligned with single-token decode. */
        const uint32_t eff_min_k = verify_mode ? 5u : pf_min_k;
        const float    eff_top_p = verify_mode ? 0.85f : pf_top_p;
        const uint32_t floor_k = eff_min_k < n_used ? eff_min_k : n_used;
        for (uint32_t t = 0; t + 1u < n; t++) {
            const int32_t *t_ids = &ids[(size_t)t * n_used];
            const float   *t_w   = &weights[(size_t)t * n_used];
            float orig_sum = 0.0f, kept_sum = 0.0f;
            uint32_t kept_cnt = 0;
            bool keep[64] = {false};
            for (uint32_t j = 0; j < n_used; j++) {
                orig_sum += t_w[j];
                const int32_t e = t_ids[j];
                if (e >= 0 && (uint32_t)e < n_exp && admitted[e]) {
                    keep[j] = true; kept_cnt++; kept_sum += t_w[j];
                }
            }
            uint32_t ord[64], nm = 0;
            for (uint32_t j = 0; j < n_used; j++) if (!keep[j]) ord[nm++] = j;
            for (uint32_t a = 0; a < nm; a++)
                for (uint32_t b = a + 1; b < nm; b++)
                    if (t_w[ord[b]] > t_w[ord[a]]) { uint32_t tmp = ord[a]; ord[a] = ord[b]; ord[b] = tmp; }
            for (uint32_t m_i = 0; m_i < nm; m_i++) {
                const uint32_t j = ord[m_i];
                if (kept_cnt < floor_k ||
                    (kept_sum < eff_top_p * orig_sum && t_w[j] >= 0.07f * orig_sum)) {
                    keep[j] = true; kept_cnt++; kept_sum += t_w[j];
                    if (t_ids[j] >= 0 && (uint32_t)t_ids[j] < n_exp) admitted[t_ids[j]] = 1;
                }
            }
        }
        /* Final pass: give EVERY token ALL of its experts that landed in `admitted` for free! */
        packed_ids.reserve(n_sel);
        packed_weights.reserve(n_sel);
        sel_tok.reserve(n_sel);
        for (uint32_t t = 0; t < n; t++) {
            tok_off[t] = packed_ids.size();
            const int32_t *t_ids = &ids[(size_t)t * n_used];
            const float   *t_w   = &weights[(size_t)t * n_used];
            float orig_sum = 0.0f, kept_sum = 0.0f;
            bool keep[64] = {false};
            uint32_t kept_cnt = 0;
            for (uint32_t j = 0; j < n_used; j++) {
                orig_sum += t_w[j];
                const int32_t e = t_ids[j];
                if (e >= 0 && (uint32_t)e < n_exp && admitted[e]) {
                    keep[j] = true; kept_cnt++; kept_sum += t_w[j];
                }
            }
            if (kept_cnt == 0) {
                for (uint32_t j = 0; j < n_used; j++) keep[j] = true;
                kept_sum = orig_sum;
            }
            const float renorm = (kept_sum > 1e-8f) ? (orig_sum / kept_sum) : 1.0f;
            for (uint32_t j = 0; j < n_used; j++) {
                if (!keep[j]) continue;
                packed_ids.push_back(t_ids[j]);
                packed_weights.push_back(t_w[j] * renorm);
                sel_tok.push_back(t);
            }
        }
        tok_off[n] = packed_ids.size();
        if (!verify_mode && n >= 4u) {
            std::vector<int32_t> pc_keep;
            pc_keep.reserve(n_exp);
            for (uint32_t e = 0; e < n_exp; e++) {
                if (admitted[e] && (in_last_tok[e] || tok_freq[e] >= 2u)) {
                    pc_keep.push_back((int32_t)e);
                }
            }
            hy4_gpu_stream_expert_cache_set_prefill_keep_mask(
                    pc_keep.empty() ? NULL : pc_keep.data(), (uint32_t)pc_keep.size());
        }
    } else {
        packed_ids.assign(ids, ids + n_sel);
        packed_weights.assign(weights, weights + n_sel);
        sel_tok.resize(n_sel);
        for (uint32_t t = 0; t < n; t++) {
            tok_off[t] = (size_t)t * n_used;
            for (uint32_t j = 0; j < n_used; j++) sel_tok[(size_t)t * n_used + j] = t;
        }
        tok_off[n] = n_sel;
    }

    const uint32_t n_packed = (uint32_t)packed_ids.size();
    hy4_gpu_tensor *gate_cache = NULL, *up_cache = NULL, *down_cache = NULL, *slot_ids_tensor = NULL;
    std::vector<int32_t> slot_ids(n_packed);
    {
        /* expert IO + H2D + slot-id D2H, all before any GEMV. */
        HY4_PROF_SCOPE(HY4_PROF_MOE_LOAD);
        const int load_ok = hy4_gpu_stream_expert_cache_begin_selected_load(&table, packed_ids.data(), n_packed);
        hy4_gpu_stream_expert_cache_set_prefill_keep_mask(NULL, 0);
        if (!load_ok) {
            fprintf(stderr, "hy4_cuda: batched MoE: begin_selected_load failed at layer %u (%u tokens)\n", layer, n);
            return -1;
        }
        if (!hy4_gpu_stream_expert_pending_load_finish()) {
            fprintf(stderr, "hy4_cuda: batched MoE: pending_load_finish failed at layer %u\n", layer);
            return -1;
        }

        hy4_gpu_stream_expert_cache_slot_pointers(&gate_cache, &up_cache, &down_cache, &slot_ids_tensor);
        if (!gate_cache || !up_cache || !down_cache || !slot_ids_tensor) {
            fprintf(stderr, "hy4_cuda: batched MoE: slot_pointers returned NULL at layer %u\n", layer);
            return -1;
        }
        if (!hy4_gpu_stream_expert_cache_last_slots(slot_ids.data(), n_packed)) {
            HY4_FWD_CHECK(cudaMemcpy(slot_ids.data(), hy4_gpu_tensor_dev_ptr(slot_ids_tensor),
                                     (size_t)n_packed * sizeof(int32_t), cudaMemcpyDeviceToHost));
        }
    }
    float *gate_cache_dev = (float *)hy4_gpu_tensor_dev_ptr(gate_cache);
    float *up_cache_dev = (float *)hy4_gpu_tensor_dev_ptr(up_cache);
    float *down_cache_dev = (float *)hy4_gpu_tensor_dev_ptr(down_cache);

    float *gate_e = arena.alloc(m->n_ff_exp);
    float *up_e = arena.alloc(m->n_ff_exp);
    float *mid = arena.alloc(m->n_ff_exp);
    float *expert_out = arena.alloc(n_embd);
    uint32_t shexp_n = m->n_ff_exp * m->n_expert_shared;
    float *gate_s = arena.alloc(shexp_n);
    float *up_s = arena.alloc(shexp_n);
    float *mid_s = arena.alloc(shexp_n);
    float *shared_out = arena.alloc(n_embd);
    if (!gate_e || !up_e || !mid || !expert_out || !gate_s || !up_s || !mid_s || !shared_out) return -1;

    const uint32_t eff_down_type = hy4_gpu_stream_expert_cache_slot_down_type(&table);
    const bool fused_moe = hy4_cuda_fused_qgemv_enabled() &&
                           hy4_gpu_stream_expert_cache_raw_loader_active() != 0 &&
                           hy4_cuda_dequant_gemv_supported(table.gate_type, n_embd) &&
                           hy4_cuda_dequant_gemv_supported(eff_down_type, m->n_ff_exp);
    const char *eo_env = getenv("HY4_PREFILL_EXPERT_OUTER");
    const bool expert_outer = (n > 1) &&
                              (fused_moe || hy4_gpu_stream_expert_cache_window_active()) &&
                              !(eo_env && *eo_env && atoi(eo_env) == 0);

    if (expert_outer) {
        float *per_sel_out = arena.alloc((uint64_t)(n_packed ? n_packed : 1u) * n_embd);
        if (!per_sel_out) return -1;

        /* Group all packed selections by cache slot in first-seen order. */
        std::vector<uint32_t> uniq_slots;
        std::vector<int32_t>  uniq_eids;
        std::vector<std::vector<size_t>> sel_by_u;
        std::unordered_map<uint32_t, size_t> slot_to_u;
        uniq_slots.reserve(n_packed);
        uniq_eids.reserve(n_packed);
        sel_by_u.reserve(n_packed);
        for (size_t sel = 0; sel < n_packed; sel++) {
            uint32_t slot = (uint32_t)slot_ids[sel];
            auto it = slot_to_u.find(slot);
            if (it == slot_to_u.end()) {
                size_t u = uniq_slots.size();
                slot_to_u[slot] = u;
                uniq_slots.push_back(slot);
                uniq_eids.push_back(packed_ids[sel]);
                sel_by_u.emplace_back();
                sel_by_u[u].push_back(sel);
            } else {
                sel_by_u[it->second].push_back(sel);
            }
        }

        float *gate_batch = fused_moe ? arena.alloc((uint64_t)n * m->n_ff_exp) : NULL;
        float *up_batch   = fused_moe ? arena.alloc((uint64_t)n * m->n_ff_exp) : NULL;
        float *mid_batch  = fused_moe ? arena.alloc((uint64_t)n * m->n_ff_exp) : NULL;
        if (fused_moe && (!gate_batch || !up_batch || !mid_batch)) return -1;
        std::vector<const float *> in_ptrs, m_ptrs;
        std::vector<float *> g_ptrs, u_ptrs, dst_ptrs;
        if (fused_moe) {
            in_ptrs.reserve(n); m_ptrs.reserve(n);
            g_ptrs.reserve(n);  u_ptrs.reserve(n); dst_ptrs.reserve(n);
        }

        for (size_t u = 0; u < uniq_slots.size(); u++) {
            if (fused_moe) {
                const uint8_t *g_raw = NULL, *u_raw = NULL, *d_raw = NULL;
                if (hy4_gpu_stream_expert_cache_raw_slot_ptrs(&table, uniq_slots[u], uniq_eids[u],
                                                              &g_raw, &u_raw, &d_raw) != 0) return -1;
                const uint32_t M = (uint32_t)sel_by_u[u].size();
                in_ptrs.resize(M); m_ptrs.resize(M);
                g_ptrs.resize(M);  u_ptrs.resize(M); dst_ptrs.resize(M);
                for (uint32_t k = 0; k < M; k++) {
                    const size_t sel = sel_by_u[u][k];
                    const uint32_t tok = sel_tok[sel];
                    in_ptrs[k]  = cur[tok];
                    g_ptrs[k]   = gate_batch + (uint64_t)k * m->n_ff_exp;
                    u_ptrs[k]   = up_batch   + (uint64_t)k * m->n_ff_exp;
                    m_ptrs[k]   = mid_batch  + (uint64_t)k * m->n_ff_exp;
                    dst_ptrs[k] = per_sel_out + (uint64_t)sel * n_embd;
                }
                HY4_PROF_SCOPE(HY4_PROF_MOE_GEMV);
                if (hy4_cuda_dequant_gemm_ptrs(table.gate_type, g_ptrs.data(), in_ptrs.data(),
                                               g_raw, n_embd, m->n_ff_exp, M, 0) != 0) return -1;
                if (hy4_cuda_dequant_gemm_ptrs(table.gate_type, u_ptrs.data(), in_ptrs.data(),
                                               u_raw, n_embd, m->n_ff_exp, M, 0) != 0) return -1;
                if (hy4_fwd_swiglu(mid_batch, gate_batch, up_batch, M * m->n_ff_exp, D->swiglu_clamp_exp) != 0) return -1;
                if (hy4_cuda_dequant_gemm_ptrs(eff_down_type, dst_ptrs.data(), m_ptrs.data(),
                                               d_raw, m->n_ff_exp, n_embd, M, 0) != 0) return -1;
            } else {
                float *w_gate = NULL, *w_up = NULL, *w_down = NULL;
                uint64_t off_gu = 0, off_down = 0;
                if (hy4_fwd_moe_expert_weights(&table, uniq_slots[u], uniq_eids[u],
                                               gate_cache_dev, up_cache_dev, down_cache_dev,
                                               n_embd, m->n_ff_exp,
                                               &w_gate, &w_up, &w_down,
                                               &off_gu, &off_down) != 0) return -1;
                for (size_t sel : sel_by_u[u]) {
                    uint32_t tok = sel_tok[sel];
                    float *dst = per_sel_out + (uint64_t)sel * n_embd;
                    HY4_PROF_SCOPE(HY4_PROF_MOE_GEMV);
                    if (hy4_fwd_gemv(gate_e, cur[tok], w_gate, n_embd, m->n_ff_exp, off_gu) != 0) return -1;
                    if (hy4_fwd_gemv(up_e, cur[tok], w_up, n_embd, m->n_ff_exp, off_gu) != 0) return -1;
                    if (hy4_fwd_swiglu(mid, gate_e, up_e, m->n_ff_exp, D->swiglu_clamp_exp) != 0) return -1;
                    if (hy4_fwd_gemv(dst, mid, w_down, m->n_ff_exp, n_embd, off_down) != 0) return -1;
                }
            }
        }

        float *gate_s_all   = arena.alloc((uint64_t)n * shexp_n);
        float *up_s_all     = arena.alloc((uint64_t)n * shexp_n);
        float *mid_s_all    = arena.alloc((uint64_t)n * shexp_n);
        float *shared_all   = arena.alloc((uint64_t)n * n_embd);
        if (!gate_s_all || !up_s_all || !mid_s_all || !shared_all) return -1;
        {
            HY4_PROF_SCOPE(HY4_PROF_MOE_GEMV);
            std::vector<float *> gs_ptrs(n), us_ptrs(n);
            for (uint32_t i = 0; i < n; i++) {
                gs_ptrs[i] = gate_s_all + (uint64_t)i * shexp_n;
                us_ptrs[i] = up_s_all   + (uint64_t)i * shexp_n;
            }
            if (hy4_fwd_gemm_weight_ptrs(gs_ptrs.data(), cur, D->ffn_gate_shexp, n_embd, shexp_n, n) != 0) return -1;
            if (hy4_fwd_gemm_weight_ptrs(us_ptrs.data(), cur, D->ffn_up_shexp,   n_embd, shexp_n, n) != 0) return -1;
            if (hy4_fwd_swiglu(mid_s_all, gate_s_all, up_s_all, n * shexp_n, 0.0f) != 0) return -1;
            if (hy4_fwd_gemm_weight_strided(shared_all, n_embd, mid_s_all, shexp_n,
                                            D->ffn_down_shexp, shexp_n, n_embd, n) != 0) return -1;
            for (uint32_t i = 0; i < n; i++) {
                const size_t lo = tok_off[i], cnt = tok_off[i + 1] - lo;
                if (cnt > 0) {
                    if (hy4_fwd_moe_weighted_sum(out[i], per_sel_out + (uint64_t)lo * n_embd,
                                                 &packed_weights[lo], (uint32_t)cnt, n_embd) != 0) return -1;
                } else {
                    HY4_FWD_CHECK(cudaMemset(out[i], 0, (size_t)n_embd * sizeof(float)));
                }
                if (hy4_fwd_add(out[i], out[i], shared_all + (uint64_t)i * n_embd, n_embd) != 0) return -1;
            }
        }
        return 0;
    }

    for (uint32_t i = 0; i < n; i++) {
        HY4_FWD_CHECK(cudaMemset(out[i], 0, (size_t)n_embd * sizeof(float)));
        for (size_t sel = tok_off[i]; sel < tok_off[i + 1]; sel++) {
            uint32_t slot = (uint32_t)slot_ids[sel];
            if (fused_moe) {
                const uint8_t *g_raw = NULL, *u_raw = NULL, *d_raw = NULL;
                if (hy4_gpu_stream_expert_cache_raw_slot_ptrs(&table, slot, packed_ids[sel],
                                                              &g_raw, &u_raw, &d_raw) != 0) return -1;
                HY4_PROF_SCOPE(HY4_PROF_MOE_GEMV);
                if (hy4_cuda_dequant_gemv(table.gate_type, gate_e, cur[i], g_raw, n_embd, m->n_ff_exp, 0) != 0) return -1;
                if (hy4_cuda_dequant_gemv(table.gate_type, up_e, cur[i], u_raw, n_embd, m->n_ff_exp, 0) != 0) return -1;
                if (hy4_fwd_swiglu(mid, gate_e, up_e, m->n_ff_exp, D->swiglu_clamp_exp) != 0) return -1;
                if (hy4_cuda_dequant_gemv(eff_down_type, expert_out, mid, d_raw, m->n_ff_exp, n_embd, 0) != 0) return -1;
                if (hy4_fwd_axpy(out[i], expert_out, packed_weights[sel], n_embd) != 0) return -1;
            } else {
                float *w_gate = NULL, *w_up = NULL, *w_down = NULL;
                uint64_t off_gu = 0, off_down = 0;
                if (hy4_fwd_moe_expert_weights(&table, slot, packed_ids[sel],
                                               gate_cache_dev, up_cache_dev, down_cache_dev,
                                               n_embd, m->n_ff_exp,
                                               &w_gate, &w_up, &w_down,
                                               &off_gu, &off_down) != 0) return -1;
                {
                    HY4_PROF_SCOPE(HY4_PROF_MOE_GEMV);
                    if (hy4_fwd_gemv(gate_e, cur[i], w_gate, n_embd, m->n_ff_exp, off_gu) != 0) return -1;
                    if (hy4_fwd_gemv(up_e, cur[i], w_up, n_embd, m->n_ff_exp, off_gu) != 0) return -1;
                    if (hy4_fwd_swiglu(mid, gate_e, up_e, m->n_ff_exp, D->swiglu_clamp_exp) != 0) return -1;
                    if (hy4_fwd_gemv(expert_out, mid, w_down, m->n_ff_exp, n_embd, off_down) != 0) return -1;
                    if (hy4_fwd_axpy(out[i], expert_out, packed_weights[sel], n_embd) != 0) return -1;
                }
            }
        }
        /* Shared expert: same unclamped silu(gate)*up as the single-token
         * path, never streamed (always resident). */
        {
            HY4_PROF_SCOPE(HY4_PROF_MOE_GEMV);
            if (hy4_fwd_gemv_weight(gate_s, cur[i], D->ffn_gate_shexp, n_embd, shexp_n) != 0) return -1;
            if (hy4_fwd_gemv_weight(up_s, cur[i], D->ffn_up_shexp, n_embd, shexp_n) != 0) return -1;
            if (hy4_fwd_swiglu(mid_s, gate_s, up_s, shexp_n, 0.0f) != 0) return -1;
            if (hy4_fwd_gemv_weight(shared_out, mid_s, D->ffn_down_shexp, shexp_n, n_embd) != 0) return -1;
            if (hy4_fwd_add(out[i], out[i], shared_out, n_embd) != 0) return -1;
        }
    }
    return 0;
}

static int hy4_fwd_dense_ffn(hy4_fwd_arena &arena, float *out, const float *cur,
                             const hy4_cpu_model *m, const hy4_fwd_dev_layer *D) {
    float *gate = arena.alloc(m->n_ff_dense);
    float *up = arena.alloc(m->n_ff_dense);
    float *mid = arena.alloc(m->n_ff_dense);
    if (!gate || !up || !mid) return -1;
    if (hy4_dev_weight_present(D->ffn_gate) &&
        hy4_dev_weight_present(D->ffn_up) &&
        hy4_dev_weight_present(D->ffn_down)) {
        if (hy4_fwd_gemv_weight(gate, cur, D->ffn_gate, m->n_embd, m->n_ff_dense) != 0) return -1;
        if (hy4_fwd_gemv_weight(up, cur, D->ffn_up, m->n_embd, m->n_ff_dense) != 0) return -1;
        if (hy4_fwd_swiglu(mid, gate, up, m->n_ff_dense, 0.0f) != 0) return -1;
        if (hy4_fwd_gemv_weight(out, mid, D->ffn_down, m->n_ff_dense, m->n_embd) != 0) return -1;
        return 0;
    }
    auto run_one = [&](const hy4_gguf_tensor *t, float *dst, const float *in,
                       uint32_t n_in, uint32_t n_out) -> int {
        hy4_fwd_arena tmp;
        hy4_dev_weight w;
        int rc = hy4_fwd_upload_weight(tmp, m, t, n_in, &w);
        if (rc == 0) rc = hy4_fwd_gemv_weight(dst, in, w, n_in, n_out);
        tmp.free_all();
        return rc;
    };
    if (run_one(D->ffn_gate_t, gate, cur, m->n_embd, m->n_ff_dense) != 0) return -1;
    if (run_one(D->ffn_up_t, up, cur, m->n_embd, m->n_ff_dense) != 0) return -1;
    if (hy4_fwd_swiglu(mid, gate, up, m->n_ff_dense, 0.0f) != 0) return -1;
    if (run_one(D->ffn_down_t, out, mid, m->n_ff_dense, m->n_embd) != 0) return -1;
    return 0;
}

/* ---------------------------------------------------------------------------
 * DSA indexer scoring kernel - used only by hy4_cuda_session.cu's real
 * multi-token indexer (the single-token harness never implements the
 * indexer at all, see hy4_cuda_forward.h). One thread per candidate KV
 * position j (0..n_kv), matching hy4_cpu_session.c's
 * indexer_score_and_select's inner formula exactly: ReLU'd per-head dot
 * product between this token's iq and position j's cached ik, weighted
 * by a per-head projection output, summed over heads
 * (docs/ARCHITECTURE.md S2.5). n_kv/n_head/head_dim are all small for
 * this harness's scale, so a thread-per-position kernel (no block-level
 * reduction) is simple and sufficiently fast. ---- */
__global__ static void hy4_indexer_score_kernel(float *scores, const float *iq, const float *ik_cache,
                                                 const float *iw, uint32_t n_kv, uint32_t n_head, uint32_t head_dim) {
    uint32_t j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n_kv) return;
    const float *ik_j = ik_cache + (uint64_t)j * head_dim;
    float score = 0.0f;
    for (uint32_t h = 0; h < n_head; h++) {
        const float *iq_h = iq + (uint64_t)h * head_dim;
        float dot = 0.0f;
        for (uint32_t i = 0; i < head_dim; i++) dot += iq_h[i] * ik_j[i];
        float relu_dot = dot > 0.0f ? dot : 0.0f;
        score += relu_dot * iw[h];
    }
    scores[j] = score;
}

static int hy4_fwd_indexer_score(float *scores, const float *iq, const float *ik_cache, const float *iw,
                                  uint32_t n_kv, uint32_t n_head, uint32_t head_dim) {
    uint32_t blocks = (n_kv + HY4_CUDA_BLOCK - 1) / HY4_CUDA_BLOCK;
    hy4_indexer_score_kernel<<<blocks, HY4_CUDA_BLOCK>>>(scores, iq, ik_cache, iw, n_kv, n_head, head_dim);
    HY4_FWD_CHECK(cudaGetLastError());
    return 0;
}

#endif
