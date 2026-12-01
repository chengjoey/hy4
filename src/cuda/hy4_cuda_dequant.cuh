#ifndef HY4_CUDA_DEQUANT_CUH
#define HY4_CUDA_DEQUANT_CUH

/* hy4_cuda_dequant.cuh - device-side IQ2_XS / Q2_K / Q8_0 / Q4_K / Q6_K /
 * BF16 dequantization.
 *
 * the device-dequant phase (routed experts) and the non-routed-dequant phase (non-routed
 * layer tensors). The device-dequant phase ported the two per-row routines in hy4_dequant.h
 * that the real routed-expert tensors actually use: gate/up are ALWAYS
 * IQ2_XS, while down is Q2_K on 9 of the 77 MoE layers
 * (1,2,3,33,34,35,65,66,67) and IQ2_XS on the other 68. A port that
 * only implements IQ2_XS would silently corrupt those 9 layers, so the
 * type is a runtime parameter and unsupported types are rejected with
 * an error instead of being guessed.
 *
 * the real-GGUF scan (a one-off scan of the tensor types) found that the
 * 822 non-routed tensors needing dequant are 663 Q8_0 + 156 IQ2_XS +
 * 3 Q6_K. Q8_0 was therefore ADDED here; Q6_K (only layer 0's dense FFN,
 * 1.3% of the F32 upload volume) kept the host fallback at the non-routed-dequant phase. The
 * official Hy4-GGUF (2026-11-25) is different: Q4_K / Q6_K / BF16 are
 * the dominant non-routed types, so all three now have device kernels;
 * the host fallback remains for Q5_K / F16 / Q8_K only.
 *
 * BIT-EXACTNESS CONTRACT :
 * every output float must match hy4_dequant_row_dispatch() bit for bit,
 * because the F32-window phase will feed these values to the unchanged hy4_gemv_kernel.
 * Consequences, all implemented in hy4_cuda_dequant.cu:
 *   - fp16 -> fp32 is integer bit manipulation, NOT __half2float, so
 *     denormals/inf/NaN payloads behave identically. All 65536 binary16
 *     bit patterns are checked by tests/test_cuda_dequant.cu.
 *   - every arithmetic step uses __fmul_rn / __fsub_rn / __fadd_rn.
 *     CUDA's default FMA contraction of `a*b-c` would otherwise differ
 *     from the host's plain multiply-then-subtract by one ulp.
 *   - iq2xs_grid is copied as raw bytes (little-endian uint64_t[512]),
 *     so both sides index the same 8 grid bytes.
 *   - the Q2_K output->byte index mapping reproduces the host loop's
 *     "16 low-half elements, then 16 high-half" ordering exactly.
 *
 * the device-dequant phase was originally isolated from CUDA_OBJS; the F32-window phase linked it into the
 * engine and the non-routed-dequant phase includes the header from hy4_cuda_kernels.cuh. Only
 * .cu translation units may include it (it contains __device__ code);
 * plain C sources must not. The parity tool also selftests all 65536
 * binary16 bit patterns through hy4_cuda_dequant_fp16_to_fp32 below.
 */

#include <cuda_runtime.h>
#include <stdint.h>

#define HY4_CUDA_DEQUANT_QK_K                 256u
#define HY4_CUDA_DEQUANT_IQ2_XS_BLOCK_BYTES  74u  /* 2 + 32*2 + 8 */
#define HY4_CUDA_DEQUANT_Q2_K_BLOCK_BYTES    84u  /* 16 + 64 + 2 + 2 */
/* Q8_0's NATIVE quant block is 34 B / 32 elements. expand() works in
 * 256-element superblocks, so 8 native blocks = 272 B / 256 floats.
 * hy4_cuda_dequant_block_bytes() reports the 256-element figure. */
#define HY4_CUDA_DEQUANT_Q8_0_BLOCK_BYTES    34u  /* 2 + 32 */
#define HY4_CUDA_DEQUANT_Q8_0_PER_256       272u  /* 8 * 34 */
/* Official Hy4 GGUF types. BF16 has no block structure; 512 B is just the
 * size of 256 elements, reported by block_bytes() for the shared
 * "bytes == elements/256 * bb" eligibility check. */
#define HY4_CUDA_DEQUANT_Q4_K_BLOCK_BYTES   144u  /* 2 + 2 + 12 + 128 */
#define HY4_CUDA_DEQUANT_Q6_K_BLOCK_BYTES   210u  /* 128 + 64 + 16 + 2 */
#define HY4_CUDA_DEQUANT_BF16_PER_256       512u  /* 256 * 2 */

/* Exact device twin of hy4_dequant.h's hy4_fp16_to_fp32(). Uses 1-cycle
 * hardware `cvt.f32.f16` for all 63,488 finite binary16 values (normals, +-0,
 * and subnormals are 100% IEEE-754 bit-identical) and preserves exact Inf/NaN
 * payload bits for exp==0x1F (verified across all 65,536 patterns by
 * tests/test_cuda_dequant --selftest-half). */
__device__ __forceinline__ float hy4_cuda_dequant_fp16_to_fp32(uint16_t h) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 530
    if (__builtin_expect((h & 0x7C00u) != 0x7C00u, 1)) {
        float f;
        asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
        return f;
    }
#endif
    uint32_t sign = (uint32_t)(h >> 15) & 0x1u;
    uint32_t exp  = (uint32_t)(h >> 10) & 0x1Fu;
    uint32_t mant = (uint32_t)h & 0x3FFu;
    uint32_t bits;

    if (exp == 0) {
        if (mant == 0) {
            bits = sign << 31; /* +-0 */
        } else {
            int shift = 0;
            while ((mant & 0x400u) == 0) { mant <<= 1; shift++; }
            mant &= 0x3FFu;
            uint32_t f_exp = (uint32_t)(127 - 15 - shift + 1);
            bits = (sign << 31) | (f_exp << 23) | (mant << 13);
        }
    } else if (exp == 0x1F) {
        bits = (sign << 31) | (0xFFu << 23) | (mant << 13); /* inf/nan */
    } else {
        uint32_t f_exp = exp - 15 + 127;
        bits = (sign << 31) | (f_exp << 23) | (mant << 13);
    }
    return __uint_as_float(bits);
}

/* opt-in raw-upload + device dequant for the NON-ROUTED
 * layer tensors in hy4_fwd_upload_tensor(). Default OFF reproduces the profiling phase
 * bit for bit with the same binary (strict A/B). The note/print helpers
 * live in this TU so the counters are shared by every .cu that includes
 * hy4_cuda_kernels.cuh (that header's upload helper is `static`, hence
 * instantiated once per TU).
 *
 * `enabled()` caches getenv once; `note()` only accumulates integers and
 * never touches CUDA, so its atexit report is safe during CUDA context
 * teardown. `stats=1` is HY4_STREAM_LAYER_DEQUANT_STATS. */
int  hy4_cuda_dequant_layer_upload_enabled(void);
void hy4_cuda_dequant_layer_upload_note(uint32_t type, int on_device,
                                        uint64_t raw_bytes, uint64_t f32_bytes);

/* Upload the IQ2_XS lookup tables into __constant__ memory exactly once.
 * Returns 0 on success, -1 on CUDA error. Called lazily by
 * hy4_cuda_dequant_expand(); the F32-window phase may call it eagerly at session open. */
int hy4_cuda_dequant_tables_init(void);

/* Expand one compressed part (device memory -> device memory) into
 * n_elements F32 values. Asynchronous: the launch is enqueued on
 * `stream`, and the caller is responsible for synchronising before it
 * reads d_out or reuses d_raw. n_elements must be a multiple of 256 for
 * the quantized types (F32 and BF16 have no block structure).
 *
 * Returns 0 on success; negative on a validation/CUDA error:
 *   -1 invalid argument (null pointer, zero count, overflow)
 *   -2 unsupported ggml type
 *   -3 CUDA launch / memcpy error
 *   -4 n_elements not 256-aligned for a quantized type
 *   -5 constant-table upload failed
 */
int hy4_cuda_dequant_expand(uint32_t type, const uint8_t *d_raw,
                            float *d_out, uint64_t n_elements,
                            cudaStream_t stream);

/* Fused dequant + GEMV switch (HY4_FUSED_QGEMV, default 1 = ON; set to 0
 * to restore the expand-to-F32 + hy4_gemv_kernel path for strict A/B). */
int hy4_cuda_fused_qgemv_enabled(void);

/* Relaxed-precision fast quantized GEMV/GEMM switch (`HY4_FAST_QGEMV` or
 * `HY4_FAST`, default 0 = OFF so default runs remain 0-ULP bit-exact).
 * When enabled, quantizes activations on-device to `Q8_1` and executes
 * warp-per-row hardware INT8 `__dp4a` dot products on sm_61+ GPUs. */
int  hy4_cuda_fast_qgemv_enabled(void);
void hy4_cuda_set_fast_qgemv_override(int mode); /* -1 = env, 0 = force 0-ULP, 1 = force fast */
void hy4_cuda_dequant_scratch_release(void);

/* On-device `Q6_K` (210 B / 256) -> `Q4_K` (144 B / 256) block transcoder
 * (`HY4_STREAM_TRANSCODE_Q4K` / `--fast`): compresses routed `down` experts
 * in VRAM by 31.4% so 5.2 GiB holds ~388 slots instead of 317. */
int hy4_cuda_dequant_transcode_q6k_to_q4k(const uint8_t *d_q6k,
                                          uint8_t *d_q4k,
                                          uint64_t n_elements,
                                          cudaStream_t stream);

/* Returns 1 if `hy4_cuda_dequant_gemv` supports `type` at row width `n_in`
 * (F32 and BF16 allow any n_in >= 1; block-256 quant types require
 * n_in > 0 && n_in % 256 == 0), else 0. */
int hy4_cuda_dequant_gemv_supported(uint32_t type, uint32_t n_in);

/* Bit-exact fused quantized GEMV: computes d_out[j] = sum_i d_in[i] * W[j, i]
 * for j in 0..n_out-1 directly from compressed device bytes `d_raw` ([n_in,
 * n_out] GGUF row-major layout), without materialising an intermediate F32
 * weight matrix in VRAM. Uses the exact per-element dequant rounding,
 * __fmaf_rn accumulation, and 256-thread tree reduction of
 * hy4_cuda_dequant_expand() + hy4_gemv_kernel, producing 0-ULP identical
 * IEEE-754 floats.
 *
 * Returns 0 on success; negative on validation/CUDA error (-1..-5, same
 * error-code contract as hy4_cuda_dequant_expand). */
int hy4_cuda_dequant_gemv(uint32_t type, float *d_out, const float *d_in,
                          const uint8_t *d_raw, uint32_t n_in, uint32_t n_out,
                          cudaStream_t stream);

/* Bit-exact multi-token quantized GEMM over up to `n_tokens` input/output
 * vectors (`d_in_ptrs[0..n_tokens-1]`, `d_out_ptrs[0..n_tokens-1]`, HOST
 * arrays of device pointers): dequantizes each weight element ONCE in
 * registers per tile of 8 tokens while preserving the exact per-token
 * __fmaf_rn accumulation and 256-thread binary reduction tree of
 * hy4_cuda_dequant_gemv (0-ULP identical for every token and row). */
int hy4_cuda_dequant_gemm_ptrs(uint32_t type,
                               float *const *h_out_ptrs,
                               const float *const *h_in_ptrs,
                               const uint8_t *d_raw,
                               uint32_t n_in, uint32_t n_out, uint32_t n_tokens,
                               cudaStream_t stream);

/* Strided convenience wrapper around hy4_cuda_dequant_gemm_ptrs where token m
 * is at `d_in + m * in_stride` and `d_out + m * out_stride`. */
int hy4_cuda_dequant_gemm_strided(uint32_t type,
                                  float *d_out, uint64_t out_stride,
                                  const float *d_in, uint64_t in_stride,
                                  const uint8_t *d_raw,
                                  uint32_t n_in, uint32_t n_out, uint32_t n_tokens,
                                  cudaStream_t stream);

/* Bit-exact multi-expert GEMV for single-token MoE decode:
 *   - gate_up_multi: computes BOTH gate_all[e*n_out] and up_all[e*n_out]
 *     for e in 0..n_experts-1 reading shared input `d_in` [n_in] in a single
 *     launch (reusing d_in and IQ2_XS shared codebook across gate+up+rows).
 *   - down_multi: computes expert_out_all[e*n_out] = W_down[e] * (d_mid_all + e*n_in)
 *     for e in 0..n_experts-1 in a single launch. */
int hy4_cuda_dequant_moe_gate_up_multi(uint32_t type,
                                       float *d_gate_all, float *d_up_all,
                                       const float *d_in,
                                       const uint8_t *const *h_gate_raw,
                                       const uint8_t *const *h_up_raw,
                                       uint32_t n_in, uint32_t n_out,
                                       uint32_t n_experts, cudaStream_t stream);

int hy4_cuda_dequant_moe_down_multi(uint32_t type,
                                    float *d_out_all,
                                    const float *d_mid_all,
                                    const uint8_t *const *h_down_raw,
                                    uint32_t n_in, uint32_t n_out,
                                    uint32_t n_experts, cudaStream_t stream);

/* On-disk bytes per 256-element block, or 4 for F32, or 0 if `type` is
 * not supported. Used by the parity tool to derive n_elements from a raw
 * file size and to validate that the file is not truncated. */
int hy4_cuda_dequant_block_bytes(uint32_t type);

/* Stable short name for diagnostics ("iq2xs", "q2k", "f32", "unknown"). */
const char *hy4_cuda_dequant_type_name(uint32_t type);

#endif /* HY4_CUDA_DEQUANT_CUH */
