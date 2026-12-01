/* hy4_cuda_dequant.cu - device dequantization for routed experts and non-routed layer tensors.
 *
 * See hy4_cuda_dequant.cuh for the bit-exactness contract. The original
 * isolation is gone: the F32-window phase linked this TU into the streaming window and the non-routed-dequant phase
 * includes its header from hy4_cuda_kernels.cuh for non-routed tensors.
 *
 * The kernels below are line-by-line ports of hy4_dequant.h's
 * hy4_dequant_row_iq2_xs() / _q2_k() / _q8_0() / _q4_k() / _q6_k() /
 * _bf16(), which are themselves verbatim copies of ggml-quants.c
 * reference code.
 * One thread produces ONE output element of a 256-element quant block;
 * a CTA has 256 threads and iterates over several quant blocks, so the
 * writes are fully coalesced and the IQ2_XS codebook is read from shared
 * memory (constant memory serialises non-uniform addresses).
 */

#include "hy4_cuda_dequant.cuh"
#include "hy4_gguf.h"          /* HY4_TENSOR_* enum values */
#include "hy4_iq2xs_tables.h"  /* machine-extracted ggml lookup tables */

#include <mutex>
#include <stdio.h>
#include <stdlib.h>   /* getenv, atoi, atexit (non-routed layer-upload switch) */

/* Raw byte copies: the host reads iq2xs_grid[qval & 511] as 8 little-
 * endian bytes of a uint64_t. Storing the array as bytes here makes the
 * device indexing identical on every host endianness we target. */
__constant__ __align__(16) uint8_t c_hy4_iq2xs_grid_bytes[512 * 8];
__constant__ __align__(16) uint8_t c_hy4_ksigns_iq2xs[128];

static std::once_flag g_hy4_tables_once;
static int            g_hy4_tables_ok = 0;

static void hy4_cuda_dequant_tables_init_once(void) {
    cudaError_t e1 = cudaMemcpyToSymbol(c_hy4_iq2xs_grid_bytes,
                                        hy4_iq2xs_grid,
                                        sizeof(hy4_iq2xs_grid));
    cudaError_t e2 = cudaMemcpyToSymbol(c_hy4_ksigns_iq2xs,
                                        hy4_ksigns_iq2xs,
                                        sizeof(hy4_ksigns_iq2xs));
    if (e1 != cudaSuccess || e2 != cudaSuccess) {
        fprintf(stderr, "hy4: cuda dequant table upload failed: %s / %s\n",
                cudaGetErrorString(e1), cudaGetErrorString(e2));
        g_hy4_tables_ok = 0;
    } else {
        g_hy4_tables_ok = 1;
    }
}

int hy4_cuda_dequant_tables_init(void) {
    std::call_once(g_hy4_tables_once, hy4_cuda_dequant_tables_init_once);
    return g_hy4_tables_ok ? 0 : -1;
}

#define HY4_CUDA_DEQUANT_CTA_THREADS 256
#define HY4_CUDA_DEQUANT_CTA_BLOCKS 8   /* quant blocks handled per CTA iteration */

/* ---------------------------------------------------------------------------
 * IQ2_XS (74 B / 256 elements)
 *
 * Host reference (hy4_dequant.h):
 *   d = fp16(blk[0..1]); qs = blk+2 (uint16_t[32]); scales = blk+66
 *   for ib32 in 0..7:
 *     db[0] = (d * (0.5f + (scales[ib32] & 0xF))) * 0.25f
 *     db[1] = (d * (0.5f + (scales[ib32] >> 4))) * 0.25f
 *     for l in 0..3:
 *       qval = qs[4*ib32 + l]; grid = grid_bytes[(qval & 511)*8]
 *       signs = ksigns[qval >> 9]; scale = db[l/2]
 *       for j in 0..7: y = ((scale * grid[j]) * (sign bit ? -1 : 1))
 *
 * Output element j maps to ib32=j/32, l=(j/8)%4, e=j%8.
 * --------------------------------------------------------------------------- */
__device__ __forceinline__ float hy4_cuda_dequant_elem_iq2_xs(
        const uint8_t *blk, int j,
        const uint8_t *s_grid, const uint8_t *s_signs) {
    const uint16_t d_bits = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
    const float d = hy4_cuda_dequant_fp16_to_fp32(d_bits);
    const uint8_t *qs = blk + 2;
    const uint8_t *scales = blk + 2 + 64;

    const int ib32 = j >> 5;
    const int l = (j >> 3) & 3;
    const int e = j & 7;
    const uint8_t sc = scales[ib32];

    const float a0 = __fadd_rn(0.5f, (float)(sc & 0xF));
    const float a1 = __fadd_rn(0.5f, (float)(sc >> 4));
    const float db0 = __fmul_rn(__fmul_rn(d, a0), 0.25f);
    const float db1 = __fmul_rn(__fmul_rn(d, a1), 0.25f);
    const float scale = (l < 2) ? db0 : db1; /* host: db[l/2] */

    const int qi = 2 * (4 * ib32 + l);
    const uint16_t qval = (uint16_t)qs[qi] | ((uint16_t)qs[qi + 1] << 8);
    const uint8_t *grid = s_grid + (uint32_t)(qval & 511) * 8;
    const uint8_t signs = s_signs[qval >> 9];
    const float sgn = ((signs >> e) & 1) ? -1.0f : 1.0f;

    return __fmul_rn(__fmul_rn(scale, (float)grid[e]), sgn);
}

__global__ static void hy4_cuda_dequant_iq2_xs_kernel(
        const uint8_t *__restrict__ raw, float *__restrict__ out,
        uint64_t nblocks) {
    __shared__ __align__(16) uint8_t s_grid[512 * 8];
    __shared__ __align__(16) uint8_t s_signs[128];
    const int tid = (int)threadIdx.x;
    reinterpret_cast<uint4 *>(s_grid)[tid] =
            reinterpret_cast<const uint4 *>(c_hy4_iq2xs_grid_bytes)[tid];
    if (tid < 8)
        reinterpret_cast<uint4 *>(s_signs)[tid] =
                reinterpret_cast<const uint4 *>(c_hy4_ksigns_iq2xs)[tid];
    __syncthreads();

    const uint64_t cta_stride = (uint64_t)gridDim.x * HY4_CUDA_DEQUANT_CTA_BLOCKS;
    for (uint64_t base = (uint64_t)blockIdx.x * HY4_CUDA_DEQUANT_CTA_BLOCKS;
         base < nblocks; base += cta_stride) {
        for (uint32_t k = 0; k < HY4_CUDA_DEQUANT_CTA_BLOCKS; k++) {
            const uint64_t b = base + k;
            if (b >= nblocks) break;
            const uint8_t *blk = raw + b * HY4_CUDA_DEQUANT_IQ2_XS_BLOCK_BYTES;
            out[b * HY4_CUDA_DEQUANT_QK_K + tid] =
                    hy4_cuda_dequant_elem_iq2_xs(blk, tid, s_grid, s_signs);
        }
    }
}

/* ---------------------------------------------------------------------------
 * Q2_K (84 B / 256 elements)
 *
 * Host reference (hy4_dequant.h):
 *   scales = blk[0..15]; q = blk+16; d = fp16(blk+80); dmin = fp16(blk+82)
 *   is = 0; qp = q
 *   for n2 in {0,128}:
 *     for j2 in 0..3:  (shift = 2*j2)
 *       sc = scales[is++]; dl = d*(sc&15); ml = dmin*(sc>>4)
 *       for l in 0..15: y++ = dl * ((qp[l] >> shift) & 3) - ml
 *       sc = scales[is++]; dl = d*(sc&15); ml = dmin*(sc>>4)
 *       for l in 0..15: y++ = dl * ((qp[l+16] >> shift) & 3) - ml
 *     qp += 32
 *
 * So for output element j: g=j/128, j2=(j%128)/32, half=(j%32)/16,
 * ll=j%16, sc index = g*8 + j2*2 + half, qs byte = q[g*32 + half*16 + ll].
 * --------------------------------------------------------------------------- */
__device__ __forceinline__ float hy4_cuda_dequant_elem_q2_k(
        const uint8_t *blk, int j) {
    const uint16_t d_bits = (uint16_t)blk[80] | ((uint16_t)blk[81] << 8);
    const uint16_t dm_bits = (uint16_t)blk[82] | ((uint16_t)blk[83] << 8);
    const float d = hy4_cuda_dequant_fp16_to_fp32(d_bits);
    const float dmin = hy4_cuda_dequant_fp16_to_fp32(dm_bits);
    const uint8_t *scales = blk;
    const uint8_t *q = blk + 16;

    const int g = j >> 7;
    const int r = j & 127;
    const int j2 = r >> 5;
    const int l = r & 31;
    const int half = l >> 4;
    const int ll = l & 15;

    const uint8_t sc = scales[g * 8 + j2 * 2 + half];
    const uint8_t qb = q[g * 32 + half * 16 + ll];
    const int shift = j2 << 1;

    const float dl = __fmul_rn(d, (float)(sc & 0xF));
    const float ml = __fmul_rn(dmin, (float)(sc >> 4));
    return __fsub_rn(__fmul_rn(dl, (float)((qb >> shift) & 3)), ml);
}

__global__ static void hy4_cuda_dequant_q2_k_kernel(
        const uint8_t *__restrict__ raw, float *__restrict__ out,
        uint64_t nblocks) {
    const int j = (int)threadIdx.x;
    const uint64_t cta_stride = (uint64_t)gridDim.x * HY4_CUDA_DEQUANT_CTA_BLOCKS;
    for (uint64_t base = (uint64_t)blockIdx.x * HY4_CUDA_DEQUANT_CTA_BLOCKS;
         base < nblocks; base += cta_stride) {
        for (uint32_t k = 0; k < HY4_CUDA_DEQUANT_CTA_BLOCKS; k++) {
            const uint64_t b = base + k;
            if (b >= nblocks) break;
            const uint8_t *blk = raw + b * HY4_CUDA_DEQUANT_Q2_K_BLOCK_BYTES;
            out[b * HY4_CUDA_DEQUANT_QK_K + j] = hy4_cuda_dequant_elem_q2_k(blk, j);
        }
    }
}

/* ---------------------------------------------------------------------------
 * Q8_0 (34 B / 32 elements).
 *
 * Host reference (hy4_dequant.h hy4_dequant_row_q8_0):
 *   d = fp16(blk[0..1]); qs = (int8_t *)(blk+2)
 *   for j in 0..31: y[j] = (float)qs[j] * d
 *
 * One CTA handles 8 native Q8_0 blocks = one 256-element superblock =
 * 272 raw bytes; thread j produces output element j:
 *   native block = j/32, inner = j%32
 *   blk = raw + ((b*8) + j/32) * 34
 * The host expression is a plain IEEE multiply (no addend, so no FMA
 * contraction is possible); __fmul_rn makes the device result the same
 * single rounding. d uses the integer-bit fp16 conversion.
 * --------------------------------------------------------------------------- */
__device__ __forceinline__ float hy4_cuda_dequant_elem_q8_0(
        const uint8_t *raw, uint64_t superblock, int j) {
    const uint64_t native = superblock * 8 + (uint64_t)(j >> 5);
    const uint8_t *blk = raw + native * HY4_CUDA_DEQUANT_Q8_0_BLOCK_BYTES;
    const uint16_t d_bits = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
    const float d = hy4_cuda_dequant_fp16_to_fp32(d_bits);
    const int8_t q = (int8_t)blk[2 + (j & 31)];
    return __fmul_rn((float)q, d);
}

__global__ static void hy4_cuda_dequant_q8_0_kernel(
        const uint8_t *__restrict__ raw, float *__restrict__ out,
        uint64_t nblocks) {
    const int j = (int)threadIdx.x;
    const uint64_t cta_stride = (uint64_t)gridDim.x * HY4_CUDA_DEQUANT_CTA_BLOCKS;
    for (uint64_t base = (uint64_t)blockIdx.x * HY4_CUDA_DEQUANT_CTA_BLOCKS;
         base < nblocks; base += cta_stride) {
        for (uint32_t k = 0; k < HY4_CUDA_DEQUANT_CTA_BLOCKS; k++) {
            const uint64_t b = base + k;
            if (b >= nblocks) break;
            out[b * HY4_CUDA_DEQUANT_QK_K + j] =
                    hy4_cuda_dequant_elem_q8_0(raw, b, j);
        }
    }
}

/* ---------------------------------------------------------------------------
 * Q4_K (144 B / 256 elements) - official Hy4 GGUF (non-routed weights and
 * routed `down` experts).
 *
 * Host reference (hy4_dequant.h hy4_dequant_row_q4_k):
 *   d = fp16(blk+0); dmin = fp16(blk+2); scales = blk+4 (12 B); q = blk+16
 *   for g in 0..3 (64 elements each), is = 2g:
 *     (sc,m) = scale_min_k4(is);   d1 = d*sc; m1 = dmin*m
 *     (sc,m) = scale_min_k4(is+1); d2 = d*sc; m2 = dmin*m
 *     l in 0..31: y = d1*(q[32g+l] & 15) - m1
 *     l in 0..31: y = d2*(q[32g+l] >> 4) - m2
 *
 * Output element j: g=j/64, hi=(j%64)/32, l=j%32, pair is=2g+hi,
 * byte q[32g+l], low nibble when hi==0 else high nibble.
 * --------------------------------------------------------------------------- */
__device__ __forceinline__ void hy4_cuda_scale_min_k4(int j, const uint8_t *q,
                                                      uint8_t *d, uint8_t *m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (uint8_t)((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        *m = (uint8_t)((q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4));
    }
}

__device__ __forceinline__ float hy4_cuda_dequant_elem_q4_k(
        const uint8_t *blk, int j) {
    const uint16_t d_bits = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
    const uint16_t dm_bits = (uint16_t)blk[2] | ((uint16_t)blk[3] << 8);
    const float d = hy4_cuda_dequant_fp16_to_fp32(d_bits);
    const float dmin = hy4_cuda_dequant_fp16_to_fp32(dm_bits);
    const uint8_t *scales = blk + 4;
    const uint8_t *q = blk + 16;

    const int g = j >> 6;
    const int hi = (j >> 5) & 1;
    const int l = j & 31;
    uint8_t sc, m;
    hy4_cuda_scale_min_k4(2 * g + hi, scales, &sc, &m);
    const uint8_t qb = q[g * 32 + l];
    const int nib = hi ? (qb >> 4) : (qb & 0xF);

    const float dl = __fmul_rn(d, (float)sc);
    const float ml = __fmul_rn(dmin, (float)m);
    return __fsub_rn(__fmul_rn(dl, (float)nib), ml);
}

__global__ static void hy4_cuda_dequant_q4_k_kernel(
        const uint8_t *__restrict__ raw, float *__restrict__ out,
        uint64_t nblocks) {
    const int j = (int)threadIdx.x;
    const uint64_t cta_stride = (uint64_t)gridDim.x * HY4_CUDA_DEQUANT_CTA_BLOCKS;
    for (uint64_t base = (uint64_t)blockIdx.x * HY4_CUDA_DEQUANT_CTA_BLOCKS;
         base < nblocks; base += cta_stride) {
        for (uint32_t k = 0; k < HY4_CUDA_DEQUANT_CTA_BLOCKS; k++) {
            const uint64_t b = base + k;
            if (b >= nblocks) break;
            const uint8_t *blk = raw + b * HY4_CUDA_DEQUANT_Q4_K_BLOCK_BYTES;
            out[b * HY4_CUDA_DEQUANT_QK_K + j] = hy4_cuda_dequant_elem_q4_k(blk, j);
        }
    }
}

/* ---------------------------------------------------------------------------
 * Q6_K (210 B / 256 elements) - official Hy4 GGUF (routed `down` experts
 * on some layers, layer 0's dense down). Was host-fallback only before.
 *
 * Host reference (hy4_dequant.h hy4_dequant_row_q6_k):
 *   ql = blk; qh = blk+128; sc = (int8_t *)(blk+192); d = fp16(blk+208)
 *   for n in 0..1 (128 elements each; ql += 64, qh += 32, sc += 8):
 *     l in 0..31, is = l/16:
 *       q1 = (ql[l]    & 15) | ((qh[l]>>0 & 3) << 4) - 32 -> y[l]    = d*sc[is+0]*q1
 *       q2 = (ql[l+32] & 15) | ((qh[l]>>2 & 3) << 4) - 32 -> y[l+32] = d*sc[is+2]*q2
 *       q3 = (ql[l]    >> 4) | ((qh[l]>>4 & 3) << 4) - 32 -> y[l+64] = d*sc[is+4]*q3
 *       q4 = (ql[l+32] >> 4) | ((qh[l]>>6 & 3) << 4) - 32 -> y[l+96] = d*sc[is+6]*q4
 *   C evaluates d*sc*q left to right: (d*sc)*q, two roundings.
 *
 * Output element j: n=j/128, quarter=(j%128)/32, l=j%32.
 * --------------------------------------------------------------------------- */
__device__ __forceinline__ float hy4_cuda_dequant_elem_q6_k(
        const uint8_t *blk, int j) {
    const uint16_t d_bits = (uint16_t)blk[208] | ((uint16_t)blk[209] << 8);
    const float d = hy4_cuda_dequant_fp16_to_fp32(d_bits);

    const int n = j >> 7;
    const int quarter = (j >> 5) & 3;
    const int l = j & 31;
    const uint8_t *ql = blk + n * 64;
    const uint8_t *qh = blk + 128 + n * 32;
    const int8_t *sc = (const int8_t *)(blk + 192 + n * 8);

    const uint8_t lo = ql[l + ((quarter & 1) ? 32 : 0)];
    const int lo4 = (quarter & 2) ? (lo >> 4) : (lo & 0xF);
    const int hi2 = (qh[l] >> (2 * quarter)) & 3;
    const int8_t qv = (int8_t)((lo4 | (hi2 << 4)) - 32);
    const int8_t s = sc[(l >> 4) + 2 * quarter];

    return __fmul_rn(__fmul_rn(d, (float)s), (float)qv);
}

__global__ static void hy4_cuda_dequant_q6_k_kernel(
        const uint8_t *__restrict__ raw, float *__restrict__ out,
        uint64_t nblocks) {
    const int j = (int)threadIdx.x;
    const uint64_t cta_stride = (uint64_t)gridDim.x * HY4_CUDA_DEQUANT_CTA_BLOCKS;
    for (uint64_t base = (uint64_t)blockIdx.x * HY4_CUDA_DEQUANT_CTA_BLOCKS;
         base < nblocks; base += cta_stride) {
        for (uint32_t k = 0; k < HY4_CUDA_DEQUANT_CTA_BLOCKS; k++) {
            const uint64_t b = base + k;
            if (b >= nblocks) break;
            const uint8_t *blk = raw + b * HY4_CUDA_DEQUANT_Q6_K_BLOCK_BYTES;
            out[b * HY4_CUDA_DEQUANT_QK_K + j] = hy4_cuda_dequant_elem_q6_k(blk, j);
        }
    }
}

/* ---------------------------------------------------------------------------
 * BF16 (2 B / element) - official Hy4 GGUF (MLA k_b / v_b / kv_a_mqa and
 * the indexer projections). Pure bit move, no arithmetic: f32 bits =
 * bf16 bits << 16, identical to hy4_dequant_row_bf16 / ggml. No 256-
 * element block structure, so any element count is accepted.
 * --------------------------------------------------------------------------- */
__device__ __forceinline__ float hy4_cuda_dequant_elem_bf16(
        const uint8_t *raw, uint64_t idx) {
    const uint32_t bits = ((uint32_t)raw[2 * idx] | ((uint32_t)raw[2 * idx + 1] << 8)) << 16;
    return __uint_as_float(bits);
}

__global__ static void hy4_cuda_dequant_bf16_kernel(
        const uint8_t *__restrict__ raw, float *__restrict__ out, uint64_t n) {
    for (uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (uint64_t)gridDim.x * blockDim.x) {
        out[i] = hy4_cuda_dequant_elem_bf16(raw, i);
    }
}

/* ---------------------------------------------------------------------------
 * Fused Dequant + GEMV / GEMM / Multi-Expert kernels
 * (0-ULP bit-exact twin of expand + hy4_gemv_kernel).
 *
 * Reduction invariant:
 *   hy4_block_reduce_sum reduces 256 partial sums via stride = 128, 64, 32,
 *   16, 8, 4, 2, 1. The first three strides combine the 8 warps at each lane
 *   l in 0..31 as:
 *     c(l) = ((v(0,l) + v(4,l)) + (v(2,l) + v(6,l)))
 *          + ((v(1,l) + v(5,l)) + (v(3,l) + v(7,l)))
 *   and strides 16..1 reduce within a single warp via __shfl_down_sync,
 *   producing the exact same IEEE-754 float bit pattern with a single CTA
 *   barrier and parallel multi-row / multi-token warp reductions.
 * --------------------------------------------------------------------------- */
__device__ __forceinline__ uint8_t hy4_ldg_u8(const uint8_t *p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 350
    return __ldg(p);
#else
    return *p;
#endif
}

__device__ __forceinline__ float hy4_ldg_f32(const float *p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 350
    return __ldg(p);
#else
    return *p;
#endif
}

__device__ __forceinline__ float hy4_warp_reduce_from_smem256(const float *sr, uint32_t lane) {
    const float a0 = __fadd_rn(sr[lane],       sr[lane + 128u]);
    const float a1 = __fadd_rn(sr[lane + 32u], sr[lane + 160u]);
    const float a2 = __fadd_rn(sr[lane + 64u], sr[lane + 192u]);
    const float a3 = __fadd_rn(sr[lane + 96u], sr[lane + 224u]);
    float c = __fadd_rn(__fadd_rn(a0, a2), __fadd_rn(a1, a3));
    c = __fadd_rn(c, __shfl_down_sync(0xffffffffu, c, 16));
    c = __fadd_rn(c, __shfl_down_sync(0xffffffffu, c, 8));
    c = __fadd_rn(c, __shfl_down_sync(0xffffffffu, c, 4));
    c = __fadd_rn(c, __shfl_down_sync(0xffffffffu, c, 2));
    c = __fadd_rn(c, __shfl_down_sync(0xffffffffu, c, 1));
    return c;
}

__device__ __forceinline__ void hy4_dequant_reduce_4rows(
        float s0, float s1, float s2, float s3,
        uint32_t row_base, uint32_t n_out, float *out,
        float s_red[4][HY4_CUDA_DEQUANT_CTA_THREADS]) {
    const uint32_t tid = threadIdx.x;
    s_red[0][tid] = s0;
    s_red[1][tid] = s1;
    s_red[2][tid] = s2;
    s_red[3][tid] = s3;
    __syncthreads();
    const uint32_t w = tid >> 5;
    const uint32_t lane = tid & 31u;
    if (w < 4u && row_base + w < n_out) {
        const float total = hy4_warp_reduce_from_smem256(s_red[w], lane);
        if (lane == 0u) out[row_base + w] = total;
    }
    __syncthreads();
}

enum { HY4_QGEMM_TILE_M = 8 };

struct hy4_qgemm_batch8 {
    const float *in[HY4_QGEMM_TILE_M];
    float       *out[HY4_QGEMM_TILE_M];
};

struct hy4_moe_gu_batch8 {
    const uint8_t *g_raw[HY4_QGEMM_TILE_M];
    const uint8_t *u_raw[HY4_QGEMM_TILE_M];
};

struct hy4_moe_dn_batch8 {
    const uint8_t *d_raw[HY4_QGEMM_TILE_M];
};

#define HY4_DEFINE_QGEMV_4ROW_KERNEL(NAME, BLOCK_BYTES, ELEM_EXPR) \
__global__ static void NAME( \
        float *__restrict__ out, const float *__restrict__ in, \
        const uint8_t *__restrict__ raw, uint32_t n_in, uint32_t n_out) { \
    __shared__ float s_red[4][HY4_CUDA_DEQUANT_CTA_THREADS]; \
    const int tid = (int)threadIdx.x; \
    const uint64_t row_blocks = n_in / HY4_CUDA_DEQUANT_QK_K; \
    const uint64_t row_stride = row_blocks * (uint64_t)(BLOCK_BYTES); \
    const uint32_t n_groups = (n_out + 3u) >> 2; \
    for (uint32_t g = blockIdx.x; g < n_groups; g += gridDim.x) { \
        const uint32_t r0 = g << 2; \
        float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f; \
        const uint8_t *p0 = raw + (uint64_t)r0 * row_stride; \
        if (r0 + 4u <= n_out) { \
            const uint8_t *p1 = p0 + row_stride; \
            const uint8_t *p2 = p1 + row_stride; \
            const uint8_t *p3 = p2 + row_stride; \
            uint64_t b = 0; \
            for (uint32_t i = (uint32_t)tid; i < n_in; i += HY4_CUDA_DEQUANT_CTA_THREADS, b++) { \
                const float xi = hy4_ldg_f32(in + i); \
                const uint64_t boff = b * (uint64_t)(BLOCK_BYTES); \
                { const uint8_t *blk = p0 + boff; sum0 = __fmaf_rn(xi, (ELEM_EXPR), sum0); } \
                { const uint8_t *blk = p1 + boff; sum1 = __fmaf_rn(xi, (ELEM_EXPR), sum1); } \
                { const uint8_t *blk = p2 + boff; sum2 = __fmaf_rn(xi, (ELEM_EXPR), sum2); } \
                { const uint8_t *blk = p3 + boff; sum3 = __fmaf_rn(xi, (ELEM_EXPR), sum3); } \
            } \
        } else { \
            const bool has1 = (r0 + 1u < n_out); \
            const bool has2 = (r0 + 2u < n_out); \
            uint64_t b = 0; \
            for (uint32_t i = (uint32_t)tid; i < n_in; i += HY4_CUDA_DEQUANT_CTA_THREADS, b++) { \
                const float xi = hy4_ldg_f32(in + i); \
                const uint64_t boff = b * (uint64_t)(BLOCK_BYTES); \
                { const uint8_t *blk = p0 + boff; sum0 = __fmaf_rn(xi, (ELEM_EXPR), sum0); } \
                if (has1) { const uint8_t *blk = p0 + row_stride + boff; sum1 = __fmaf_rn(xi, (ELEM_EXPR), sum1); } \
                if (has2) { const uint8_t *blk = p0 + 2ull * row_stride + boff; sum2 = __fmaf_rn(xi, (ELEM_EXPR), sum2); } \
            } \
        } \
        hy4_dequant_reduce_4rows(sum0, sum1, sum2, sum3, r0, n_out, out, s_red); \
    } \
}

__global__ static void hy4_cuda_qgemv_iq2_xs_kernel(
        float *__restrict__ out, const float *__restrict__ in,
        const uint8_t *__restrict__ raw, uint32_t n_in, uint32_t n_out) {
    __shared__ __align__(16) uint8_t s_grid[512 * 8];
    __shared__ __align__(16) uint8_t s_signs[128];
    __shared__ float s_red[4][HY4_CUDA_DEQUANT_CTA_THREADS];
    const int tid = (int)threadIdx.x;
    reinterpret_cast<uint4 *>(s_grid)[tid] =
            reinterpret_cast<const uint4 *>(c_hy4_iq2xs_grid_bytes)[tid];
    if (tid < 8)
        reinterpret_cast<uint4 *>(s_signs)[tid] =
                reinterpret_cast<const uint4 *>(c_hy4_ksigns_iq2xs)[tid];
    __syncthreads();

    const uint64_t row_blocks = n_in / HY4_CUDA_DEQUANT_QK_K;
    const uint64_t row_stride = row_blocks * HY4_CUDA_DEQUANT_IQ2_XS_BLOCK_BYTES;
    const uint32_t n_groups = (n_out + 3u) >> 2;
    for (uint32_t g = blockIdx.x; g < n_groups; g += gridDim.x) {
        const uint32_t r0 = g << 2;
        float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
        const uint8_t *p0 = raw + (uint64_t)r0 * row_stride;
        if (r0 + 4u <= n_out) {
            const uint8_t *p1 = p0 + row_stride;
            const uint8_t *p2 = p1 + row_stride;
            const uint8_t *p3 = p2 + row_stride;
            uint64_t boff = 0;
            for (uint32_t i = (uint32_t)tid; i < n_in;
                 i += HY4_CUDA_DEQUANT_CTA_THREADS, boff += HY4_CUDA_DEQUANT_IQ2_XS_BLOCK_BYTES) {
                const float xi = hy4_ldg_f32(in + i);
                sum0 = __fmaf_rn(xi, hy4_cuda_dequant_elem_iq2_xs(p0 + boff, tid, s_grid, s_signs), sum0);
                sum1 = __fmaf_rn(xi, hy4_cuda_dequant_elem_iq2_xs(p1 + boff, tid, s_grid, s_signs), sum1);
                sum2 = __fmaf_rn(xi, hy4_cuda_dequant_elem_iq2_xs(p2 + boff, tid, s_grid, s_signs), sum2);
                sum3 = __fmaf_rn(xi, hy4_cuda_dequant_elem_iq2_xs(p3 + boff, tid, s_grid, s_signs), sum3);
            }
        } else {
            const bool has1 = (r0 + 1u < n_out);
            const bool has2 = (r0 + 2u < n_out);
            uint64_t boff = 0;
            for (uint32_t i = (uint32_t)tid; i < n_in;
                 i += HY4_CUDA_DEQUANT_CTA_THREADS, boff += HY4_CUDA_DEQUANT_IQ2_XS_BLOCK_BYTES) {
                const float xi = hy4_ldg_f32(in + i);
                sum0 = __fmaf_rn(xi, hy4_cuda_dequant_elem_iq2_xs(p0 + boff, tid, s_grid, s_signs), sum0);
                if (has1) sum1 = __fmaf_rn(xi, hy4_cuda_dequant_elem_iq2_xs(p0 + row_stride + boff, tid, s_grid, s_signs), sum1);
                if (has2) sum2 = __fmaf_rn(xi, hy4_cuda_dequant_elem_iq2_xs(p0 + 2ull * row_stride + boff, tid, s_grid, s_signs), sum2);
            }
        }
        hy4_dequant_reduce_4rows(sum0, sum1, sum2, sum3, r0, n_out, out, s_red);
    }
}

HY4_DEFINE_QGEMV_4ROW_KERNEL(hy4_cuda_qgemv_q2_k_kernel, HY4_CUDA_DEQUANT_Q2_K_BLOCK_BYTES,
                             hy4_cuda_dequant_elem_q2_k(blk, tid))
HY4_DEFINE_QGEMV_4ROW_KERNEL(hy4_cuda_qgemv_q8_0_kernel, HY4_CUDA_DEQUANT_Q8_0_PER_256,
                             hy4_cuda_dequant_elem_q8_0(blk, 0, tid))
HY4_DEFINE_QGEMV_4ROW_KERNEL(hy4_cuda_qgemv_q4_k_kernel, HY4_CUDA_DEQUANT_Q4_K_BLOCK_BYTES,
                             hy4_cuda_dequant_elem_q4_k(blk, tid))
HY4_DEFINE_QGEMV_4ROW_KERNEL(hy4_cuda_qgemv_q6_k_kernel, HY4_CUDA_DEQUANT_Q6_K_BLOCK_BYTES,
                             hy4_cuda_dequant_elem_q6_k(blk, tid))

__global__ static void hy4_cuda_qgemv_bf16_kernel(
        float *__restrict__ out, const float *__restrict__ in,
        const uint8_t *__restrict__ raw, uint32_t n_in, uint32_t n_out) {
    __shared__ float s_red[4][HY4_CUDA_DEQUANT_CTA_THREADS];
    const int tid = (int)threadIdx.x;
    const uint32_t n_groups = (n_out + 3u) >> 2;
    for (uint32_t g = blockIdx.x; g < n_groups; g += gridDim.x) {
        const uint32_t r0 = g << 2;
        float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
        const uint64_t base0 = (uint64_t)r0 * n_in;
        if (r0 + 4u <= n_out) {
            for (uint32_t i = (uint32_t)tid; i < n_in; i += HY4_CUDA_DEQUANT_CTA_THREADS) {
                const float xi = hy4_ldg_f32(in + i);
                sum0 = __fmaf_rn(xi, hy4_cuda_dequant_elem_bf16(raw, base0 + i), sum0);
                sum1 = __fmaf_rn(xi, hy4_cuda_dequant_elem_bf16(raw, base0 + n_in + i), sum1);
                sum2 = __fmaf_rn(xi, hy4_cuda_dequant_elem_bf16(raw, base0 + 2ull * n_in + i), sum2);
                sum3 = __fmaf_rn(xi, hy4_cuda_dequant_elem_bf16(raw, base0 + 3ull * n_in + i), sum3);
            }
        } else {
            const bool has1 = (r0 + 1u < n_out);
            const bool has2 = (r0 + 2u < n_out);
            for (uint32_t i = (uint32_t)tid; i < n_in; i += HY4_CUDA_DEQUANT_CTA_THREADS) {
                const float xi = hy4_ldg_f32(in + i);
                sum0 = __fmaf_rn(xi, hy4_cuda_dequant_elem_bf16(raw, base0 + i), sum0);
                if (has1) sum1 = __fmaf_rn(xi, hy4_cuda_dequant_elem_bf16(raw, base0 + n_in + i), sum1);
                if (has2) sum2 = __fmaf_rn(xi, hy4_cuda_dequant_elem_bf16(raw, base0 + 2ull * n_in + i), sum2);
            }
        }
        hy4_dequant_reduce_4rows(sum0, sum1, sum2, sum3, r0, n_out, out, s_red);
    }
}

__global__ static void hy4_cuda_qgemv_f32_kernel(
        float *__restrict__ out, const float *__restrict__ in,
        const float *__restrict__ w, uint32_t n_in, uint32_t n_out) {
    __shared__ float s_red[4][HY4_CUDA_DEQUANT_CTA_THREADS];
    const int tid = (int)threadIdx.x;
    const uint32_t n_groups = (n_out + 3u) >> 2;
    for (uint32_t g = blockIdx.x; g < n_groups; g += gridDim.x) {
        const uint32_t r0 = g << 2;
        float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
        const float *p0 = w + (uint64_t)r0 * n_in;
        if (r0 + 4u <= n_out) {
            const float *p1 = p0 + n_in, *p2 = p1 + n_in, *p3 = p2 + n_in;
            for (uint32_t i = (uint32_t)tid; i < n_in; i += HY4_CUDA_DEQUANT_CTA_THREADS) {
                const float xi = hy4_ldg_f32(in + i);
                sum0 = __fmaf_rn(xi, hy4_ldg_f32(p0 + i), sum0);
                sum1 = __fmaf_rn(xi, hy4_ldg_f32(p1 + i), sum1);
                sum2 = __fmaf_rn(xi, hy4_ldg_f32(p2 + i), sum2);
                sum3 = __fmaf_rn(xi, hy4_ldg_f32(p3 + i), sum3);
            }
        } else {
            const bool has1 = (r0 + 1u < n_out);
            const bool has2 = (r0 + 2u < n_out);
            for (uint32_t i = (uint32_t)tid; i < n_in; i += HY4_CUDA_DEQUANT_CTA_THREADS) {
                const float xi = hy4_ldg_f32(in + i);
                sum0 = __fmaf_rn(xi, hy4_ldg_f32(p0 + i), sum0);
                if (has1) sum1 = __fmaf_rn(xi, hy4_ldg_f32(p0 + n_in + i), sum1);
                if (has2) sum2 = __fmaf_rn(xi, hy4_ldg_f32(p0 + 2ull * n_in + i), sum2);
            }
        }
        hy4_dequant_reduce_4rows(sum0, sum1, sum2, sum3, r0, n_out, out, s_red);
    }
}

/* ---------------------------------------------------------------------------
 * Multi-token batched QGEMM (up to 8 tokens per pass, 1 weight dequant for all
 * K tokens, 8 warps reduce the K tokens in parallel, 0-ULP bit-exact).
 * --------------------------------------------------------------------------- */
__device__ __forceinline__ void hy4_dequant_reduce_ktokens(
        const float sums[HY4_QGEMM_TILE_M], uint32_t k_tok, uint32_t row,
        const hy4_qgemm_batch8 &batch,
        float s_red[HY4_QGEMM_TILE_M][HY4_CUDA_DEQUANT_CTA_THREADS]) {
    const uint32_t tid = threadIdx.x;
    #pragma unroll
    for (int m = 0; m < HY4_QGEMM_TILE_M; m++) {
        if ((uint32_t)m < k_tok) s_red[m][tid] = sums[m];
    }
    __syncthreads();
    const uint32_t w = tid >> 5;
    const uint32_t lane = tid & 31u;
    if (w < k_tok) {
        const float total = hy4_warp_reduce_from_smem256(s_red[w], lane);
        if (lane == 0u) batch.out[w][row] = total;
    }
    __syncthreads();
}

#define HY4_ACCUM_KTOKENS(W_VAL) \
    do { \
        const float _w = (W_VAL); \
        if (k_tok == 8u) { \
            sums[0] = __fmaf_rn(hy4_ldg_f32(batch.in[0] + i), _w, sums[0]); \
            sums[1] = __fmaf_rn(hy4_ldg_f32(batch.in[1] + i), _w, sums[1]); \
            sums[2] = __fmaf_rn(hy4_ldg_f32(batch.in[2] + i), _w, sums[2]); \
            sums[3] = __fmaf_rn(hy4_ldg_f32(batch.in[3] + i), _w, sums[3]); \
            sums[4] = __fmaf_rn(hy4_ldg_f32(batch.in[4] + i), _w, sums[4]); \
            sums[5] = __fmaf_rn(hy4_ldg_f32(batch.in[5] + i), _w, sums[5]); \
            sums[6] = __fmaf_rn(hy4_ldg_f32(batch.in[6] + i), _w, sums[6]); \
            sums[7] = __fmaf_rn(hy4_ldg_f32(batch.in[7] + i), _w, sums[7]); \
        } else { \
            for (uint32_t _m = 0; _m < k_tok; _m++) \
                sums[_m] = __fmaf_rn(hy4_ldg_f32(batch.in[_m] + i), _w, sums[_m]); \
        } \
    } while (0)

__global__ static void hy4_cuda_qgemm_iq2_xs_kernel(
        hy4_qgemm_batch8 batch, uint32_t k_tok,
        const uint8_t *__restrict__ raw, uint32_t n_in, uint32_t n_out) {
    __shared__ __align__(16) uint8_t s_grid[512 * 8];
    __shared__ __align__(16) uint8_t s_signs[128];
    __shared__ float s_red[HY4_QGEMM_TILE_M][HY4_CUDA_DEQUANT_CTA_THREADS];
    const int tid = (int)threadIdx.x;
    reinterpret_cast<uint4 *>(s_grid)[tid] =
            reinterpret_cast<const uint4 *>(c_hy4_iq2xs_grid_bytes)[tid];
    if (tid < 8)
        reinterpret_cast<uint4 *>(s_signs)[tid] =
                reinterpret_cast<const uint4 *>(c_hy4_ksigns_iq2xs)[tid];
    __syncthreads();

    const uint64_t row_blocks = n_in / HY4_CUDA_DEQUANT_QK_K;
    for (uint32_t row = blockIdx.x; row < n_out; row += gridDim.x) {
        float sums[HY4_QGEMM_TILE_M] = {0,0,0,0,0,0,0,0};
        uint64_t blk_idx = (uint64_t)row * row_blocks;
        for (uint32_t i = (uint32_t)tid; i < n_in; i += HY4_CUDA_DEQUANT_CTA_THREADS, blk_idx++) {
            const uint8_t *blk = raw + blk_idx * HY4_CUDA_DEQUANT_IQ2_XS_BLOCK_BYTES;
            HY4_ACCUM_KTOKENS(hy4_cuda_dequant_elem_iq2_xs(blk, tid, s_grid, s_signs));
        }
        hy4_dequant_reduce_ktokens(sums, k_tok, row, batch, s_red);
    }
}

#define HY4_DEFINE_QGEMM_KERNEL(NAME, BLOCK_BYTES, ELEM_EXPR) \
__global__ static void NAME( \
        hy4_qgemm_batch8 batch, uint32_t k_tok, \
        const uint8_t *__restrict__ raw, uint32_t n_in, uint32_t n_out) { \
    __shared__ float s_red[HY4_QGEMM_TILE_M][HY4_CUDA_DEQUANT_CTA_THREADS]; \
    const int tid = (int)threadIdx.x; \
    const uint64_t row_blocks = n_in / HY4_CUDA_DEQUANT_QK_K; \
    for (uint32_t row = blockIdx.x; row < n_out; row += gridDim.x) { \
        float sums[HY4_QGEMM_TILE_M] = {0,0,0,0,0,0,0,0}; \
        uint64_t sb = (uint64_t)row * row_blocks; \
        for (uint32_t i = (uint32_t)tid; i < n_in; i += HY4_CUDA_DEQUANT_CTA_THREADS, sb++) { \
            const uint8_t *blk = raw + sb * (uint64_t)(BLOCK_BYTES); \
            (void)blk; \
            HY4_ACCUM_KTOKENS(ELEM_EXPR); \
        } \
        hy4_dequant_reduce_ktokens(sums, k_tok, row, batch, s_red); \
    } \
}

HY4_DEFINE_QGEMM_KERNEL(hy4_cuda_qgemm_q2_k_kernel, HY4_CUDA_DEQUANT_Q2_K_BLOCK_BYTES,
                        hy4_cuda_dequant_elem_q2_k(blk, tid))
HY4_DEFINE_QGEMM_KERNEL(hy4_cuda_qgemm_q8_0_kernel, HY4_CUDA_DEQUANT_Q8_0_PER_256,
                        hy4_cuda_dequant_elem_q8_0(blk, 0, tid))
HY4_DEFINE_QGEMM_KERNEL(hy4_cuda_qgemm_q4_k_kernel, HY4_CUDA_DEQUANT_Q4_K_BLOCK_BYTES,
                        hy4_cuda_dequant_elem_q4_k(blk, tid))
HY4_DEFINE_QGEMM_KERNEL(hy4_cuda_qgemm_q6_k_kernel, HY4_CUDA_DEQUANT_Q6_K_BLOCK_BYTES,
                        hy4_cuda_dequant_elem_q6_k(blk, tid))

__global__ static void hy4_cuda_qgemm_bf16_kernel(
        hy4_qgemm_batch8 batch, uint32_t k_tok,
        const uint8_t *__restrict__ raw, uint32_t n_in, uint32_t n_out) {
    __shared__ float s_red[HY4_QGEMM_TILE_M][HY4_CUDA_DEQUANT_CTA_THREADS];
    const int tid = (int)threadIdx.x;
    for (uint32_t row = blockIdx.x; row < n_out; row += gridDim.x) {
        float sums[HY4_QGEMM_TILE_M] = {0,0,0,0,0,0,0,0};
        const uint64_t row_off = (uint64_t)row * n_in;
        for (uint32_t i = (uint32_t)tid; i < n_in; i += HY4_CUDA_DEQUANT_CTA_THREADS) {
            HY4_ACCUM_KTOKENS(hy4_cuda_dequant_elem_bf16(raw, row_off + i));
        }
        hy4_dequant_reduce_ktokens(sums, k_tok, row, batch, s_red);
    }
}

__global__ static void hy4_cuda_qgemm_f32_kernel(
        hy4_qgemm_batch8 batch, uint32_t k_tok,
        const float *__restrict__ w, uint32_t n_in, uint32_t n_out) {
    __shared__ float s_red[HY4_QGEMM_TILE_M][HY4_CUDA_DEQUANT_CTA_THREADS];
    const int tid = (int)threadIdx.x;
    for (uint32_t row = blockIdx.x; row < n_out; row += gridDim.x) {
        float sums[HY4_QGEMM_TILE_M] = {0,0,0,0,0,0,0,0};
        const float *row_ptr = w + (uint64_t)row * n_in;
        for (uint32_t i = (uint32_t)tid; i < n_in; i += HY4_CUDA_DEQUANT_CTA_THREADS) {
            HY4_ACCUM_KTOKENS(hy4_ldg_f32(row_ptr + i));
        }
        hy4_dequant_reduce_ktokens(sums, k_tok, row, batch, s_red);
    }
}

/* ---------------------------------------------------------------------------
 * Multi-expert single-token MoE kernels (launches all E<=8 experts at once on
 * gridDim.y = E, computing 2 gate rows + 2 up rows simultaneously per CTA).
 * --------------------------------------------------------------------------- */
__global__ static void hy4_cuda_moe_gu_iq2_xs_kernel(
        float *__restrict__ gate_all, float *__restrict__ up_all,
        const float *__restrict__ in, hy4_moe_gu_batch8 batch,
        uint32_t n_in, uint32_t n_out) {
    __shared__ __align__(16) uint8_t s_grid[512 * 8];
    __shared__ __align__(16) uint8_t s_signs[128];
    __shared__ float s_red[4][HY4_CUDA_DEQUANT_CTA_THREADS];
    const int tid = (int)threadIdx.x;
    reinterpret_cast<uint4 *>(s_grid)[tid] =
            reinterpret_cast<const uint4 *>(c_hy4_iq2xs_grid_bytes)[tid];
    if (tid < 8)
        reinterpret_cast<uint4 *>(s_signs)[tid] =
                reinterpret_cast<const uint4 *>(c_hy4_ksigns_iq2xs)[tid];
    __syncthreads();

    const uint32_t e = blockIdx.y;
    const uint8_t *g_raw = batch.g_raw[e];
    const uint8_t *u_raw = batch.u_raw[e];
    float *g_out = gate_all + (uint64_t)e * n_out;
    float *u_out = up_all   + (uint64_t)e * n_out;
    const uint64_t row_blocks = n_in / HY4_CUDA_DEQUANT_QK_K;
    const uint64_t row_stride = row_blocks * HY4_CUDA_DEQUANT_IQ2_XS_BLOCK_BYTES;
    const uint32_t n_pairs = (n_out + 1u) >> 1;

    for (uint32_t p = blockIdx.x; p < n_pairs; p += gridDim.x) {
        const uint32_t r0 = p << 1;
        const bool has1 = (r0 + 1u < n_out);
        float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
        const uint8_t *gp0 = g_raw + (uint64_t)r0 * row_stride;
        const uint8_t *up0 = u_raw + (uint64_t)r0 * row_stride;
        uint64_t boff = 0;
        if (has1) {
            const uint8_t *gp1 = gp0 + row_stride;
            const uint8_t *up1 = up0 + row_stride;
            for (uint32_t i = (uint32_t)tid; i < n_in;
                 i += HY4_CUDA_DEQUANT_CTA_THREADS, boff += HY4_CUDA_DEQUANT_IQ2_XS_BLOCK_BYTES) {
                const float xi = hy4_ldg_f32(in + i);
                g0 = __fmaf_rn(xi, hy4_cuda_dequant_elem_iq2_xs(gp0 + boff, tid, s_grid, s_signs), g0);
                g1 = __fmaf_rn(xi, hy4_cuda_dequant_elem_iq2_xs(gp1 + boff, tid, s_grid, s_signs), g1);
                u0 = __fmaf_rn(xi, hy4_cuda_dequant_elem_iq2_xs(up0 + boff, tid, s_grid, s_signs), u0);
                u1 = __fmaf_rn(xi, hy4_cuda_dequant_elem_iq2_xs(up1 + boff, tid, s_grid, s_signs), u1);
            }
        } else {
            for (uint32_t i = (uint32_t)tid; i < n_in;
                 i += HY4_CUDA_DEQUANT_CTA_THREADS, boff += HY4_CUDA_DEQUANT_IQ2_XS_BLOCK_BYTES) {
                const float xi = hy4_ldg_f32(in + i);
                g0 = __fmaf_rn(xi, hy4_cuda_dequant_elem_iq2_xs(gp0 + boff, tid, s_grid, s_signs), g0);
                u0 = __fmaf_rn(xi, hy4_cuda_dequant_elem_iq2_xs(up0 + boff, tid, s_grid, s_signs), u0);
            }
        }
        s_red[0][tid] = g0; s_red[1][tid] = g1; s_red[2][tid] = u0; s_red[3][tid] = u1;
        __syncthreads();
        const uint32_t w = (uint32_t)tid >> 5;
        const uint32_t lane = (uint32_t)tid & 31u;
        if (w < 4u) {
            const float tot = hy4_warp_reduce_from_smem256(s_red[w], lane);
            if (lane == 0u) {
                if (w == 0u)               g_out[r0]      = tot;
                else if (w == 1u && has1)  g_out[r0 + 1u] = tot;
                else if (w == 2u)          u_out[r0]      = tot;
                else if (w == 3u && has1)  u_out[r0 + 1u] = tot;
            }
        }
        __syncthreads();
    }
}

#define HY4_DEFINE_MOE_DN_MULTI_KERNEL(NAME, BLOCK_BYTES, ELEM_EXPR) \
__global__ static void NAME( \
        float *__restrict__ out_all, const float *__restrict__ mid_all, \
        hy4_moe_dn_batch8 batch, uint32_t n_in, uint32_t n_out) { \
    __shared__ float s_red[4][HY4_CUDA_DEQUANT_CTA_THREADS]; \
    const int tid = (int)threadIdx.x; \
    const uint32_t e = blockIdx.y; \
    const uint8_t *raw = batch.d_raw[e]; \
    const float *in = mid_all + (uint64_t)e * n_in; \
    float *out = out_all + (uint64_t)e * n_out; \
    const uint64_t row_blocks = n_in / HY4_CUDA_DEQUANT_QK_K; \
    const uint64_t row_stride = row_blocks * (uint64_t)(BLOCK_BYTES); \
    const uint32_t n_groups = (n_out + 3u) >> 2; \
    for (uint32_t g = blockIdx.x; g < n_groups; g += gridDim.x) { \
        const uint32_t r0 = g << 2; \
        float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f; \
        const uint8_t *p0 = raw + (uint64_t)r0 * row_stride; \
        if (r0 + 4u <= n_out) { \
            const uint8_t *p1 = p0 + row_stride, *p2 = p1 + row_stride, *p3 = p2 + row_stride; \
            uint64_t b = 0; \
            for (uint32_t i = (uint32_t)tid; i < n_in; i += HY4_CUDA_DEQUANT_CTA_THREADS, b++) { \
                const float xi = hy4_ldg_f32(in + i); \
                const uint64_t boff = b * (uint64_t)(BLOCK_BYTES); \
                { const uint8_t *blk = p0 + boff; const uint64_t sb = (uint64_t)r0 * row_blocks + b; (void)blk; (void)sb; sum0 = __fmaf_rn(xi, (ELEM_EXPR), sum0); } \
                { const uint8_t *blk = p1 + boff; const uint64_t sb = (uint64_t)(r0 + 1u) * row_blocks + b; (void)blk; (void)sb; sum1 = __fmaf_rn(xi, (ELEM_EXPR), sum1); } \
                { const uint8_t *blk = p2 + boff; const uint64_t sb = (uint64_t)(r0 + 2u) * row_blocks + b; (void)blk; (void)sb; sum2 = __fmaf_rn(xi, (ELEM_EXPR), sum2); } \
                { const uint8_t *blk = p3 + boff; const uint64_t sb = (uint64_t)(r0 + 3u) * row_blocks + b; (void)blk; (void)sb; sum3 = __fmaf_rn(xi, (ELEM_EXPR), sum3); } \
            } \
        } else { \
            const bool has1 = (r0 + 1u < n_out), has2 = (r0 + 2u < n_out); \
            uint64_t b = 0; \
            for (uint32_t i = (uint32_t)tid; i < n_in; i += HY4_CUDA_DEQUANT_CTA_THREADS, b++) { \
                const float xi = hy4_ldg_f32(in + i); \
                const uint64_t boff = b * (uint64_t)(BLOCK_BYTES); \
                { const uint8_t *blk = p0 + boff; const uint64_t sb = (uint64_t)r0 * row_blocks + b; (void)blk; (void)sb; sum0 = __fmaf_rn(xi, (ELEM_EXPR), sum0); } \
                if (has1) { const uint8_t *blk = p0 + row_stride + boff; const uint64_t sb = (uint64_t)(r0 + 1u) * row_blocks + b; (void)blk; (void)sb; sum1 = __fmaf_rn(xi, (ELEM_EXPR), sum1); } \
                if (has2) { const uint8_t *blk = p0 + 2ull * row_stride + boff; const uint64_t sb = (uint64_t)(r0 + 2u) * row_blocks + b; (void)blk; (void)sb; sum2 = __fmaf_rn(xi, (ELEM_EXPR), sum2); } \
            } \
        } \
        hy4_dequant_reduce_4rows(sum0, sum1, sum2, sum3, r0, n_out, out, s_red); \
    } \
}

__global__ static void hy4_cuda_moe_dn_iq2_xs_kernel(
        float *__restrict__ out_all, const float *__restrict__ mid_all,
        hy4_moe_dn_batch8 batch, uint32_t n_in, uint32_t n_out) {
    __shared__ __align__(16) uint8_t s_grid[512 * 8];
    __shared__ __align__(16) uint8_t s_signs[128];
    __shared__ float s_red[4][HY4_CUDA_DEQUANT_CTA_THREADS];
    const int tid = (int)threadIdx.x;
    reinterpret_cast<uint4 *>(s_grid)[tid] =
            reinterpret_cast<const uint4 *>(c_hy4_iq2xs_grid_bytes)[tid];
    if (tid < 8)
        reinterpret_cast<uint4 *>(s_signs)[tid] =
                reinterpret_cast<const uint4 *>(c_hy4_ksigns_iq2xs)[tid];
    __syncthreads();

    const uint32_t e = blockIdx.y;
    const uint8_t *raw = batch.d_raw[e];
    const float *in = mid_all + (uint64_t)e * n_in;
    float *out = out_all + (uint64_t)e * n_out;
    const uint64_t row_blocks = n_in / HY4_CUDA_DEQUANT_QK_K;
    const uint64_t row_stride = row_blocks * HY4_CUDA_DEQUANT_IQ2_XS_BLOCK_BYTES;
    const uint32_t n_groups = (n_out + 3u) >> 2;
    for (uint32_t g = blockIdx.x; g < n_groups; g += gridDim.x) {
        const uint32_t r0 = g << 2;
        float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
        const uint8_t *p0 = raw + (uint64_t)r0 * row_stride;
        if (r0 + 4u <= n_out) {
            const uint8_t *p1 = p0 + row_stride, *p2 = p1 + row_stride, *p3 = p2 + row_stride;
            uint64_t boff = 0;
            for (uint32_t i = (uint32_t)tid; i < n_in;
                 i += HY4_CUDA_DEQUANT_CTA_THREADS, boff += HY4_CUDA_DEQUANT_IQ2_XS_BLOCK_BYTES) {
                const float xi = hy4_ldg_f32(in + i);
                sum0 = __fmaf_rn(xi, hy4_cuda_dequant_elem_iq2_xs(p0 + boff, tid, s_grid, s_signs), sum0);
                sum1 = __fmaf_rn(xi, hy4_cuda_dequant_elem_iq2_xs(p1 + boff, tid, s_grid, s_signs), sum1);
                sum2 = __fmaf_rn(xi, hy4_cuda_dequant_elem_iq2_xs(p2 + boff, tid, s_grid, s_signs), sum2);
                sum3 = __fmaf_rn(xi, hy4_cuda_dequant_elem_iq2_xs(p3 + boff, tid, s_grid, s_signs), sum3);
            }
        } else {
            const bool has1 = (r0 + 1u < n_out), has2 = (r0 + 2u < n_out);
            uint64_t boff = 0;
            for (uint32_t i = (uint32_t)tid; i < n_in;
                 i += HY4_CUDA_DEQUANT_CTA_THREADS, boff += HY4_CUDA_DEQUANT_IQ2_XS_BLOCK_BYTES) {
                const float xi = hy4_ldg_f32(in + i);
                sum0 = __fmaf_rn(xi, hy4_cuda_dequant_elem_iq2_xs(p0 + boff, tid, s_grid, s_signs), sum0);
                if (has1) sum1 = __fmaf_rn(xi, hy4_cuda_dequant_elem_iq2_xs(p0 + row_stride + boff, tid, s_grid, s_signs), sum1);
                if (has2) sum2 = __fmaf_rn(xi, hy4_cuda_dequant_elem_iq2_xs(p0 + 2ull * row_stride + boff, tid, s_grid, s_signs), sum2);
            }
        }
        hy4_dequant_reduce_4rows(sum0, sum1, sum2, sum3, r0, n_out, out, s_red);
    }
}

HY4_DEFINE_MOE_DN_MULTI_KERNEL(hy4_cuda_moe_dn_q2_k_kernel, HY4_CUDA_DEQUANT_Q2_K_BLOCK_BYTES,
                               hy4_cuda_dequant_elem_q2_k(blk, tid))
HY4_DEFINE_MOE_DN_MULTI_KERNEL(hy4_cuda_moe_dn_q4_k_kernel, HY4_CUDA_DEQUANT_Q4_K_BLOCK_BYTES,
                               hy4_cuda_dequant_elem_q4_k(blk, tid))
HY4_DEFINE_MOE_DN_MULTI_KERNEL(hy4_cuda_moe_dn_q6_k_kernel, HY4_CUDA_DEQUANT_Q6_K_BLOCK_BYTES,
                               hy4_cuda_dequant_elem_q6_k(blk, tid))

/* ---------------------------------------------------------------------------
 * non-routed layer-tensor upload switch + counters.
 * --------------------------------------------------------------------------- */
static int hy4_p6_layer_enabled(void) {
    const char *s = getenv("HY4_STREAM_LAYER_DEQUANT");
    return (s && *s && atoi(s) != 0) ? 1 : 0;
}

struct hy4_p6_layer_stats {
    uint64_t device_tensors, device_raw_bytes, device_f32_bytes;
    uint64_t host_tensors,   host_raw_bytes,   host_f32_bytes;
};
static hy4_p6_layer_stats g_p6_stats;      /* zero-initialised */
static bool               g_p6_stats_on = false;
static bool               g_p6_stats_registered = false;

static void hy4_p6_stats_report(void) {
    if (!g_p6_stats_on) return;
    fprintf(stderr,
            "hy4: layer dequant stats: device tensors=%llu raw=%lluB f32=%lluB "
            "host-fallback tensors=%llu raw=%lluB f32=%lluB\n",
            (unsigned long long)g_p6_stats.device_tensors,
            (unsigned long long)g_p6_stats.device_raw_bytes,
            (unsigned long long)g_p6_stats.device_f32_bytes,
            (unsigned long long)g_p6_stats.host_tensors,
            (unsigned long long)g_p6_stats.host_raw_bytes,
            (unsigned long long)g_p6_stats.host_f32_bytes);
}

int hy4_cuda_dequant_layer_upload_enabled(void) {
    static const int cached = hy4_p6_layer_enabled();
    if (!g_p6_stats_registered) {
        const char *s = getenv("HY4_STREAM_LAYER_DEQUANT_STATS");
        g_p6_stats_on = (s && *s && atoi(s) != 0);
        if (g_p6_stats_on) atexit(hy4_p6_stats_report);
        g_p6_stats_registered = true;
    }
    return cached;
}

void hy4_cuda_dequant_layer_upload_note(uint32_t type, int on_device,
                                        uint64_t raw_bytes, uint64_t f32_bytes) {
    if (!on_device) {
        /* Expected for Q6_K (only 3 tensors, layer 0). One line per type,
         * so a future GGUF with an unported type is visible immediately
         * rather than silently falling back for every tensor. */
        static uint32_t warned[8] = {0};
        static int n_warned = 0;
        uint32_t seen = 0;
        int i;
        for (i = 0; i < n_warned; i++) if (warned[i] == type) { seen = 1; break; }
        if (!seen) {
            if (n_warned < 8) warned[n_warned++] = type;
            fprintf(stderr,
                    "hy4: layer dequant: no device kernel for type %s (%u); "
                    "using the host fallback for these tensors\n",
                    hy4_cuda_dequant_type_name(type), type);
        }
    }
    if (!g_p6_stats_on) return;
    if (on_device) {
        g_p6_stats.device_tensors++;
        g_p6_stats.device_raw_bytes += raw_bytes;
        g_p6_stats.device_f32_bytes += f32_bytes;
    } else {
        g_p6_stats.host_tensors++;
        g_p6_stats.host_raw_bytes += raw_bytes;
        g_p6_stats.host_f32_bytes += f32_bytes;
    }
}

/* Bytes per 256-ELEMENT superblock (F32: 4 bytes per single element).
 * Q8_0's native 32-element block is 34 B, so 8 of them = 272 B. */
int hy4_cuda_dequant_block_bytes(uint32_t type) {
    switch (type) {
    case HY4_TENSOR_F32:    return 4;
    case HY4_TENSOR_IQ2_XS: return (int)HY4_CUDA_DEQUANT_IQ2_XS_BLOCK_BYTES;
    case HY4_TENSOR_Q2_K:   return (int)HY4_CUDA_DEQUANT_Q2_K_BLOCK_BYTES;
    case HY4_TENSOR_Q8_0:   return (int)HY4_CUDA_DEQUANT_Q8_0_PER_256;
    case HY4_TENSOR_Q4_K:   return (int)HY4_CUDA_DEQUANT_Q4_K_BLOCK_BYTES;
    case HY4_TENSOR_Q6_K:   return (int)HY4_CUDA_DEQUANT_Q6_K_BLOCK_BYTES;
    case HY4_TENSOR_BF16:   return (int)HY4_CUDA_DEQUANT_BF16_PER_256;
    default:                return 0;   /* Q5_K / F16 -> host fallback */
    }
}

const char *hy4_cuda_dequant_type_name(uint32_t type) {
    switch (type) {
    case HY4_TENSOR_F32:    return "f32";
    case HY4_TENSOR_IQ2_XS: return "iq2xs";
    case HY4_TENSOR_Q2_K:   return "q2k";
    case HY4_TENSOR_Q8_0:   return "q8_0";
    case HY4_TENSOR_Q4_K:   return "q4_k";
    case HY4_TENSOR_Q6_K:   return "q6_k";
    case HY4_TENSOR_BF16:   return "bf16";
    /* Host-fallback types are named too: the once-per-type fallback
     * notice must say "Q5_K", not "unknown (13)". */
    case HY4_TENSOR_Q5_K:   return "q5_k(host-only)";
    case HY4_TENSOR_Q8_K:   return "q8_k(host-only)";
    case HY4_TENSOR_F16:    return "f16(host-only)";
    default:                return "unknown";
    }
}

int hy4_cuda_dequant_expand(uint32_t type, const uint8_t *d_raw,
                            float *d_out, uint64_t n_elements,
                            cudaStream_t stream) {
    if (!d_raw || !d_out || !n_elements) return -1;
    if (n_elements > UINT64_MAX / sizeof(float)) return -1;

    if (type == HY4_TENSOR_F32) {
        /* Synthetic all-F32 GGUF: the "compressed" bytes ARE the F32
         * values, so expansion is just a device-to-device copy. */
        return cudaMemcpyAsync(d_out, d_raw, (size_t)n_elements * sizeof(float),
                               cudaMemcpyDeviceToDevice, stream) == cudaSuccess ? 0 : -3;
    }
    if (type == HY4_TENSOR_BF16) {
        uint64_t g = (n_elements + HY4_CUDA_DEQUANT_CTA_THREADS - 1) /
                     HY4_CUDA_DEQUANT_CTA_THREADS;
        if (g > 4096) g = 4096;
        hy4_cuda_dequant_bf16_kernel<<<(unsigned)g, HY4_CUDA_DEQUANT_CTA_THREADS,
                                       0, stream>>>(d_raw, d_out, n_elements);
        return cudaGetLastError() == cudaSuccess ? 0 : -3;
    }
    const int bb = hy4_cuda_dequant_block_bytes(type);
    if (!bb) return -2;                          /* never guess a quant type */
    if (n_elements % HY4_CUDA_DEQUANT_QK_K != 0) return -4;

    const uint64_t nblocks = n_elements / HY4_CUDA_DEQUANT_QK_K;
    if (nblocks > UINT64_MAX / (uint64_t)bb) return -1;
    if (type == HY4_TENSOR_IQ2_XS && hy4_cuda_dequant_tables_init() != 0) return -5;

    uint64_t grid64 = (nblocks + HY4_CUDA_DEQUANT_CTA_BLOCKS - 1) /
                      HY4_CUDA_DEQUANT_CTA_BLOCKS;
    if (grid64 > 4096) grid64 = 4096;
    if (grid64 == 0) grid64 = 1;

    if (type == HY4_TENSOR_IQ2_XS) {
        hy4_cuda_dequant_iq2_xs_kernel<<<(unsigned)grid64,
                                         HY4_CUDA_DEQUANT_CTA_THREADS,
                                         0, stream>>>(d_raw, d_out, nblocks);
    } else if (type == HY4_TENSOR_Q8_0) {
        hy4_cuda_dequant_q8_0_kernel<<<(unsigned)grid64,
                                       HY4_CUDA_DEQUANT_CTA_THREADS,
                                       0, stream>>>(d_raw, d_out, nblocks);
    } else if (type == HY4_TENSOR_Q4_K) {
        hy4_cuda_dequant_q4_k_kernel<<<(unsigned)grid64,
                                       HY4_CUDA_DEQUANT_CTA_THREADS,
                                       0, stream>>>(d_raw, d_out, nblocks);
    } else if (type == HY4_TENSOR_Q6_K) {
        hy4_cuda_dequant_q6_k_kernel<<<(unsigned)grid64,
                                       HY4_CUDA_DEQUANT_CTA_THREADS,
                                       0, stream>>>(d_raw, d_out, nblocks);
    } else {
        hy4_cuda_dequant_q2_k_kernel<<<(unsigned)grid64,
                                       HY4_CUDA_DEQUANT_CTA_THREADS,
                                       0, stream>>>(d_raw, d_out, nblocks);
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -3;
}

static int hy4_fused_qgemv_env(void) {
    const char *s = getenv("HY4_FUSED_QGEMV");
    if (s && *s) return atoi(s) != 0 ? 1 : 0;
    return 1; /* default ON: 0-ULP bit-exact, eliminates F32 expand + VRAM */
}

int hy4_cuda_fused_qgemv_enabled(void) {
    static const int cached = hy4_fused_qgemv_env();
    return cached;
}

/* ---------------------------------------------------------------------------
 * Fast Q8_1 + __dp4a Warp-per-Row GEMV / GEMM / Multi-Expert MoE + Q6_K->Q4_K
 * slot transcoder (`HY4_FAST_QGEMV=1` or `HY4_FAST=1`; default OFF keeps all
 * paths 100% 0-ULP bit-identical).
 * --------------------------------------------------------------------------- */
static int g_fast_qgemv_override = -1;

static int hy4_fast_qgemv_env(void) {
    const char *s = getenv("HY4_FAST_QGEMV");
    if (s && *s) return atoi(s) != 0 ? 1 : 0;
    const char *f = getenv("HY4_FAST");
    if (f && *f) return atoi(f) != 0 ? 1 : 0;
    return 0;
}

int hy4_cuda_fast_qgemv_enabled(void) {
    if (g_fast_qgemv_override >= 0) return g_fast_qgemv_override;
    static const int cached = hy4_fast_qgemv_env();
    return cached;
}

void hy4_cuda_set_fast_qgemv_override(int mode) {
    g_fast_qgemv_override = mode;
}

struct __align__(8) hy4_block_q8_1 {
    float   d;      /* amax / 127.0f */
    float   s;      /* d * sum_{i=0..31} qs[i] */
    int32_t qs[8];  /* 32 signed int8 values packed 4 per int32 */
};

static hy4_block_q8_1 *g_q8_1_dev = NULL;
static size_t          g_q8_1_cap_blocks = 0;
static bool            g_q8_1_atexit_reg = false;

void hy4_cuda_dequant_scratch_release(void) {
    if (g_q8_1_dev) {
        cudaFree(g_q8_1_dev);
        g_q8_1_dev = NULL;
    }
    g_q8_1_cap_blocks = 0;
}

static hy4_block_q8_1 *hy4_q8_1_scratch_ensure(size_t need_blocks) {
    if (need_blocks == 0) return NULL;
    if (g_q8_1_dev && g_q8_1_cap_blocks >= need_blocks) return g_q8_1_dev;
    /* Pre-size to at least 32K blocks (~1.25 MiB = 64 vectors of dim 16384)
     * so normal inference allocates once and never resizes mid-run. */
    size_t alloc_blocks = need_blocks < 32768u ? 32768u : need_blocks;
    if (g_q8_1_dev) {
        cudaDeviceSynchronize();
        cudaFree(g_q8_1_dev);
        g_q8_1_dev = NULL;
        g_q8_1_cap_blocks = 0;
    }
    if (cudaMalloc((void **)&g_q8_1_dev, alloc_blocks * sizeof(hy4_block_q8_1)) != cudaSuccess) {
        g_q8_1_dev = NULL;
        return NULL;
    }
    g_q8_1_cap_blocks = alloc_blocks;
    if (!g_q8_1_atexit_reg) {
        g_q8_1_atexit_reg = true;
        atexit(hy4_cuda_dequant_scratch_release);
    }
    return g_q8_1_dev;
}

__device__ __forceinline__ int hy4_dp4a(int a, int b, int c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    return __dp4a(a, b, c);
#else
    const int8_t *pa = (const int8_t *)&a;
    const int8_t *pb = (const int8_t *)&b;
    return c + (int)pa[0] * (int)pb[0] + (int)pa[1] * (int)pb[1]
             + (int)pa[2] * (int)pb[2] + (int)pa[3] * (int)pb[3];
#endif
}

__device__ __forceinline__ uint16_t hy4_load_u16_ua(const uint8_t *p) {
    if ((((uintptr_t)p) & 1u) == 0u) return __ldg((const uint16_t *)p);
    return (uint16_t)hy4_ldg_u8(p) | ((uint16_t)hy4_ldg_u8(p + 1) << 8);
}

__device__ __forceinline__ uint32_t hy4_load_u32_ua(const uint8_t *p) {
    if ((((uintptr_t)p) & 3u) == 0u) return __ldg((const uint32_t *)p);
    if ((((uintptr_t)p) & 1u) == 0u) {
        const uint16_t lo = __ldg((const uint16_t *)p);
        const uint16_t hi = __ldg((const uint16_t *)(p + 2));
        return (uint32_t)lo | ((uint32_t)hi << 16);
    }
    return (uint32_t)hy4_ldg_u8(p) |
           ((uint32_t)hy4_ldg_u8(p + 1) << 8) |
           ((uint32_t)hy4_ldg_u8(p + 2) << 16) |
           ((uint32_t)hy4_ldg_u8(p + 3) << 24);
}

__device__ __forceinline__ uint16_t hy4_cuda_fp32_to_fp16_bits(float f) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 530
    uint16_t h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
    return h;
#else
    union { float f; uint32_t u; } v = { f };
    uint32_t sign = (v.u >> 16) & 0x8000u;
    int exp = (int)((v.u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = v.u & 0x7FFFFFu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7BFFu);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (mant >> 13));
#endif
}

__device__ __forceinline__ float hy4_warp_sum_f32(float v) {
    v += __shfl_down_sync(0xffffffffu, v, 16);
    v += __shfl_down_sync(0xffffffffu, v, 8);
    v += __shfl_down_sync(0xffffffffu, v, 4);
    v += __shfl_down_sync(0xffffffffu, v, 2);
    v += __shfl_down_sync(0xffffffffu, v, 1);
    return v;
}

__device__ __forceinline__ void hy4_quantize_q8_1_warp(
        hy4_block_q8_1 *dst, const float *src32, uint32_t lane) {
    const float val = hy4_ldg_f32(src32 + lane);
    float amax = fabsf(val);
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 16));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    const float d  = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(val * id);
    if (q >  127) q =  127;
    if (q < -127) q = -127;

    const uint32_t uq = (uint32_t)(uint8_t)(int8_t)q;
    uint32_t p = uq;
    p |= __shfl_down_sync(0xffffffffu, uq, 1) << 8;
    p |= __shfl_down_sync(0xffffffffu, uq, 2) << 16;
    p |= __shfl_down_sync(0xffffffffu, uq, 3) << 24;
    if ((lane & 3u) == 0u) dst->qs[lane >> 2] = (int32_t)p;

    int sum_q = q;
    sum_q += __shfl_xor_sync(0xffffffffu, sum_q, 16);
    sum_q += __shfl_xor_sync(0xffffffffu, sum_q, 8);
    sum_q += __shfl_xor_sync(0xffffffffu, sum_q, 4);
    sum_q += __shfl_xor_sync(0xffffffffu, sum_q, 2);
    sum_q += __shfl_xor_sync(0xffffffffu, sum_q, 1);
    if (lane == 0u) {
        dst->d = d;
        dst->s = d * (float)sum_q;
    }
}

__global__ static void hy4_quantize_q8_1_strided_kernel(
        hy4_block_q8_1 *__restrict__ out_all,
        const float *__restrict__ in_all,
        uint32_t n_blocks32, uint32_t n_vecs) {
    const uint32_t v = blockIdx.y;
    if (v >= n_vecs) return;
    const uint32_t w = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t b32 = blockIdx.x * 8u + w;
    if (b32 >= n_blocks32) return;
    hy4_quantize_q8_1_warp(out_all + (uint64_t)v * n_blocks32 + b32,
                           in_all  + (uint64_t)v * (n_blocks32 * 32u) + b32 * 32u,
                           lane);
}

__global__ static void hy4_quantize_q8_1_batch_kernel(
        hy4_block_q8_1 *__restrict__ out_all,
        hy4_qgemm_batch8 batch, uint32_t k_tok, uint32_t n_blocks32) {
    const uint32_t m = blockIdx.y;
    if (m >= k_tok) return;
    const uint32_t w = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t b32 = blockIdx.x * 8u + w;
    if (b32 >= n_blocks32) return;
    hy4_quantize_q8_1_warp(out_all + (uint64_t)m * n_blocks32 + b32,
                           batch.in[m] + b32 * 32u, lane);
}

/* All bytes in hy4_iq2xs_grid are odd integers in [8, 43], so bitwise-invert + 1
 * on negative lanes never overflows out of bit 7. */
__device__ __forceinline__ int32_t hy4_iq2_apply_signs4(uint32_t g4, uint32_t s4) {
    const uint32_t ones = (s4 * 0x00204081u) & 0x01010101u;
    const uint32_t mask = ones * 0xFFu;
    return (int32_t)((g4 ^ mask) + ones);
}

__device__ __forceinline__ void hy4_unpack_iq2_xs_lane(
        const uint8_t *blk, uint32_t lane,
        const uint2 *s_grid_u2, const uint8_t *s_signs,
        int32_t *w0_out, int32_t *w1_out, float *scale_out) {
    const float d = hy4_cuda_dequant_fp16_to_fp32(hy4_load_u16_ua(blk));
    const uint16_t qval = hy4_load_u16_ua(blk + 2u + 2u * lane);
    const uint8_t sc = blk[66u + (lane >> 2)];
    const float nib = (float)(((lane & 3u) < 2u) ? (sc & 0xFu) : (sc >> 4));
    *scale_out = d * (0.5f + nib) * 0.25f;
    const uint2 g8 = s_grid_u2[qval & 511u];
    const uint32_t signs = (uint32_t)s_signs[qval >> 9];
    *w0_out = hy4_iq2_apply_signs4(g8.x, signs & 0xFu);
    *w1_out = hy4_iq2_apply_signs4(g8.y, (signs >> 4) & 0xFu);
}

__device__ __forceinline__ void hy4_unpack_q8_0_lane(
        const uint8_t *blk256, uint32_t lane,
        int32_t *w0_out, int32_t *w1_out, float *scale_out) {
    const uint8_t *nb = blk256 + (lane >> 2) * HY4_CUDA_DEQUANT_Q8_0_BLOCK_BYTES;
    *scale_out = hy4_cuda_dequant_fp16_to_fp32(hy4_load_u16_ua(nb));
    const uint8_t *qp = nb + 2u + ((lane & 3u) << 3);
    *w0_out = (int32_t)hy4_load_u32_ua(qp);
    *w1_out = (int32_t)hy4_load_u32_ua(qp + 4u);
}

__device__ __forceinline__ void hy4_unpack_q4_k_lane(
        const uint8_t *blk, uint32_t lane,
        int32_t *w0_out, int32_t *w1_out, float *dl_out, float *ml_out) {
    const float d    = hy4_cuda_dequant_fp16_to_fp32(hy4_load_u16_ua(blk));
    const float dmin = hy4_cuda_dequant_fp16_to_fp32(hy4_load_u16_ua(blk + 2u));
    uint8_t sc, m;
    hy4_cuda_scale_min_k4((int)(lane >> 2), blk + 4u, &sc, &m);
    *dl_out = d * (float)sc;
    *ml_out = ((lane & 3u) == 0u) ? (dmin * (float)m) : 0.0f;
    const uint32_t g = lane >> 3;
    const uint32_t hi = (lane >> 2) & 1u;
    const uint8_t *qp = blk + 16u + g * 32u + ((lane & 3u) << 3);
    const uint32_t qw0 = hy4_load_u32_ua(qp);
    const uint32_t qw1 = hy4_load_u32_ua(qp + 4u);
    *w0_out = (int32_t)(hi ? ((qw0 >> 4) & 0x0F0F0F0Fu) : (qw0 & 0x0F0F0F0Fu));
    *w1_out = (int32_t)(hi ? ((qw1 >> 4) & 0x0F0F0F0Fu) : (qw1 & 0x0F0F0F0Fu));
}

__device__ __forceinline__ void hy4_unpack_q6_k_lane(
        const uint8_t *blk, uint32_t lane,
        int32_t *w0_out, int32_t *w1_out, float *scale_out) {
    const float d = hy4_cuda_dequant_fp16_to_fp32(hy4_load_u16_ua(blk + 208u));
    const uint32_t n = lane >> 4;
    const uint32_t quarter = (lane >> 2) & 3u;
    const uint32_t rem32 = (lane & 3u) << 3;
    const uint8_t *ql = blk + n * 64u + ((quarter & 1u) ? 32u : 0u) + rem32;
    const uint8_t *qh = blk + 128u + n * 32u + rem32;
    const int8_t *sc = (const int8_t *)(blk + 192u + n * 8u);
    *scale_out = d * (float)sc[(rem32 >> 4) + 2u * quarter];
    const uint32_t qw0 = hy4_load_u32_ua(ql), qw1 = hy4_load_u32_ua(ql + 4u);
    const uint32_t hw0 = hy4_load_u32_ua(qh), hw1 = hy4_load_u32_ua(qh + 4u);
    const uint32_t lo0 = (quarter & 2u) ? ((qw0 >> 4) & 0x0F0F0F0Fu) : (qw0 & 0x0F0F0F0Fu);
    const uint32_t lo1 = (quarter & 2u) ? ((qw1 >> 4) & 0x0F0F0F0Fu) : (qw1 & 0x0F0F0F0Fu);
    const uint32_t sh = 2u * quarter;
    const uint32_t u6_0 = lo0 | (((hw0 >> sh) & 0x03030303u) << 4);
    const uint32_t u6_1 = lo1 | (((hw1 >> sh) & 0x03030303u) << 4);
    *w0_out = (int32_t)((u6_0 & 0x1F1F1F1Fu) | (((~u6_0) & 0x20202020u) * 7u));
    *w1_out = (int32_t)((u6_1 & 0x1F1F1F1Fu) | (((~u6_1) & 0x20202020u) * 7u));
}

__device__ __forceinline__ void hy4_unpack_q2_k_lane(
        const uint8_t *blk, uint32_t lane,
        int32_t *w0_out, int32_t *w1_out, float *dl_out, float *ml_out) {
    const float d    = hy4_cuda_dequant_fp16_to_fp32(hy4_load_u16_ua(blk + 80u));
    const float dmin = hy4_cuda_dequant_fp16_to_fp32(hy4_load_u16_ua(blk + 82u));
    const uint32_t g = lane >> 4;
    const uint32_t j2 = (lane >> 2) & 3u;
    const uint32_t half = (lane >> 1) & 1u;
    const uint32_t ll = (lane & 1u) << 3;
    const uint8_t sc = blk[g * 8u + j2 * 2u + half];
    *dl_out = d * (float)(sc & 0xFu);
    *ml_out = dmin * (float)(sc >> 4);
    const uint8_t *qp = blk + 16u + g * 32u + half * 16u + ll;
    const uint32_t shift = j2 << 1;
    *w0_out = (int32_t)((hy4_load_u32_ua(qp) >> shift) & 0x03030303u);
    *w1_out = (int32_t)((hy4_load_u32_ua(qp + 4u) >> shift) & 0x03030303u);
}

/* Warp-per-2-rows __dp4a GEMV (16 rows per 256-thread CTA, 0 shared-memory
 * reduction barriers). */
__global__ static void hy4_cuda_fast_qgemv_iq2_xs_kernel(
        float *__restrict__ out, const hy4_block_q8_1 *__restrict__ x_q8,
        const uint8_t *__restrict__ raw, uint32_t n_in, uint32_t n_out) {
    __shared__ __align__(16) uint8_t s_grid[512 * 8];
    __shared__ __align__(16) uint8_t s_signs[128];
    const uint32_t tid = threadIdx.x;
    reinterpret_cast<uint4 *>(s_grid)[tid] =
            reinterpret_cast<const uint4 *>(c_hy4_iq2xs_grid_bytes)[tid];
    if (tid < 8u)
        reinterpret_cast<uint4 *>(s_signs)[tid] =
                reinterpret_cast<const uint4 *>(c_hy4_ksigns_iq2xs)[tid];
    __syncthreads();
    const uint2 *s_grid_u2 = reinterpret_cast<const uint2 *>(s_grid);

    const uint32_t w = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t sub2 = (lane & 3u) << 1;
    const uint64_t row_blocks = n_in / HY4_CUDA_DEQUANT_QK_K;
    const uint64_t row_stride = row_blocks * HY4_CUDA_DEQUANT_IQ2_XS_BLOCK_BYTES;
    const uint32_t n_cta_tiles = (n_out + 15u) >> 4;

    for (uint32_t tile = blockIdx.x; tile < n_cta_tiles; tile += gridDim.x) {
        const uint32_t r0 = (tile << 4) + (w << 1);
        if (r0 >= n_out) continue;
        const bool has1 = (r0 + 1u < n_out);
        float sum0 = 0.0f, sum1 = 0.0f;
        const uint8_t *p0 = raw + (uint64_t)r0 * row_stride;
        const uint8_t *p1 = p0 + row_stride;
        for (uint64_t b = 0; b < row_blocks; b++) {
            const hy4_block_q8_1 &xq = x_q8[b * 8u + (lane >> 2)];
            const int q0 = xq.qs[sub2], q1 = xq.qs[sub2 + 1u];
            const float dx = xq.d;
            const uint64_t boff = b * HY4_CUDA_DEQUANT_IQ2_XS_BLOCK_BYTES;
            int32_t w0, w1; float sc;
            hy4_unpack_iq2_xs_lane(p0 + boff, lane, s_grid_u2, s_signs, &w0, &w1, &sc);
            sum0 += (sc * dx) * (float)hy4_dp4a(w0, q0, hy4_dp4a(w1, q1, 0));
            if (has1) {
                hy4_unpack_iq2_xs_lane(p1 + boff, lane, s_grid_u2, s_signs, &w0, &w1, &sc);
                sum1 += (sc * dx) * (float)hy4_dp4a(w0, q0, hy4_dp4a(w1, q1, 0));
            }
        }
        sum0 = hy4_warp_sum_f32(sum0);
        if (has1) sum1 = hy4_warp_sum_f32(sum1);
        if (lane == 0u) {
            out[r0] = sum0;
            if (has1) out[r0 + 1u] = sum1;
        }
    }
}

__device__ __forceinline__ float hy4_fast_dot_q8_0(
        const uint8_t *blk, uint32_t lane, int q0, int q1, float dx, float sx) {
    (void)sx;
    int32_t w0, w1; float sc;
    hy4_unpack_q8_0_lane(blk, lane, &w0, &w1, &sc);
    return (sc * dx) * (float)hy4_dp4a(w0, q0, hy4_dp4a(w1, q1, 0));
}

__device__ __forceinline__ float hy4_fast_dot_q4_k(
        const uint8_t *blk, uint32_t lane, int q0, int q1, float dx, float sx) {
    int32_t w0, w1; float dl, ml;
    hy4_unpack_q4_k_lane(blk, lane, &w0, &w1, &dl, &ml);
    return (dl * dx) * (float)hy4_dp4a(w0, q0, hy4_dp4a(w1, q1, 0)) - ml * sx;
}

__device__ __forceinline__ float hy4_fast_dot_q6_k(
        const uint8_t *blk, uint32_t lane, int q0, int q1, float dx, float sx) {
    (void)sx;
    int32_t w0, w1; float sc;
    hy4_unpack_q6_k_lane(blk, lane, &w0, &w1, &sc);
    return (sc * dx) * (float)hy4_dp4a(w0, q0, hy4_dp4a(w1, q1, 0));
}

__device__ __forceinline__ float hy4_fast_dot_q2_k(
        const uint8_t *blk, uint32_t lane, int q0, int q1, float dx, float sx) {
    (void)sx;
    int32_t w0, w1; float dl, ml;
    hy4_unpack_q2_k_lane(blk, lane, &w0, &w1, &dl, &ml);
    const int qs2 = hy4_dp4a(0x01010101, q0, hy4_dp4a(0x01010101, q1, 0));
    return dx * (dl * (float)hy4_dp4a(w0, q0, hy4_dp4a(w1, q1, 0)) - ml * (float)qs2);
}

#define HY4_DEFINE_FAST_QGEMV_KERNEL(NAME, BLOCK_BYTES, DOT_FN) \
__global__ static void NAME( \
        float *__restrict__ out, const hy4_block_q8_1 *__restrict__ x_q8, \
        const uint8_t *__restrict__ raw, uint32_t n_in, uint32_t n_out) { \
    const uint32_t w = threadIdx.x >> 5; \
    const uint32_t lane = threadIdx.x & 31u; \
    const uint32_t sub2 = (lane & 3u) << 1; \
    const uint64_t row_blocks = n_in / HY4_CUDA_DEQUANT_QK_K; \
    const uint64_t row_stride = row_blocks * (uint64_t)(BLOCK_BYTES); \
    const uint32_t n_cta_tiles = (n_out + 15u) >> 4; \
    for (uint32_t tile = blockIdx.x; tile < n_cta_tiles; tile += gridDim.x) { \
        const uint32_t r0 = (tile << 4) + (w << 1); \
        if (r0 >= n_out) continue; \
        const bool has1 = (r0 + 1u < n_out); \
        float sum0 = 0.0f, sum1 = 0.0f; \
        const uint8_t *p0 = raw + (uint64_t)r0 * row_stride; \
        const uint8_t *p1 = p0 + row_stride; \
        for (uint64_t b = 0; b < row_blocks; b++) { \
            const hy4_block_q8_1 &xq = x_q8[b * 8u + (lane >> 2)]; \
            const int q0 = xq.qs[sub2], q1 = xq.qs[sub2 + 1u]; \
            const float dx = xq.d, sx = xq.s; \
            const uint64_t boff = b * (uint64_t)(BLOCK_BYTES); \
            sum0 += DOT_FN(p0 + boff, lane, q0, q1, dx, sx); \
            if (has1) sum1 += DOT_FN(p1 + boff, lane, q0, q1, dx, sx); \
        } \
        sum0 = hy4_warp_sum_f32(sum0); \
        if (has1) sum1 = hy4_warp_sum_f32(sum1); \
        if (lane == 0u) { \
            out[r0] = sum0; \
            if (has1) out[r0 + 1u] = sum1; \
        } \
    } \
}

HY4_DEFINE_FAST_QGEMV_KERNEL(hy4_cuda_fast_qgemv_q8_0_kernel, HY4_CUDA_DEQUANT_Q8_0_PER_256, hy4_fast_dot_q8_0)
HY4_DEFINE_FAST_QGEMV_KERNEL(hy4_cuda_fast_qgemv_q4_k_kernel, HY4_CUDA_DEQUANT_Q4_K_BLOCK_BYTES, hy4_fast_dot_q4_k)
HY4_DEFINE_FAST_QGEMV_KERNEL(hy4_cuda_fast_qgemv_q6_k_kernel, HY4_CUDA_DEQUANT_Q6_K_BLOCK_BYTES, hy4_fast_dot_q6_k)
HY4_DEFINE_FAST_QGEMV_KERNEL(hy4_cuda_fast_qgemv_q2_k_kernel, HY4_CUDA_DEQUANT_Q2_K_BLOCK_BYTES, hy4_fast_dot_q2_k)

/* Multi-token Warp-per-Row __dp4a QGEMM: unpacks each weight block ONCE per
 * warp and accumulates all k_tok<=8 quantized token activations in registers
 * with zero shared-memory barriers. */
__global__ static void hy4_cuda_fast_qgemm_iq2_xs_kernel(
        hy4_qgemm_batch8 batch, uint32_t k_tok,
        const hy4_block_q8_1 *__restrict__ x_q8_all, uint32_t n_blocks32,
        const uint8_t *__restrict__ raw, uint32_t n_in, uint32_t n_out) {
    __shared__ __align__(16) uint8_t s_grid[512 * 8];
    __shared__ __align__(16) uint8_t s_signs[128];
    const uint32_t tid = threadIdx.x;
    reinterpret_cast<uint4 *>(s_grid)[tid] =
            reinterpret_cast<const uint4 *>(c_hy4_iq2xs_grid_bytes)[tid];
    if (tid < 8u)
        reinterpret_cast<uint4 *>(s_signs)[tid] =
                reinterpret_cast<const uint4 *>(c_hy4_ksigns_iq2xs)[tid];
    __syncthreads();
    const uint2 *s_grid_u2 = reinterpret_cast<const uint2 *>(s_grid);

    const uint32_t w = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t sub2 = (lane & 3u) << 1;
    const uint64_t row_blocks = n_in / HY4_CUDA_DEQUANT_QK_K;
    const uint64_t row_stride = row_blocks * HY4_CUDA_DEQUANT_IQ2_XS_BLOCK_BYTES;
    const uint32_t n_cta_tiles = (n_out + 7u) >> 3;

    for (uint32_t tile = blockIdx.x; tile < n_cta_tiles; tile += gridDim.x) {
        const uint32_t row = (tile << 3) + w;
        if (row >= n_out) continue;
        float sums[HY4_QGEMM_TILE_M] = {0,0,0,0,0,0,0,0};
        const uint8_t *rp = raw + (uint64_t)row * row_stride;
        for (uint64_t b = 0; b < row_blocks; b++) {
            int32_t w0, w1; float sc;
            hy4_unpack_iq2_xs_lane(rp + b * HY4_CUDA_DEQUANT_IQ2_XS_BLOCK_BYTES,
                                   lane, s_grid_u2, s_signs, &w0, &w1, &sc);
            const uint32_t xb = (uint32_t)b * 8u + (lane >> 2);
            for (uint32_t m = 0; m < k_tok; m++) {
                const hy4_block_q8_1 &xq = x_q8_all[(uint64_t)m * n_blocks32 + xb];
                sums[m] += (sc * xq.d) * (float)hy4_dp4a(w0, xq.qs[sub2], hy4_dp4a(w1, xq.qs[sub2 + 1u], 0));
            }
        }
        for (uint32_t m = 0; m < k_tok; m++) {
            const float tot = hy4_warp_sum_f32(sums[m]);
            if (lane == 0u) batch.out[m][row] = tot;
        }
    }
}

#define HY4_DEFINE_FAST_QGEMM_KERNEL(NAME, BLOCK_BYTES, ...) \
__global__ static void NAME( \
        hy4_qgemm_batch8 batch, uint32_t k_tok, \
        const hy4_block_q8_1 *__restrict__ x_q8_all, uint32_t n_blocks32, \
        const uint8_t *__restrict__ raw, uint32_t n_in, uint32_t n_out) { \
    const uint32_t w = threadIdx.x >> 5; \
    const uint32_t lane = threadIdx.x & 31u; \
    const uint32_t sub2 = (lane & 3u) << 1; \
    const uint64_t row_blocks = n_in / HY4_CUDA_DEQUANT_QK_K; \
    const uint64_t row_stride = row_blocks * (uint64_t)(BLOCK_BYTES); \
    const uint32_t n_cta_tiles = (n_out + 7u) >> 3; \
    for (uint32_t tile = blockIdx.x; tile < n_cta_tiles; tile += gridDim.x) { \
        const uint32_t row = (tile << 3) + w; \
        if (row >= n_out) continue; \
        float sums[HY4_QGEMM_TILE_M] = {0,0,0,0,0,0,0,0}; \
        const uint8_t *rp = raw + (uint64_t)row * row_stride; \
        for (uint64_t b = 0; b < row_blocks; b++) { \
            const uint8_t *blk = rp + b * (uint64_t)(BLOCK_BYTES); \
            const uint32_t xb = (uint32_t)b * 8u + (lane >> 2); \
            __VA_ARGS__ \
        } \
        for (uint32_t m = 0; m < k_tok; m++) { \
            const float tot = hy4_warp_sum_f32(sums[m]); \
            if (lane == 0u) batch.out[m][row] = tot; \
        } \
    } \
}

HY4_DEFINE_FAST_QGEMM_KERNEL(hy4_cuda_fast_qgemm_q8_0_kernel, HY4_CUDA_DEQUANT_Q8_0_PER_256,
    int32_t w0, w1; float sc; hy4_unpack_q8_0_lane(blk, lane, &w0, &w1, &sc);
    for (uint32_t m = 0; m < k_tok; m++) {
        const hy4_block_q8_1 &xq = x_q8_all[(uint64_t)m * n_blocks32 + xb];
        sums[m] += (sc * xq.d) * (float)hy4_dp4a(w0, xq.qs[sub2], hy4_dp4a(w1, xq.qs[sub2 + 1u], 0));
    })

HY4_DEFINE_FAST_QGEMM_KERNEL(hy4_cuda_fast_qgemm_q4_k_kernel, HY4_CUDA_DEQUANT_Q4_K_BLOCK_BYTES,
    int32_t w0, w1; float dl, ml; hy4_unpack_q4_k_lane(blk, lane, &w0, &w1, &dl, &ml);
    for (uint32_t m = 0; m < k_tok; m++) {
        const hy4_block_q8_1 &xq = x_q8_all[(uint64_t)m * n_blocks32 + xb];
        sums[m] += (dl * xq.d) * (float)hy4_dp4a(w0, xq.qs[sub2], hy4_dp4a(w1, xq.qs[sub2 + 1u], 0)) - ml * xq.s;
    })

HY4_DEFINE_FAST_QGEMM_KERNEL(hy4_cuda_fast_qgemm_q6_k_kernel, HY4_CUDA_DEQUANT_Q6_K_BLOCK_BYTES,
    int32_t w0, w1; float sc; hy4_unpack_q6_k_lane(blk, lane, &w0, &w1, &sc);
    for (uint32_t m = 0; m < k_tok; m++) {
        const hy4_block_q8_1 &xq = x_q8_all[(uint64_t)m * n_blocks32 + xb];
        sums[m] += (sc * xq.d) * (float)hy4_dp4a(w0, xq.qs[sub2], hy4_dp4a(w1, xq.qs[sub2 + 1u], 0));
    })

HY4_DEFINE_FAST_QGEMM_KERNEL(hy4_cuda_fast_qgemm_q2_k_kernel, HY4_CUDA_DEQUANT_Q2_K_BLOCK_BYTES,
    int32_t w0, w1; float dl, ml; hy4_unpack_q2_k_lane(blk, lane, &w0, &w1, &dl, &ml);
    for (uint32_t m = 0; m < k_tok; m++) {
        const hy4_block_q8_1 &xq = x_q8_all[(uint64_t)m * n_blocks32 + xb];
        const int q0 = xq.qs[sub2], q1 = xq.qs[sub2 + 1u];
        const int qs2 = hy4_dp4a(0x01010101, q0, hy4_dp4a(0x01010101, q1, 0));
        sums[m] += xq.d * (dl * (float)hy4_dp4a(w0, q0, hy4_dp4a(w1, q1, 0)) - ml * (float)qs2);
    })

/* Fast Multi-Expert single-token MoE gate+up (IQ2_XS) and down (Q4_K/Q6_K/IQ2_XS/Q2_K):
 * 8 warps/CTA, each warp computes 2 gate rows + 2 up rows (or 2 down rows) with
 * zero shared-memory reduction barriers. */
__global__ static void hy4_cuda_fast_moe_gu_iq2_xs_kernel(
        float *__restrict__ gate_all, float *__restrict__ up_all,
        const hy4_block_q8_1 *__restrict__ x_q8, hy4_moe_gu_batch8 batch,
        uint32_t n_in, uint32_t n_out) {
    __shared__ __align__(16) uint8_t s_grid[512 * 8];
    __shared__ __align__(16) uint8_t s_signs[128];
    const uint32_t tid = threadIdx.x;
    reinterpret_cast<uint4 *>(s_grid)[tid] =
            reinterpret_cast<const uint4 *>(c_hy4_iq2xs_grid_bytes)[tid];
    if (tid < 8u)
        reinterpret_cast<uint4 *>(s_signs)[tid] =
                reinterpret_cast<const uint4 *>(c_hy4_ksigns_iq2xs)[tid];
    __syncthreads();
    const uint2 *s_grid_u2 = reinterpret_cast<const uint2 *>(s_grid);

    const uint32_t e = blockIdx.y;
    const uint8_t *g_raw = batch.g_raw[e];
    const uint8_t *u_raw = batch.u_raw[e];
    float *g_out = gate_all + (uint64_t)e * n_out;
    float *u_out = up_all   + (uint64_t)e * n_out;
    const uint32_t w = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t sub2 = (lane & 3u) << 1;
    const uint64_t row_blocks = n_in / HY4_CUDA_DEQUANT_QK_K;
    const uint64_t row_stride = row_blocks * HY4_CUDA_DEQUANT_IQ2_XS_BLOCK_BYTES;
    const uint32_t n_cta_tiles = (n_out + 15u) >> 4;

    for (uint32_t tile = blockIdx.x; tile < n_cta_tiles; tile += gridDim.x) {
        const uint32_t r0 = (tile << 4) + (w << 1);
        if (r0 >= n_out) continue;
        const bool has1 = (r0 + 1u < n_out);
        float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
        const uint8_t *gp0 = g_raw + (uint64_t)r0 * row_stride;
        const uint8_t *up0 = u_raw + (uint64_t)r0 * row_stride;
        for (uint64_t b = 0; b < row_blocks; b++) {
            const hy4_block_q8_1 &xq = x_q8[b * 8u + (lane >> 2)];
            const int q0 = xq.qs[sub2], q1 = xq.qs[sub2 + 1u];
            const float dx = xq.d;
            const uint64_t boff = b * HY4_CUDA_DEQUANT_IQ2_XS_BLOCK_BYTES;
            int32_t w0, w1; float sc;
            hy4_unpack_iq2_xs_lane(gp0 + boff, lane, s_grid_u2, s_signs, &w0, &w1, &sc);
            g0 += (sc * dx) * (float)hy4_dp4a(w0, q0, hy4_dp4a(w1, q1, 0));
            hy4_unpack_iq2_xs_lane(up0 + boff, lane, s_grid_u2, s_signs, &w0, &w1, &sc);
            u0 += (sc * dx) * (float)hy4_dp4a(w0, q0, hy4_dp4a(w1, q1, 0));
            if (has1) {
                hy4_unpack_iq2_xs_lane(gp0 + row_stride + boff, lane, s_grid_u2, s_signs, &w0, &w1, &sc);
                g1 += (sc * dx) * (float)hy4_dp4a(w0, q0, hy4_dp4a(w1, q1, 0));
                hy4_unpack_iq2_xs_lane(up0 + row_stride + boff, lane, s_grid_u2, s_signs, &w0, &w1, &sc);
                u1 += (sc * dx) * (float)hy4_dp4a(w0, q0, hy4_dp4a(w1, q1, 0));
            }
        }
        g0 = hy4_warp_sum_f32(g0);
        u0 = hy4_warp_sum_f32(u0);
        if (has1) { g1 = hy4_warp_sum_f32(g1); u1 = hy4_warp_sum_f32(u1); }
        if (lane == 0u) {
            g_out[r0] = g0;
            u_out[r0] = u0;
            if (has1) { g_out[r0 + 1u] = g1; u_out[r0 + 1u] = u1; }
        }
    }
}

__global__ static void hy4_cuda_fast_moe_dn_iq2_xs_kernel(
        float *__restrict__ out_all, const hy4_block_q8_1 *__restrict__ mid_q8_all,
        uint32_t n_blocks32, hy4_moe_dn_batch8 batch, uint32_t n_in, uint32_t n_out) {
    __shared__ __align__(16) uint8_t s_grid[512 * 8];
    __shared__ __align__(16) uint8_t s_signs[128];
    const uint32_t tid = threadIdx.x;
    reinterpret_cast<uint4 *>(s_grid)[tid] =
            reinterpret_cast<const uint4 *>(c_hy4_iq2xs_grid_bytes)[tid];
    if (tid < 8u)
        reinterpret_cast<uint4 *>(s_signs)[tid] =
                reinterpret_cast<const uint4 *>(c_hy4_ksigns_iq2xs)[tid];
    __syncthreads();
    const uint2 *s_grid_u2 = reinterpret_cast<const uint2 *>(s_grid);

    const uint32_t e = blockIdx.y;
    const uint8_t *raw = batch.d_raw[e];
    const hy4_block_q8_1 *x_q8 = mid_q8_all + (uint64_t)e * n_blocks32;
    float *out = out_all + (uint64_t)e * n_out;
    const uint32_t w = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t sub2 = (lane & 3u) << 1;
    const uint64_t row_blocks = n_in / HY4_CUDA_DEQUANT_QK_K;
    const uint64_t row_stride = row_blocks * HY4_CUDA_DEQUANT_IQ2_XS_BLOCK_BYTES;
    const uint32_t n_cta_tiles = (n_out + 15u) >> 4;
    for (uint32_t tile = blockIdx.x; tile < n_cta_tiles; tile += gridDim.x) {
        const uint32_t r0 = (tile << 4) + (w << 1);
        if (r0 >= n_out) continue;
        const bool has1 = (r0 + 1u < n_out);
        float sum0 = 0.0f, sum1 = 0.0f;
        const uint8_t *p0 = raw + (uint64_t)r0 * row_stride;
        for (uint64_t b = 0; b < row_blocks; b++) {
            const hy4_block_q8_1 &xq = x_q8[b * 8u + (lane >> 2)];
            const int q0 = xq.qs[sub2], q1 = xq.qs[sub2 + 1u];
            const float dx = xq.d;
            const uint64_t boff = b * HY4_CUDA_DEQUANT_IQ2_XS_BLOCK_BYTES;
            int32_t w0, w1; float sc;
            hy4_unpack_iq2_xs_lane(p0 + boff, lane, s_grid_u2, s_signs, &w0, &w1, &sc);
            sum0 += (sc * dx) * (float)hy4_dp4a(w0, q0, hy4_dp4a(w1, q1, 0));
            if (has1) {
                hy4_unpack_iq2_xs_lane(p0 + row_stride + boff, lane, s_grid_u2, s_signs, &w0, &w1, &sc);
                sum1 += (sc * dx) * (float)hy4_dp4a(w0, q0, hy4_dp4a(w1, q1, 0));
            }
        }
        sum0 = hy4_warp_sum_f32(sum0);
        if (has1) sum1 = hy4_warp_sum_f32(sum1);
        if (lane == 0u) {
            out[r0] = sum0;
            if (has1) out[r0 + 1u] = sum1;
        }
    }
}

#define HY4_DEFINE_FAST_MOE_DN_KERNEL(NAME, BLOCK_BYTES, DOT_FN) \
__global__ static void NAME( \
        float *__restrict__ out_all, const hy4_block_q8_1 *__restrict__ mid_q8_all, \
        uint32_t n_blocks32, hy4_moe_dn_batch8 batch, uint32_t n_in, uint32_t n_out) { \
    const uint32_t e = blockIdx.y; \
    const uint8_t *raw = batch.d_raw[e]; \
    const hy4_block_q8_1 *x_q8 = mid_q8_all + (uint64_t)e * n_blocks32; \
    float *out = out_all + (uint64_t)e * n_out; \
    const uint32_t w = threadIdx.x >> 5; \
    const uint32_t lane = threadIdx.x & 31u; \
    const uint32_t sub2 = (lane & 3u) << 1; \
    const uint64_t row_blocks = n_in / HY4_CUDA_DEQUANT_QK_K; \
    const uint64_t row_stride = row_blocks * (uint64_t)(BLOCK_BYTES); \
    const uint32_t n_cta_tiles = (n_out + 15u) >> 4; \
    for (uint32_t tile = blockIdx.x; tile < n_cta_tiles; tile += gridDim.x) { \
        const uint32_t r0 = (tile << 4) + (w << 1); \
        if (r0 >= n_out) continue; \
        const bool has1 = (r0 + 1u < n_out); \
        float sum0 = 0.0f, sum1 = 0.0f; \
        const uint8_t *p0 = raw + (uint64_t)r0 * row_stride; \
        for (uint64_t b = 0; b < row_blocks; b++) { \
            const hy4_block_q8_1 &xq = x_q8[b * 8u + (lane >> 2)]; \
            const int q0 = xq.qs[sub2], q1 = xq.qs[sub2 + 1u]; \
            const float dx = xq.d, sx = xq.s; \
            const uint64_t boff = b * (uint64_t)(BLOCK_BYTES); \
            sum0 += DOT_FN(p0 + boff, lane, q0, q1, dx, sx); \
            if (has1) sum1 += DOT_FN(p0 + row_stride + boff, lane, q0, q1, dx, sx); \
        } \
        sum0 = hy4_warp_sum_f32(sum0); \
        if (has1) sum1 = hy4_warp_sum_f32(sum1); \
        if (lane == 0u) { \
            out[r0] = sum0; \
            if (has1) out[r0 + 1u] = sum1; \
        } \
    } \
}

HY4_DEFINE_FAST_MOE_DN_KERNEL(hy4_cuda_fast_moe_dn_q4_k_kernel, HY4_CUDA_DEQUANT_Q4_K_BLOCK_BYTES, hy4_fast_dot_q4_k)
HY4_DEFINE_FAST_MOE_DN_KERNEL(hy4_cuda_fast_moe_dn_q6_k_kernel, HY4_CUDA_DEQUANT_Q6_K_BLOCK_BYTES, hy4_fast_dot_q6_k)
HY4_DEFINE_FAST_MOE_DN_KERNEL(hy4_cuda_fast_moe_dn_q2_k_kernel, HY4_CUDA_DEQUANT_Q2_K_BLOCK_BYTES, hy4_fast_dot_q2_k)

/* On-device Q6_K (210 B / 256) -> Q4_K (144 B / 256) transcoder:
 * 1 warp (32 lanes) transcodes 1 superblock with optimal asymmetric per-32
 * scales/mins and zero shared memory. */
__global__ static void hy4_cuda_transcode_q6k_to_q4k_kernel(
        const uint8_t *__restrict__ src_q6k,
        uint8_t *__restrict__ dst_q4k,
        uint64_t nblocks) {
    const uint32_t w = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint64_t stride = (uint64_t)gridDim.x * 8ull;
    for (uint64_t b = (uint64_t)blockIdx.x * 8ull + w; b < nblocks; b += stride) {
        const uint8_t *sblk = src_q6k + b * HY4_CUDA_DEQUANT_Q6_K_BLOCK_BYTES;
        uint8_t *dblk = dst_q4k + b * HY4_CUDA_DEQUANT_Q4_K_BLOCK_BYTES;

        float vals[8];
        float my_dl = 0.0f, my_ml = 0.0f;
        #pragma unroll
        for (int is = 0; is < 8; is++) {
            const float v = hy4_cuda_dequant_elem_q6_k(sblk, is * 32 + (int)lane);
            vals[is] = v;
            float vmin = v, vmax = v;
            vmin = fminf(vmin, __shfl_xor_sync(0xffffffffu, vmin, 16));
            vmin = fminf(vmin, __shfl_xor_sync(0xffffffffu, vmin, 8));
            vmin = fminf(vmin, __shfl_xor_sync(0xffffffffu, vmin, 4));
            vmin = fminf(vmin, __shfl_xor_sync(0xffffffffu, vmin, 2));
            vmin = fminf(vmin, __shfl_xor_sync(0xffffffffu, vmin, 1));
            vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, 16));
            vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, 8));
            vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, 4));
            vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, 2));
            vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, 1));
            const float ml = (vmin < 0.0f) ? (-vmin) : 0.0f;
            const float hi_pos = (vmax > 0.0f) ? vmax : 0.0f;
            const float dl = (hi_pos + ml) * (1.0f / 15.0f);
            if ((int)lane == is) { my_dl = dl; my_ml = ml; }
        }

        float max_dl = my_dl, max_ml = my_ml;
        max_dl = fmaxf(max_dl, __shfl_xor_sync(0xffffffffu, max_dl, 4));
        max_dl = fmaxf(max_dl, __shfl_xor_sync(0xffffffffu, max_dl, 2));
        max_dl = fmaxf(max_dl, __shfl_xor_sync(0xffffffffu, max_dl, 1));
        max_dl = __shfl_sync(0xffffffffu, max_dl, 0);
        max_ml = fmaxf(max_ml, __shfl_xor_sync(0xffffffffu, max_ml, 4));
        max_ml = fmaxf(max_ml, __shfl_xor_sync(0xffffffffu, max_ml, 2));
        max_ml = fmaxf(max_ml, __shfl_xor_sync(0xffffffffu, max_ml, 1));
        max_ml = __shfl_sync(0xffffffffu, max_ml, 0);

        const uint16_t hd  = hy4_cuda_fp32_to_fp16_bits(max_dl * (1.0f / 63.0f));
        const uint16_t hdm = hy4_cuda_fp32_to_fp16_bits(max_ml * (1.0f / 63.0f));
        const float d    = hy4_cuda_dequant_fp16_to_fp32(hd);
        const float dmin = hy4_cuda_dequant_fp16_to_fp32(hdm);

        int sc_i = (d > 0.0f) ? __float2int_rn(my_dl / d) : 0;
        int m_i  = (dmin > 0.0f) ? __float2int_rn(my_ml / dmin) : 0;
        if (sc_i < 0) sc_i = 0; else if (sc_i > 63) sc_i = 63;
        if (m_i  < 0) m_i  = 0; else if (m_i  > 63) m_i  = 63;

        const int sc_hi4 = __shfl_sync(0xffffffffu, sc_i, (lane + 4u) & 31u);
        const int m_hi4  = __shfl_sync(0xffffffffu, m_i,  (lane + 4u) & 31u);
        if (lane == 0u) {
            dblk[0] = (uint8_t)(hd & 0xFFu);
            dblk[1] = (uint8_t)(hd >> 8);
            dblk[2] = (uint8_t)(hdm & 0xFFu);
            dblk[3] = (uint8_t)(hdm >> 8);
        }
        if (lane < 4u) {
            dblk[4u  + lane] = (uint8_t)((sc_i & 63) | ((sc_hi4 >> 4) << 6));
            dblk[8u  + lane] = (uint8_t)((m_i  & 63) | ((m_hi4  >> 4) << 6));
            dblk[12u + lane] = (uint8_t)((sc_hi4 & 0xF) | ((m_hi4 & 0xF) << 4));
        }

        #pragma unroll
        for (int g = 0; g < 4; g++) {
            const int sc0 = __shfl_sync(0xffffffffu, sc_i, 2 * g);
            const int m0  = __shfl_sync(0xffffffffu, m_i,  2 * g);
            const int sc1 = __shfl_sync(0xffffffffu, sc_i, 2 * g + 1);
            const int m1  = __shfl_sync(0xffffffffu, m_i,  2 * g + 1);
            const float dl0 = d * (float)sc0, ml0 = dmin * (float)m0;
            const float dl1 = d * (float)sc1, ml1 = dmin * (float)m1;
            int q0 = (dl0 > 0.0f) ? __float2int_rn((vals[2 * g]     + ml0) / dl0) : 0;
            int q1 = (dl1 > 0.0f) ? __float2int_rn((vals[2 * g + 1] + ml1) / dl1) : 0;
            if (q0 < 0) q0 = 0; else if (q0 > 15) q0 = 15;
            if (q1 < 0) q1 = 0; else if (q1 > 15) q1 = 15;
            dblk[16u + 32u * (uint32_t)g + lane] = (uint8_t)(q0 | (q1 << 4));
        }
    }
}

int hy4_cuda_dequant_transcode_q6k_to_q4k(const uint8_t *d_q6k,
                                          uint8_t *d_q4k,
                                          uint64_t n_elements,
                                          cudaStream_t stream) {
    if (!d_q6k || !d_q4k || !n_elements) return -1;
    if (n_elements % HY4_CUDA_DEQUANT_QK_K != 0) return -4;
    const uint64_t nblocks = n_elements / HY4_CUDA_DEQUANT_QK_K;
    uint64_t grid64 = (nblocks + 7ull) / 8ull;
    if (grid64 > 2048ull) grid64 = 2048ull;
    if (grid64 == 0ull) grid64 = 1ull;
    hy4_cuda_transcode_q6k_to_q4k_kernel<<<(unsigned)grid64, HY4_CUDA_DEQUANT_CTA_THREADS, 0, stream>>>(
            d_q6k, d_q4k, nblocks);
    return cudaGetLastError() == cudaSuccess ? 0 : -3;
}

int hy4_cuda_dequant_gemv_supported(uint32_t type, uint32_t n_in) {
    if (n_in == 0) return 0;
    if (type == HY4_TENSOR_F32 || type == HY4_TENSOR_BF16) return 1;
    const int bb = hy4_cuda_dequant_block_bytes(type);
    if (!bb) return 0;
    return (n_in % HY4_CUDA_DEQUANT_QK_K == 0) ? 1 : 0;
}

int hy4_cuda_dequant_gemv(uint32_t type, float *d_out, const float *d_in,
                          const uint8_t *d_raw, uint32_t n_in, uint32_t n_out,
                          cudaStream_t stream) {
    if (!d_out || !d_in || !d_raw || !n_in || !n_out) return -1;
    const uint64_t n_elements = (uint64_t)n_in * (uint64_t)n_out;
    if (n_elements > UINT64_MAX / sizeof(float)) return -1;

    const uint32_t n_groups = (n_out + 3u) >> 2;
    /* Persistent cap at 320 CTAs (8 CTAs/SM on T4) for IQ2_XS so its 4.1 KiB
     * shared codebook is populated once per CTA instead of once per 4 rows. */
    const unsigned grid_cap = (type == HY4_TENSOR_IQ2_XS) ? 320u : 1024u;
    const unsigned grid = (unsigned)(n_groups > grid_cap ? grid_cap : (n_groups ? n_groups : 1u));

    if (type == HY4_TENSOR_F32) {
        hy4_cuda_qgemv_f32_kernel<<<grid, HY4_CUDA_DEQUANT_CTA_THREADS, 0, stream>>>(
                d_out, d_in, (const float *)d_raw, n_in, n_out);
        return cudaGetLastError() == cudaSuccess ? 0 : -3;
    }
    if (type == HY4_TENSOR_BF16) {
        hy4_cuda_qgemv_bf16_kernel<<<grid, HY4_CUDA_DEQUANT_CTA_THREADS, 0, stream>>>(
                d_out, d_in, d_raw, n_in, n_out);
        return cudaGetLastError() == cudaSuccess ? 0 : -3;
    }

    const int bb = hy4_cuda_dequant_block_bytes(type);
    if (!bb) return -2;
    if (n_in % HY4_CUDA_DEQUANT_QK_K != 0) return -4;
    if (type == HY4_TENSOR_IQ2_XS && hy4_cuda_dequant_tables_init() != 0) return -5;

    if (hy4_cuda_fast_qgemv_enabled()) {
        const uint32_t n_blocks32 = n_in >> 5;
        hy4_block_q8_1 *x_q8 = hy4_q8_1_scratch_ensure(n_blocks32);
        if (x_q8) {
            const unsigned qgrid = (n_blocks32 + 7u) >> 3;
            hy4_quantize_q8_1_strided_kernel<<<qgrid ? qgrid : 1u, HY4_CUDA_DEQUANT_CTA_THREADS, 0, stream>>>(
                    x_q8, d_in, n_blocks32, 1u);
            const uint32_t n_tiles = (n_out + 15u) >> 4;
            const unsigned fgrid = (unsigned)(n_tiles > grid_cap ? grid_cap : (n_tiles ? n_tiles : 1u));
            switch (type) {
            case HY4_TENSOR_IQ2_XS:
                hy4_cuda_fast_qgemv_iq2_xs_kernel<<<fgrid, HY4_CUDA_DEQUANT_CTA_THREADS, 0, stream>>>(
                        d_out, x_q8, d_raw, n_in, n_out);
                return cudaGetLastError() == cudaSuccess ? 0 : -3;
            case HY4_TENSOR_Q8_0:
                hy4_cuda_fast_qgemv_q8_0_kernel<<<fgrid, HY4_CUDA_DEQUANT_CTA_THREADS, 0, stream>>>(
                        d_out, x_q8, d_raw, n_in, n_out);
                return cudaGetLastError() == cudaSuccess ? 0 : -3;
            case HY4_TENSOR_Q4_K:
                hy4_cuda_fast_qgemv_q4_k_kernel<<<fgrid, HY4_CUDA_DEQUANT_CTA_THREADS, 0, stream>>>(
                        d_out, x_q8, d_raw, n_in, n_out);
                return cudaGetLastError() == cudaSuccess ? 0 : -3;
            case HY4_TENSOR_Q6_K:
                hy4_cuda_fast_qgemv_q6_k_kernel<<<fgrid, HY4_CUDA_DEQUANT_CTA_THREADS, 0, stream>>>(
                        d_out, x_q8, d_raw, n_in, n_out);
                return cudaGetLastError() == cudaSuccess ? 0 : -3;
            case HY4_TENSOR_Q2_K:
                hy4_cuda_fast_qgemv_q2_k_kernel<<<fgrid, HY4_CUDA_DEQUANT_CTA_THREADS, 0, stream>>>(
                        d_out, x_q8, d_raw, n_in, n_out);
                return cudaGetLastError() == cudaSuccess ? 0 : -3;
            default:
                break;
            }
        }
    }

    switch (type) {
    case HY4_TENSOR_IQ2_XS:
        hy4_cuda_qgemv_iq2_xs_kernel<<<grid, HY4_CUDA_DEQUANT_CTA_THREADS, 0, stream>>>(
                d_out, d_in, d_raw, n_in, n_out);
        break;
    case HY4_TENSOR_Q8_0:
        hy4_cuda_qgemv_q8_0_kernel<<<grid, HY4_CUDA_DEQUANT_CTA_THREADS, 0, stream>>>(
                d_out, d_in, d_raw, n_in, n_out);
        break;
    case HY4_TENSOR_Q4_K:
        hy4_cuda_qgemv_q4_k_kernel<<<grid, HY4_CUDA_DEQUANT_CTA_THREADS, 0, stream>>>(
                d_out, d_in, d_raw, n_in, n_out);
        break;
    case HY4_TENSOR_Q6_K:
        hy4_cuda_qgemv_q6_k_kernel<<<grid, HY4_CUDA_DEQUANT_CTA_THREADS, 0, stream>>>(
                d_out, d_in, d_raw, n_in, n_out);
        break;
    case HY4_TENSOR_Q2_K:
        hy4_cuda_qgemv_q2_k_kernel<<<grid, HY4_CUDA_DEQUANT_CTA_THREADS, 0, stream>>>(
                d_out, d_in, d_raw, n_in, n_out);
        break;
    default:
        return -2;
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -3;
}

int hy4_cuda_dequant_gemm_ptrs(uint32_t type,
                               float *const *h_out_ptrs,
                               const float *const *h_in_ptrs,
                               const uint8_t *d_raw,
                               uint32_t n_in, uint32_t n_out, uint32_t n_tokens,
                               cudaStream_t stream) {
    if (!h_out_ptrs || !h_in_ptrs || !d_raw || !n_in || !n_out || !n_tokens) return -1;
    for (uint32_t m = 0; m < n_tokens; m++) {
        if (!h_out_ptrs[m] || !h_in_ptrs[m]) return -1;
    }
    if (n_tokens == 1u) {
        return hy4_cuda_dequant_gemv(type, h_out_ptrs[0], h_in_ptrs[0], d_raw, n_in, n_out, stream);
    }
    const uint64_t n_elements = (uint64_t)n_in * (uint64_t)n_out;
    if (n_elements > UINT64_MAX / sizeof(float)) return -1;

    if (type != HY4_TENSOR_F32 && type != HY4_TENSOR_BF16) {
        const int bb = hy4_cuda_dequant_block_bytes(type);
        if (!bb) return -2;
        if (n_in % HY4_CUDA_DEQUANT_QK_K != 0) return -4;
        if (type == HY4_TENSOR_IQ2_XS && hy4_cuda_dequant_tables_init() != 0) return -5;
    }

    const unsigned grid_cap = (type == HY4_TENSOR_IQ2_XS) ? 320u : 1024u;
    const unsigned grid = (unsigned)(n_out > grid_cap ? grid_cap : n_out);
    const bool want_fast = hy4_cuda_fast_qgemv_enabled() != 0 &&
                           type != HY4_TENSOR_F32 && type != HY4_TENSOR_BF16;

    for (uint32_t m0 = 0; m0 < n_tokens; m0 += HY4_QGEMM_TILE_M) {
        const uint32_t k_tok = (n_tokens - m0 > HY4_QGEMM_TILE_M) ? HY4_QGEMM_TILE_M : (n_tokens - m0);
        if (k_tok == 1u) {
            int rc = hy4_cuda_dequant_gemv(type, h_out_ptrs[m0], h_in_ptrs[m0],
                                           d_raw, n_in, n_out, stream);
            if (rc != 0) return rc;
            continue;
        }
        hy4_qgemm_batch8 batch;
        for (uint32_t m = 0; m < HY4_QGEMM_TILE_M; m++) {
            batch.in[m]  = (m < k_tok) ? h_in_ptrs[m0 + m]  : NULL;
            batch.out[m] = (m < k_tok) ? h_out_ptrs[m0 + m] : NULL;
        }
        if (want_fast) {
            const uint32_t n_blocks32 = n_in >> 5;
            hy4_block_q8_1 *x_q8 = hy4_q8_1_scratch_ensure((size_t)k_tok * n_blocks32);
            if (x_q8) {
                dim3 qgrid((n_blocks32 + 7u) >> 3, k_tok);
                if (qgrid.x == 0u) qgrid.x = 1u;
                hy4_quantize_q8_1_batch_kernel<<<qgrid, HY4_CUDA_DEQUANT_CTA_THREADS, 0, stream>>>(
                        x_q8, batch, k_tok, n_blocks32);
                const uint32_t n_tiles = (n_out + 7u) >> 3;
                const unsigned fgrid = (unsigned)(n_tiles > grid_cap ? grid_cap : (n_tiles ? n_tiles : 1u));
                switch (type) {
                case HY4_TENSOR_IQ2_XS:
                    hy4_cuda_fast_qgemm_iq2_xs_kernel<<<fgrid, HY4_CUDA_DEQUANT_CTA_THREADS, 0, stream>>>(
                            batch, k_tok, x_q8, n_blocks32, d_raw, n_in, n_out);
                    break;
                case HY4_TENSOR_Q8_0:
                    hy4_cuda_fast_qgemm_q8_0_kernel<<<fgrid, HY4_CUDA_DEQUANT_CTA_THREADS, 0, stream>>>(
                            batch, k_tok, x_q8, n_blocks32, d_raw, n_in, n_out);
                    break;
                case HY4_TENSOR_Q4_K:
                    hy4_cuda_fast_qgemm_q4_k_kernel<<<fgrid, HY4_CUDA_DEQUANT_CTA_THREADS, 0, stream>>>(
                            batch, k_tok, x_q8, n_blocks32, d_raw, n_in, n_out);
                    break;
                case HY4_TENSOR_Q6_K:
                    hy4_cuda_fast_qgemm_q6_k_kernel<<<fgrid, HY4_CUDA_DEQUANT_CTA_THREADS, 0, stream>>>(
                            batch, k_tok, x_q8, n_blocks32, d_raw, n_in, n_out);
                    break;
                case HY4_TENSOR_Q2_K:
                    hy4_cuda_fast_qgemm_q2_k_kernel<<<fgrid, HY4_CUDA_DEQUANT_CTA_THREADS, 0, stream>>>(
                            batch, k_tok, x_q8, n_blocks32, d_raw, n_in, n_out);
                    break;
                default:
                    return -2;
                }
                if (cudaGetLastError() != cudaSuccess) return -3;
                continue;
            }
        }
        switch (type) {
        case HY4_TENSOR_F32:
            hy4_cuda_qgemm_f32_kernel<<<grid, HY4_CUDA_DEQUANT_CTA_THREADS, 0, stream>>>(
                    batch, k_tok, (const float *)d_raw, n_in, n_out);
            break;
        case HY4_TENSOR_BF16:
            hy4_cuda_qgemm_bf16_kernel<<<grid, HY4_CUDA_DEQUANT_CTA_THREADS, 0, stream>>>(
                    batch, k_tok, d_raw, n_in, n_out);
            break;
        case HY4_TENSOR_IQ2_XS:
            hy4_cuda_qgemm_iq2_xs_kernel<<<grid, HY4_CUDA_DEQUANT_CTA_THREADS, 0, stream>>>(
                    batch, k_tok, d_raw, n_in, n_out);
            break;
        case HY4_TENSOR_Q8_0:
            hy4_cuda_qgemm_q8_0_kernel<<<grid, HY4_CUDA_DEQUANT_CTA_THREADS, 0, stream>>>(
                    batch, k_tok, d_raw, n_in, n_out);
            break;
        case HY4_TENSOR_Q4_K:
            hy4_cuda_qgemm_q4_k_kernel<<<grid, HY4_CUDA_DEQUANT_CTA_THREADS, 0, stream>>>(
                    batch, k_tok, d_raw, n_in, n_out);
            break;
        case HY4_TENSOR_Q6_K:
            hy4_cuda_qgemm_q6_k_kernel<<<grid, HY4_CUDA_DEQUANT_CTA_THREADS, 0, stream>>>(
                    batch, k_tok, d_raw, n_in, n_out);
            break;
        case HY4_TENSOR_Q2_K:
            hy4_cuda_qgemm_q2_k_kernel<<<grid, HY4_CUDA_DEQUANT_CTA_THREADS, 0, stream>>>(
                    batch, k_tok, d_raw, n_in, n_out);
            break;
        default:
            return -2;
        }
        if (cudaGetLastError() != cudaSuccess) return -3;
    }
    return 0;
}

int hy4_cuda_dequant_gemm_strided(uint32_t type,
                                  float *d_out, uint64_t out_stride,
                                  const float *d_in, uint64_t in_stride,
                                  const uint8_t *d_raw,
                                  uint32_t n_in, uint32_t n_out, uint32_t n_tokens,
                                  cudaStream_t stream) {
    if (!d_out || !d_in || !d_raw || !n_in || !n_out || !n_tokens) return -1;
    if (n_tokens == 1u) {
        return hy4_cuda_dequant_gemv(type, d_out, d_in, d_raw, n_in, n_out, stream);
    }
    const float *ins[HY4_QGEMM_TILE_M];
    float *outs[HY4_QGEMM_TILE_M];
    for (uint32_t m0 = 0; m0 < n_tokens; m0 += HY4_QGEMM_TILE_M) {
        const uint32_t k = (n_tokens - m0 > HY4_QGEMM_TILE_M) ? HY4_QGEMM_TILE_M : (n_tokens - m0);
        for (uint32_t m = 0; m < k; m++) {
            ins[m]  = d_in  + (uint64_t)(m0 + m) * in_stride;
            outs[m] = d_out + (uint64_t)(m0 + m) * out_stride;
        }
        int rc = hy4_cuda_dequant_gemm_ptrs(type, outs, ins, d_raw, n_in, n_out, k, stream);
        if (rc != 0) return rc;
    }
    return 0;
}

int hy4_cuda_dequant_moe_gate_up_multi(uint32_t type,
                                       float *d_gate_all, float *d_up_all,
                                       const float *d_in,
                                       const uint8_t *const *h_gate_raw,
                                       const uint8_t *const *h_up_raw,
                                       uint32_t n_in, uint32_t n_out,
                                       uint32_t n_experts, cudaStream_t stream) {
    if (!d_gate_all || !d_up_all || !d_in || !h_gate_raw || !h_up_raw ||
        !n_in || !n_out || !n_experts) return -1;
    if (type == HY4_TENSOR_IQ2_XS && n_in % HY4_CUDA_DEQUANT_QK_K == 0) {
        if (hy4_cuda_dequant_tables_init() != 0) return -5;
        if (hy4_cuda_fast_qgemv_enabled()) {
            const uint32_t n_blocks32 = n_in >> 5;
            hy4_block_q8_1 *x_q8 = hy4_q8_1_scratch_ensure(n_blocks32);
            if (x_q8) {
                const unsigned qgrid = (n_blocks32 + 7u) >> 3;
                hy4_quantize_q8_1_strided_kernel<<<qgrid ? qgrid : 1u, HY4_CUDA_DEQUANT_CTA_THREADS, 0, stream>>>(
                        x_q8, d_in, n_blocks32, 1u);
                const uint32_t n_tiles = (n_out + 15u) >> 4;
                for (uint32_t e0 = 0; e0 < n_experts; e0 += HY4_QGEMM_TILE_M) {
                    const uint32_t k = (n_experts - e0 > HY4_QGEMM_TILE_M) ? HY4_QGEMM_TILE_M : (n_experts - e0);
                    hy4_moe_gu_batch8 batch;
                    for (uint32_t e = 0; e < HY4_QGEMM_TILE_M; e++) {
                        if (e < k && (!h_gate_raw[e0 + e] || !h_up_raw[e0 + e])) return -1;
                        batch.g_raw[e] = (e < k) ? h_gate_raw[e0 + e] : NULL;
                        batch.u_raw[e] = (e < k) ? h_up_raw[e0 + e]   : NULL;
                    }
                    const unsigned gx_cap = (320u + k - 1u) / k;
                    const unsigned gx = (unsigned)(n_tiles > gx_cap ? (gx_cap ? gx_cap : 1u) : (n_tiles ? n_tiles : 1u));
                    dim3 grid(gx, k);
                    hy4_cuda_fast_moe_gu_iq2_xs_kernel<<<grid, HY4_CUDA_DEQUANT_CTA_THREADS, 0, stream>>>(
                            d_gate_all + (uint64_t)e0 * n_out,
                            d_up_all   + (uint64_t)e0 * n_out,
                            x_q8, batch, n_in, n_out);
                    if (cudaGetLastError() != cudaSuccess) return -3;
                }
                return 0;
            }
        }
        const uint32_t n_pairs = (n_out + 1u) >> 1;
        for (uint32_t e0 = 0; e0 < n_experts; e0 += HY4_QGEMM_TILE_M) {
            const uint32_t k = (n_experts - e0 > HY4_QGEMM_TILE_M) ? HY4_QGEMM_TILE_M : (n_experts - e0);
            hy4_moe_gu_batch8 batch;
            for (uint32_t e = 0; e < HY4_QGEMM_TILE_M; e++) {
                if (e < k && (!h_gate_raw[e0 + e] || !h_up_raw[e0 + e])) return -1;
                batch.g_raw[e] = (e < k) ? h_gate_raw[e0 + e] : NULL;
                batch.u_raw[e] = (e < k) ? h_up_raw[e0 + e]   : NULL;
            }
            const unsigned gx_cap = (320u + k - 1u) / k;
            const unsigned gx = (unsigned)(n_pairs > gx_cap ? (gx_cap ? gx_cap : 1u) : (n_pairs ? n_pairs : 1u));
            dim3 grid(gx, k);
            hy4_cuda_moe_gu_iq2_xs_kernel<<<grid, HY4_CUDA_DEQUANT_CTA_THREADS, 0, stream>>>(
                    d_gate_all + (uint64_t)e0 * n_out,
                    d_up_all   + (uint64_t)e0 * n_out,
                    d_in, batch, n_in, n_out);
            if (cudaGetLastError() != cudaSuccess) return -3;
        }
        return 0;
    }
    for (uint32_t e = 0; e < n_experts; e++) {
        int rc = hy4_cuda_dequant_gemv(type, d_gate_all + (uint64_t)e * n_out,
                                       d_in, h_gate_raw[e], n_in, n_out, stream);
        if (rc == 0) rc = hy4_cuda_dequant_gemv(type, d_up_all + (uint64_t)e * n_out,
                                                d_in, h_up_raw[e], n_in, n_out, stream);
        if (rc != 0) return rc;
    }
    return 0;
}

int hy4_cuda_dequant_moe_down_multi(uint32_t type,
                                    float *d_out_all,
                                    const float *d_mid_all,
                                    const uint8_t *const *h_down_raw,
                                    uint32_t n_in, uint32_t n_out,
                                    uint32_t n_experts, cudaStream_t stream) {
    if (!d_out_all || !d_mid_all || !h_down_raw || !n_in || !n_out || !n_experts) return -1;
    const bool fast_type = (type == HY4_TENSOR_IQ2_XS || type == HY4_TENSOR_Q2_K ||
                            type == HY4_TENSOR_Q4_K   || type == HY4_TENSOR_Q6_K);
    if (fast_type && n_in % HY4_CUDA_DEQUANT_QK_K == 0) {
        if (type == HY4_TENSOR_IQ2_XS && hy4_cuda_dequant_tables_init() != 0) return -5;
        if (hy4_cuda_fast_qgemv_enabled()) {
            const uint32_t n_blocks32 = n_in >> 5;
            hy4_block_q8_1 *mid_q8 = hy4_q8_1_scratch_ensure((size_t)n_experts * n_blocks32);
            if (mid_q8) {
                dim3 qgrid((n_blocks32 + 7u) >> 3, n_experts);
                if (qgrid.x == 0u) qgrid.x = 1u;
                hy4_quantize_q8_1_strided_kernel<<<qgrid, HY4_CUDA_DEQUANT_CTA_THREADS, 0, stream>>>(
                        mid_q8, d_mid_all, n_blocks32, n_experts);
                const uint32_t n_tiles = (n_out + 15u) >> 4;
                for (uint32_t e0 = 0; e0 < n_experts; e0 += HY4_QGEMM_TILE_M) {
                    const uint32_t k = (n_experts - e0 > HY4_QGEMM_TILE_M) ? HY4_QGEMM_TILE_M : (n_experts - e0);
                    hy4_moe_dn_batch8 batch;
                    for (uint32_t e = 0; e < HY4_QGEMM_TILE_M; e++) {
                        if (e < k && !h_down_raw[e0 + e]) return -1;
                        batch.d_raw[e] = (e < k) ? h_down_raw[e0 + e] : NULL;
                    }
                    const unsigned gx_cap = ((type == HY4_TENSOR_IQ2_XS ? 320u : 1024u) + k - 1u) / k;
                    const unsigned gx = (unsigned)(n_tiles > gx_cap ? (gx_cap ? gx_cap : 1u) : (n_tiles ? n_tiles : 1u));
                    dim3 grid(gx, k);
                    const hy4_block_q8_1 *q8_slice = mid_q8 + (uint64_t)e0 * n_blocks32;
                    switch (type) {
                    case HY4_TENSOR_IQ2_XS:
                        hy4_cuda_fast_moe_dn_iq2_xs_kernel<<<grid, HY4_CUDA_DEQUANT_CTA_THREADS, 0, stream>>>(
                                d_out_all + (uint64_t)e0 * n_out, q8_slice, n_blocks32, batch, n_in, n_out);
                        break;
                    case HY4_TENSOR_Q2_K:
                        hy4_cuda_fast_moe_dn_q2_k_kernel<<<grid, HY4_CUDA_DEQUANT_CTA_THREADS, 0, stream>>>(
                                d_out_all + (uint64_t)e0 * n_out, q8_slice, n_blocks32, batch, n_in, n_out);
                        break;
                    case HY4_TENSOR_Q4_K:
                        hy4_cuda_fast_moe_dn_q4_k_kernel<<<grid, HY4_CUDA_DEQUANT_CTA_THREADS, 0, stream>>>(
                                d_out_all + (uint64_t)e0 * n_out, q8_slice, n_blocks32, batch, n_in, n_out);
                        break;
                    case HY4_TENSOR_Q6_K:
                        hy4_cuda_fast_moe_dn_q6_k_kernel<<<grid, HY4_CUDA_DEQUANT_CTA_THREADS, 0, stream>>>(
                                d_out_all + (uint64_t)e0 * n_out, q8_slice, n_blocks32, batch, n_in, n_out);
                        break;
                    default:
                        return -2;
                    }
                    if (cudaGetLastError() != cudaSuccess) return -3;
                }
                return 0;
            }
        }
        const uint32_t n_groups = (n_out + 3u) >> 2;
        for (uint32_t e0 = 0; e0 < n_experts; e0 += HY4_QGEMM_TILE_M) {
            const uint32_t k = (n_experts - e0 > HY4_QGEMM_TILE_M) ? HY4_QGEMM_TILE_M : (n_experts - e0);
            hy4_moe_dn_batch8 batch;
            for (uint32_t e = 0; e < HY4_QGEMM_TILE_M; e++) {
                if (e < k && !h_down_raw[e0 + e]) return -1;
                batch.d_raw[e] = (e < k) ? h_down_raw[e0 + e] : NULL;
            }
            const unsigned gx_cap = ((type == HY4_TENSOR_IQ2_XS ? 320u : 1024u) + k - 1u) / k;
            const unsigned gx = (unsigned)(n_groups > gx_cap ? (gx_cap ? gx_cap : 1u) : (n_groups ? n_groups : 1u));
            dim3 grid(gx, k);
            switch (type) {
            case HY4_TENSOR_IQ2_XS:
                hy4_cuda_moe_dn_iq2_xs_kernel<<<grid, HY4_CUDA_DEQUANT_CTA_THREADS, 0, stream>>>(
                        d_out_all + (uint64_t)e0 * n_out, d_mid_all + (uint64_t)e0 * n_in,
                        batch, n_in, n_out);
                break;
            case HY4_TENSOR_Q2_K:
                hy4_cuda_moe_dn_q2_k_kernel<<<grid, HY4_CUDA_DEQUANT_CTA_THREADS, 0, stream>>>(
                        d_out_all + (uint64_t)e0 * n_out, d_mid_all + (uint64_t)e0 * n_in,
                        batch, n_in, n_out);
                break;
            case HY4_TENSOR_Q4_K:
                hy4_cuda_moe_dn_q4_k_kernel<<<grid, HY4_CUDA_DEQUANT_CTA_THREADS, 0, stream>>>(
                        d_out_all + (uint64_t)e0 * n_out, d_mid_all + (uint64_t)e0 * n_in,
                        batch, n_in, n_out);
                break;
            case HY4_TENSOR_Q6_K:
                hy4_cuda_moe_dn_q6_k_kernel<<<grid, HY4_CUDA_DEQUANT_CTA_THREADS, 0, stream>>>(
                        d_out_all + (uint64_t)e0 * n_out, d_mid_all + (uint64_t)e0 * n_in,
                        batch, n_in, n_out);
                break;
            default:
                return -2;
            }
            if (cudaGetLastError() != cudaSuccess) return -3;
        }
        return 0;
    }
    for (uint32_t e = 0; e < n_experts; e++) {
        int rc = hy4_cuda_dequant_gemv(type, d_out_all + (uint64_t)e * n_out,
                                       d_mid_all + (uint64_t)e * n_in,
                                       h_down_raw[e], n_in, n_out, stream);
        if (rc != 0) return rc;
    }
    return 0;
}
