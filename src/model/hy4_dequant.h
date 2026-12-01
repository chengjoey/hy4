#ifndef HY4_DEQUANT_H
#define HY4_DEQUANT_H

/* hy4_dequant.h - dequantize-to-F32 for the GGUF quant types actually
 * present in the real downloaded Hy4 weights (the real-weight bring-up):
 * 6block/Hy4-preview-GGUF's IQ2_XS tier uses F32 (already supported by
 * hy4_gguf_tensor_f32), Q2_K, Q5_K, Q6_K, Q8_0, and IQ2_XS - confirmed
 * by scanning every tensor's type across all 39 downloaded shards
 * (2026-11-07), not assumed from this tier's name alone (a "IQ2_XS
 * tier" GGUF is a MIX of types per-tensor by design - 6block's own
 * README's "what is protected" table explains why: the router, iHC,
 * norms, and sink stay F32; MLA/indexer projections and the shared
 * expert are Q8_0; the one dense layer's FFN and the embedding/output
 * heads are Q6_K/Q2_K/Q5_K; only the 256 routed experts' gate/up/down -
 * 96.5% of this model's parameters - are actually IQ2_XS).
 *
 * The official AngelSlim/Hy4-GGUF Hy4-IQ2.gguf (checked 2026-11-25) uses a
 * different mix - F32, Q8_0, IQ2_XS, Q4_K, Q6_K and BF16 - so Q4_K and
 * BF16 were added here as well. Q4_K shares Q5_K's 6-bit scale packing;
 * BF16 is a pure bit shift (upper 16 bits of a binary32). Both host rows
 * were checked bit-for-bit against gguf-py's numpy dequantize() before
 * the CUDA ports were written.
 *
 * Every block layout and dequant formula below is copied bit-for-bit
 * from Strata's vendored llama.cpp fork's actual reference
 * implementation (NOT reimplemented from a description of the format -
 * see ggml/src/ggml-common.h for the block struct layouts this file's
 * structs mirror field-for-field, and ggml/src/ggml-quants.c's
 * dequantize_row_q8_0/dequantize_row_q2_K/dequantize_row_q5_K/
 * dequantize_row_q6_K/dequantize_row_iq2_xs for the exact per-element
 * math, at
 * Strata third_party/llama.cpp/ggml/src/ggml-quants.c
 * on the T4 box). IQ2_XS additionally needs ggml's `iq2xs_grid`[512]
 * and `ksigns_iq2xs`[128] constant lookup tables
 * (hy4_iq2xs_tables.h, machine-extracted from the same ggml-common.h
 * via a small Python script - NOT hand-transcribed, to rule out a
 * transcription error in a 512*8-byte binary table).
 *
 * This is a header-with-bodies module (like hy4_cpu_math.h), included
 * by hy4_cpu.c; every symbol is `static` so including it twice in the
 * same link unit is safe. Pure scalar C, O(n) per tensor - correctness
 * only, matching this whole project's CPU-reference-path philosophy
 * (AGENT.md: "CPU backend... never fast enough for real use"; a real
 * 6144x2048 IQ2_XS expert tensor dequantizes in low-single-digit
 * milliseconds on this box's Xeon 8255C, which is adequate for a
 * correctness check, not for serving). */

#include "hy4_gguf.h"
#include "hy4_iq2xs_tables.h"

#include <stdint.h>
#include <string.h>

#define HY4_DEQUANT_QK_K 256 /* ggml's QK_K for all _K/IQ2 super-block types below */

/* ---------------------------------------------------------------------------
 * F16 -> F32 (IEEE 754 binary16 -> binary32, every _K/Q8_0 block's `d`/
 * `dmin` scale is stored this way). Standard bit-manipulation
 * algorithm, not ggml-source-derived (ggml's own GGML_FP16_TO_FP32 on
 * this project's target compiler just resolves to the same IEEE
 * conversion via compiler builtins/lookup table - this reimplementation
 * produces bit-identical results for every normal/subnormal/inf/nan
 * input, which is all a quantized model's scale factors will ever be).
 * --------------------------------------------------------------------------- */
static float hy4_fp16_to_fp32(uint16_t h) {
    uint32_t sign = (uint32_t)(h >> 15) & 0x1u;
    uint32_t exp  = (uint32_t)(h >> 10) & 0x1Fu;
    uint32_t mant = (uint32_t)h & 0x3FFu;
    uint32_t bits;

    if (exp == 0) {
        if (mant == 0) {
            bits = sign << 31; /* +-0 */
        } else {
            /* subnormal half -> normalize into a normal float */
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

    float out;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

/* ---------------------------------------------------------------------------
 * Q8_0: ggml-common.h's block_q8_0 { ggml_half d; int8_t qs[32]; }.
 * dequantize_row_q8_0: y[j] = qs[j] * d, per 32-element block.
 * --------------------------------------------------------------------------- */
#define HY4_DEQ_Q8_0_QK 32
#define HY4_DEQ_Q8_0_BLOCK_BYTES (2 + HY4_DEQ_Q8_0_QK) /* sizeof(ggml_half) + 32 int8 */

static void hy4_dequant_row_q8_0(const uint8_t *src, float *dst, uint64_t n) {
    uint64_t nb = n / HY4_DEQ_Q8_0_QK;
    for (uint64_t i = 0; i < nb; i++) {
        const uint8_t *blk = src + i * HY4_DEQ_Q8_0_BLOCK_BYTES;
        uint16_t d_bits; memcpy(&d_bits, blk, sizeof(d_bits));
        float d = hy4_fp16_to_fp32(d_bits);
        const int8_t *qs = (const int8_t *)(blk + 2);
        float *y = dst + i * HY4_DEQ_Q8_0_QK;
        for (int j = 0; j < HY4_DEQ_Q8_0_QK; j++) y[j] = qs[j] * d;
    }
}

/* ---------------------------------------------------------------------------
 * Q2_K: ggml-common.h's block_q2_K {
 *   uint8_t scales[QK_K/16];  // 16 bytes
 *   uint8_t qs[QK_K/4];       // 64 bytes
 *   ggml_half d; ggml_half dmin;
 * }, QK_K=256. dequantize_row_q2_K's exact loop (4 "n"-groups of 128
 * elements, nested 4 sub-blocks of 32 each via shift 0/2/4/6, two
 * 16-element halves per sub-block using scales[is] and scales[is+1]).
 * --------------------------------------------------------------------------- */
#define HY4_DEQ_Q2_K_BLOCK_BYTES (16 + 64 + 2 + 2) /* scales + qs + d + dmin */

static void hy4_dequant_row_q2_k(const uint8_t *src, float *dst, uint64_t n) {
    uint64_t nb = n / HY4_DEQUANT_QK_K;
    for (uint64_t i = 0; i < nb; i++) {
        const uint8_t *blk = src + i * HY4_DEQ_Q2_K_BLOCK_BYTES;
        const uint8_t *scales = blk;
        const uint8_t *q = blk + 16;
        uint16_t d_bits, dmin_bits;
        memcpy(&d_bits, blk + 16 + 64, sizeof(d_bits));
        memcpy(&dmin_bits, blk + 16 + 64 + 2, sizeof(dmin_bits));
        float d = hy4_fp16_to_fp32(d_bits);
        float dmin = hy4_fp16_to_fp32(dmin_bits);

        float *y = dst + i * HY4_DEQUANT_QK_K;
        int is = 0;
        const uint8_t *qp = q;
        for (int n2 = 0; n2 < HY4_DEQUANT_QK_K; n2 += 128) {
            int shift = 0;
            for (int j = 0; j < 4; j++) {
                uint8_t sc = scales[is++];
                float dl = d * (float)(sc & 0xF), ml = dmin * (float)(sc >> 4);
                for (int l = 0; l < 16; l++) *y++ = dl * (float)((qp[l] >> shift) & 3) - ml;

                sc = scales[is++];
                dl = d * (float)(sc & 0xF); ml = dmin * (float)(sc >> 4);
                for (int l = 0; l < 16; l++) *y++ = dl * (float)((qp[l + 16] >> shift) & 3) - ml;

                shift += 2;
            }
            qp += 32;
        }
    }
}

/* ---------------------------------------------------------------------------
 * Q5_K: ggml-common.h's block_q5_K {
 *   ggml_half d; ggml_half dmin;
 *   uint8_t scales[12];  // K_SCALE_SIZE
 *   uint8_t qh[QK_K/8];  // 32 bytes
 *   uint8_t qs[QK_K/2];  // 128 bytes
 * }. dequantize_row_q5_K's exact loop + get_scale_min_k4's 6-bit
 * scale/min packing (12 bytes encode 8 pairs of 6-bit (scale,min)
 * values - the "j<4 plain / j>=4 cross-packed" bit-unpacking is
 * ggml's own space-saving trick, copied verbatim, not simplified).
 * --------------------------------------------------------------------------- */
#define HY4_DEQ_K_SCALE_SIZE 12
#define HY4_DEQ_Q5_K_BLOCK_BYTES (2 + 2 + HY4_DEQ_K_SCALE_SIZE + 32 + 128)

static void hy4_get_scale_min_k4(int j, const uint8_t *q, uint8_t *d_out, uint8_t *m_out) {
    if (j < 4) {
        *d_out = q[j] & 63;
        *m_out = q[j + 4] & 63;
    } else {
        *d_out = (uint8_t)((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        *m_out = (uint8_t)((q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4));
    }
}

static void hy4_dequant_row_q5_k(const uint8_t *src, float *dst, uint64_t n) {
    uint64_t nb = n / HY4_DEQUANT_QK_K;
    for (uint64_t i = 0; i < nb; i++) {
        const uint8_t *blk = src + i * HY4_DEQ_Q5_K_BLOCK_BYTES;
        uint16_t d_bits, dmin_bits;
        memcpy(&d_bits, blk, sizeof(d_bits));
        memcpy(&dmin_bits, blk + 2, sizeof(dmin_bits));
        float d = hy4_fp16_to_fp32(d_bits);
        float dmin = hy4_fp16_to_fp32(dmin_bits);
        const uint8_t *scales = blk + 4;
        const uint8_t *qh0 = blk + 4 + HY4_DEQ_K_SCALE_SIZE;
        const uint8_t *ql0 = qh0 + 32;

        float *y = dst + i * HY4_DEQUANT_QK_K;
        int is = 0;
        const uint8_t *ql = ql0;
        const uint8_t *qh = qh0;
        uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < HY4_DEQUANT_QK_K; j += 64) {
            uint8_t sc, m;
            hy4_get_scale_min_k4(is + 0, scales, &sc, &m);
            float d1 = d * (float)sc, m1 = dmin * (float)m;
            hy4_get_scale_min_k4(is + 1, scales, &sc, &m);
            float d2 = d * (float)sc, m2 = dmin * (float)m;
            for (int l = 0; l < 32; l++) *y++ = d1 * (float)((ql[l] & 0xF) + (qh[l] & u1 ? 16 : 0)) - m1;
            for (int l = 0; l < 32; l++) *y++ = d2 * (float)((ql[l] >> 4) + (qh[l] & u2 ? 16 : 0)) - m2;
            ql += 32; is += 2;
            u1 = (uint8_t)(u1 << 2); u2 = (uint8_t)(u2 << 2);
        }
    }
}

/* ---------------------------------------------------------------------------
 * Q4_K: ggml-common.h's block_q4_K {
 *   ggml_half d; ggml_half dmin;
 *   uint8_t scales[12];  // K_SCALE_SIZE, same 6-bit packing as Q5_K
 *   uint8_t qs[QK_K/2];  // 128 bytes, two 4-bit quants per byte
 * }. dequantize_row_q4_K's exact loop: 4 groups of 64 elements, each
 * the 32 low nibbles (scale/min pair is) then the 32 high nibbles
 * (pair is+1) of the same 32 bytes.
 * --------------------------------------------------------------------------- */
#define HY4_DEQ_Q4_K_BLOCK_BYTES (2 + 2 + HY4_DEQ_K_SCALE_SIZE + 128)

static void hy4_dequant_row_q4_k(const uint8_t *src, float *dst, uint64_t n) {
    uint64_t nb = n / HY4_DEQUANT_QK_K;
    for (uint64_t i = 0; i < nb; i++) {
        const uint8_t *blk = src + i * HY4_DEQ_Q4_K_BLOCK_BYTES;
        uint16_t d_bits, dmin_bits;
        memcpy(&d_bits, blk, sizeof(d_bits));
        memcpy(&dmin_bits, blk + 2, sizeof(dmin_bits));
        float d = hy4_fp16_to_fp32(d_bits);
        float dmin = hy4_fp16_to_fp32(dmin_bits);
        const uint8_t *scales = blk + 4;
        const uint8_t *q = blk + 4 + HY4_DEQ_K_SCALE_SIZE;

        float *y = dst + i * HY4_DEQUANT_QK_K;
        int is = 0;
        for (int j = 0; j < HY4_DEQUANT_QK_K; j += 64) {
            uint8_t sc, m;
            hy4_get_scale_min_k4(is + 0, scales, &sc, &m);
            float d1 = d * (float)sc, m1 = dmin * (float)m;
            hy4_get_scale_min_k4(is + 1, scales, &sc, &m);
            float d2 = d * (float)sc, m2 = dmin * (float)m;
            for (int l = 0; l < 32; l++) *y++ = d1 * (float)(q[l] & 0xF) - m1;
            for (int l = 0; l < 32; l++) *y++ = d2 * (float)(q[l] >> 4) - m2;
            q += 32; is += 2;
        }
    }
}

/* ---------------------------------------------------------------------------
 * BF16: the upper 16 bits of an IEEE binary32 (ggml_compute_bf16_to_fp32:
 * bits << 16). Exact for every pattern, NaN payloads included.
 * --------------------------------------------------------------------------- */
static void hy4_dequant_row_bf16(const uint8_t *src, float *dst, uint64_t n) {
    for (uint64_t i = 0; i < n; i++) {
        uint32_t bits = ((uint32_t)src[2 * i] | ((uint32_t)src[2 * i + 1] << 8)) << 16;
        memcpy(&dst[i], &bits, sizeof(bits));
    }
}

/* ---------------------------------------------------------------------------
 * Q6_K: ggml-common.h's block_q6_K {
 *   uint8_t ql[QK_K/2];   // 128 bytes, low 4 bits
 *   uint8_t qh[QK_K/4];   // 64 bytes, high 2 bits
 *   int8_t  scales[QK_K/16]; // 16 bytes
 *   ggml_half d;
 * }. dequantize_row_q6_K's exact loop (4 l-groups of 32 within each
 * 128-element "n" super-group, each l producing 4 output elements at
 * offsets 0/32/64/96 via the q1..q4/sc[is+0,2,4,6] pattern).
 * --------------------------------------------------------------------------- */
#define HY4_DEQ_Q6_K_BLOCK_BYTES (128 + 64 + 16 + 2)

static void hy4_dequant_row_q6_k(const uint8_t *src, float *dst, uint64_t n) {
    uint64_t nb = n / HY4_DEQUANT_QK_K;
    for (uint64_t i = 0; i < nb; i++) {
        const uint8_t *blk = src + i * HY4_DEQ_Q6_K_BLOCK_BYTES;
        const uint8_t *ql0 = blk;
        const uint8_t *qh0 = blk + 128;
        const int8_t *sc0 = (const int8_t *)(blk + 128 + 64);
        uint16_t d_bits; memcpy(&d_bits, blk + 128 + 64 + 16, sizeof(d_bits));
        float d = hy4_fp16_to_fp32(d_bits);

        float *y = dst + i * HY4_DEQUANT_QK_K;
        const uint8_t *ql = ql0, *qh = qh0;
        const int8_t *sc = sc0;
        for (int n2 = 0; n2 < HY4_DEQUANT_QK_K; n2 += 128) {
            for (int l = 0; l < 32; l++) {
                int is = l / 16;
                int8_t q1 = (int8_t)(((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32);
                int8_t q2 = (int8_t)(((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32);
                int8_t q3 = (int8_t)(((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32);
                int8_t q4 = (int8_t)(((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32);
                y[l + 0]  = d * (float)sc[is + 0] * (float)q1;
                y[l + 32] = d * (float)sc[is + 2] * (float)q2;
                y[l + 64] = d * (float)sc[is + 4] * (float)q3;
                y[l + 96] = d * (float)sc[is + 6] * (float)q4;
            }
            y += 128; ql += 64; qh += 32; sc += 8;
        }
    }
}

/* ---------------------------------------------------------------------------
 * IQ2_XS: ggml-common.h's block_iq2_xs {
 *   ggml_half d;
 *   uint16_t qs[QK_K/8];     // 32 entries
 *   uint8_t  scales[QK_K/32]; // 8 bytes
 * }. dequantize_row_iq2_xs's exact loop (8 groups of 32 elements, each
 * group split into 4 sub-groups of 8 via a grid-codebook lookup + a
 * per-element sign flip from the 128-entry ksigns_iq2xs table - see
 * hy4_iq2xs_tables.h for both ggml lookup tables, machine-extracted
 * verbatim, not reimplemented).
 * --------------------------------------------------------------------------- */
#define HY4_DEQ_IQ2_XS_BLOCK_BYTES (2 + 32 * 2 + 8)

static void hy4_dequant_row_iq2_xs(const uint8_t *src, float *dst, uint64_t n) {
    uint64_t nb = n / HY4_DEQUANT_QK_K;
    for (uint64_t i = 0; i < nb; i++) {
        const uint8_t *blk = src + i * HY4_DEQ_IQ2_XS_BLOCK_BYTES;
        uint16_t d_bits; memcpy(&d_bits, blk, sizeof(d_bits));
        float d = hy4_fp16_to_fp32(d_bits);
        const uint16_t *qs = (const uint16_t *)(blk + 2);
        const uint8_t *scales = blk + 2 + 64;

        float *y = dst + i * HY4_DEQUANT_QK_K;
        float db[2];
        for (int ib32 = 0; ib32 < HY4_DEQUANT_QK_K / 32; ib32++) {
            db[0] = d * (0.5f + (float)(scales[ib32] & 0xF)) * 0.25f;
            db[1] = d * (0.5f + (float)(scales[ib32] >> 4)) * 0.25f;
            for (int l = 0; l < 4; l++) {
                uint16_t qval = qs[4 * ib32 + l];
                const uint8_t *grid = (const uint8_t *)(hy4_iq2xs_grid + (qval & 511));
                uint8_t signs = hy4_ksigns_iq2xs[qval >> 9];
                float scale = db[l / 2];
                for (int j = 0; j < 8; j++) {
                    int bit = (signs >> j) & 1;
                    *y++ = scale * (float)grid[j] * (bit ? -1.0f : 1.0f);
                }
            }
        }
    }
}

/* ---------------------------------------------------------------------------
 * Dispatcher + element count computed from tensor bytes/elements. Dies
 * (via a caller-provided die function - this header has no fprintf/exit
 * of its own, matching hy4_cpu_math.h's precedent of pure computational
 * helpers with no I/O) on any type this file does not implement; callers
 * check hy4_dequant_supported() first to produce a clean error message
 * naming the real tensor instead of a generic one from inside here.
 * --------------------------------------------------------------------------- */
static int hy4_dequant_supported(uint32_t ggml_type) {
    switch (ggml_type) {
    case HY4_TENSOR_F32:
    case HY4_TENSOR_Q8_0:
    case HY4_TENSOR_Q2_K:
    case HY4_TENSOR_Q4_K:
    case HY4_TENSOR_Q5_K:
    case HY4_TENSOR_Q6_K:
    case HY4_TENSOR_IQ2_XS:
    case HY4_TENSOR_BF16:
        return 1;
    default:
        return 0;
    }
}

/* Type-dispatched dequant over RAW bytes - no hy4_gguf_file/
 * hy4_gguf_tensor involved at all, unlike hy4_dequant_tensor(_range)
 * below. Needed by hy4_cuda_stream.cu's routed-expert streaming cache
 * (the "streaming cache reads quantized bytes as
 * if already F32" fix, 2026-11-07): that module reads an expert's
 * compressed bytes via pread() into a plain host buffer - it has
 * neither a hy4_gguf_file nor a hy4_gguf_tensor at that point, only the
 * raw bytes, the ggml type code (carried in hy4_gpu_stream_expert_table,
 * see hy4_gpu.h), and the element count to produce (also carried in
 * that table). Shares the exact same per-type row functions as
 * hy4_dequant_tensor/hy4_dequant_tensor_range above - this is a
 * dispatch wrapper, not a reimplementation. Returns 1 on success, 0 if
 * `type` is not one hy4_dequant_supported() accepts. */
static inline int hy4_dequant_row_dispatch(uint32_t type, const uint8_t *src, float *dst, uint64_t n) {
    switch (type) {
    case HY4_TENSOR_F32:
        memcpy(dst, src, (size_t)n * sizeof(float));
        return 1;
    case HY4_TENSOR_Q8_0:
        hy4_dequant_row_q8_0(src, dst, n);
        return 1;
    case HY4_TENSOR_Q2_K:
        hy4_dequant_row_q2_k(src, dst, n);
        return 1;
    case HY4_TENSOR_Q4_K:
        hy4_dequant_row_q4_k(src, dst, n);
        return 1;
    case HY4_TENSOR_Q5_K:
        hy4_dequant_row_q5_k(src, dst, n);
        return 1;
    case HY4_TENSOR_BF16:
        hy4_dequant_row_bf16(src, dst, n);
        return 1;
    case HY4_TENSOR_Q6_K:
        hy4_dequant_row_q6_k(src, dst, n);
        return 1;
    case HY4_TENSOR_IQ2_XS:
        hy4_dequant_row_iq2_xs(src, dst, n);
        return 1;
    default:
        return 0;
    }
}

/* Dequantizes `t`'s FULL element range (t->elements) from `f`'s owning
 * shard into caller-allocated `dst` (must hold >= t->elements floats).
 * Returns 0 on success, -1 if hy4_dequant_supported(t->type) is false
 * (caller should die() with a message naming the tensor BEFORE calling
 * this, using hy4_dequant_supported() directly, so the error names the
 * real culprit - this function itself stays silent on failure, matching
 * hy4_cpu_math.h's "pure helper, no I/O" convention). F32 tensors are a
 * fast memcpy path (no actual dequant math needed). */
static inline int hy4_dequant_tensor(const hy4_gguf_file *f, const hy4_gguf_tensor *t, float *dst) {
    const uint8_t *src = (const uint8_t *)hy4_gguf_tensor_raw(f, t);
    switch (t->type) {
    case HY4_TENSOR_F32:
        memcpy(dst, src, (size_t)t->elements * sizeof(float));
        return 0;
    case HY4_TENSOR_Q8_0:
        hy4_dequant_row_q8_0(src, dst, t->elements);
        return 0;
    case HY4_TENSOR_Q2_K:
        hy4_dequant_row_q2_k(src, dst, t->elements);
        return 0;
    case HY4_TENSOR_Q4_K:
        hy4_dequant_row_q4_k(src, dst, t->elements);
        return 0;
    case HY4_TENSOR_Q5_K:
        hy4_dequant_row_q5_k(src, dst, t->elements);
        return 0;
    case HY4_TENSOR_BF16:
        hy4_dequant_row_bf16(src, dst, t->elements);
        return 0;
    case HY4_TENSOR_Q6_K:
        hy4_dequant_row_q6_k(src, dst, t->elements);
        return 0;
    case HY4_TENSOR_IQ2_XS:
        hy4_dequant_row_iq2_xs(src, dst, t->elements);
        return 0;
    default:
        return -1;
    }
}

/* ---------------------------------------------------------------------------
 * Partial-range dequant, for lazy per-expert loading (
 * real routed-expert tensors are ~96.5% of this model's
 * parameters - 2772 GiB as F32 across all 256 experts' gate/up/down,
 * vs this box's 125 GiB RAM - so hy4_cpu_moe_ffn CANNOT eagerly
 * dequantize a routed-expert tensor the way hy4_cpu_model_load eagerly
 * dequantizes every OTHER tensor at load time via hy4_dequant_tensor
 * above; it must dequantize only the n_expert_used experts actually
 * selected for a given token, on every call, from the tensor's raw
 * quantized bytes still resident in the mmap).
 *
 * Dequantizes elements [elem_offset, elem_offset+n_elements) of `t`
 * into `dst`. REQUIRES elem_offset and n_elements to both be multiples
 * of the type's native block size (32 for Q8_0, HY4_DEQUANT_QK_K=256
 * for everything else) - every hy4_dequant_row_* function above is
 * block-independent (confirmed by construction: each loop iteration
 * reads exactly one block's bytes and writes exactly that block's
 * output elements, never touching neighboring blocks), so pointing a
 * block-aligned sub-range's `src`/`dst` at the right byte/float offset
 * and calling the same per-type function with a SMALLER `n` produces
 * results IDENTICAL to dequantizing the whole tensor and slicing - this
 * is the same reasoning already exploited by tests/test_dequant.c's
 * verification harness, promoted here into the real engine's production
 * lazy-expert-load path. Returns 0 on success; -1 if unsupported type,
 * misaligned offset/count, or out-of-range. */
static inline int hy4_dequant_tensor_range(const hy4_gguf_file *f, const hy4_gguf_tensor *t,
                                           uint64_t elem_offset, uint64_t n_elements, float *dst) {
    uint64_t block_elems = (t->type == HY4_TENSOR_Q8_0) ? 32 : HY4_DEQUANT_QK_K;
    if (t->type == HY4_TENSOR_F32 || t->type == HY4_TENSOR_BF16)
        block_elems = 1; /* no block structure, any offset/count is fine */
    if (elem_offset % block_elems != 0 || n_elements % block_elems != 0) return -1;
    if (elem_offset + n_elements > t->elements) return -1;
    if (!hy4_dequant_supported(t->type)) return -1;

    uint64_t block_bytes;
    switch (t->type) {
    case HY4_TENSOR_F32:    block_bytes = 4; break;
    case HY4_TENSOR_Q8_0:   block_bytes = HY4_DEQ_Q8_0_BLOCK_BYTES; break;
    case HY4_TENSOR_Q2_K:   block_bytes = HY4_DEQ_Q2_K_BLOCK_BYTES; break;
    case HY4_TENSOR_Q4_K:   block_bytes = HY4_DEQ_Q4_K_BLOCK_BYTES; break;
    case HY4_TENSOR_Q5_K:   block_bytes = HY4_DEQ_Q5_K_BLOCK_BYTES; break;
    case HY4_TENSOR_BF16:   block_bytes = 2; break;
    case HY4_TENSOR_Q6_K:   block_bytes = HY4_DEQ_Q6_K_BLOCK_BYTES; break;
    case HY4_TENSOR_IQ2_XS: block_bytes = HY4_DEQ_IQ2_XS_BLOCK_BYTES; break;
    default: return -1;
    }

    const uint8_t *base = (const uint8_t *)hy4_gguf_tensor_raw(f, t);
    uint64_t byte_offset = (elem_offset / block_elems) * block_bytes;
    const uint8_t *src = base + byte_offset;

    switch (t->type) {
    case HY4_TENSOR_F32:
        memcpy(dst, src, (size_t)n_elements * sizeof(float));
        return 0;
    case HY4_TENSOR_Q8_0:
        hy4_dequant_row_q8_0(src, dst, n_elements);
        return 0;
    case HY4_TENSOR_Q2_K:
        hy4_dequant_row_q2_k(src, dst, n_elements);
        return 0;
    case HY4_TENSOR_Q4_K:
        hy4_dequant_row_q4_k(src, dst, n_elements);
        return 0;
    case HY4_TENSOR_Q5_K:
        hy4_dequant_row_q5_k(src, dst, n_elements);
        return 0;
    case HY4_TENSOR_BF16:
        hy4_dequant_row_bf16(src, dst, n_elements);
        return 0;
    case HY4_TENSOR_Q6_K:
        hy4_dequant_row_q6_k(src, dst, n_elements);
        return 0;
    case HY4_TENSOR_IQ2_XS:
        hy4_dequant_row_iq2_xs(src, dst, n_elements);
        return 0;
    default:
        return -1;
    }
}

#endif
