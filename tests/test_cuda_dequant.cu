/* tests/test_cuda_dequant.cu - device dequant bit-exact harness (routed experts and non-routed tensors).
 *
 * Compares the device dequant module (hy4_cuda_dequant.cu) against the
 * trusted host implementation (hy4_dequant.h's
 * hy4_dequant_row_dispatch) on REAL bytes extracted from the downloaded
 * GGUF (tools/extract_expert_bytes.py for routed experts, a similar one-off extractor for
 * the non-routed Q8_0/IQ2_XS tensors).
 *
 * Three modes:
 *   test_cuda_dequant --selftest-half
 *       all 65536 binary16 bit patterns, device vs host fp16->fp32
 *   test_cuda_dequant --negative
 *       unsupported type / misaligned count / null / zero are rejected
 *   test_cuda_dequant RAWFILE TYPE [N_ELEMENTS]
 *       full-part dequant, ALL floats compared bit-for-bit. TYPE is
 *       iq2xs | q2k | q8_0 | f32 or a ggml numeric type code.
 *       N_ELEMENTS defaults to the whole file.
 *
 * This executable is standalone by design; the module itself is linked
 * into `hy4` since the F32-window phase, and the non-routed-dequant phase also calls it for non-routed tensors.
 */

#include "hy4_cuda_dequant.cuh"
#include "hy4_dequant.h"   /* host reference: hy4_dequant_row_dispatch */
#include "hy4_gguf.h"      /* HY4_TENSOR_* */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CUDA_CHECK(call) do {                                                  \
    cudaError_t e_ = (call);                                                   \
    if (e_ != cudaSuccess) {                                                   \
        fprintf(stderr, "CUDA error %s:%d: %s (%s)\n", __FILE__, __LINE__,    \
                cudaGetErrorName(e_), cudaGetErrorString(e_));                  \
        return 1;                                                              \
    }                                                                          \
} while (0)

static uint32_t parse_type(const char *s) {
    if (!strcmp(s, "f32"))   return HY4_TENSOR_F32;
    if (!strcmp(s, "iq2xs")) return HY4_TENSOR_IQ2_XS;
    if (!strcmp(s, "q2k"))   return HY4_TENSOR_Q2_K;
    if (!strcmp(s, "q8_0") || !strcmp(s, "q80")) return HY4_TENSOR_Q8_0;
    if (!strcmp(s, "q4_k") || !strcmp(s, "q4k")) return HY4_TENSOR_Q4_K;
    if (!strcmp(s, "q6_k") || !strcmp(s, "q6k")) return HY4_TENSOR_Q6_K;
    if (!strcmp(s, "bf16")) return HY4_TENSOR_BF16;
    return (uint32_t)strtoul(s, NULL, 10);
}

/* ---------------------------------------------------------------------------
 * All 65536 binary16 patterns. This is what makes the fp16->fp32 port
 * trustworthy for denormals, infinities, NaNs and signed zeros, not just
 * the handful of scale values that happen to occur in one expert.
 * --------------------------------------------------------------------------- */
__global__ static void hy4_half_selftest_kernel(uint32_t *bits) {
    const int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < 65536) {
        float f = hy4_cuda_dequant_fp16_to_fp32((uint16_t)i);
        bits[i] = __float_as_uint(f);
    }
}

static int half_selftest(void) {
    uint32_t *h_dev = (uint32_t *)malloc(65536 * sizeof(uint32_t));
    uint32_t *h_ref = (uint32_t *)malloc(65536 * sizeof(uint32_t));
    uint32_t *d_bits = NULL;
    if (!h_dev || !h_ref) { fprintf(stderr, "oom\n"); return 1; }

    for (int i = 0; i < 65536; i++) {
        float f = hy4_fp16_to_fp32((uint16_t)i);
        memcpy(&h_ref[i], &f, sizeof(f));
    }
    CUDA_CHECK(cudaMalloc((void **)&d_bits, 65536 * sizeof(uint32_t)));
    hy4_half_selftest_kernel<<<256, 256>>>(d_bits);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(h_dev, d_bits, 65536 * sizeof(uint32_t),
                          cudaMemcpyDeviceToHost));

    size_t diff = 0; long first = -1;
    for (int i = 0; i < 65536; i++) {
        if (h_dev[i] != h_ref[i]) {
            if (first < 0) first = i;
            diff++;
        }
    }
    printf("fp16 selftest: patterns=65536 diff_bits=%zu first_diff=%ld %s\n",
           diff, first, diff ? "FAIL" : "PASS");
    if (first >= 0)
        printf("  h=0x%04x host=0x%08x device=0x%08x\n",
               (unsigned)first, h_ref[first], h_dev[first]);
    cudaFree(d_bits);
    free(h_dev); free(h_ref);
    return diff ? 1 : 0;
}

/* Validation failures must be explicit error codes, never a silent
 * mis-interpretation of the quant type (the Q2_K-down trap). */
static int negative_selftest(void) {
    void *d_raw = NULL; void *d_out = NULL;
    CUDA_CHECK(cudaMalloc(&d_raw, 1024));
    CUDA_CHECK(cudaMalloc(&d_out, 4096));

    struct { const char *name; uint32_t type; const uint8_t *raw; float *out;
             uint64_t n; int want; } cases[] = {
        /* Q4_K / Q6_K / BF16 are supported since the official Hy4 GGUF;
         * Q5_K (Hy4-preview's output.weight) stays host-only. */
        {"unsupported Q5_K",  HY4_TENSOR_Q5_K,   (const uint8_t *)d_raw, (float *)d_out, 256,  -2},
        {"misaligned Q4_K",   HY4_TENSOR_Q4_K,   (const uint8_t *)d_raw, (float *)d_out, 255,  -4},
        {"misaligned Q6_K",   HY4_TENSOR_Q6_K,   (const uint8_t *)d_raw, (float *)d_out, 255,  -4},
        {"valid BF16 n=255",  HY4_TENSOR_BF16,   (const uint8_t *)d_raw, (float *)d_out, 255,   0},
        {"valid Q4_K n=256",  HY4_TENSOR_Q4_K,   (const uint8_t *)d_raw, (float *)d_out, 256,   0},
        {"misaligned n=255",  HY4_TENSOR_IQ2_XS, (const uint8_t *)d_raw, (float *)d_out, 255,  -4},
        {"misaligned Q8_0",   HY4_TENSOR_Q8_0,   (const uint8_t *)d_raw, (float *)d_out, 255,  -4},
        {"null raw",          HY4_TENSOR_IQ2_XS, NULL,                   (float *)d_out, 256,  -1},
        {"null out",          HY4_TENSOR_IQ2_XS, (const uint8_t *)d_raw, NULL,            256,  -1},
        {"zero elements",     HY4_TENSOR_IQ2_XS, (const uint8_t *)d_raw, (float *)d_out, 0,    -1},
        {"valid F32 n=1",     HY4_TENSOR_F32,    (const uint8_t *)d_raw, (float *)d_out, 1,     0},
        {"valid Q2_K n=256",  HY4_TENSOR_Q2_K,   (const uint8_t *)d_raw, (float *)d_out, 256,   0},
        {"valid Q8_0 n=256",  HY4_TENSOR_Q8_0,   (const uint8_t *)d_raw, (float *)d_out, 256,   0},
    };
    int bad = 0;
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        int got = hy4_cuda_dequant_expand(cases[i].type, cases[i].raw,
                                          cases[i].out, cases[i].n, 0);
        int ok = (got == cases[i].want);
        printf("negative: %-20s rc=%d want=%d %s\n",
               cases[i].name, got, cases[i].want, ok ? "PASS" : "FAIL");
        if (!ok) bad = 1;
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaFree(d_raw); cudaFree(d_out);
    return bad;
}

/* Reference GEMV matching hy4_cuda_kernels.cuh's hy4_gemv_kernel when
 * compiled with default -fmad=true (this test TU uses -fmad=false, so
 * __fmaf_rn is written explicitly to reproduce hy4_cuda_session.o). */
__global__ static void ref_gemv_f32_kernel(float *out, const float *in,
                                           const float *w, uint32_t n_in,
                                           uint32_t n_out) {
    uint32_t j = blockIdx.x;
    if (j >= n_out) return;
    const float *row = w + (uint64_t)j * n_in;
    float sum = 0.0f;
    for (uint32_t i = threadIdx.x; i < n_in; i += blockDim.x)
        sum = __fmaf_rn(in[i], row[i], sum);
    __shared__ float buf[256];
    buf[threadIdx.x] = sum;
    __syncthreads();
    for (uint32_t stride = 128; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride)
            buf[threadIdx.x] = __fadd_rn(buf[threadIdx.x], buf[threadIdx.x + stride]);
        __syncthreads();
    }
    if (threadIdx.x == 0) out[j] = buf[0];
}

static uint64_t gemv_rng_state = 0x517cc1b727220a95ull;
static uint32_t gemv_rng32(void) {
    gemv_rng_state ^= gemv_rng_state << 13;
    gemv_rng_state ^= gemv_rng_state >> 7;
    gemv_rng_state ^= gemv_rng_state << 17;
    return (uint32_t)(gemv_rng_state >> 16);
}
static void gemv_finite_half(uint8_t *p) {
    uint16_t h = (uint16_t)(p[0] | (p[1] << 8));
    /* Keep scale moderate [-8, 8] so 6144-element dot products stay finite. */
    uint16_t exp = (h >> 10) & 0x1Fu;
    if (exp > 18) h = (uint16_t)((h & 0x83FFu) | (15u << 10));
    p[0] = (uint8_t)h; p[1] = (uint8_t)(h >> 8);
}

static int gemv_parity_one(uint32_t type, uint32_t n_in, uint32_t n_out) {
    const uint64_t n = (uint64_t)n_in * n_out;
    const int bb = hy4_cuda_dequant_block_bytes(type);
    const uint64_t raw_bytes =
        (type == HY4_TENSOR_F32)  ? n * sizeof(float) :
        (type == HY4_TENSOR_BF16) ? n * 2ull :
                                    (n / 256ull) * (uint64_t)bb;
    uint8_t *h_raw = (uint8_t *)malloc((size_t)raw_bytes);
    float   *h_in  = (float *)malloc((size_t)n_in * sizeof(float));
    float   *h_ref = (float *)malloc((size_t)n_out * sizeof(float));
    float   *h_got = (float *)malloc((size_t)n_out * sizeof(float));
    if (!h_raw || !h_in || !h_ref || !h_got) { fprintf(stderr, "oom\n"); return 1; }

    for (uint32_t i = 0; i < n_in; i++)
        h_in[i] = ((float)(int32_t)(gemv_rng32() & 0xFFFFu) - 32768.0f) * (1.0f / 16384.0f);

    if (type == HY4_TENSOR_F32) {
        float *wf = (float *)h_raw;
        for (uint64_t i = 0; i < n; i++)
            wf[i] = ((float)(int32_t)(gemv_rng32() & 0xFFFFu) - 32768.0f) * (1.0f / 16384.0f);
    } else if (type == HY4_TENSOR_BF16) {
        for (uint64_t i = 0; i < n; i++) {
            float v = ((float)(int32_t)(gemv_rng32() & 0xFFFFu) - 32768.0f) * (1.0f / 8192.0f);
            uint32_t bits; memcpy(&bits, &v, 4);
            uint16_t bf = (uint16_t)(bits >> 16);
            h_raw[2 * i] = (uint8_t)bf;
            h_raw[2 * i + 1] = (uint8_t)(bf >> 8);
        }
    } else {
        for (uint64_t i = 0; i < raw_bytes; i++) h_raw[i] = (uint8_t)gemv_rng32();
        const uint64_t nb = n / 256ull;
        for (uint64_t b = 0; b < nb; b++) {
            uint8_t *blk = h_raw + b * (uint64_t)bb;
            switch (type) {
            case HY4_TENSOR_IQ2_XS: gemv_finite_half(blk); break;
            case HY4_TENSOR_Q2_K:   gemv_finite_half(blk + 80); gemv_finite_half(blk + 82); break;
            case HY4_TENSOR_Q4_K:   gemv_finite_half(blk); gemv_finite_half(blk + 2); break;
            case HY4_TENSOR_Q6_K:   gemv_finite_half(blk + 208); break;
            case HY4_TENSOR_Q8_0:   for (int k = 0; k < 8; k++) gemv_finite_half(blk + 34 * k); break;
            default: break;
            }
        }
    }

    uint8_t *d_raw = NULL; float *d_w_f32 = NULL, *d_in = NULL, *d_ref = NULL, *d_got = NULL;
    CUDA_CHECK(cudaMalloc((void **)&d_raw,   (size_t)raw_bytes));
    CUDA_CHECK(cudaMalloc((void **)&d_w_f32, (size_t)n * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **)&d_in,    (size_t)n_in * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **)&d_ref,   (size_t)n_out * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **)&d_got,   (size_t)n_out * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_raw, h_raw, (size_t)raw_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_in,  h_in,  (size_t)n_in * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_got, 0xFF,  (size_t)n_out * sizeof(float)));

    int rc1 = hy4_cuda_dequant_expand(type, d_raw, d_w_f32, n, 0);
    ref_gemv_f32_kernel<<<n_out, 256>>>(d_ref, d_in, d_w_f32, n_in, n_out);
    int rc2 = hy4_cuda_dequant_gemv(type, d_got, d_in, d_raw, n_in, n_out, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_ref, d_ref, (size_t)n_out * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_got, d_got, (size_t)n_out * sizeof(float), cudaMemcpyDeviceToHost));

    uint32_t diff = 0, first = UINT32_MAX;
    for (uint32_t j = 0; j < n_out; j++) {
        if (memcmp(&h_ref[j], &h_got[j], sizeof(float)) != 0) {
            if (first == UINT32_MAX) first = j;
            diff++;
        }
    }
    int ok = (rc1 == 0 && rc2 == 0 && diff == 0);
    printf("gemv-parity: %-6s %4ux%-5u rc=%d/%d diff_bits=%u %s\n",
           hy4_cuda_dequant_type_name(type), n_in, n_out, rc1, rc2, diff,
           ok ? "PASS" : "FAIL");
    if (first != UINT32_MAX) {
        uint32_t a, g; memcpy(&a, &h_ref[first], 4); memcpy(&g, &h_got[first], 4);
        printf("  first diff at row %u: expand+gemv=0x%08x (%.9g) fused=0x%08x (%.9g)\n",
               first, a, (double)h_ref[first], g, (double)h_got[first]);
    }

    cudaFree(d_raw); cudaFree(d_w_f32); cudaFree(d_in); cudaFree(d_ref); cudaFree(d_got);
    free(h_raw); free(h_in); free(h_ref); free(h_got);
    return ok ? 0 : 1;
}

static int gemv_parity_selftest(void) {
    const uint32_t types[] = { HY4_TENSOR_F32, HY4_TENSOR_BF16, HY4_TENSOR_Q8_0,
                               HY4_TENSOR_Q2_K, HY4_TENSOR_Q4_K, HY4_TENSOR_Q6_K,
                               HY4_TENSOR_IQ2_XS };
    int bad = 0;
    for (size_t i = 0; i < sizeof(types) / sizeof(types[0]); i++) {
        bad |= gemv_parity_one(types[i], 512, 37);
        bad |= gemv_parity_one(types[i], 6144, 64);
    }
    /* Grid-stride coverage (> 4096 rows) and unaligned BF16/F32 n_in. */
    bad |= gemv_parity_one(HY4_TENSOR_IQ2_XS, 512, 4123);
    bad |= gemv_parity_one(HY4_TENSOR_Q8_0,   512, 4123);
    bad |= gemv_parity_one(HY4_TENSOR_BF16,   257, 19);
    bad |= gemv_parity_one(HY4_TENSOR_F32,    131, 17);

    /* Negative validation checks for hy4_cuda_dequant_gemv. */
    void *d_buf = NULL;
    CUDA_CHECK(cudaMalloc(&d_buf, 4096));
    bad |= (hy4_cuda_dequant_gemv(HY4_TENSOR_Q5_K,   (float *)d_buf, (float *)d_buf, (uint8_t *)d_buf, 256, 4, 0) != -2);
    bad |= (hy4_cuda_dequant_gemv(HY4_TENSOR_IQ2_XS, (float *)d_buf, (float *)d_buf, (uint8_t *)d_buf, 255, 4, 0) != -4);
    bad |= (hy4_cuda_dequant_gemv(HY4_TENSOR_Q4_K,   NULL,           (float *)d_buf, (uint8_t *)d_buf, 256, 4, 0) != -1);
    bad |= (hy4_cuda_dequant_gemv(HY4_TENSOR_Q4_K,   (float *)d_buf, (float *)d_buf, (uint8_t *)d_buf, 0,   4, 0) != -1);
    cudaFree(d_buf);

    /* Multi-token QGEMM + multi-expert MoE gate/up & down parity (0-ULP vs gemv). */
    for (size_t i = 0; i < sizeof(types) / sizeof(types[0]); i++) {
        const uint32_t t = types[i];
        const uint32_t n_in = 512, n_out = 43, n_tok = 11; /* spans 8 + 3 tile split */
        const int bb = hy4_cuda_dequant_block_bytes(t);
        const uint64_t n_el = (uint64_t)n_in * n_out;
        const uint64_t raw_b = (t == HY4_TENSOR_F32) ? n_el * 4 :
                               (t == HY4_TENSOR_BF16) ? n_el * 2 : (n_el / 256) * (uint64_t)bb;
        uint8_t *h_r = (uint8_t *)malloc((size_t)raw_b);
        float *h_in = (float *)malloc((size_t)n_tok * n_in * sizeof(float));
        float *h_ref = (float *)malloc((size_t)n_tok * n_out * sizeof(float));
        float *h_got = (float *)malloc((size_t)n_tok * n_out * sizeof(float));
        for (uint64_t b = 0; b < raw_b; b++) h_r[b] = (uint8_t)((b * 131u + 17u) & 0x3Fu);
        for (uint32_t k = 0; k < n_tok * n_in; k++) h_in[k] = ((float)((int)(k % 97) - 48)) * 0.03125f;
        uint8_t *d_r = NULL; float *d_in = NULL, *d_ref = NULL, *d_got = NULL;
        CUDA_CHECK(cudaMalloc((void **)&d_r, (size_t)raw_b));
        CUDA_CHECK(cudaMalloc((void **)&d_in, (size_t)n_tok * n_in * sizeof(float)));
        CUDA_CHECK(cudaMalloc((void **)&d_ref, (size_t)n_tok * n_out * sizeof(float)));
        CUDA_CHECK(cudaMalloc((void **)&d_got, (size_t)n_tok * n_out * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_r, h_r, (size_t)raw_b, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_in, h_in, (size_t)n_tok * n_in * sizeof(float), cudaMemcpyHostToDevice));
        for (uint32_t m = 0; m < n_tok; m++)
            bad |= (hy4_cuda_dequant_gemv(t, d_ref + m * n_out, d_in + m * n_in, d_r, n_in, n_out, 0) != 0);
        bad |= (hy4_cuda_dequant_gemm_strided(t, d_got, n_out, d_in, n_in, d_r, n_in, n_out, n_tok, 0) != 0);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_ref, d_ref, (size_t)n_tok * n_out * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_got, d_got, (size_t)n_tok * n_out * sizeof(float), cudaMemcpyDeviceToHost));
        size_t df = 0;
        for (uint32_t k = 0; k < n_tok * n_out; k++)
            if (memcmp(&h_ref[k], &h_got[k], 4) != 0) df++;
        printf("gemm: %-6s %ux%ux%u diff_bits=%zu %s\n", hy4_cuda_dequant_type_name(t),
               n_in, n_out, n_tok, df, df == 0 ? "PASS" : "FAIL");
        bad |= (df != 0);
        cudaFree(d_r); cudaFree(d_in); cudaFree(d_ref); cudaFree(d_got);
        free(h_r); free(h_in); free(h_ref); free(h_got);
    }
    {
        /* Multi-expert gate+up (IQ2_XS) and down (Q6_K) parity across E=8 experts. */
        const uint32_t E = 8, n_in = 512, n_out = 35;
        const uint64_t gu_b = ((uint64_t)n_in * n_out / 256) * HY4_CUDA_DEQUANT_IQ2_XS_BLOCK_BYTES;
        const uint64_t dn_b = ((uint64_t)n_in * n_out / 256) * HY4_CUDA_DEQUANT_Q6_K_BLOCK_BYTES;
        uint8_t *h_gu = (uint8_t *)malloc((size_t)(2 * E * gu_b));
        uint8_t *h_dn = (uint8_t *)malloc((size_t)(E * dn_b));
        float *h_in = (float *)malloc((size_t)(E * n_in * sizeof(float)));
        for (size_t b = 0; b < 2 * E * gu_b; b++) h_gu[b] = (uint8_t)((b * 73u + 11u) & 0x3Fu);
        for (size_t b = 0; b < E * dn_b; b++)     h_dn[b] = (uint8_t)((b * 59u + 23u) & 0x3Fu);
        for (size_t k = 0; k < E * n_in; k++)     h_in[k] = ((float)((int)(k % 61) - 30)) * 0.0625f;
        uint8_t *d_gu = NULL, *d_dn = NULL; float *d_in = NULL;
        float *d_gref = NULL, *d_uref = NULL, *d_dref = NULL;
        float *d_ggot = NULL, *d_ugot = NULL, *d_dgot = NULL;
        CUDA_CHECK(cudaMalloc((void **)&d_gu, (size_t)(2 * E * gu_b)));
        CUDA_CHECK(cudaMalloc((void **)&d_dn, (size_t)(E * dn_b)));
        CUDA_CHECK(cudaMalloc((void **)&d_in, (size_t)(E * n_in * sizeof(float))));
        CUDA_CHECK(cudaMalloc((void **)&d_gref, (size_t)(E * n_out * sizeof(float))));
        CUDA_CHECK(cudaMalloc((void **)&d_uref, (size_t)(E * n_out * sizeof(float))));
        CUDA_CHECK(cudaMalloc((void **)&d_dref, (size_t)(E * n_out * sizeof(float))));
        CUDA_CHECK(cudaMalloc((void **)&d_ggot, (size_t)(E * n_out * sizeof(float))));
        CUDA_CHECK(cudaMalloc((void **)&d_ugot, (size_t)(E * n_out * sizeof(float))));
        CUDA_CHECK(cudaMalloc((void **)&d_dgot, (size_t)(E * n_out * sizeof(float))));
        CUDA_CHECK(cudaMemcpy(d_gu, h_gu, (size_t)(2 * E * gu_b), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_dn, h_dn, (size_t)(E * dn_b), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_in, h_in, (size_t)(E * n_in * sizeof(float)), cudaMemcpyHostToDevice));
        const uint8_t *gp[8], *up[8], *dp[8];
        for (uint32_t e = 0; e < E; e++) {
            gp[e] = d_gu + e * gu_b;
            up[e] = d_gu + (E + e) * gu_b;
            dp[e] = d_dn + e * dn_b;
            bad |= hy4_cuda_dequant_gemv(HY4_TENSOR_IQ2_XS, d_gref + e * n_out, d_in, gp[e], n_in, n_out, 0);
            bad |= hy4_cuda_dequant_gemv(HY4_TENSOR_IQ2_XS, d_uref + e * n_out, d_in, up[e], n_in, n_out, 0);
            bad |= hy4_cuda_dequant_gemv(HY4_TENSOR_Q6_K,   d_dref + e * n_out, d_in + e * n_in, dp[e], n_in, n_out, 0);
        }
        bad |= hy4_cuda_dequant_moe_gate_up_multi(HY4_TENSOR_IQ2_XS, d_ggot, d_ugot, d_in, gp, up, n_in, n_out, E, 0);
        bad |= hy4_cuda_dequant_moe_down_multi(HY4_TENSOR_Q6_K, d_dgot, d_in, dp, n_in, n_out, E, 0);
        CUDA_CHECK(cudaDeviceSynchronize());
        float h_a[8 * 35], h_b[8 * 35];
        size_t df = 0;
        CUDA_CHECK(cudaMemcpy(h_a, d_gref, sizeof(h_a), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_b, d_ggot, sizeof(h_b), cudaMemcpyDeviceToHost));
        for (size_t k = 0; k < E * n_out; k++) if (memcmp(&h_a[k], &h_b[k], 4) != 0) df++;
        CUDA_CHECK(cudaMemcpy(h_a, d_uref, sizeof(h_a), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_b, d_ugot, sizeof(h_b), cudaMemcpyDeviceToHost));
        for (size_t k = 0; k < E * n_out; k++) if (memcmp(&h_a[k], &h_b[k], 4) != 0) df++;
        CUDA_CHECK(cudaMemcpy(h_a, d_dref, sizeof(h_a), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_b, d_dgot, sizeof(h_b), cudaMemcpyDeviceToHost));
        for (size_t k = 0; k < E * n_out; k++) if (memcmp(&h_a[k], &h_b[k], 4) != 0) df++;
        printf("moe_multi: E=%u %ux%u diff_bits=%zu %s\n", E, n_in, n_out, df, df == 0 ? "PASS" : "FAIL");
        bad |= (df != 0);
        cudaFree(d_gu); cudaFree(d_dn); cudaFree(d_in);
        cudaFree(d_gref); cudaFree(d_uref); cudaFree(d_dref);
        cudaFree(d_ggot); cudaFree(d_ugot); cudaFree(d_dgot);
        free(h_gu); free(h_dn); free(h_in);
    }
    printf("gemv parity: %s\n", bad ? "FAIL" : "ALL PASS");
    return bad;
}

/* ---------------------------------------------------------------------------
 * Full-part parity: host reference vs device expansion, bit for bit.
 * --------------------------------------------------------------------------- */
static int part_parity(const char *path, uint32_t type, uint64_t n_arg) {
    const int bb = hy4_cuda_dequant_block_bytes(type);
    if (!bb) {
        fprintf(stderr, "unsupported type %u (%s)\n", type,
                hy4_cuda_dequant_type_name(type));
        return 1;
    }

    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); return 1; }
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return 1; }
    long fsize_l = ftell(f);
    if (fsize_l < 0 || fseek(f, 0, SEEK_SET) != 0) { fclose(f); return 1; }
    const uint64_t fsize = (uint64_t)fsize_l;

    /* A truncated raw file must be detected, not silently rounded down. */
    const uint64_t elems_per_block = (type == HY4_TENSOR_F32) ? 1u
                                                              : HY4_CUDA_DEQUANT_QK_K;
    const uint64_t bytes_per_block = (uint64_t)bb;
    if (fsize % bytes_per_block != 0) {
        fprintf(stderr, "truncated raw file: %llu bytes is not a multiple of %llu\n",
                (unsigned long long)fsize, (unsigned long long)bytes_per_block);
        fclose(f); return 1;
    }
    const uint64_t file_n = (fsize / bytes_per_block) * elems_per_block;
    const uint64_t n = n_arg ? n_arg : file_n;
    if (n == 0 || n > file_n) {
        fprintf(stderr, "n=%llu exceeds file capacity %llu\n",
                (unsigned long long)n, (unsigned long long)file_n);
        fclose(f); return 1;
    }
    if (n % elems_per_block != 0) {
        fprintf(stderr, "n=%llu is not %llu-aligned\n",
                (unsigned long long)n, (unsigned long long)elems_per_block);
        fclose(f); return 1;
    }
    const uint64_t raw_bytes = (n / elems_per_block) * bytes_per_block;

    uint8_t *raw = (uint8_t *)malloc((size_t)raw_bytes);
    float *ref = (float *)malloc((size_t)n * sizeof(float));
    float *got = (float *)malloc((size_t)n * sizeof(float));
    if (!raw || !ref || !got) { fprintf(stderr, "oom\n"); fclose(f); return 1; }
    if (fread(raw, 1, (size_t)raw_bytes, f) != raw_bytes) {
        fprintf(stderr, "short read\n"); fclose(f); return 1;
    }
    fclose(f);

    if (!hy4_dequant_row_dispatch(type, raw, ref, n)) {
        fprintf(stderr, "host reference dequant rejected type %u\n", type);
        return 1;
    }

    uint8_t *d_raw = NULL; float *d_out = NULL;
    CUDA_CHECK(cudaMalloc((void **)&d_raw, (size_t)raw_bytes));
    CUDA_CHECK(cudaMalloc((void **)&d_out, (size_t)n * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_raw, raw, (size_t)raw_bytes, cudaMemcpyHostToDevice));
    int rc = hy4_cuda_dequant_expand(type, d_raw, d_out, n, 0);
    if (rc != 0) {
        fprintf(stderr, "device expand failed rc=%d\n", rc);
        return 1;
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(got, d_out, (size_t)n * sizeof(float),
                          cudaMemcpyDeviceToHost));

    const uint32_t *a = (const uint32_t *)ref, *b = (const uint32_t *)got;
    size_t diff_bits = 0; long long first = -1; float max_abs = 0.0f;
    for (uint64_t i = 0; i < n; i++) {
        if (a[i] != b[i]) {
            if (first < 0) first = (long long)i;
            diff_bits++;
        }
        float d = fabsf(ref[i] - got[i]);
        if (d > max_abs) max_abs = d;
    }

    printf("part=%-6s type=%-5s n=%llu blocks=%llu raw=%lluB "
           "diff_bits=%zu max_abs=%.9g first_diff=%lld %s\n",
           strrchr(path, '/') ? strrchr(path, '/') + 1 : path,
           hy4_cuda_dequant_type_name(type),
           (unsigned long long)n,
           (unsigned long long)(n / elems_per_block),
           (unsigned long long)raw_bytes,
           diff_bits, (double)max_abs, first,
           diff_bits ? "FAIL" : "PASS");
    if (first >= 0)
        printf("  first mismatch idx=%lld host=%.9g (0x%08x) "
               "device=%.9g (0x%08x)\n",
               first, (double)ref[first], a[first],
               (double)got[first], b[first]);

    cudaFree(d_raw); cudaFree(d_out);
    free(raw); free(ref); free(got);
    return diff_bits ? 1 : 0;
}

/* ---------------------------------------------------------------------------
 * Random-block parity for every supported type (no model file needed).
 * Every byte is random except the fp16 scale fields, which are forced
 * finite: the device's IEEE ops return the canonical NaN while x86 keeps
 * the input payload, so a NaN scale would differ for reasons unrelated to
 * the port (real GGUF scales are never NaN/inf). BF16 is a bit move, so
 * its raw NaN/inf patterns are kept and must match too.
 * --------------------------------------------------------------------------- */
static uint64_t rng_state = 0x9e3779b97f4a7c15ull;
static uint32_t rng32(void) {
    rng_state ^= rng_state << 13; rng_state ^= rng_state >> 7; rng_state ^= rng_state << 17;
    return (uint32_t)(rng_state >> 16);
}
static void finite_half(uint8_t *p) {
    uint16_t h = (uint16_t)(p[0] | (p[1] << 8));
    if (((h >> 10) & 0x1F) == 0x1F) h &= (uint16_t)~(1u << 14);  /* exp 31 -> 15 */
    p[0] = (uint8_t)h; p[1] = (uint8_t)(h >> 8);
}

static int random_parity_one(uint32_t type, uint64_t n) {
    const int bb = hy4_cuda_dequant_block_bytes(type);
    const uint64_t raw_bytes = (type == HY4_TENSOR_BF16) ? n * 2
                                                         : (n / 256) * (uint64_t)bb;
    uint8_t *raw = (uint8_t *)malloc((size_t)raw_bytes);
    float *ref = (float *)malloc((size_t)n * sizeof(float));
    float *got = (float *)malloc((size_t)n * sizeof(float));
    if (!raw || !ref || !got) { fprintf(stderr, "oom\n"); return 1; }
    for (uint64_t i = 0; i < raw_bytes; i++) raw[i] = (uint8_t)rng32();
    const uint64_t nb = n / 256;
    for (uint64_t b = 0; b < nb && type != HY4_TENSOR_BF16; b++) {
        uint8_t *blk = raw + b * (uint64_t)bb;
        switch (type) {
        case HY4_TENSOR_IQ2_XS: finite_half(blk); break;
        case HY4_TENSOR_Q2_K:   finite_half(blk + 80); finite_half(blk + 82); break;
        case HY4_TENSOR_Q4_K:   finite_half(blk); finite_half(blk + 2); break;
        case HY4_TENSOR_Q6_K:   finite_half(blk + 208); break;
        case HY4_TENSOR_Q8_0:   for (int k = 0; k < 8; k++) finite_half(blk + 34 * k); break;
        default: break;
        }
    }
    if (!hy4_dequant_row_dispatch(type, raw, ref, n)) {
        fprintf(stderr, "host rejected type %u\n", type); return 1;
    }
    uint8_t *d_raw = NULL; float *d_out = NULL;
    CUDA_CHECK(cudaMalloc((void **)&d_raw, (size_t)raw_bytes));
    CUDA_CHECK(cudaMalloc((void **)&d_out, (size_t)n * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_raw, raw, (size_t)raw_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_out, 0xFF, (size_t)n * sizeof(float)));
    int rc = hy4_cuda_dequant_expand(type, d_raw, d_out, n, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(got, d_out, (size_t)n * sizeof(float), cudaMemcpyDeviceToHost));
    uint64_t diff = 0, first = UINT64_MAX;
    for (uint64_t i = 0; i < n; i++)
        if (memcmp(&ref[i], &got[i], sizeof(float)) != 0) { if (first == UINT64_MAX) first = i; diff++; }
    printf("random: %-6s n=%-9llu rc=%d diff_bits=%llu %s\n", hy4_cuda_dequant_type_name(type),
           (unsigned long long)n, rc, (unsigned long long)diff, (rc == 0 && diff == 0) ? "PASS" : "FAIL");
    if (first != UINT64_MAX) {
        uint32_t a, g; memcpy(&a, &ref[first], 4); memcpy(&g, &got[first], 4);
        printf("  first diff at %llu: host=0x%08x device=0x%08x\n", (unsigned long long)first, a, g);
    }
    cudaFree(d_raw); cudaFree(d_out); free(raw); free(ref); free(got);
    return (rc == 0 && diff == 0) ? 0 : 1;
}

static int random_parity(void) {
    const uint32_t types[] = { HY4_TENSOR_IQ2_XS, HY4_TENSOR_Q2_K, HY4_TENSOR_Q8_0,
                               HY4_TENSOR_Q4_K, HY4_TENSOR_Q6_K, HY4_TENSOR_BF16 };
    int bad = 0;
    for (size_t i = 0; i < sizeof(types) / sizeof(types[0]); i++)
        bad |= random_parity_one(types[i], 4096ull * 256);
    bad |= random_parity_one(HY4_TENSOR_BF16, 1000003);   /* odd, unaligned count */
    printf("random parity: %s\n", bad ? "FAIL" : "ALL PASS");
    return bad;
}

static double vec_cosine(const float *a, const float *b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; i++) {
        dot += (double)a[i] * (double)b[i];
        na  += (double)a[i] * (double)a[i];
        nb  += (double)b[i] * (double)b[i];
    }
    return (na > 0.0 && nb > 0.0) ? dot / (sqrt(na) * sqrt(nb)) : 1.0;
}

static int fast_parity_selftest(void) {
    const uint32_t qtypes[] = { HY4_TENSOR_Q8_0, HY4_TENSOR_Q2_K, HY4_TENSOR_Q4_K,
                                HY4_TENSOR_Q6_K, HY4_TENSOR_IQ2_XS };
    int bad = 0;

    for (size_t i = 0; i < sizeof(qtypes) / sizeof(qtypes[0]); i++) {
        const uint32_t t = qtypes[i];
        const uint32_t n_in = 1024, n_out = 53, n_tok = 11;
        const int bb = hy4_cuda_dequant_block_bytes(t);
        const uint64_t n_el = (uint64_t)n_in * n_out;
        const uint64_t raw_b = (n_el / 256) * (uint64_t)bb;
        uint8_t *h_r = (uint8_t *)malloc((size_t)raw_b);
        float *h_in = (float *)malloc((size_t)n_tok * n_in * sizeof(float));
        float *h_ref = (float *)malloc((size_t)n_tok * n_out * sizeof(float));
        float *h_got = (float *)malloc((size_t)n_tok * n_out * sizeof(float));
        for (uint64_t b = 0; b < raw_b; b++) h_r[b] = (uint8_t)rng32();
        for (uint64_t b = 0; b < n_el / 256; b++) {
            uint8_t *blk = h_r + b * (uint64_t)bb;
            switch (t) {
            case HY4_TENSOR_IQ2_XS: finite_half(blk); break;
            case HY4_TENSOR_Q2_K:   finite_half(blk + 80); finite_half(blk + 82); break;
            case HY4_TENSOR_Q4_K:   finite_half(blk); finite_half(blk + 2); break;
            case HY4_TENSOR_Q6_K:   finite_half(blk + 208); break;
            case HY4_TENSOR_Q8_0:   for (int k = 0; k < 8; k++) finite_half(blk + 34 * k); break;
            default: break;
            }
        }
        /* Keep scales gentle so random blocks stay well away from float overflow. */
        for (uint64_t b = 0; b < n_el / 256; b++) {
            uint8_t *blk = h_r + b * (uint64_t)bb;
            auto tame = [](uint8_t *p) { p[0] = 0x00; p[1] = 0x38; /* fp16 0.5 */ };
            switch (t) {
            case HY4_TENSOR_IQ2_XS: tame(blk); break;
            case HY4_TENSOR_Q2_K:   tame(blk + 80); tame(blk + 82); break;
            case HY4_TENSOR_Q4_K:   tame(blk); tame(blk + 2); break;
            case HY4_TENSOR_Q6_K:   tame(blk + 208); break;
            case HY4_TENSOR_Q8_0:   for (int k = 0; k < 8; k++) tame(blk + 34 * k); break;
            default: break;
            }
        }
        for (uint32_t k = 0; k < n_tok * n_in; k++)
            h_in[k] = sinf((float)k * 0.137f) * 1.75f;

        uint8_t *d_r = NULL; float *d_in = NULL, *d_ref = NULL, *d_got = NULL;
        CUDA_CHECK(cudaMalloc((void **)&d_r, (size_t)raw_b));
        CUDA_CHECK(cudaMalloc((void **)&d_in, (size_t)n_tok * n_in * sizeof(float)));
        CUDA_CHECK(cudaMalloc((void **)&d_ref, (size_t)n_tok * n_out * sizeof(float)));
        CUDA_CHECK(cudaMalloc((void **)&d_got, (size_t)n_tok * n_out * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_r, h_r, (size_t)raw_b, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_in, h_in, (size_t)n_tok * n_in * sizeof(float), cudaMemcpyHostToDevice));

        hy4_cuda_set_fast_qgemv_override(0);
        bad |= (hy4_cuda_dequant_gemv(t, d_ref, d_in, d_r, n_in, n_out, 0) != 0);
        hy4_cuda_set_fast_qgemv_override(1);
        bad |= (hy4_cuda_dequant_gemv(t, d_got, d_in, d_r, n_in, n_out, 0) != 0);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_ref, d_ref, (size_t)n_out * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_got, d_got, (size_t)n_out * sizeof(float), cudaMemcpyDeviceToHost));
        double cos_v = vec_cosine(h_ref, h_got, n_out);

        hy4_cuda_set_fast_qgemv_override(0);
        bad |= (hy4_cuda_dequant_gemm_strided(t, d_ref, n_out, d_in, n_in, d_r, n_in, n_out, n_tok, 0) != 0);
        hy4_cuda_set_fast_qgemv_override(1);
        bad |= (hy4_cuda_dequant_gemm_strided(t, d_got, n_out, d_in, n_in, d_r, n_in, n_out, n_tok, 0) != 0);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_ref, d_ref, (size_t)n_tok * n_out * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_got, d_got, (size_t)n_tok * n_out * sizeof(float), cudaMemcpyDeviceToHost));
        double cos_m = vec_cosine(h_ref, h_got, (size_t)n_tok * n_out);

        bool ok = cos_v > 0.9999 && cos_m > 0.9999;
        printf("fast_dp4a: %-6s cos_gemv=%.7f cos_gemm=%.7f %s\n",
               hy4_cuda_dequant_type_name(t), cos_v, cos_m, ok ? "PASS" : "FAIL");
        bad |= !ok;
        cudaFree(d_r); cudaFree(d_in); cudaFree(d_ref); cudaFree(d_got);
        free(h_r); free(h_in); free(h_ref); free(h_got);
    }

    /* Fast multi-expert gate+up (IQ2_XS) + down (Q4_K & Q6_K) + Q6_K->Q4_K transcode check. */
    {
        const uint32_t E = 8, n_in = 512, n_out = 35;
        const uint64_t gu_b  = ((uint64_t)n_in * n_out / 256) * HY4_CUDA_DEQUANT_IQ2_XS_BLOCK_BYTES;
        const uint64_t q6_b  = ((uint64_t)n_in * n_out / 256) * HY4_CUDA_DEQUANT_Q6_K_BLOCK_BYTES;
        const uint64_t q4_b  = ((uint64_t)n_in * n_out / 256) * HY4_CUDA_DEQUANT_Q4_K_BLOCK_BYTES;
        uint8_t *h_gu = (uint8_t *)malloc((size_t)(2 * E * gu_b));
        uint8_t *h_q6 = (uint8_t *)malloc((size_t)(E * q6_b));
        float   *h_in = (float *)malloc((size_t)(E * n_in * sizeof(float)));
        for (size_t b = 0; b < 2 * E * gu_b; b++) h_gu[b] = (uint8_t)((b * 73u + 11u) & 0x3Fu);
        for (size_t b = 0; b < E * q6_b; b++)     h_q6[b] = (uint8_t)((b * 59u + 23u) & 0x7Fu);
        for (size_t blk = 0; blk < 2 * E * ((size_t)n_in * n_out / 256); blk++) {
            h_gu[blk * 74 + 0] = 0x00; h_gu[blk * 74 + 1] = 0x38;
        }
        for (size_t blk = 0; blk < E * ((size_t)n_in * n_out / 256); blk++) {
            h_q6[blk * 210 + 208] = 0x00; h_q6[blk * 210 + 209] = 0x38;
        }
        for (size_t k = 0; k < E * n_in; k++) h_in[k] = cosf((float)k * 0.091f) * 1.5f;

        uint8_t *d_gu = NULL, *d_q6 = NULL, *d_q4 = NULL; float *d_in = NULL;
        float *d_gref = NULL, *d_uref = NULL, *d_dref = NULL;
        float *d_ggot = NULL, *d_ugot = NULL, *d_dgot = NULL, *d_dtc = NULL;
        CUDA_CHECK(cudaMalloc((void **)&d_gu, (size_t)(2 * E * gu_b)));
        CUDA_CHECK(cudaMalloc((void **)&d_q6, (size_t)(E * q6_b)));
        CUDA_CHECK(cudaMalloc((void **)&d_q4, (size_t)(E * q4_b)));
        CUDA_CHECK(cudaMalloc((void **)&d_in, (size_t)(E * n_in * sizeof(float))));
        CUDA_CHECK(cudaMalloc((void **)&d_gref, (size_t)(E * n_out * sizeof(float))));
        CUDA_CHECK(cudaMalloc((void **)&d_uref, (size_t)(E * n_out * sizeof(float))));
        CUDA_CHECK(cudaMalloc((void **)&d_dref, (size_t)(E * n_out * sizeof(float))));
        CUDA_CHECK(cudaMalloc((void **)&d_ggot, (size_t)(E * n_out * sizeof(float))));
        CUDA_CHECK(cudaMalloc((void **)&d_ugot, (size_t)(E * n_out * sizeof(float))));
        CUDA_CHECK(cudaMalloc((void **)&d_dgot, (size_t)(E * n_out * sizeof(float))));
        CUDA_CHECK(cudaMalloc((void **)&d_dtc,  (size_t)(E * n_out * sizeof(float))));
        CUDA_CHECK(cudaMemcpy(d_gu, h_gu, (size_t)(2 * E * gu_b), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_q6, h_q6, (size_t)(E * q6_b), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_in, h_in, (size_t)(E * n_in * sizeof(float)), cudaMemcpyHostToDevice));

        bad |= (hy4_cuda_dequant_transcode_q6k_to_q4k(d_q6, d_q4, (uint64_t)E * n_in * n_out, 0) != 0);
        const uint8_t *gp[8], *up[8], *dp6[8], *dp4[8];
        for (uint32_t e = 0; e < E; e++) {
            gp[e]  = d_gu + e * gu_b;
            up[e]  = d_gu + (E + e) * gu_b;
            dp6[e] = d_q6 + e * q6_b;
            dp4[e] = d_q4 + e * q4_b;
        }
        hy4_cuda_set_fast_qgemv_override(0);
        bad |= hy4_cuda_dequant_moe_gate_up_multi(HY4_TENSOR_IQ2_XS, d_gref, d_uref, d_in, gp, up, n_in, n_out, E, 0);
        bad |= hy4_cuda_dequant_moe_down_multi(HY4_TENSOR_Q6_K, d_dref, d_in, dp6, n_in, n_out, E, 0);

        hy4_cuda_set_fast_qgemv_override(1);
        bad |= hy4_cuda_dequant_moe_gate_up_multi(HY4_TENSOR_IQ2_XS, d_ggot, d_ugot, d_in, gp, up, n_in, n_out, E, 0);
        bad |= hy4_cuda_dequant_moe_down_multi(HY4_TENSOR_Q6_K, d_dgot, d_in, dp6, n_in, n_out, E, 0);
        bad |= hy4_cuda_dequant_moe_down_multi(HY4_TENSOR_Q4_K, d_dtc,  d_in, dp4, n_in, n_out, E, 0);
        CUDA_CHECK(cudaDeviceSynchronize());

        float hg0[8 * 35], hg1[8 * 35], hu0[8 * 35], hu1[8 * 35], hd0[8 * 35], hd1[8 * 35], htc[8 * 35];
        CUDA_CHECK(cudaMemcpy(hg0, d_gref, sizeof(hg0), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hg1, d_ggot, sizeof(hg1), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hu0, d_uref, sizeof(hu0), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hu1, d_ugot, sizeof(hu1), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hd0, d_dref, sizeof(hd0), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hd1, d_dgot, sizeof(hd1), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(htc, d_dtc,  sizeof(htc), cudaMemcpyDeviceToHost));
        double cg = vec_cosine(hg0, hg1, E * n_out);
        double cu = vec_cosine(hu0, hu1, E * n_out);
        double cd = vec_cosine(hd0, hd1, E * n_out);
        double ct = vec_cosine(hd0, htc, E * n_out);
        bool ok = cg > 0.9999 && cu > 0.9999 && cd > 0.9999 && ct > 0.995;
        printf("fast_moe: cos_gate=%.7f cos_up=%.7f cos_dn=%.7f cos_q6_to_q4=%.6f %s\n",
               cg, cu, cd, ct, ok ? "PASS" : "FAIL");
        bad |= !ok;

        cudaFree(d_gu); cudaFree(d_q6); cudaFree(d_q4); cudaFree(d_in);
        cudaFree(d_gref); cudaFree(d_uref); cudaFree(d_dref);
        cudaFree(d_ggot); cudaFree(d_ugot); cudaFree(d_dgot); cudaFree(d_dtc);
        free(h_gu); free(h_q6); free(h_in);
    }

    hy4_cuda_set_fast_qgemv_override(-1);
    hy4_cuda_dequant_scratch_release();
    printf("fast parity: %s\n", bad ? "FAIL" : "ALL PASS");
    return bad;
}

int main(int argc, char **argv) {
    if (argc >= 2 && !strcmp(argv[1], "--selftest-half")) return half_selftest();
    if (argc >= 2 && !strcmp(argv[1], "--random"))        return random_parity();
    if (argc >= 2 && !strcmp(argv[1], "--negative"))      return negative_selftest();
    if (argc >= 2 && !strcmp(argv[1], "--gemv-parity"))   return gemv_parity_selftest();
    if (argc >= 2 && !strcmp(argv[1], "--fast-parity"))   return fast_parity_selftest();
    if (argc < 3) {
        fprintf(stderr,
                "usage: %s --selftest-half | --negative | --random | --gemv-parity | --fast-parity | RAWFILE TYPE [N_ELEMENTS]\n"
                "  TYPE: iq2xs | q2k | q8_0 | q4_k | q6_k | bf16 | f32 | ggml numeric type code\n",
                argv[0]);
        return 2;
    }
    return part_parity(argv[1], parse_type(argv[2]),
                       argc >= 4 ? strtoull(argv[3], NULL, 10) : 0);
}
