#ifndef HY4_CPU_MATH_H
#define HY4_CPU_MATH_H

/* Shared scalar-math helpers for the CPU reference paths (hy4_cpu.c's
 * single-token forward and hy4_cpu_session.c's multi-token sequential
 * decode). Factored out here so there is exactly one copy of each
 * formula - any future correction (e.g. a RoPE/LayerNorm/matvec
 * convention fix) applies to both call sites automatically instead of
 * risking the two reference paths silently drifting apart.
 *
 * All functions are `static inline` (header-only, no .c file) since
 * every caller compiles this TU-locally - matches hy4_cpu.c's existing
 * style of small static helpers, just promoted to a shared header. */

#include <math.h>
#include <stdint.h>
#include <string.h>

static inline float hy4_sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }
static inline float hy4_siluf(float x) { return x * hy4_sigmoidf(x); }

/* out[j] = sum_i in[i] * W[j*n_in + i], matching ggml_mul_mat's
 * convention for a GGUF weight tensor whose dims are [n_in, n_out]. */
static inline void hy4_matvec(float *out, const float *in, const float *w, uint32_t n_in, uint32_t n_out) {
    for (uint32_t j = 0; j < n_out; j++) {
        float acc = 0.0f;
        const float *row = w + (uint64_t)j * n_in;
        for (uint32_t i = 0; i < n_in; i++) acc += in[i] * row[i];
        out[j] = acc;
    }
}

/* Same, but for one "batch" slot (head/expert) of a 3D GGUF tensor whose
 * dims are [n_in, n_out, n_batch] - the batch-th slice is a contiguous
 * [n_in, n_out] block starting at batch*n_in*n_out. */
static inline void hy4_matvec_batched(float *out, const float *in, const float *w,
                                       uint32_t n_in, uint32_t n_out, uint32_t batch) {
    hy4_matvec(out, in, w + (uint64_t)batch * n_in * n_out, n_in, n_out);
}

static inline void hy4_rms_norm(float *out, const float *in, const float *weight, uint32_t n, float eps) {
    double ss = 0.0;
    for (uint32_t i = 0; i < n; i++) ss += (double)in[i] * (double)in[i];
    float scale = (float)(1.0 / sqrt(ss / (double)n + (double)eps));
    for (uint32_t i = 0; i < n; i++) out[i] = in[i] * scale * weight[i];
}

/* LayerNorm WITH bias (mean-subtracted, variance-normalized, then
 * weight*x+bias) - distinct from RMSNorm above. The ONLY place Hy4 uses
 * this is the DSA indexer's k_norm (docs/ARCHITECTURE.md S2.5); every
 * other norm in the model is RMSNorm. Matches
 * ggml_compute_forward_norm_f32's formula exactly (mean/variance over
 * the full row, no Bessel correction - variance divides by n not n-1). */
static inline void hy4_layer_norm(float *out, const float *in, const float *weight, const float *bias,
                                   uint32_t n, float eps) {
    double sum = 0.0;
    for (uint32_t i = 0; i < n; i++) sum += (double)in[i];
    double mean = sum / (double)n;
    double var = 0.0;
    for (uint32_t i = 0; i < n; i++) { double d = (double)in[i] - mean; var += d * d; }
    var /= (double)n;
    float scale = (float)(1.0 / sqrt(var + (double)eps));
    for (uint32_t i = 0; i < n; i++) {
        out[i] = (float)(((double)in[i] - mean) * scale) * weight[i] + bias[i];
    }
}

/* RoPE, GGML_ROPE_TYPE_NORM convention (confirmed from
 * ggml/src/ggml-cpu/ops.cpp's rotate_pairs()/ggml_rope_cache_init(), and
 * llama-model.cpp's llama_model_rope_type() comment "HY_V4 rotates
 * consecutive pairs, matching the reference implementation" - this is
 * the ADJACENT-pair convention (x[2i],x[2i+1] rotated together), NOT
 * the NEOX half-split convention (x[i],x[i+n/2])). Rotates `n_rot`
 * elements of `x` starting at `offset` in place; everything outside
 * [offset, offset+n_rot) is left untouched (matches the reference's
 * "fill the remain channels with data from src tensor" passthrough).
 * No YaRN/frequency-scaling support (ext_factor=0, freq_scale=1,
 * attn_factor=1 for Hy4 - rope_parameters.rope_type is "default"). */
static inline void hy4_rope_apply_ex(float *x, uint32_t offset, uint32_t n_rot, uint32_t pos,
                                     float freq_base, bool neox) {
    float theta_scale = powf(freq_base, -2.0f / (float)n_rot);
    float theta = (float)pos;
    if (neox) {
        uint32_t half = n_rot >> 1;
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

static inline void hy4_rope_apply(float *x, uint32_t offset, uint32_t n_rot, uint32_t pos, float freq_base) {
    hy4_rope_apply_ex(x, offset, n_rot, pos, freq_base, false);
}

#endif
