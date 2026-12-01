/* hy4_cpu_session.c - multi-token sequential CPU decode session. See
 * hy4_cpu.h's module comment above hy4_cpu_session_open/_decode for the
 * scope statement: this is the REAL removal of hy4_cpu_forward_token's
 * single-token/no-RoPE/no-indexer limitation, implementing real RoPE
 * (hy4_cpu_math.h's GGML_ROPE_TYPE_NORM convention), a real growing
 * per-layer KV cache, and the real DSA indexer (LayerNorm k_norm,
 * ReLU-sum score, top-k mask, full/shared layer scheduling).
 *
 * Ground truth for every formula below was read directly from Strata's
 * vendored llama.cpp fork's actual source (not the PR description) on
 * 2026-11-07, specifically:
 *   - src/models/hy-v4.cpp: build_attention_dsa, build_indexer_top_k
 *   - src/llama-graph.cpp: build_attn (the top_k/DSA overload) - confirms
 *     the indexer's top-k selection is a HARD MASK (only selected
 *     positions get a finite softmax score; everything else is
 *     -INFINITY, exactly like causal masking), not a soft reweighting.
 *   - ggml/src/ggml-cpu/ops.cpp: rotate_pairs/ggml_rope_cache_init (RoPE
 *     formula, GGML_ROPE_TYPE_NORM = consecutive-pair rotation, confirmed
 *     by llama_model_rope_type()'s comment "HY_V4 rotates consecutive
 *     pairs, matching the reference implementation").
 *
 * Key fact that simplifies this module's cache design: the DSA top-k
 * SELECTION is recomputed fresh every decode call (it is a local
 * variable scoped to one graph build in the reference, never persisted
 * across calls) - only the indexer's K-projection (`ik`) is actually
 * cached per position, exactly like the main attention's kv_cmpr/k_pe.
 * A "full" indexer layer computes+caches its OWN ik for the current
 * position, then scores the CURRENT token's query against every cached
 * ik up to and including this position; "shared" layers have no
 * indexer tensors of their own and simply reuse whichever top-k set the
 * nearest preceding full layer computed THIS SAME forward call. */

#include "hy4_cpu.h"
#include "hy4_cpu_math.h"
#include "hy4_gguf.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void die(const char *msg) {
    fprintf(stderr, "hy4_cpu_session: %s\n", msg);
    exit(1);
}

static void *xmalloc(size_t n) {
    void *p = malloc(n);
    if (!p && n > 0) die("out of memory");
    return p;
}

struct hy4_cpu_session {
    hy4_cpu_model *m;      /* not owned */
    uint32_t pos;          /* next position to decode == tokens decoded so far */
    uint32_t max_pos;

    /* Persistent per-layer caches, flat [layer][position][...]. */
    float *kv_cmpr_cache;    /* [n_layer][max_pos][n_kv_lora], post-RMSNorm, doubles as V */
    float *k_pe_cache;       /* [n_layer][max_pos][qk_rope_dim], post-RoPE */
    float *indexer_k_cache;  /* [n_layer][max_pos][indexer_head_dim], post-LayerNorm+RoPE;
                               * only ever written/read for "full" indexer layers, but
                               * allocated uniformly per-layer to keep indexing simple. */

    /* Per-decode-call scratch, sized once from the model's real dims at
     * open time and reused every call (avoids both repeated malloc/free
     * churn and oversized stack frames for real Hy4-scale n_embd=6144 /
     * n_ff_dense=18432 / n_vocab=120832). */
    float *embd, *hc_streams, *residual1, *residual2;
    float *collapsed1, *collapsed2, *post1, *post2;
    float *normed1, *normed2;
    float *qr, *qr_norm, *q, *kv_cmpr_pe, *kv_cmpr_cur, *q_nope_absorbed;
    float *attn_compressed, *attn_raw, *attn_gate_proj, *attn_gated, *attn_out, *ffn_out;
    float *final_collapsed, *final_normed, *logits;
    float *iq, *ik_cur, *iw, *idx_scores;
    uint32_t *last_top_k;   /* selected kv-position indices, this forward call only */
    uint32_t  last_top_k_n;
};

static float *cache_row(float *cache, uint64_t layer_stride, uint32_t il, uint64_t pos_stride, uint32_t pos) {
    return cache + (uint64_t)il * layer_stride + (uint64_t)pos * pos_stride;
}

hy4_cpu_session *hy4_cpu_session_open(hy4_cpu_model *m, uint32_t max_pos) {
    if (max_pos == 0) die("max_pos must be >= 1");
    hy4_cpu_session *s = xmalloc(sizeof(*s));
    memset(s, 0, sizeof(*s));
    s->m = m;
    s->max_pos = max_pos;

    uint32_t attn_width = m->n_head * m->v_head_dim;
    uint32_t q_width = m->n_head * m->qk_head_dim;
    uint32_t hc_width = m->n_hc * m->n_embd;

    s->kv_cmpr_cache   = xmalloc((uint64_t)m->n_layer * max_pos * m->n_kv_lora * sizeof(float));
    s->k_pe_cache      = xmalloc((uint64_t)m->n_layer * max_pos * m->qk_rope_dim * sizeof(float));
    s->indexer_k_cache = xmalloc((uint64_t)m->n_layer * max_pos * m->indexer_head_dim * sizeof(float));

    s->embd         = xmalloc((uint64_t)m->n_embd * sizeof(float));
    s->hc_streams   = xmalloc((uint64_t)hc_width * sizeof(float));
    s->residual1    = xmalloc((uint64_t)hc_width * sizeof(float));
    s->residual2    = xmalloc((uint64_t)hc_width * sizeof(float));
    s->collapsed1   = xmalloc((uint64_t)m->n_embd * sizeof(float));
    s->collapsed2   = xmalloc((uint64_t)m->n_embd * sizeof(float));
    s->post1        = xmalloc((uint64_t)m->n_hc * sizeof(float));
    s->post2        = xmalloc((uint64_t)m->n_hc * sizeof(float));
    s->normed1      = xmalloc((uint64_t)m->n_embd * sizeof(float));
    s->normed2      = xmalloc((uint64_t)m->n_embd * sizeof(float));
    s->qr           = xmalloc((uint64_t)m->n_lora_q * sizeof(float));
    s->qr_norm      = xmalloc((uint64_t)m->n_lora_q * sizeof(float));
    s->q            = xmalloc((uint64_t)q_width * sizeof(float));
    s->kv_cmpr_pe   = xmalloc((uint64_t)(m->n_kv_lora + m->qk_rope_dim) * sizeof(float));
    s->kv_cmpr_cur  = xmalloc((uint64_t)m->n_kv_lora * sizeof(float));
    s->q_nope_absorbed = xmalloc((uint64_t)m->n_kv_lora * sizeof(float));
    s->attn_compressed = xmalloc((uint64_t)m->n_kv_lora * sizeof(float));
    s->attn_raw     = xmalloc((uint64_t)attn_width * sizeof(float));
    s->attn_gate_proj = xmalloc((uint64_t)attn_width * sizeof(float));
    s->attn_gated   = xmalloc((uint64_t)attn_width * sizeof(float));
    s->attn_out     = xmalloc((uint64_t)m->n_embd * sizeof(float));
    s->ffn_out      = xmalloc((uint64_t)m->n_embd * sizeof(float));
    s->final_collapsed = xmalloc((uint64_t)m->n_embd * sizeof(float));
    s->final_normed = xmalloc((uint64_t)m->n_embd * sizeof(float));
    s->logits       = xmalloc((uint64_t)m->n_vocab * sizeof(float));

    s->iq        = xmalloc((uint64_t)m->n_indexer_head * m->indexer_head_dim * sizeof(float));
    s->ik_cur    = xmalloc((uint64_t)m->indexer_head_dim * sizeof(float));
    s->iw        = xmalloc((uint64_t)m->n_indexer_head * sizeof(float));
    s->idx_scores = xmalloc((uint64_t)max_pos * sizeof(float));
    s->last_top_k = xmalloc((uint64_t)max_pos * sizeof(uint32_t)); /* capped by max_pos, never exceeds indexer_top_k either */

    return s;
}

void hy4_cpu_session_free(hy4_cpu_session *s) {
    if (!s) return;
    free(s->kv_cmpr_cache); free(s->k_pe_cache); free(s->indexer_k_cache);
    free(s->embd); free(s->hc_streams); free(s->residual1); free(s->residual2);
    free(s->collapsed1); free(s->collapsed2); free(s->post1); free(s->post2);
    free(s->normed1); free(s->normed2);
    free(s->qr); free(s->qr_norm); free(s->q); free(s->kv_cmpr_pe); free(s->kv_cmpr_cur);
    free(s->q_nope_absorbed);
    free(s->attn_compressed); free(s->attn_raw); free(s->attn_gate_proj); free(s->attn_gated);
    free(s->attn_out); free(s->ffn_out);
    free(s->final_collapsed); free(s->final_normed); free(s->logits);
    free(s->iq); free(s->ik_cur); free(s->iw); free(s->idx_scores); free(s->last_top_k);
    free(s);
}

uint32_t hy4_cpu_session_pos(const hy4_cpu_session *s) { return s->pos; }

/* ---------------------------------------------------------------------------
 * cross-request KV reuse primitives (host memcpy only).
 * Layout is IDENTICAL to hy4_cuda_session.cu's export/import bytes:
 * cache-major -> layer-major -> position-major -> dim-minor.
 * ------------------------------------------------------------------------- */
static void hy4_cpu_kv_spans(const hy4_cpu_session *s,
                             float *caches[3], uint32_t dims[3]) {
    caches[0] = s->kv_cmpr_cache;        dims[0] = s->m->n_kv_lora;
    caches[1] = s->k_pe_cache;           dims[1] = s->m->qk_rope_dim;
    caches[2] = s->indexer_k_cache;      dims[2] = s->m->indexer_head_dim;
}

uint32_t hy4_cpu_session_max_pos(const hy4_cpu_session *s) {
    return s ? s->max_pos : 0;
}

uint64_t hy4_cpu_session_kv_bytes(const hy4_cpu_session *s, uint32_t n_pos) {
    if (!s || !s->m) return 0;
    uint64_t dim = (uint64_t)s->m->n_kv_lora + s->m->qk_rope_dim
                 + s->m->indexer_head_dim;
    return (uint64_t)s->m->n_layer * n_pos * dim * sizeof(float);
}

int hy4_cpu_session_copy_prefix(hy4_cpu_session *dst,
                                const hy4_cpu_session *src, uint32_t n_pos) {
    if (!dst || !src || dst == src || dst->m != src->m) return -1;
    if (n_pos > src->pos || n_pos > dst->max_pos) return -1;
    float *dc[3], *sc[3];
    uint32_t dd[3], sd[3];
    hy4_cpu_kv_spans(dst, dc, dd);
    hy4_cpu_kv_spans(src, sc, sd);
    for (int c = 0; c < 3; c++) if (dd[c] != sd[c]) return -1;
    for (int c = 0; c < 3; c++) {
        size_t bytes = (size_t)n_pos * dd[c] * sizeof(float);
        if (bytes == 0) continue;
        size_t dstride = (size_t)dst->max_pos * dd[c];
        size_t sstride = (size_t)src->max_pos * sd[c];
        for (uint32_t il = 0; il < dst->m->n_layer; il++)
            memcpy(dc[c] + il * dstride, sc[c] + il * sstride, bytes);
    }
    dst->pos = n_pos;
    dst->last_top_k_n = 0; /* per-forward scratch */
    return 0;
}

int hy4_cpu_session_export_kv(const hy4_cpu_session *s, uint32_t n_pos,
                              void *host, uint64_t cap, uint64_t *needed) {
    uint64_t need = hy4_cpu_session_kv_bytes(s, n_pos);
    if (needed) *needed = need;
    if (!s || !s->m || n_pos > s->pos) return -1;
    if (!host || cap < need) return -1;
    if (need == 0) return 0;
    float *caches[3];
    uint32_t dims[3];
    hy4_cpu_kv_spans(s, caches, dims);
    uint8_t *out = (uint8_t *)host;
    for (int c = 0; c < 3; c++) {
        size_t bytes = (size_t)n_pos * dims[c] * sizeof(float);
        size_t stride = (size_t)s->max_pos * dims[c];
        for (uint32_t il = 0; il < s->m->n_layer; il++) {
            memcpy(out, caches[c] + il * stride, bytes);
            out += bytes;
        }
    }
    return 0;
}

int hy4_cpu_session_import_kv(hy4_cpu_session *s, uint32_t n_pos,
                              const void *host, uint64_t bytes) {
    if (!s || !s->m || !host || n_pos > s->max_pos) return -1;
    if (bytes != hy4_cpu_session_kv_bytes(s, n_pos)) return -1;
    if (bytes == 0) { s->pos = n_pos; s->last_top_k_n = 0; return 0; }
    float *caches[3];
    uint32_t dims[3];
    hy4_cpu_kv_spans(s, caches, dims);
    const uint8_t *in = (const uint8_t *)host;
    for (int c = 0; c < 3; c++) {
        size_t chunk = (size_t)n_pos * dims[c] * sizeof(float);
        size_t stride = (size_t)s->max_pos * dims[c];
        for (uint32_t il = 0; il < s->m->n_layer; il++) {
            memcpy(caches[c] + il * stride, in, chunk);
            in += chunk;
        }
    }
    s->pos = n_pos;
    s->last_top_k_n = 0;
    return 0;
}

void hy4_cpu_session_set_pos(hy4_cpu_session *s, uint32_t pos) {
    if (!s || pos > s->max_pos) return;
    s->pos = pos;
    s->last_top_k_n = 0;
}

typedef struct { uint32_t idx; float val; } hy4_session_scored;
static int cmp_scored_desc(const void *a, const void *b) {
    float va = ((const hy4_session_scored *)a)->val, vb = ((const hy4_session_scored *)b)->val;
    return va < vb ? 1 : (va > vb ? -1 : 0);
}

/* Indexer, step 1/2: compute this token's iq (per-head, roped tail)
 * and ik (single shared head, LayerNorm'd, roped tail) into s->iq/
 * s->ik_cur. Mirrors build_indexer_top_k's iq/ik projections exactly
 * (docs/ARCHITECTURE.md S2.5). The caller is responsible for writing
 * s->ik_cur into this layer's cache slot before calling step 2 below -
 * kept as two explicit steps (rather than one function that also
 * writes the cache) so the call site makes the "cache BEFORE scoring,
 * and scoring is self-inclusive (reads positions 0..pos, including the
 * row just written)" sequencing visible, matching the reference's
 * cpy_k-then-get_k ordering in build_indexer_top_k. */
static void indexer_project(hy4_cpu_session *s, const hy4_cpu_model *m, const hy4_cpu_layer_data *LD,
                            const float *cur, const float *qr_norm, uint32_t pos) {
    uint32_t head_dim = m->indexer_head_dim;
    uint32_t rope_off = head_dim - m->qk_rope_dim; /* nope part first, rope tail last - same split as main attn */

    hy4_matvec(s->iq, qr_norm, LD->indexer_q_b, m->n_lora_q, m->n_indexer_head * head_dim);
    for (uint32_t h = 0; h < m->n_indexer_head; h++) {
        hy4_rope_apply_ex(s->iq, h * head_dim + rope_off, m->qk_rope_dim, pos, m->rope_freq_base, m->rope_neox);
    }

    float ik_raw[1024];
    if (head_dim > sizeof(ik_raw) / sizeof(ik_raw[0])) die("indexer_head_dim exceeds scratch buffer");
    hy4_matvec(ik_raw, cur, LD->indexer_k, m->n_embd, head_dim);
    hy4_layer_norm(s->ik_cur, ik_raw, LD->indexer_k_norm_w, LD->indexer_k_norm_b, head_dim, m->rms_eps);
    hy4_rope_apply_ex(s->ik_cur, rope_off, m->qk_rope_dim, pos, m->rope_freq_base, m->rope_neox);
}

/* Indexer, step 2/2: score s->iq against every cached ik up to and
 * including `pos` (the current layer's cache, already updated by the
 * caller with this position's s->ik_cur), then select the top-k
 * position indices into s->last_top_k[0..last_top_k_n). */
static void indexer_score_and_select(hy4_cpu_session *s, const hy4_cpu_model *m, const hy4_cpu_layer_data *LD,
                                     const float *cur, uint32_t il, uint32_t pos) {
    hy4_matvec(s->iw, cur, LD->indexer_proj, m->n_embd, m->n_indexer_head);
    float wscale = 1.0f / sqrtf((float)m->indexer_head_dim * (float)m->n_indexer_head);
    for (uint32_t h = 0; h < m->n_indexer_head; h++) s->iw[h] *= wscale;

    uint32_t n_kv = pos + 1;
    uint32_t head_dim = m->indexer_head_dim;
    for (uint32_t j = 0; j < n_kv; j++) {
        const float *ik_j = cache_row(s->indexer_k_cache, (uint64_t)s->max_pos * head_dim, il, head_dim, j);
        float score = 0.0f;
        for (uint32_t h = 0; h < m->n_indexer_head; h++) {
            const float *iq_h = s->iq + (uint64_t)h * head_dim;
            float dot = 0.0f;
            for (uint32_t i = 0; i < head_dim; i++) dot += iq_h[i] * ik_j[i];
            float relu_dot = dot > 0.0f ? dot : 0.0f;
            score += relu_dot * s->iw[h];
        }
        s->idx_scores[j] = score;
    }

    uint32_t n_top_k = m->indexer_top_k < n_kv ? m->indexer_top_k : n_kv;
    hy4_session_scored *scored = xmalloc((uint64_t)n_kv * sizeof(*scored));
    for (uint32_t j = 0; j < n_kv; j++) { scored[j].idx = j; scored[j].val = s->idx_scores[j]; }
    qsort(scored, n_kv, sizeof(scored[0]), cmp_scored_desc);
    for (uint32_t k = 0; k < n_top_k; k++) s->last_top_k[k] = scored[k].idx;
    s->last_top_k_n = n_top_k;
    free(scored);
}

/* Per-layer attention: real RoPE (applied fresh each call to this
 * token's q_pe/k_pe, then k_pe cached post-rotation), real growing KV
 * cache (kv_cmpr_cache/k_pe_cache up to and including `pos`), real DSA
 * top-k masking (only s->last_top_k[0..last_top_k_n) positions
 * contribute to the softmax - everything else is implicitly -INFINITY,
 * matching build_attn's hard-mask semantics exactly, not a soft
 * reweighting), real learnable-sink softmax correction. Mirrors
 * build_attention_dsa + build_attn_mha's sinks formula. */
static void session_attn(hy4_cpu_session *s, const hy4_cpu_model *m, const hy4_cpu_layer_data *LD,
                         float *attn_out_raw, const float *normed, uint32_t il, uint32_t pos) {
    hy4_matvec(s->qr, normed, LD->wq_a, m->n_embd, m->n_lora_q);
    hy4_rms_norm(s->qr_norm, s->qr, LD->wq_a_norm, m->n_lora_q, m->rms_eps);

    if (m->is_indexer_full[il]) {
        indexer_project(s, m, LD, normed, s->qr_norm, pos);
        float *ik_slot = cache_row(s->indexer_k_cache, (uint64_t)s->max_pos * m->indexer_head_dim, il,
                                    m->indexer_head_dim, pos);
        memcpy(ik_slot, s->ik_cur, m->indexer_head_dim * sizeof(float));
        indexer_score_and_select(s, m, LD, normed, il, pos);
    }
    /* "shared" layers (is_indexer_full[il]==false) intentionally do
     * nothing here - s->last_top_k/last_top_k_n already hold whatever
     * the nearest preceding full layer computed earlier THIS SAME
     * session_decode() call (layer 0 is always full per
     * hy4_cpu_model_load's check, so last_top_k is always populated by
     * the time any shared layer is reached). */

    hy4_matvec(s->q, s->qr_norm, LD->wq_b, m->n_lora_q, m->n_head * m->qk_head_dim);
    for (uint32_t h = 0; h < m->n_head; h++) {
        hy4_rope_apply_ex(s->q, h * m->qk_head_dim + m->qk_nope_dim, m->qk_rope_dim, pos, m->rope_freq_base, m->rope_neox);
    }

    uint32_t kv_pe_width = m->n_kv_lora + m->qk_rope_dim;
    hy4_matvec(s->kv_cmpr_pe, normed, LD->wkv_a_mqa, m->n_embd, kv_pe_width);
    float *k_pe_cur = s->kv_cmpr_pe + m->n_kv_lora;
    hy4_rope_apply_ex(k_pe_cur, 0, m->qk_rope_dim, pos, m->rope_freq_base, m->rope_neox);
    hy4_rms_norm(s->kv_cmpr_cur, s->kv_cmpr_pe, LD->wkv_a_norm, m->n_kv_lora, m->rms_eps);

    /* Cache this position's (post-RoPE, post-RMSNorm) KV. */
    memcpy(cache_row(s->kv_cmpr_cache, (uint64_t)s->max_pos * m->n_kv_lora, il, m->n_kv_lora, pos),
           s->kv_cmpr_cur, m->n_kv_lora * sizeof(float));
    memcpy(cache_row(s->k_pe_cache, (uint64_t)s->max_pos * m->qk_rope_dim, il, m->qk_rope_dim, pos),
           k_pe_cur, m->qk_rope_dim * sizeof(float));

    float kq_scale = 1.0f / sqrtf((float)m->qk_head_dim);
    float *scores = xmalloc((uint64_t)s->last_top_k_n * sizeof(float));

    for (uint32_t h = 0; h < m->n_head; h++) {
        const float *q_nope_h = s->q + (uint64_t)h * m->qk_head_dim;
        const float *q_pe_h   = s->q + (uint64_t)h * m->qk_head_dim + m->qk_nope_dim;
        hy4_matvec_batched(s->q_nope_absorbed, q_nope_h, LD->wk_b, m->qk_nope_dim, m->n_kv_lora, h);

        float mx = -INFINITY;
        for (uint32_t t = 0; t < s->last_top_k_n; t++) {
            uint32_t j = s->last_top_k[t];
            const float *kv_j = cache_row(s->kv_cmpr_cache, (uint64_t)s->max_pos * m->n_kv_lora, il, m->n_kv_lora, j);
            const float *kpe_j = cache_row(s->k_pe_cache, (uint64_t)s->max_pos * m->qk_rope_dim, il, m->qk_rope_dim, j);
            float score = 0.0f;
            for (uint32_t i = 0; i < m->n_kv_lora; i++) score += s->q_nope_absorbed[i] * kv_j[i];
            for (uint32_t i = 0; i < m->qk_rope_dim; i++) score += q_pe_h[i] * kpe_j[i];
            score *= kq_scale;
            scores[t] = score;
            if (score > mx) mx = score;
        }
        float sink = LD->attn_sinks[h];
        if (sink > mx) mx = sink;

        float sum = expf(sink - mx);
        for (uint32_t t = 0; t < s->last_top_k_n; t++) sum += expf(scores[t] - mx);

        memset(s->attn_compressed, 0, m->n_kv_lora * sizeof(float));
        for (uint32_t t = 0; t < s->last_top_k_n; t++) {
            uint32_t j = s->last_top_k[t];
            const float *kv_j = cache_row(s->kv_cmpr_cache, (uint64_t)s->max_pos * m->n_kv_lora, il, m->n_kv_lora, j);
            float weight = expf(scores[t] - mx) / sum;
            for (uint32_t i = 0; i < m->n_kv_lora; i++) s->attn_compressed[i] += weight * kv_j[i];
        }

        float *out_h = attn_out_raw + (uint64_t)h * m->v_head_dim;
        hy4_matvec_batched(out_h, s->attn_compressed, LD->wv_b, m->n_kv_lora, m->v_head_dim, h);
    }
    free(scores);
}

int hy4_cpu_session_decode(hy4_cpu_session *s, int32_t token,
                           float *logits_out, uint32_t logits_cap, uint32_t *n_vocab_out) {
    const hy4_cpu_model *m = s->m;
    if (n_vocab_out) *n_vocab_out = m->n_vocab;
    if (token < 0 || (uint32_t)token >= m->n_vocab) return -1;
    if (s->pos >= s->max_pos) return -1;
    uint32_t pos = s->pos;

    if (hy4_cpu_token_embd_row(m, token, s->embd) != 0) return -1;
    for (uint32_t k = 0; k < m->n_hc; k++) {
        memcpy(s->hc_streams + (uint64_t)k * m->n_embd, s->embd, m->n_embd * sizeof(float));
    }

    for (uint32_t il = 0; il < m->n_layer; il++) {
        const hy4_cpu_layer *L = &m->layers[il];
        hy4_cpu_layer_data LD;
        hy4_cpu_resolve_layer(m, il, &LD);

        /* --- attention sub-block --- */
        memcpy(s->residual1, s->hc_streams, (uint64_t)m->n_hc * m->n_embd * sizeof(float));
        hy4_cpu_hc_pre(s->collapsed1, s->post1, s->hc_streams, LD.hc_attn_fn, LD.hc_attn_base, LD.hc_attn_scale,
                      m->n_hc, m->n_embd, m->hc_eps, m->hc_magnitude);
        hy4_rms_norm(s->normed1, s->collapsed1, LD.attn_norm, m->n_embd, m->rms_eps);

        session_attn(s, m, &LD, s->attn_raw, s->normed1, il, pos);

        uint32_t attn_width = m->n_head * m->v_head_dim;
        hy4_matvec(s->attn_gate_proj, s->normed1, LD.attn_gate, m->n_embd, attn_width);
        for (uint32_t i = 0; i < attn_width; i++) {
            s->attn_gated[i] = s->attn_raw[i] * hy4_sigmoidf(s->attn_gate_proj[i]);
        }
        hy4_matvec(s->attn_out, s->attn_gated, LD.wo, attn_width, m->n_embd);

        hy4_cpu_hc_post(s->hc_streams, s->attn_out, s->residual1, s->post1, m->n_hc, m->n_embd);

        /* --- ffn sub-block --- */
        memcpy(s->residual2, s->hc_streams, (uint64_t)m->n_hc * m->n_embd * sizeof(float));
        hy4_cpu_hc_pre(s->collapsed2, s->post2, s->hc_streams, LD.hc_ffn_fn, LD.hc_ffn_base, LD.hc_ffn_scale,
                      m->n_hc, m->n_embd, m->hc_eps, m->hc_magnitude);
        hy4_rms_norm(s->normed2, s->collapsed2, LD.ffn_norm, m->n_embd, m->rms_eps);

        if (LD.is_dense) hy4_cpu_dense_ffn(s->ffn_out, s->normed2, m, &LD);
        else hy4_cpu_moe_ffn(s->ffn_out, s->normed2, m, L, &LD);

        hy4_cpu_hc_post(s->hc_streams, s->ffn_out, s->residual2, s->post2, m->n_hc, m->n_embd);

        hy4_cpu_release_layer(&LD);
    }

    hy4_cpu_hc_head(s->final_collapsed, s->hc_streams, m->hc_head_fn, m->hc_head_base, m->hc_head_scale,
                   m->n_hc, m->n_embd, m->hc_eps);
    hy4_rms_norm(s->final_normed, s->final_collapsed, m->output_norm, m->n_embd, m->rms_eps);
    hy4_matvec(s->logits, s->final_normed, hy4_cpu_ensure_output_f32(s->m), m->n_embd, m->n_vocab);

    uint32_t n_copy = m->n_vocab < logits_cap ? m->n_vocab : logits_cap;
    memcpy(logits_out, s->logits, n_copy * sizeof(float));

    s->pos = pos + 1;
    return 0;
}
