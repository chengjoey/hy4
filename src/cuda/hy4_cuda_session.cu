/* hy4_cuda_session.cu - multi-token sequential CUDA decode session. See
 * hy4_cuda_session.h for the full scope statement: this is the CUDA
 * mirror of hy4_cpu_session.c's EXACT per-call sequencing (real RoPE,
 * real growing KV cache, real DSA indexer with full/shared scheduling -
 * ground truth citations are in hy4_cpu_session.c's header comment and
 * apply unchanged here, since this file implements the identical
 * formulas as CUDA kernels instead of scalar C).
 *
 * Memory strategy, unlike hy4_cuda_forward.cu's fresh-arena-per-call -
 * and REVISED from this file's original design, see the "Per-layer
 * VRAM-resident-window rewrite" paragraph below for why:
 *  - ONE long-lived arena (`s->arena`) holds only the small GLOBAL
 *    tensors (output/output_norm/hc_head_*, uploaded once at
 *    hy4_cuda_session_open, never re-uploaded) plus the device-resident
 *    KV/indexer-K caches, sized for `max_pos` positions up front -
 *    mirrors hy4_cpu_session_open's single allocation pass for those
 *    SAME tensors (hy4_cpu_model's dequant_bufs equivalent).
 *  - A SECOND, per-call arena (`scratch`) is allocated and freed inside
 *    hy4_cuda_session_decode for that call's scratch tensors (qr, q,
 *    attn_raw, etc.) - these do not need to persist across calls, same
 *    reasoning as hy4_cuda_forward_token's single arena.
 *  - A THIRD, per-LAYER arena (`layer_arena`, local to one iteration of
 *    the decode loop) holds that one layer's uploaded non-routed
 *    tensors - uploaded right before the layer's math, freed
 *    immediately after, never resident for more than one layer at a
 *    time. This is the "VRAM-resident-window" piece; see below.
 *
 * Host round-trips for tiny per-call data (the HC pre/head gate math,
 * the indexer's top-k sort) mirror hy4_cuda_forward.cu's existing
 * precedent - these are O(n_hc) / O(n_kv) sized, not real GPU work.
 *
 * Per-layer VRAM-resident-window rewrite (2026-11-07, during the real-weight
 * bring-up): hy4_cuda_session_open used to call hy4_fwd_upload_layer for
 * ALL m->n_layer layers UP FRONT, unconditionally bulk-uploading every
 * layer's non-routed-expert tensors (attn/MLA/HC/shared-expert/
 * dense-FFN) to device memory - fine for the small synthetic test GGUF
 * this harness was built against, but at REAL Hy4 scale those tensors
 * alone total ~96 GiB as F32 across 78 layers (the exact same scale
 * problem hy4_cpu.h/hy4_cpu.c's layer-by-layer lazy-dequant rewrite
 * already solved on the CPU/host-RAM side - see that header's module
 * comment), and the T4 has only ~14.6 GiB of VRAM. Confirmed by direct
 * test: hy4_cuda_session_open against the real downloaded GGUF failed
 * outright ("failed to open session(s)") before this rewrite.
 *
 * Fix: hy4_cuda_session_open no longer uploads any per-layer tensor at
 * open time - it only allocates the persistent KV/indexer-K caches and
 * the small global tensors (output/output_norm/hc_head_*, ~2.8 GiB for
 * real Hy4, dominated by the output/lm_head matrix). Each decode()
 * call's layer loop uploads ONE layer's non-routed tensors into a
 * fresh `layer_arena` right before using them, then frees that arena
 * before moving to the next layer - mirroring hy4_cpu_resolve_layer/
 * hy4_cpu_release_layer's per-layer lifetime exactly, just on the GPU.
 * Peak transient VRAM for one real layer's non-routed tensors is ~1.3
 * GiB (same order as the CPU-side comment's measurement, since it's
 * the identical tensor set) - comfortably inside the ~14.6 GiB budget
 * alongside the ~2.8 GiB of always-resident global tensors and the KV
 * caches. `stream_routed_experts` is UNCHANGED by this rewrite: it
 * still only controls whether the three big ROUTED-expert tensors are
 * bulk-uploaded per layer (true: NO, consumed via
 * hy4_gpu_stream_expert_cache_* instead) or not (false: yes, uploaded
 * into `layer_arena` too, transiently, alongside everything else) -
 * `false` (bulk-upload every one of n_expert experts, e.g. 256 for
 * real Hy4) remains infeasible at real scale regardless of this fix
 * (one layer's 256 experts are ~35 GiB as F32, bigger than the box's
 * entire VRAM even for ONE layer's transient window) and is still only
 * meant for the small synthetic test GGUF, exactly as before - this
 * rewrite does not change that pre-existing scope boundary, only fixes
 * the NON-routed tensors' eager-upload-at-open-time problem.
 *
 * REAL-WEIGHT BUGS FOUND AND FIXED later the same day (during
 * the real-weight bring-up): the streamed cache used to pread the raw quantized bytes
 * straight into a device buffer that hy4_fwd_moe_ffn_streamed then read
 * as plain F32 (silently correct for the all-F32 synthetic GGUF, but an
 * Xid 31 MMU fault / garbage logits on real IQ2_XS weights), and it used
 * one global model fd even though a real multi-shard GGUF's gate/up/down
 * tensors can live in different shard files. hy4_cuda_stream.cu now
 * dequantizes each expert part before H2D, sizes device slots by the
 * DEQUANTIZED F32 element count, and carries a per-tensor fd in
 * hy4_gpu_stream_expert_table. Both fixes were verified on the real
 * 218.96 GiB GGUF with compute-sanitizer and llama.cpp top-1 parity.
 *
 * batched prefill now also deduplicates the ROUTED
 * experts themselves. See hy4_cuda_session_prefill below and
 * hy4_fwd_moe_ffn_streamed_batched in hy4_cuda_kernels.cuh. */

#include "hy4_cuda_session.h"
#include "hy4_cuda_kernels.cuh"
#include "hy4_cuda_profile.h" /* read-only phase probes (default off) */
#include "hy4_cuda_resident.h" /* inert residency registry (default off) */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>

/* DSA top-k selection state. Valid across ALL LAYERS of one token's
 * forward (set by that token's nearest preceding "full" indexer layer,
 * read by its subsequent "shared" layers). Batched prefill processes
 * several tokens under the SAME uploaded layer, so this state MUST be
 * per-token: reusing one slot would make token i read token i-1's
 * selected positions, which is wrong as soon as their pos differs.
 * Single-token decode() uses s->topk; prefill() allocates one slot per
 * token from a local arena. */
typedef struct {
    int32_t *ids_dev;   /* device, capacity max_pos */
    uint32_t n;
} hy4_sess_topk;

struct hy4_cuda_session {
    const hy4_cpu_model *m;
    uint32_t pos, max_pos;
    bool stream_routed_experts; /* see hy4_cuda_session_open's doc comment */

    /* Persistent: global tensors (small - output/output_norm/hc_head_*)
     * plus the device-resident KV/indexer-K caches, lives for the
     * session's lifetime. Per-layer weights are deliberately NOT part
     * of this arena any more (the per-layer
     * VRAM-window rewrite, 2026-11-07) - see this file's module header
     * comment for why: each decode() call's layer loop uploads one
     * layer's weights into its OWN fresh, short-lived arena instead,
     * mirroring hy4_cpu_resolve_layer/hy4_cpu_release_layer. */
    hy4_fwd_arena arena;

    float *output_norm_dev, *hc_head_fn_dev, *hc_head_base_dev, *hc_head_scale_dev;
    hy4_dev_weight output_w;

    /* Device-resident per-layer caches, flat [n_layer][max_pos][...] -
     * same layout convention as hy4_cpu_session's cache_row helper. */
    float *kv_cmpr_cache, *k_pe_cache, *indexer_k_cache;

    /* Default top-k slot used by single-token decode() (see
     * hy4_sess_topk's comment above for why prefill() allocates its own). */
    hy4_sess_topk topk;
};

static float *cache_row(float *cache, uint64_t layer_stride, uint32_t il, uint64_t pos_stride, uint32_t pos) {
    return cache + (uint64_t)il * layer_stride + (uint64_t)pos * pos_stride;
}

hy4_cuda_session *hy4_cuda_session_open(const hy4_cpu_model *m, uint32_t max_pos, bool stream_routed_experts) {
    if (max_pos == 0) return NULL;
    hy4_cuda_session *s = new hy4_cuda_session();
    s->m = m;
    s->pos = 0;
    s->max_pos = max_pos;
    s->topk.ids_dev = NULL;
    s->topk.n = 0;
    s->stream_routed_experts = stream_routed_experts;

    hy4_resident_session_enter((const void *)m);

    /* Only the global tensors (output/output_norm/hc_head_*; output.weight
     * stays in its native Q8_0 compressed form when fused QGEMV is active,
     * and is reused across sessions via hy4_resident_global_lookup) and the
     * persistent KV/indexer caches below are allocated at open time. */
    s->output_norm_dev = s->arena.upload(m->output_norm, m->n_embd);
    if (hy4_fwd_upload_global_weight(s->arena, m, m->output_tensor, m->n_embd, &s->output_w) != 0 ||
        !hy4_dev_weight_present(s->output_w)) {
        s->arena.free_all();
        delete s;
        hy4_resident_session_leave();
        return NULL;
    }
    s->hc_head_fn_dev = s->arena.upload(m->hc_head_fn, (uint64_t)m->n_hc * m->n_embd * m->n_hc);
    s->hc_head_base_dev = s->arena.upload(m->hc_head_base, m->n_hc);
    s->hc_head_scale_dev = s->arena.upload(m->hc_head_scale, 1);

    s->kv_cmpr_cache = s->arena.alloc((uint64_t)m->n_layer * max_pos * m->n_kv_lora);
    s->k_pe_cache = s->arena.alloc((uint64_t)m->n_layer * max_pos * m->qk_rope_dim);
    s->indexer_k_cache = s->arena.alloc((uint64_t)m->n_layer * max_pos * m->indexer_head_dim);
    if (!s->kv_cmpr_cache || !s->k_pe_cache || !s->indexer_k_cache) {
        s->arena.free_all();
        delete s;
        hy4_resident_session_leave();
        return NULL;
    }

    if (cudaMalloc(&s->topk.ids_dev, (size_t)max_pos * sizeof(int32_t)) != cudaSuccess) {
        s->arena.free_all();
        delete s;
        hy4_resident_session_leave();
        return NULL;
    }
    s->arena.ptrs.push_back(s->topk.ids_dev); /* tracked for free_all() at session close too */
    return s;
}

void hy4_cuda_session_free(hy4_cuda_session *s) {
    if (!s) return;
    s->arena.free_all();
    delete s;
    hy4_devpool_trim();
    /* release resident device buffers when the LAST live session
     * closes (parity harnesses keep two sessions open). Idempotent, and
     * atexit() is the safety net. */
    hy4_resident_session_leave();
}

uint32_t hy4_cuda_session_pos(const hy4_cuda_session *s) { return s->pos; }

/* ---------------------------------------------------------------------------
 * cross-request KV reuse primitives.
 *
 * The entire persistent timeline is `pos` plus the three flat caches
 * [n_layer][max_pos][dim]. topk is per-forward scratch (layer 0 is
 * always a full indexer layer), so copying these three is sufficient
 * and needs NO kernel / arithmetic / RoPE work. Host snapshots use a
 * fixed cache-major -> layer-major -> position-major layout shared
 * with hy4_cpu_session.c, so a snapshot is backend-agnostic.
 *
 * ------------------------------------------------------------------------- */
static void hy4_cuda_kv_spans(const hy4_cuda_session *s,
                              float *caches[3], uint32_t dims[3]) {
    caches[0] = s->kv_cmpr_cache;        dims[0] = s->m->n_kv_lora;
    caches[1] = s->k_pe_cache;           dims[1] = s->m->qk_rope_dim;
    caches[2] = s->indexer_k_cache;      dims[2] = s->m->indexer_head_dim;
}

uint32_t hy4_cuda_session_max_pos(const hy4_cuda_session *s) {
    return s ? s->max_pos : 0;
}

uint64_t hy4_cuda_session_kv_bytes(const hy4_cuda_session *s, uint32_t n_pos) {
    if (!s || !s->m) return 0;
    uint64_t dim = (uint64_t)s->m->n_kv_lora + s->m->qk_rope_dim
                 + s->m->indexer_head_dim;
    return (uint64_t)s->m->n_layer * n_pos * dim * sizeof(float);
}

int hy4_cuda_session_copy_prefix(hy4_cuda_session *dst,
                                 const hy4_cuda_session *src, uint32_t n_pos) {
    if (!dst || !src || dst == src || dst->m != src->m) return -1;
    if (n_pos > src->pos || n_pos > dst->max_pos) return -1;
    float *dc[3], *sc[3];
    uint32_t dd[3], sd[3];
    hy4_cuda_kv_spans(dst, dc, dd);
    hy4_cuda_kv_spans(src, sc, sd);
    for (int c = 0; c < 3; c++) if (dd[c] != sd[c]) return -1;
    for (int c = 0; c < 3; c++) {
        uint64_t bytes = (uint64_t)n_pos * dd[c] * sizeof(float);
        if (bytes == 0) continue;
        uint64_t dstride = (uint64_t)dst->max_pos * dd[c];
        uint64_t sstride = (uint64_t)src->max_pos * sd[c];
        for (uint32_t il = 0; il < dst->m->n_layer; il++) {
            if (cudaMemcpy(dc[c] + il * dstride, sc[c] + il * sstride,
                           bytes, cudaMemcpyDeviceToDevice) != cudaSuccess) return -1;
        }
    }
    dst->pos = n_pos;
    dst->topk.n = 0; /* per-forward scratch; recomputed at the next full indexer layer */
    return 0;
}

int hy4_cuda_session_export_kv(const hy4_cuda_session *s, uint32_t n_pos,
                               void *host, uint64_t cap, uint64_t *needed) {
    uint64_t need = hy4_cuda_session_kv_bytes(s, n_pos);
    if (needed) *needed = need;
    if (!s || !s->m || n_pos > s->pos) return -1;
    if (!host || cap < need) return -1;
    if (need == 0) return 0;
    float *caches[3];
    uint32_t dims[3];
    hy4_cuda_kv_spans(s, caches, dims);
    uint8_t *out = (uint8_t *)host;
    for (int c = 0; c < 3; c++) {
        uint64_t bytes = (uint64_t)n_pos * dims[c] * sizeof(float);
        uint64_t stride = (uint64_t)s->max_pos * dims[c];
        for (uint32_t il = 0; il < s->m->n_layer; il++) {
            if (cudaMemcpy(out, caches[c] + il * stride, bytes,
                           cudaMemcpyDeviceToHost) != cudaSuccess) return -1;
            out += bytes;
        }
    }
    return 0;
}

int hy4_cuda_session_import_kv(hy4_cuda_session *s, uint32_t n_pos,
                               const void *host, uint64_t bytes) {
    if (!s || !s->m || !host || n_pos > s->max_pos) return -1;
    if (bytes != hy4_cuda_session_kv_bytes(s, n_pos)) return -1;
    if (bytes == 0) { s->pos = n_pos; s->topk.n = 0; return 0; }
    float *caches[3];
    uint32_t dims[3];
    hy4_cuda_kv_spans(s, caches, dims);
    const uint8_t *in = (const uint8_t *)host;
    for (int c = 0; c < 3; c++) {
        uint64_t chunk = (uint64_t)n_pos * dims[c] * sizeof(float);
        uint64_t stride = (uint64_t)s->max_pos * dims[c];
        for (uint32_t il = 0; il < s->m->n_layer; il++) {
            if (cudaMemcpy(caches[c] + il * stride, in, chunk,
                           cudaMemcpyHostToDevice) != cudaSuccess) return -1;
            in += chunk;
        }
    }
    s->pos = n_pos;
    s->topk.n = 0;
    return 0;
}

void hy4_cuda_session_set_pos(hy4_cuda_session *s, uint32_t pos) {
    if (!s || pos > s->max_pos) return;
    s->pos = pos;
    s->topk.n = 0;
}

typedef struct { uint32_t idx; float val; } hy4_sess_scored;
static int cmp_scored_desc(const void *a, const void *b) {
    float va = ((const hy4_sess_scored *)a)->val, vb = ((const hy4_sess_scored *)b)->val;
    return va < vb ? 1 : (va > vb ? -1 : 0);
}

/* Indexer full-layer path: project+rope this token's iq/ik (GPU),
 * cache ik (D2D copy into this layer's cache slot), score against every
 * cached position 0..pos (hy4_fwd_indexer_score kernel), then download
 * the small [n_kv] score vector to host for the top-k sort (mirrors
 * hy4_cpu_session.c's indexer_score_and_select exactly - the sort
 * itself is O(n_kv log n_kv) scalar work, not worth a GPU kernel at
 * this harness's scale), and upload the selected position list back to
 * device for hy4_fwd_sess_attn to consume. Updates `tk`, which persists
 * for the rest of THIS TOKEN's forward (decode() or one batched-prefill
 * token) - see hy4_sess_topk's comment. */
static int indexer_full_layer(hy4_cuda_session *s, hy4_fwd_arena &scratch, const hy4_fwd_dev_layer &D,
                              const float *normed, const float *qr_norm, uint32_t il, uint32_t pos,
                              hy4_sess_topk *tk) {
    const hy4_cpu_model *m = s->m;
    uint32_t head_dim = m->indexer_head_dim;
    uint32_t rope_off = head_dim - m->qk_rope_dim;

    /* iq comes from qr_norm (n_lora_q-wide, the SAME shared Q-lora-
     * normed tensor the main MLA Q path uses - docs/ARCHITECTURE.md
     * S2.5 and hy4_cpu_session.c's indexer_project's exact convention);
     * ik/iw come from `normed` (n_embd-wide) - these are NOT the same
     * input tensor, do not conflate them. */
    float *iq = scratch.alloc((uint64_t)m->n_indexer_head * head_dim);
    if (hy4_fwd_gemv_weight(iq, qr_norm, D.indexer_q_b, m->n_lora_q, m->n_indexer_head * head_dim) != 0) return -1;
    for (uint32_t h = 0; h < m->n_indexer_head; h++) {
        if (hy4_fwd_rope(iq, h * head_dim + rope_off, m->qk_rope_dim, pos, m->rope_freq_base, m->rope_neox) != 0) return -1;
    }

    float *ik_raw = scratch.alloc(head_dim);
    if (hy4_fwd_gemv_weight(ik_raw, normed, D.indexer_k, m->n_embd, head_dim) != 0) return -1;
    float *ik_cur = scratch.alloc(head_dim);
    if (hy4_fwd_layer_norm(ik_cur, ik_raw, D.indexer_k_norm_w, D.indexer_k_norm_b, head_dim, m->rms_eps) != 0) return -1;
    if (hy4_fwd_rope(ik_cur, rope_off, m->qk_rope_dim, pos, m->rope_freq_base, m->rope_neox) != 0) return -1;

    float *ik_slot = cache_row(s->indexer_k_cache, (uint64_t)s->max_pos * head_dim, il, head_dim, pos);
    HY4_FWD_CHECK(cudaMemcpy(ik_slot, ik_cur, head_dim * sizeof(float), cudaMemcpyDeviceToDevice));

    float *iw = scratch.alloc(m->n_indexer_head);
    if (hy4_fwd_gemv_weight(iw, normed, D.indexer_proj, m->n_embd, m->n_indexer_head) != 0) return -1;
    float wscale = 1.0f / sqrtf((float)head_dim * (float)m->n_indexer_head);
    if (hy4_fwd_scale_inplace(iw, wscale, m->n_indexer_head) != 0) return -1;

    uint32_t n_kv = pos + 1;
    float *ik_cache_layer = cache_row(s->indexer_k_cache, (uint64_t)s->max_pos * head_dim, il, 0, 0);
    float *scores = scratch.alloc(n_kv);
    if (hy4_fwd_indexer_score(scores, iq, ik_cache_layer, iw, n_kv, m->n_indexer_head, head_dim) != 0) return -1;

    if (n_kv > s->max_pos) { fprintf(stderr, "hy4_cuda_session: n_kv exceeds max_pos scratch\n"); return -1; }
    std::vector<float> scores_host(n_kv);
    HY4_FWD_CHECK(cudaMemcpy(scores_host.data(), scores, n_kv * sizeof(float), cudaMemcpyDeviceToHost));

    std::vector<hy4_sess_scored> scored(n_kv);
    for (uint32_t j = 0; j < n_kv; j++) { scored[j].idx = j; scored[j].val = scores_host[j]; }
    qsort(scored.data(), n_kv, sizeof(scored[0]), cmp_scored_desc);

    uint32_t n_top_k = m->indexer_top_k < n_kv ? m->indexer_top_k : n_kv;
    std::vector<int32_t> top_k_host(n_top_k);
    for (uint32_t k = 0; k < n_top_k; k++) top_k_host[k] = (int32_t)scored[k].idx;
    HY4_FWD_CHECK(cudaMemcpy(tk->ids_dev, top_k_host.data(), n_top_k * sizeof(int32_t), cudaMemcpyHostToDevice));
    tk->n = n_top_k;
    return 0;
}

/* Per-layer attention: real RoPE applied to this token's q_pe/k_pe,
 * real growing KV cache append, real DSA top-k masking via
 * hy4_fwd_sess_attn (restricted to s->last_top_k_dev[0..last_top_k_n)),
 * real learnable-sink softmax correction (folded into that same
 * kernel). Mirrors hy4_cpu_session.c's session_attn exactly. */
static int session_attn(hy4_cuda_session *s, hy4_fwd_arena &scratch, const hy4_fwd_dev_layer &D,
                        float *attn_out_raw, const float *normed, uint32_t il, uint32_t pos,
                        hy4_sess_topk *tk) {
    const hy4_cpu_model *m = s->m;

    float *qr = scratch.alloc(m->n_lora_q);
    if (hy4_fwd_gemv_weight(qr, normed, D.wq_a, m->n_embd, m->n_lora_q) != 0) return -1;
    float *qr_norm = scratch.alloc(m->n_lora_q);
    if (hy4_fwd_rms_norm(qr_norm, qr, D.wq_a_norm, m->n_lora_q, m->rms_eps) != 0) return -1;

    if (m->is_indexer_full[il]) {
        if (indexer_full_layer(s, scratch, D, normed, qr_norm, il, pos, tk) != 0) return -1;
    }

    uint64_t q_width = (uint64_t)m->n_head * m->qk_head_dim;
    float *q = scratch.alloc(q_width);
    if (hy4_fwd_gemv_weight(q, qr_norm, D.wq_b, m->n_lora_q, (uint32_t)q_width) != 0) return -1;
    for (uint32_t h = 0; h < m->n_head; h++) {
        if (hy4_fwd_rope(q, h * m->qk_head_dim + m->qk_nope_dim, m->qk_rope_dim, pos, m->rope_freq_base, m->rope_neox) != 0) return -1;
    }

    uint64_t kv_pe_width = (uint64_t)m->n_kv_lora + m->qk_rope_dim;
    float *kv_cmpr_pe = scratch.alloc(kv_pe_width);
    if (hy4_fwd_gemv_weight(kv_cmpr_pe, normed, D.wkv_a_mqa, m->n_embd, (uint32_t)kv_pe_width) != 0) return -1;
    float *k_pe_cur = kv_cmpr_pe + m->n_kv_lora;
    if (hy4_fwd_rope(k_pe_cur, 0, m->qk_rope_dim, pos, m->rope_freq_base, m->rope_neox) != 0) return -1;

    float *kv_cmpr_cur = scratch.alloc(m->n_kv_lora);
    if (hy4_fwd_rms_norm(kv_cmpr_cur, kv_cmpr_pe, D.wkv_a_norm, m->n_kv_lora, m->rms_eps) != 0) return -1;

    float *kv_slot = cache_row(s->kv_cmpr_cache, (uint64_t)s->max_pos * m->n_kv_lora, il, m->n_kv_lora, pos);
    HY4_FWD_CHECK(cudaMemcpy(kv_slot, kv_cmpr_cur, m->n_kv_lora * sizeof(float), cudaMemcpyDeviceToDevice));
    float *kpe_slot = cache_row(s->k_pe_cache, (uint64_t)s->max_pos * m->qk_rope_dim, il, m->qk_rope_dim, pos);
    HY4_FWD_CHECK(cudaMemcpy(kpe_slot, k_pe_cur, m->qk_rope_dim * sizeof(float), cudaMemcpyDeviceToDevice));

    float kq_scale = 1.0f / sqrtf((float)m->qk_head_dim);
    float *kv_cache_layer = cache_row(s->kv_cmpr_cache, (uint64_t)s->max_pos * m->n_kv_lora, il, 0, 0);
    float *k_pe_cache_layer = cache_row(s->k_pe_cache, (uint64_t)s->max_pos * m->qk_rope_dim, il, 0, 0);

    if (hy4_fwd_sess_attn(attn_out_raw, q, kv_cache_layer, k_pe_cache_layer,
                         tk->ids_dev, tk->n, D.wk_b, D.wv_b, D.attn_sinks,
                         m->n_head, m->qk_head_dim, m->qk_nope_dim, m->qk_rope_dim,
                         m->n_kv_lora, m->v_head_dim, kq_scale) != 0) return -1;
    return 0;
}

/* Runs one layer's attention+FFN sub-blocks (the former main-loop body,
 * factored into its own function so hy4_cuda_session_decode's loop can
 * cleanly bracket it with a per-layer upload/free pair - see this
 * file's module header comment on the per-layer VRAM-window rewrite).
 * `D` must already be uploaded (hy4_fwd_upload_layer, into a fresh
 * `layer_arena` the caller owns) and remains valid for the duration of
 * this call only. Returns 0 on success, -1 on any failure (matching
 * every other hy4_fwd_*'s early-return convention in this file); on
 * error, any partial scratch allocations are the CALLER's
 * responsibility to free via its own `scratch` arena, same as before
 * this refactor. */
/* per-token FFN-side state captured by
 * decode_one_layer_pre() so a whole token group's routed experts can be
 * loaded in ONE union batch before any token's FFN is applied. See
 * hy4_cuda_session_prefill and hy4_fwd_moe_ffn_streamed_batched. */
typedef struct {
    float   *normed2;      /* device [n_embd], FFN input */
    float   *residual2;    /* device [n_hc*n_embd] */
    float   *post2;        /* device [n_hc] */
    int32_t  ids[64];      /* host, router top-k (n_expert_used <= 64) */
    float    weights[64];  /* host, matching router weights */
} hy4_sess_ffn_state;

/* Attention sub-block, shared by the single-token decode path and the
 * batched-prefill split path. One function, so the RoPE/KV/indexer/HC
 * math of the two paths can never drift apart. */
static int decode_one_layer_attn(hy4_cuda_session *s, hy4_fwd_arena &scratch,
                                 const hy4_fwd_dev_layer &D, float *hc_streams,
                                 uint32_t il, uint32_t pos, hy4_sess_topk *tk) {
    HY4_PROF_SCOPE(HY4_PROF_ATTN_ROUTER); /* attention + HC (router is a separate adjacent scope) */
    const hy4_cpu_model *m = s->m;
    uint32_t n_embd = m->n_embd, n_hc = m->n_hc;

    float *residual1 = scratch.alloc((uint64_t)n_hc * n_embd);
    if (!residual1) return -1;
    if (cudaMemcpy(residual1, hc_streams, (uint64_t)n_hc * n_embd * sizeof(float),
                   cudaMemcpyDeviceToDevice) != cudaSuccess) return -1;

    float *collapsed1 = scratch.alloc(n_embd);
    float *post1 = scratch.alloc(n_hc);
    if (!collapsed1 || !post1) return -1;
    if (hy4_fwd_hc_pre(scratch, collapsed1, post1, hc_streams, D.hc_attn_fn, D.hc_attn_base, D.hc_attn_scale,
                       n_hc, n_embd, m->hc_eps, m->hc_magnitude,
                       D.hc_attn_base_h, D.hc_attn_scale_h) != 0) return -1;

    float *normed1 = scratch.alloc(n_embd);
    if (!normed1) return -1;
    if (hy4_fwd_rms_norm(normed1, collapsed1, D.attn_norm, n_embd, m->rms_eps) != 0) return -1;

    float *attn_raw = scratch.alloc((uint64_t)m->n_head * m->v_head_dim);
    if (!attn_raw) return -1;
    if (session_attn(s, scratch, D, attn_raw, normed1, il, pos, tk) != 0) return -1;

    uint64_t attn_width = (uint64_t)m->n_head * m->v_head_dim;
    float *gate = scratch.alloc(attn_width);
    if (!gate) return -1;
    if (hy4_fwd_gemv_weight(gate, normed1, D.attn_gate, n_embd, (uint32_t)attn_width) != 0) return -1;
    if (hy4_fwd_sigmoid_mul(attn_raw, gate, (uint32_t)attn_width) != 0) return -1;

    float *attn_out = scratch.alloc(n_embd);
    if (!attn_out) return -1;
    if (hy4_fwd_gemv_weight(attn_out, attn_raw, D.wo, (uint32_t)attn_width, n_embd) != 0) return -1;

    if (hy4_fwd_hc_post(hc_streams, attn_out, residual1, post1, n_hc, n_embd) != 0) return -1;
    return 0;
}

/* Split-path PHASE 1 (batched prefill only): attention sub-block + the
 * FFN's HC-pre/RMSNorm, then the router - but NO expert load and NO FFN
 * yet. The caller collects these states for every token at this layer,
 * then calls hy4_fwd_moe_ffn_streamed_batched on the group union, then
 * phase 2 (decode_one_layer_post) to finish.
 *
 * Causality: attention writes token i's KV/indexer entries, which tokens
 * i+1..n read at THIS layer. Phase 1 still runs in ascending token order
 * for all tokens before any phase 2, so every token sees exactly the KV
 * prefix a sequential decode would have produced. Phase 2 only touches
 * that token's own hc_streams (an in-place HC post), so its ordering
 * relative to other tokens is irrelevant. */
static int decode_one_layer_pre(hy4_cuda_session *s, hy4_fwd_arena &scratch,
                                const hy4_fwd_dev_layer &D, float *hc_streams,
                                uint32_t il, uint32_t pos, hy4_sess_topk *tk,
                                hy4_sess_ffn_state *st) {
    const hy4_cpu_model *m = s->m;
    uint32_t n_embd = m->n_embd, n_hc = m->n_hc;
    if (decode_one_layer_attn(s, scratch, D, hc_streams, il, pos, tk) != 0) return -1;

    st->residual2 = scratch.alloc((uint64_t)n_hc * n_embd);
    st->post2 = scratch.alloc(n_hc);
    st->normed2 = scratch.alloc(n_embd);
    if (!st->residual2 || !st->post2 || !st->normed2) return -1;
    if (cudaMemcpy(st->residual2, hc_streams, (uint64_t)n_hc * n_embd * sizeof(float),
                   cudaMemcpyDeviceToDevice) != cudaSuccess) return -1;

    float *collapsed2 = scratch.alloc(n_embd);
    if (!collapsed2) return -1;
    if (hy4_fwd_hc_pre(scratch, collapsed2, st->post2, hc_streams, D.hc_ffn_fn, D.hc_ffn_base, D.hc_ffn_scale,
                       n_hc, n_embd, m->hc_eps, m->hc_magnitude,
                       D.hc_ffn_base_h, D.hc_ffn_scale_h) != 0) return -1;
    if (hy4_fwd_rms_norm(st->normed2, collapsed2, D.ffn_norm, n_embd, m->rms_eps) != 0) return -1;

    {
        HY4_PROF_SCOPE(HY4_PROF_ATTN_ROUTER); /* router GEMV + D2H top-k */
        return hy4_fwd_moe_router_host(scratch, st->normed2, m, &D, st->ids, st->weights);
    }
}

/* True projection-batched Phase 1 for `n` prefill tokens at MoE layer `il`:
 * batches all token-independent projections (hc_pre, wq_a, indexer projections,
 * wq_b, wkv_a_mqa, attn_gate, wo, ffn hc_pre, router) via 0-ULP QGEMM while
 * running the causal KV/indexer scoring steps in ascending token order. */
static int decode_one_layer_pre_batched_all(hy4_cuda_session *s, hy4_fwd_arena &scratch,
                                            const hy4_fwd_dev_layer &D, float *hc_all,
                                            uint32_t il, uint32_t base, uint32_t n,
                                            hy4_sess_topk *tks, hy4_sess_ffn_state *st,
                                            int32_t *ids_flat, float *w_flat) {
    HY4_PROF_SCOPE(HY4_PROF_ATTN_ROUTER);
    const hy4_cpu_model *m = s->m;
    const uint32_t n_embd = m->n_embd, n_hc = m->n_hc;
    const uint64_t hc_stride = (uint64_t)n_hc * n_embd;

    float *residual1 = scratch.alloc((uint64_t)n * hc_stride);
    float *collapsed1 = scratch.alloc((uint64_t)n * n_embd);
    float *post1 = scratch.alloc((uint64_t)n * n_hc);
    float *normed1 = scratch.alloc((uint64_t)n * n_embd);
    if (!residual1 || !collapsed1 || !post1 || !normed1) return -1;
    HY4_FWD_CHECK(cudaMemcpy(residual1, hc_all, (size_t)n * hc_stride * sizeof(float), cudaMemcpyDeviceToDevice));

    if (hy4_fwd_hc_pre_batched(scratch, collapsed1, post1, hc_all,
                               D.hc_attn_fn, D.hc_attn_base, D.hc_attn_scale,
                               D.hc_attn_base_h, D.hc_attn_scale_h,
                               n, n_hc, n_embd, m->hc_eps, m->hc_magnitude) != 0) return -1;
    if (hy4_fwd_rms_norm_batched(normed1, collapsed1, D.attn_norm, n, n_embd, m->rms_eps) != 0) return -1;

    float *qr_all = scratch.alloc((uint64_t)n * m->n_lora_q);
    float *qr_norm_all = scratch.alloc((uint64_t)n * m->n_lora_q);
    if (!qr_all || !qr_norm_all) return -1;
    if (hy4_fwd_gemm_weight_strided(qr_all, m->n_lora_q, normed1, n_embd,
                                    D.wq_a, n_embd, m->n_lora_q, n) != 0) return -1;
    if (hy4_fwd_rms_norm_batched(qr_norm_all, qr_all, D.wq_a_norm, n, m->n_lora_q, m->rms_eps) != 0) return -1;

    if (m->is_indexer_full[il]) {
        const uint32_t head_dim = m->indexer_head_dim;
        const uint32_t rope_off = head_dim - m->qk_rope_dim;
        const uint64_t iq_width = (uint64_t)m->n_indexer_head * head_dim;
        float *iq_all = scratch.alloc((uint64_t)n * iq_width);
        float *ik_raw_all = scratch.alloc((uint64_t)n * head_dim);
        float *ik_cur_all = scratch.alloc((uint64_t)n * head_dim);
        float *iw_all = scratch.alloc((uint64_t)n * m->n_indexer_head);
        if (!iq_all || !ik_raw_all || !ik_cur_all || !iw_all) return -1;

        if (hy4_fwd_gemm_weight_strided(iq_all, iq_width, qr_norm_all, m->n_lora_q,
                                        D.indexer_q_b, m->n_lora_q, (uint32_t)iq_width, n) != 0) return -1;
        if (hy4_fwd_rope_batched(iq_all, n, iq_width, m->n_indexer_head, head_dim,
                                 rope_off, m->qk_rope_dim, base, m->rope_freq_base, m->rope_neox) != 0) return -1;

        if (hy4_fwd_gemm_weight_strided(ik_raw_all, head_dim, normed1, n_embd,
                                        D.indexer_k, n_embd, head_dim, n) != 0) return -1;
        for (uint32_t i = 0; i < n; i++) {
            if (hy4_fwd_layer_norm(ik_cur_all + (uint64_t)i * head_dim,
                                   ik_raw_all + (uint64_t)i * head_dim,
                                   D.indexer_k_norm_w, D.indexer_k_norm_b, head_dim, m->rms_eps) != 0) return -1;
        }
        if (hy4_fwd_rope_batched(ik_cur_all, n, head_dim, 1, head_dim,
                                 rope_off, m->qk_rope_dim, base, m->rope_freq_base, m->rope_neox) != 0) return -1;

        float *ik_dst0 = cache_row(s->indexer_k_cache, (uint64_t)s->max_pos * head_dim, il, head_dim, base);
        HY4_FWD_CHECK(cudaMemcpy(ik_dst0, ik_cur_all, (size_t)n * head_dim * sizeof(float), cudaMemcpyDeviceToDevice));

        if (hy4_fwd_gemm_weight_strided(iw_all, m->n_indexer_head, normed1, n_embd,
                                        D.indexer_proj, n_embd, m->n_indexer_head, n) != 0) return -1;
        const float wscale = 1.0f / sqrtf((float)head_dim * (float)m->n_indexer_head);
        if (hy4_fwd_scale_inplace(iw_all, wscale, n * m->n_indexer_head) != 0) return -1;

        float *ik_cache_layer = cache_row(s->indexer_k_cache, (uint64_t)s->max_pos * head_dim, il, 0, 0);
        float *scores_scratch = scratch.alloc(base + n);
        if (!scores_scratch) return -1;
        std::vector<float> scores_host(base + n);
        std::vector<hy4_sess_scored> scored(base + n);
        std::vector<int32_t> top_k_host(base + n);
        for (uint32_t i = 0; i < n; i++) {
            const uint32_t n_kv = base + i + 1;
            if (hy4_fwd_indexer_score(scores_scratch, iq_all + (uint64_t)i * iq_width,
                                      ik_cache_layer, iw_all + (uint64_t)i * m->n_indexer_head,
                                      n_kv, m->n_indexer_head, head_dim) != 0) return -1;
            HY4_FWD_CHECK(cudaMemcpy(scores_host.data(), scores_scratch, n_kv * sizeof(float), cudaMemcpyDeviceToHost));
            for (uint32_t j = 0; j < n_kv; j++) { scored[j].idx = j; scored[j].val = scores_host[j]; }
            qsort(scored.data(), n_kv, sizeof(scored[0]), cmp_scored_desc);
            uint32_t n_top_k = m->indexer_top_k < n_kv ? m->indexer_top_k : n_kv;
            for (uint32_t k = 0; k < n_top_k; k++) top_k_host[k] = (int32_t)scored[k].idx;
            HY4_FWD_CHECK(cudaMemcpy(tks[i].ids_dev, top_k_host.data(), n_top_k * sizeof(int32_t), cudaMemcpyHostToDevice));
            tks[i].n = n_top_k;
        }
    }

    const uint64_t q_width = (uint64_t)m->n_head * m->qk_head_dim;
    float *q_all = scratch.alloc((uint64_t)n * q_width);
    if (!q_all) return -1;
    if (hy4_fwd_gemm_weight_strided(q_all, q_width, qr_norm_all, m->n_lora_q,
                                    D.wq_b, m->n_lora_q, (uint32_t)q_width, n) != 0) return -1;
    if (hy4_fwd_rope_batched(q_all, n, q_width, m->n_head, m->qk_head_dim,
                             m->qk_nope_dim, m->qk_rope_dim, base, m->rope_freq_base, m->rope_neox) != 0) return -1;

    const uint64_t kv_pe_width = (uint64_t)m->n_kv_lora + m->qk_rope_dim;
    float *kv_cmpr_pe_all = scratch.alloc((uint64_t)n * kv_pe_width);
    if (!kv_cmpr_pe_all) return -1;
    if (hy4_fwd_gemm_weight_strided(kv_cmpr_pe_all, kv_pe_width, normed1, n_embd,
                                    D.wkv_a_mqa, n_embd, (uint32_t)kv_pe_width, n) != 0) return -1;
    if (hy4_fwd_rope_batched(kv_cmpr_pe_all, n, kv_pe_width, 1, (uint32_t)kv_pe_width,
                             m->n_kv_lora, m->qk_rope_dim, base, m->rope_freq_base, m->rope_neox) != 0) return -1;

    for (uint32_t i = 0; i < n; i++) {
        const uint32_t pos = base + i;
        float *row_pe = kv_cmpr_pe_all + (uint64_t)i * kv_pe_width;
        float *kv_slot = cache_row(s->kv_cmpr_cache, (uint64_t)s->max_pos * m->n_kv_lora, il, m->n_kv_lora, pos);
        if (hy4_fwd_rms_norm(kv_slot, row_pe, D.wkv_a_norm, m->n_kv_lora, m->rms_eps) != 0) return -1;
        float *kpe_slot = cache_row(s->k_pe_cache, (uint64_t)s->max_pos * m->qk_rope_dim, il, m->qk_rope_dim, pos);
        HY4_FWD_CHECK(cudaMemcpy(kpe_slot, row_pe + m->n_kv_lora, m->qk_rope_dim * sizeof(float), cudaMemcpyDeviceToDevice));
    }

    const uint64_t attn_width = (uint64_t)m->n_head * m->v_head_dim;
    float *attn_raw_all = scratch.alloc((uint64_t)n * attn_width);
    float *gate_all = scratch.alloc((uint64_t)n * attn_width);
    float *attn_out_all = scratch.alloc((uint64_t)n * n_embd);
    if (!attn_raw_all || !gate_all || !attn_out_all) return -1;

    const float kq_scale = 1.0f / sqrtf((float)m->qk_head_dim);
    float *kv_cache_layer = cache_row(s->kv_cmpr_cache, (uint64_t)s->max_pos * m->n_kv_lora, il, 0, 0);
    float *k_pe_cache_layer = cache_row(s->k_pe_cache, (uint64_t)s->max_pos * m->qk_rope_dim, il, 0, 0);
    for (uint32_t i = 0; i < n; i++) {
        if (hy4_fwd_sess_attn(attn_raw_all + (uint64_t)i * attn_width,
                              q_all + (uint64_t)i * q_width,
                              kv_cache_layer, k_pe_cache_layer,
                              tks[i].ids_dev, tks[i].n, D.wk_b, D.wv_b, D.attn_sinks,
                              m->n_head, m->qk_head_dim, m->qk_nope_dim, m->qk_rope_dim,
                              m->n_kv_lora, m->v_head_dim, kq_scale) != 0) return -1;
    }

    if (hy4_fwd_gemm_weight_strided(gate_all, attn_width, normed1, n_embd,
                                    D.attn_gate, n_embd, (uint32_t)attn_width, n) != 0) return -1;
    if (hy4_fwd_sigmoid_mul(attn_raw_all, gate_all, n * (uint32_t)attn_width) != 0) return -1;
    if (hy4_fwd_gemm_weight_strided(attn_out_all, n_embd, attn_raw_all, attn_width,
                                    D.wo, (uint32_t)attn_width, n_embd, n) != 0) return -1;
    if (hy4_fwd_hc_post_batched(hc_all, attn_out_all, residual1, post1, n, n_hc, n_embd) != 0) return -1;

    /* FFN Phase 1: batched hc_pre + ffn_norm + router across all `n` tokens. */
    float *residual2_all = scratch.alloc((uint64_t)n * hc_stride);
    float *collapsed2_all = scratch.alloc((uint64_t)n * n_embd);
    float *post2_all = scratch.alloc((uint64_t)n * n_hc);
    float *normed2_all = scratch.alloc((uint64_t)n * n_embd);
    if (!residual2_all || !collapsed2_all || !post2_all || !normed2_all) return -1;
    HY4_FWD_CHECK(cudaMemcpy(residual2_all, hc_all, (size_t)n * hc_stride * sizeof(float), cudaMemcpyDeviceToDevice));

    if (hy4_fwd_hc_pre_batched(scratch, collapsed2_all, post2_all, hc_all,
                               D.hc_ffn_fn, D.hc_ffn_base, D.hc_ffn_scale,
                               D.hc_ffn_base_h, D.hc_ffn_scale_h,
                               n, n_hc, n_embd, m->hc_eps, m->hc_magnitude) != 0) return -1;
    if (hy4_fwd_rms_norm_batched(normed2_all, collapsed2_all, D.ffn_norm, n, n_embd, m->rms_eps) != 0) return -1;
    if (hy4_fwd_moe_router_host_batched(scratch, normed2_all, n, m, &D, ids_flat, w_flat) != 0) return -1;

    for (uint32_t i = 0; i < n; i++) {
        st[i].residual2 = residual2_all + (uint64_t)i * hc_stride;
        st[i].post2     = post2_all     + (uint64_t)i * n_hc;
        st[i].normed2   = normed2_all   + (uint64_t)i * n_embd;
        memcpy(st[i].ids,     &ids_flat[(size_t)i * m->n_expert_used], (size_t)m->n_expert_used * sizeof(int32_t));
        memcpy(st[i].weights, &w_flat[(size_t)i * m->n_expert_used],   (size_t)m->n_expert_used * sizeof(float));
    }
    return 0;
}

/* Split-path PHASE 2: apply the (already batch-computed) FFN output. */
static int decode_one_layer_post(hy4_cuda_session *s, float *hc_streams,
                                 const hy4_sess_ffn_state *st, float *ffn_out) {
    HY4_PROF_SCOPE(HY4_PROF_FFN_POST);
    return hy4_fwd_hc_post(hc_streams, ffn_out, st->residual2, st->post2,
                           s->m->n_hc, s->m->n_embd);
}

static int decode_one_layer(hy4_cuda_session *s, hy4_fwd_arena &scratch, const hy4_fwd_dev_layer &D,
                            float *hc_streams, uint32_t il, uint32_t pos,
                            hy4_sess_topk *tk, bool allow_prefetch) {
    const hy4_cpu_model *m = s->m;
    uint32_t n_embd = m->n_embd, n_hc = m->n_hc;

    /* --- attention sub-block (factored out for the batched-prefill
     * split path, see decode_one_layer_attn above) --- */
    if (decode_one_layer_attn(s, scratch, D, hc_streams, il, pos, tk) != 0) return -1;

    /* --- ffn sub-block --- */
    float *residual2 = scratch.alloc((uint64_t)n_hc * n_embd);
    if (cudaMemcpy(residual2, hc_streams, (uint64_t)n_hc * n_embd * sizeof(float),
                   cudaMemcpyDeviceToDevice) != cudaSuccess) return -1;

    float *collapsed2 = scratch.alloc(n_embd);
    float *post2 = scratch.alloc(n_hc);
    if (hy4_fwd_hc_pre(scratch, collapsed2, post2, hc_streams, D.hc_ffn_fn, D.hc_ffn_base, D.hc_ffn_scale,
                      n_hc, n_embd, m->hc_eps, m->hc_magnitude,
                      D.hc_ffn_base_h, D.hc_ffn_scale_h) != 0) return -1;

    float *normed2 = scratch.alloc(n_embd);
    if (hy4_fwd_rms_norm(normed2, collapsed2, D.ffn_norm, n_embd, m->rms_eps) != 0) return -1;

    float *ffn_out = scratch.alloc(n_embd);
    int rc;
    if (D.is_dense) {
        rc = hy4_fwd_dense_ffn(scratch, ffn_out, normed2, m, &D);
    } else if (s->stream_routed_experts) {
        /* Look-ahead target for hy4_fwd_moe_ffn_streamed's prefetch
         * (that function's own header comment in hy4_cuda_kernels.cuh):
         * the NEXT non-dense layer after `il`, if any, within THIS
         * SAME forward call - not across decode() calls, since the
         * prefetched range must not outlive the main cache's next
         * actual consumer. NULL/0 (no prefetch issued) if `il` is the
         * last MoE layer this pass touches. `next_L` is CPU-side
         * metadata only (m->layers[jl], never an uploaded
         * hy4_fwd_dev_layer) - the per-layer VRAM-window rewrite means
         * no layer but `il` itself is ever uploaded at a time, and the
         * prefetch only needs to know the next layer's file offsets,
         * never its actual weight data (see
         * hy4_fwd_build_expert_table_from_meta's comment in
         * hy4_cuda_kernels.cuh). */
        const hy4_cpu_layer *next_L = NULL;
        uint32_t next_layer = 0;
        /* Batched prefill interleaves tokens under ONE uploaded layer, so
         * the "next consumer" is the same layer's next token, not the next
         * MoE layer. Prefetch's look-ahead contract cannot express that
         * (and it is effectively disabled at real 256-expert scale by the
         * 4 GiB VRAM cap anyway), so prefill passes allow_prefetch=false
         * and issues no look-ahead at all. decode() keeps the original
         * behaviour bit-for-bit. */
        if (allow_prefetch) {
            for (uint32_t jl = il + 1; jl < m->n_layer; jl++) {
                if (!m->layers[jl].is_dense) { next_L = &m->layers[jl]; next_layer = jl; break; }
            }
        }
        rc = hy4_fwd_moe_ffn_streamed(scratch, ffn_out, normed2, m, &D, il, next_L, next_layer,
                                      allow_prefetch ? hc_streams : NULL);
    } else {
        rc = hy4_fwd_moe_ffn(scratch, ffn_out, normed2, m, &D);
    }
    if (rc != 0) return -1;

    {
        HY4_PROF_SCOPE(HY4_PROF_FFN_POST);
        if (hy4_fwd_hc_post(hc_streams, ffn_out, residual2, post2, n_hc, n_embd) != 0) return -1;
    }
    return 0;
}

int hy4_cuda_session_decode(hy4_cuda_session *s, int32_t token,
                            float *logits_out, uint32_t logits_cap, uint32_t *n_vocab_out) {
    const hy4_cpu_model *m = s->m;
    if (n_vocab_out) *n_vocab_out = m->n_vocab;
    if (token < 0 || (uint32_t)token >= m->n_vocab) return -1;
    if (s->pos >= s->max_pos) return -1;
    uint32_t pos = s->pos;

    hy4_fwd_arena scratch; /* freed at the end of this call - see module header */
    uint32_t n_embd = m->n_embd, n_hc = m->n_hc;

    float *hc_streams = scratch.alloc((uint64_t)n_hc * n_embd);
    {
        HY4_PROF_SCOPE(HY4_PROF_INIT);
        std::vector<float> embd_host(n_embd);
        if (hy4_cpu_token_embd_row(m, token, embd_host.data()) != 0) { scratch.free_all(); return -1; }
        float *embd_dev = scratch.upload(embd_host.data(), n_embd);
        for (uint32_t k = 0; k < n_hc; k++) {
            if (!embd_dev || cudaMemcpy(hc_streams + (uint64_t)k * n_embd, embd_dev, n_embd * sizeof(float),
                                        cudaMemcpyDeviceToDevice) != cudaSuccess) { scratch.free_all(); return -1; }
        }
    }

    for (uint32_t il = 0; il < m->n_layer; il++) {
        /* Per-layer VRAM window (the real-weight bring-up, 2026-11-07):
         * upload layer `il`'s non-routed tensors into a FRESH, SHORT-
         * LIVED arena right before this layer's math, then free that
         * arena unconditionally before moving to layer il+1 - mirrors
         * hy4_cpu_resolve_layer/hy4_cpu_release_layer's lifetime
         * exactly, just on the GPU. `layer_arena` is local to this loop
         * iteration, not `scratch` (which lives for the whole decode()
         * call) - freeing it here must NOT touch any of `scratch`'s
         * allocations (hc_streams, the KV-cache D2D copies already
         * made, etc.), which is exactly what a separate hy4_fwd_arena
         * instance guarantees (each one tracks only its own
         * cudaMalloc'd pointers, see hy4_fwd_arena's definition in
         * hy4_cuda_kernels.cuh). */
        hy4_fwd_arena layer_arena;
        hy4_fwd_dev_layer D;
        if (hy4_fwd_upload_layer(layer_arena, m, &m->layers[il], &D,
                                 !s->stream_routed_experts,
                                 s->stream_routed_experts) != 0) {
            layer_arena.free_all();
            hy4_prefetch_drop_all();
            scratch.free_all();
            return -1;
        }
        /* HY4_LAYER_PREFETCH: start layer il+1's non-routed H2D now, on a
         * separate copy stream, so it overlaps layer il's math. */
        if (il + 1 < m->n_layer) hy4_fwd_prefetch_layer(m, &m->layers[il + 1]);

        int rc = decode_one_layer(s, scratch, D, hc_streams, il, pos, &s->topk, true);
        {
            /* cudaFree of this layer's ~20 device buffers. */
            HY4_PROF_SCOPE(HY4_PROF_LAYER_FREE);
            layer_arena.free_all(); /* always free layer il's weights before touching layer il+1, success or not */
        }
        if (rc != 0) { hy4_prefetch_drop_all(); scratch.free_all(); return -1; }
    }
    hy4_prefetch_drop_all();   /* normally empty: every prefetch was consumed */

    {
        HY4_PROF_SCOPE(HY4_PROF_HEAD);
        float *final_collapsed = scratch.alloc(n_embd);
        if (hy4_fwd_hc_head(scratch, final_collapsed, hc_streams, s->hc_head_fn_dev, s->hc_head_base_dev, s->hc_head_scale_dev,
                            n_hc, n_embd, m->hc_eps, m->hc_head_base, m->hc_head_scale) != 0) { scratch.free_all(); return -1; }

        float *final_normed = scratch.alloc(n_embd);
        if (hy4_fwd_rms_norm(final_normed, final_collapsed, s->output_norm_dev, n_embd, m->rms_eps) != 0) {
            scratch.free_all(); return -1;
        }

        float *logits_dev = scratch.alloc(m->n_vocab);
        if (hy4_fwd_gemv_weight(logits_dev, final_normed, s->output_w, n_embd, m->n_vocab) != 0) {
            scratch.free_all(); return -1;
        }

        uint32_t n_copy = m->n_vocab < logits_cap ? m->n_vocab : logits_cap;
        if (cudaMemcpy(logits_out, logits_dev, n_copy * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
            scratch.free_all(); return -1;
        }
    }

    scratch.free_all();
    s->pos = pos + 1;
    hy4_profile_flush(); /* resolve this forward's CUDA events (completed stream 0) */
    return 0;
}

/* ---------------------------------------------------------------------------
 * Batched prefill.
 *
 * A prompt of N tokens used to cost N full forwards, and each forward
 * re-uploads/re-dequantizes ALL 78 layers from the 218.96 GiB GGUF. On
 * this T4 one real-weight forward takes ~6 minutes, so a 22-token chat
 * prompt was effectively unusable (~2 hours of prefill alone).
 *
 * The transformer is causal but layer-sequential: token i at layer il
 * only needs the KV/indexer entries that tokens 0..i-1 wrote at THAT
 * layer. So we can invert the loop from
 *
 *     for token: for layer: upload(layer); compute(layer, token)
 * to
 *     for layer: upload(layer); for token: compute(layer, token)
 *
 * uploading (and dequantizing / H2D-copying) each layer's non-routed
 * weights exactly ONCE for the whole prompt. The math per (layer, token)
 * is byte-for-byte the same decode_one_layer call, just with a per-token
 * hc_streams buffer, per-token DSA top-k slot and pos = base + i. Because
 * tokens still run in ascending order within a layer, token i sees the
 * already-written KV of tokens 0..i-1 - identical to N sequential
 * decode() calls.
 *
 * Each token gets its OWN short-lived scratch arena (freed immediately
 * after its layer step), so VRAM does not grow with N. Prefetch is
 * disabled (allow_prefetch=false) because the streaming cache's
 * look-ahead contract targets the NEXT LAYER, which is no longer the next
 * consumer when tokens are interleaved under one layer.
 *
 * Only the LAST token's logits are returned - that is all a generation
 * loop needs to sample token N+1. Advances s->pos by n.
 * --------------------------------------------------------------------------- */
static int hy4_cuda_session_prefill_impl(hy4_cuda_session *s, const int32_t *tokens, uint32_t n,
                                         float *logits_out, uint32_t logits_cap, bool all_tokens,
                                         uint32_t *n_vocab_out) {
    if (!s) return -1;
    const hy4_cpu_model *m = s->m;
    if (n_vocab_out) *n_vocab_out = m->n_vocab;
    if (!tokens || !logits_out || n == 0) return -1;
    if ((uint64_t)s->pos + n > s->max_pos) return -1;
    for (uint32_t i = 0; i < n; i++) {
        if (tokens[i] < 0 || (uint32_t)tokens[i] >= m->n_vocab) return -1;
    }

    const uint32_t base = s->pos;
    const uint32_t n_embd = m->n_embd, n_hc = m->n_hc;
    const uint64_t hc_stride = (uint64_t)n_hc * n_embd;

    /* Lives for the whole call: one hc_streams buffer per token plus one
     * DSA top-k slot per token (see hy4_sess_topk's comment). */
    hy4_fwd_arena persistent;
    float *hc_all = persistent.alloc((uint64_t)n * hc_stride);
    if (!hc_all) return -1;
    std::vector<hy4_sess_topk> tks(n);
    for (uint32_t i = 0; i < n; i++) {
        tks[i].ids_dev = persistent.alloc_i32(s->max_pos);
        tks[i].n = 0;
        if (!tks[i].ids_dev) { persistent.free_all(); return -1; }
    }

    /* Initialise every token's hc streams from its embedding. */
    {
        HY4_PROF_SCOPE(HY4_PROF_INIT);
        hy4_fwd_arena init_arena;
        std::vector<float> embd_host(n_embd);
        for (uint32_t i = 0; i < n; i++) {
            if (hy4_cpu_token_embd_row(m, tokens[i], embd_host.data()) != 0) {
                init_arena.free_all(); persistent.free_all(); return -1;
            }
            float *embd_dev = init_arena.upload(embd_host.data(), n_embd);
            if (!embd_dev) { init_arena.free_all(); persistent.free_all(); return -1; }
            float *hc_i = hc_all + (uint64_t)i * hc_stride;
            for (uint32_t k = 0; k < n_hc; k++) {
                if (cudaMemcpy(hc_i + (uint64_t)k * n_embd, embd_dev,
                               (size_t)n_embd * sizeof(float), cudaMemcpyDeviceToDevice) != cudaSuccess) {
                    init_arena.free_all(); persistent.free_all(); return -1;
                }
            }
        }
        init_arena.free_all();
    }

    /* LAYER-OUTER / TOKEN-INNER: the actual optimisation. A real-weight
     * prefill takes minutes per layer (expert pread + dequant + H2D), so
     * HY4_PREFILL_PROGRESS=1 emits an unbuffered per-layer progress line
     * to stderr for long runs. Off by default to keep parity output clean. */
    const bool show_progress = getenv("HY4_PREFILL_PROGRESS") != NULL;
    /* HY4_EXPERT_STATS=1 reports how many expert loads the union batching
     * actually performed per MoE layer, versus the naive n*n_used - the
     * number that drives this path's IO/dequant cost. */
    const bool stats = getenv("HY4_EXPERT_STATS") != NULL;
    /* HY4_EXPERT_BATCH=0 restores the exact one-token-at-a-time
     * streamed MoE path inside prefill - useful as an A/B baseline and
     * as a safety fallback. Default on. */
    const char *batch_env = getenv("HY4_EXPERT_BATCH");
    const bool expert_batch_enabled = !(batch_env && strcmp(batch_env, "0") == 0);
    uint64_t stat_loads = 0, stat_groups = 0, stat_moe_layers = 0;
    for (uint32_t il = 0; il < m->n_layer; il++) {
        if (show_progress && !all_tokens) {
            fprintf(stderr, "prefill: layer %u/%u (%u tokens)\n", il + 1, m->n_layer, n);
            fflush(stderr);
        }
        hy4_fwd_arena layer_arena;
        hy4_fwd_dev_layer D;
        if (hy4_fwd_upload_layer(layer_arena, m, &m->layers[il], &D,
                                 !s->stream_routed_experts) != 0) {
            layer_arena.free_all(); hy4_prefetch_drop_all(); persistent.free_all(); return -1;
        }
        /* Overlap layer il+1's non-routed H2D with layer il's prefill work. */
        if (il + 1 < m->n_layer) hy4_fwd_prefetch_layer(m, &m->layers[il + 1]);
        /* on a streamed MoE layer, collect ALL tokens' router
         * selections first, then load their expert UNION once per token
         * group and share the device slots across the group. Dense layers
         * and the bulk-upload (non-streamed) path have no expert IO to
         * amortise, so they keep the original per-token decode exactly. */
        const bool batch_experts = !D.is_dense && s->stream_routed_experts && expert_batch_enabled;
        if (batch_experts) stat_moe_layers++;
        const uint64_t loads_before = stat_loads, groups_before = stat_groups;
        int r = 0;
        if (!batch_experts) {
            for (uint32_t i = 0; i < n; i++) {
                hy4_fwd_arena tok_scratch;
                float *hc_i = hc_all + (uint64_t)i * hc_stride;
                r = decode_one_layer(s, tok_scratch, D, hc_i, il, base + i, &tks[i], false);
                tok_scratch.free_all();
                if (r != 0) break;
            }
        } else {
            const uint32_t n_used = m->n_expert_used;
            /* Use the real RAW compressed-cache slot capacity (244 on Hy4,
             * 376 on preview) unless HY4_PREFILL_RAW_SLOTS=0 restores the
             * legacy F32 slot cap (28) for A/B comparison.
             * HY4_PREFILL_GROUP_SLOTS=N optionally caps each group's unique
             * expert count (default 0 = full raw cache). Note: capping to a
             * smaller group pipelines group k's GPU expand+GEMV with group
             * k+1's CPU pread; with HY4_PREFILL_EXPERT_OUTER=1 each group
             * still expands every expert in the group only once. */
            const char *raw_slots_env = getenv("HY4_PREFILL_RAW_SLOTS");
            const bool use_raw_slots = !(raw_slots_env && *raw_slots_env &&
                                         atoi(raw_slots_env) == 0);
            uint32_t slots = hy4_gpu_stream_expert_cache_configured_count();
            if (use_raw_slots) {
                hy4_gpu_stream_expert_table t_probe = hy4_fwd_build_expert_table(m, &D, il);
                uint32_t raw_cap = hy4_gpu_stream_expert_cache_capacity_for_table(&t_probe);
                if (raw_cap > slots) slots = raw_cap;
            }
            const char *grp_env = getenv("HY4_PREFILL_GROUP_SLOTS");
            if (grp_env && *grp_env) {
                int v = atoi(grp_env);
                if (v >= (int)n_used && (uint32_t)v < slots) slots = (uint32_t)v;
            }
            if (slots < n_used) {
                fprintf(stderr, "hy4: expert cache has %u slots, need >= %u for one token\n", slots, n_used);
                layer_arena.free_all(); hy4_prefetch_drop_all(); persistent.free_all(); return -1;
            }

            /* One arena for the WHOLE layer's per-token intermediates.
             * They are tiny (normed2 + residual2 + post2 per token, a few
             * MiB even for a long prompt), and must survive from phase 1
             * (all tokens' attention/router) until phase 2. */
            hy4_fwd_arena layer_scratch;
            float *ffn_out_all = layer_scratch.alloc((uint64_t)n * n_embd);
            std::vector<hy4_sess_ffn_state> st(n);
            std::vector<int32_t> ids_flat((size_t)n * n_used);
            std::vector<float> w_flat((size_t)n * n_used);
            if (!ffn_out_all) {
                layer_scratch.free_all(); layer_arena.free_all(); hy4_prefetch_drop_all(); persistent.free_all(); return -1;
            }

            const char *bp_env = getenv("HY4_PREFILL_BATCH_PROJ");
            const bool batch_proj = (n > 1) && hy4_cuda_fused_qgemv_enabled() &&
                                    !(bp_env && *bp_env && atoi(bp_env) == 0);
            if (batch_proj) {
                r = decode_one_layer_pre_batched_all(s, layer_scratch, D, hc_all, il, base, n,
                                                     tks.data(), st.data(), ids_flat.data(), w_flat.data());
            } else {
                for (uint32_t i = 0; i < n; i++) {
                    float *hc_i = hc_all + (uint64_t)i * hc_stride;
                    r = decode_one_layer_pre(s, layer_scratch, D, hc_i, il, base + i, &tks[i], &st[i]);
                    if (r != 0) break;
                    memcpy(&ids_flat[(size_t)i * n_used], st[i].ids, (size_t)n_used * sizeof(int32_t));
                    memcpy(&w_flat[(size_t)i * n_used], st[i].weights, (size_t)n_used * sizeof(float));
                }
            }

            /* Greedy grouping: pack consecutive tokens while their expert
             * UNION still fits the cache's configured slot count. Staying
             * within `slots` keeps stream_ensure_cache_sized from growing
             * the device cache (which would blow the T4's 16 GiB VRAM),
             * and keeps each token's whole top-k inside ONE load so its
             * accumulation order - hence the float result - is unchanged.
             * A group boundary is always placed BETWEEN tokens, never
             * inside one token's top-k. */
            auto flush_group = [&](uint32_t a, uint32_t b) -> int {
                uint32_t gn = b - a;
                std::vector<const float *> cur_g(gn);
                std::vector<float *> out_g(gn);
                for (uint32_t k = 0; k < gn; k++) {
                    cur_g[k] = st[a + k].normed2;
                    out_g[k] = ffn_out_all + (uint64_t)(a + k) * n_embd;
                }
                if (stats) {
                    std::vector<uint8_t> u(m->n_expert, 0);
                    for (uint32_t k = 0; k < gn; k++)
                        for (uint32_t j = 0; j < n_used; j++) {
                            uint32_t e = (uint32_t)ids_flat[(size_t)(a + k) * n_used + j];
                            if (e < m->n_expert) u[e] = 1;
                        }
                    for (uint32_t e = 0; e < m->n_expert; e++) stat_loads += u[e];
                    stat_groups++;
                }
                if (hy4_fwd_moe_ffn_streamed_batched(layer_scratch, cur_g.data(), out_g.data(),
                        &ids_flat[(size_t)a * n_used], &w_flat[(size_t)a * n_used],
                        gn, m, &D, il, all_tokens) != 0) return -1;
                for (uint32_t k = 0; k < gn; k++) {
                    float *hc_i = hc_all + (uint64_t)(a + k) * hc_stride;
                    if (decode_one_layer_post(s, hc_i, &st[a + k], out_g[k]) != 0) return -1;
                }
                return 0;
            };

            if (r == 0) {
                std::vector<uint8_t> seen(m->n_expert, 0);
                uint32_t uniq = 0, g0 = 0;
                for (uint32_t i = 0; i < n; i++) {
                    uint32_t added = 0;
                    for (uint32_t j = 0; j < n_used; j++) {
                        uint32_t e = (uint32_t)ids_flat[(size_t)i * n_used + j];
                        if (e < m->n_expert && !seen[e]) added++;
                    }
                    if (uniq + added > slots && i > g0) {
                        r = flush_group(g0, i);
                        if (r != 0) break;
                        g0 = i;
                        seen.assign(m->n_expert, 0);
                        uniq = 0;
                    }
                    for (uint32_t j = 0; j < n_used; j++) {
                        uint32_t e = (uint32_t)ids_flat[(size_t)i * n_used + j];
                        if (e < m->n_expert && !seen[e]) { seen[e] = 1; uniq++; }
                    }
                }
                if (r == 0 && g0 < n) r = flush_group(g0, n);
            }
            layer_scratch.free_all();
        }
        if (stats && batch_experts) {
            fprintf(stderr, "prefill: layer %u/%u expert loads=%llu groups=%llu (naive %u)\n",
                    il + 1, m->n_layer,
                    (unsigned long long)(stat_loads - loads_before),
                    (unsigned long long)(stat_groups - groups_before),
                    n * m->n_expert_used);
            fflush(stderr);
        }
        if (r != 0) { layer_arena.free_all(); hy4_prefetch_drop_all(); persistent.free_all(); return -1; }
        {
            /* cudaFree of this layer's ~20 device buffers. */
            HY4_PROF_SCOPE(HY4_PROF_LAYER_FREE);
            layer_arena.free_all();
        }
    }
    hy4_prefetch_drop_all();

    /* Head + lm_head: LAST token only for normal prefill, or ALL tokens for
     * speculative multi-token verification (`all_tokens=true`). */
    {
        HY4_PROF_SCOPE(HY4_PROF_HEAD);
        hy4_fwd_arena head;
        float *final_collapsed = head.alloc(n_embd);
        float *final_normed = head.alloc(n_embd);
        float *logits_dev = head.alloc(m->n_vocab);
        if (!final_collapsed || !final_normed || !logits_dev) {
            head.free_all(); persistent.free_all(); return -1;
        }
        const uint32_t i_start = all_tokens ? 0u : (n - 1u);
        const uint32_t n_copy = m->n_vocab < logits_cap ? m->n_vocab : logits_cap;
        int r = 0;
        for (uint32_t i = i_start; i < n && r == 0; i++) {
            float *hc_i = hc_all + (uint64_t)i * hc_stride;
            r = hy4_fwd_hc_head(head, final_collapsed, hc_i,
                                s->hc_head_fn_dev, s->hc_head_base_dev, s->hc_head_scale_dev,
                                n_hc, n_embd, m->hc_eps);
            if (r == 0) r = hy4_fwd_rms_norm(final_normed, final_collapsed, s->output_norm_dev,
                                             n_embd, m->rms_eps);
            if (r == 0) r = hy4_fwd_gemv_weight(logits_dev, final_normed, s->output_w,
                                                n_embd, m->n_vocab);
            float *dst = all_tokens ? (logits_out + (size_t)i * (size_t)logits_cap) : logits_out;
            if (r == 0 && cudaMemcpy(dst, logits_dev, (size_t)n_copy * sizeof(float),
                                     cudaMemcpyDeviceToHost) != cudaSuccess) r = -1;
        }
        head.free_all();
        if (r != 0) { persistent.free_all(); return -1; }
    }

    if (stats && stat_moe_layers > 0) {
        uint64_t naive = (uint64_t)stat_moe_layers * n * m->n_expert_used;
        fprintf(stderr,
                "hy4: expert batching: %llu MoE layers, %llu groups, %llu union expert loads "
                "(naive %llu, %.1f%% saved)\n",
                (unsigned long long)stat_moe_layers, (unsigned long long)stat_groups,
                (unsigned long long)stat_loads, (unsigned long long)naive,
                100.0 * (1.0 - (double)stat_loads / (double)naive));
    }

    persistent.free_all();
    s->pos = base + n;
    hy4_profile_flush(); /* resolve this forward's CUDA events (completed stream 0) */
    /* HY4_DEVPOOL: prefill's large batch-sized blocks never match decode's
     * sizes; return them so they do not crowd the expert cache. Small
     * speculative verify batches (all_tokens && n <= 8) keep devpool warm. */
    if (!all_tokens || n > 8) hy4_devpool_trim();
    return 0;
}

int hy4_cuda_session_prefill(hy4_cuda_session *s, const int32_t *tokens, uint32_t n,
                             float *logits_out, uint32_t logits_cap, uint32_t *n_vocab_out) {
    return hy4_cuda_session_prefill_impl(s, tokens, n, logits_out, logits_cap, false, n_vocab_out);
}

int hy4_cuda_session_prefill_all(hy4_cuda_session *s, const int32_t *tokens, uint32_t n,
                                 float *logits_all_out, uint32_t logits_stride,
                                 uint32_t *n_vocab_out) {
    return hy4_cuda_session_prefill_impl(s, tokens, n, logits_all_out, logits_stride, true, n_vocab_out);
}
