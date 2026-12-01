/* hy4_cuda_forward.cu - CUDA/CPU parity harness. See
 * hy4_cuda_forward.h for the full scope statement (single token, no KV
 * history, no RoPE, no indexer - mirrors hy4_cpu.c's math function-for-
 * function, just executed as CUDA kernels on uploaded device tensors).
 *
 * Kernels and per-layer upload/HC/MoE/dense-FFN orchestration now live
 * in hy4_cuda_kernels.cuh, shared with hy4_cuda_session.cu's multi-token
 * path - this file only contains the single-token-specific host loop
 * (hy4_cuda_forward_token) and its fresh-arena-per-call memory strategy.
 * This file does NOT implement hy4_gpu.h's device contract (expert
 * streaming, MLA absorption as a persistent KV cache, multi-token
 * batching) - it is a self-contained correctness check, one token at a
 * time, uploading and freeing per-layer device memory as it goes. */

#include "hy4_cuda_forward.h"
#include "hy4_cuda_kernels.cuh"

/* ---------------------------------------------------------------------------
 * Host orchestration: mirrors hy4_cpu_forward_token()'s layer loop
 * exactly (same order of operations), just issuing CUDA kernels and
 * uploading each layer's tensors on demand (freed via the arena at the
 * very end). m->layers[il]'s pointers are host pointers into the mmap'd
 * GGUF (same hy4_cpu_model from hy4_cpu_model_load) - every one used
 * below gets uploaded to device memory before any kernel touches it.
 * --------------------------------------------------------------------------- */

int hy4_cuda_forward_token(const hy4_cpu_model *m, int32_t token, uint32_t pos,
                           float *logits_out, uint32_t logits_cap, uint32_t *n_vocab_out) {
    (void)pos; /* unused - see hy4_cpu.c's attn_one_layer RoPE-cancellation note; identical here */
    if (n_vocab_out) *n_vocab_out = m->n_vocab;
    if (token < 0 || (uint32_t)token >= m->n_vocab) return -1;

    hy4_fwd_arena arena;
    uint32_t n_embd = m->n_embd, n_hc = m->n_hc;

    std::vector<float> embd_host(n_embd);
    if (hy4_cpu_token_embd_row(m, token, embd_host.data()) != 0) return -1;
    float *embd_dev = arena.upload(embd_host.data(), n_embd);
    float *hc_streams = arena.alloc((uint64_t)n_hc * n_embd);
    for (uint32_t k = 0; k < n_hc; k++) {
        HY4_FWD_CHECK(cudaMemcpy(hc_streams + (uint64_t)k * n_embd, embd_dev, n_embd * sizeof(float),
                                  cudaMemcpyDeviceToDevice));
    }

    float *output_norm_dev = arena.upload(m->output_norm, n_embd);
    hy4_dev_weight output_w;
    if (hy4_fwd_upload_weight(arena, m, m->output_tensor, n_embd, &output_w) != 0) {
        arena.free_all(); return -1;
    }
    float *hc_head_fn_dev = arena.upload(m->hc_head_fn, (uint64_t)n_hc * n_embd * n_hc);
    float *hc_head_base_dev = arena.upload(m->hc_head_base, n_hc);
    float *hc_head_scale_dev = arena.upload(m->hc_head_scale, 1);

    float kq_scale = 1.0f / sqrtf((float)m->qk_head_dim);

    for (uint32_t il = 0; il < m->n_layer; il++) {
        const hy4_cpu_layer *L = &m->layers[il];
        hy4_fwd_dev_layer D;
        if (hy4_fwd_upload_layer(arena, m, L, &D) != 0) { arena.free_all(); return -1; }

        /* --- attention sub-block --- */
        float *residual1 = arena.alloc((uint64_t)n_hc * n_embd);
        HY4_FWD_CHECK(cudaMemcpy(residual1, hc_streams, (uint64_t)n_hc * n_embd * sizeof(float),
                                  cudaMemcpyDeviceToDevice));

        float *collapsed1 = arena.alloc(n_embd);
        float *post1 = arena.alloc(n_hc);
        if (hy4_fwd_hc_pre(arena, collapsed1, post1, hc_streams, D.hc_attn_fn, D.hc_attn_base, D.hc_attn_scale,
                           n_hc, n_embd, m->hc_eps, m->hc_magnitude) != 0) { arena.free_all(); return -1; }

        float *normed1 = arena.alloc(n_embd);
        if (hy4_fwd_rms_norm(normed1, collapsed1, D.attn_norm, n_embd, m->rms_eps) != 0) { arena.free_all(); return -1; }

        float *qr = arena.alloc(m->n_lora_q);
        if (hy4_fwd_gemv_weight(qr, normed1, D.wq_a, n_embd, m->n_lora_q) != 0) { arena.free_all(); return -1; }
        float *qr_norm = arena.alloc(m->n_lora_q);
        if (hy4_fwd_rms_norm(qr_norm, qr, D.wq_a_norm, m->n_lora_q, m->rms_eps) != 0) { arena.free_all(); return -1; }

        uint64_t q_width = (uint64_t)m->n_head * m->qk_head_dim;
        float *q = arena.alloc(q_width);
        if (hy4_fwd_gemv_weight(q, qr_norm, D.wq_b, m->n_lora_q, (uint32_t)q_width) != 0) { arena.free_all(); return -1; }

        uint64_t kv_pe_width = (uint64_t)m->n_kv_lora + m->qk_rope_dim;
        float *kv_cmpr_pe = arena.alloc(kv_pe_width);
        if (hy4_fwd_gemv_weight(kv_cmpr_pe, normed1, D.wkv_a_mqa, n_embd, (uint32_t)kv_pe_width) != 0) { arena.free_all(); return -1; }
        float *kv_cmpr_raw = kv_cmpr_pe;                 /* first n_kv_lora elements */
        float *k_pe = kv_cmpr_pe + m->n_kv_lora;          /* last qk_rope_dim elements */

        float *kv_cmpr = arena.alloc(m->n_kv_lora);
        if (hy4_fwd_rms_norm(kv_cmpr, kv_cmpr_raw, D.wkv_a_norm, m->n_kv_lora, m->rms_eps) != 0) { arena.free_all(); return -1; }

        float *attn_raw = arena.alloc((uint64_t)m->n_head * m->v_head_dim);
        if (hy4_fwd_attn(attn_raw, q, kv_cmpr, k_pe, D.wk_b, D.wv_b, D.attn_sinks,
                         m->n_head, m->qk_head_dim, m->qk_nope_dim, m->qk_rope_dim,
                         m->n_kv_lora, m->v_head_dim, kq_scale) != 0) { arena.free_all(); return -1; }

        uint64_t attn_width = (uint64_t)m->n_head * m->v_head_dim;
        float *gate = arena.alloc(attn_width);
        if (hy4_fwd_gemv_weight(gate, normed1, D.attn_gate, n_embd, (uint32_t)attn_width) != 0) { arena.free_all(); return -1; }
        if (hy4_fwd_sigmoid_mul(attn_raw, gate, (uint32_t)attn_width) != 0) { arena.free_all(); return -1; }

        float *attn_out = arena.alloc(n_embd);
        if (hy4_fwd_gemv_weight(attn_out, attn_raw, D.wo, (uint32_t)attn_width, n_embd) != 0) { arena.free_all(); return -1; }

        if (hy4_fwd_hc_post(hc_streams, attn_out, residual1, post1, n_hc, n_embd) != 0) { arena.free_all(); return -1; }

        /* --- ffn sub-block --- */
        float *residual2 = arena.alloc((uint64_t)n_hc * n_embd);
        HY4_FWD_CHECK(cudaMemcpy(residual2, hc_streams, (uint64_t)n_hc * n_embd * sizeof(float),
                                  cudaMemcpyDeviceToDevice));

        float *collapsed2 = arena.alloc(n_embd);
        float *post2 = arena.alloc(n_hc);
        if (hy4_fwd_hc_pre(arena, collapsed2, post2, hc_streams, D.hc_ffn_fn, D.hc_ffn_base, D.hc_ffn_scale,
                           n_hc, n_embd, m->hc_eps, m->hc_magnitude) != 0) { arena.free_all(); return -1; }

        float *normed2 = arena.alloc(n_embd);
        if (hy4_fwd_rms_norm(normed2, collapsed2, D.ffn_norm, n_embd, m->rms_eps) != 0) { arena.free_all(); return -1; }

        float *ffn_out = arena.alloc(n_embd);
        int rc = L->is_dense ? hy4_fwd_dense_ffn(arena, ffn_out, normed2, m, &D)
                              : hy4_fwd_moe_ffn(arena, ffn_out, normed2, m, &D);
        if (rc != 0) { arena.free_all(); return -1; }

        if (hy4_fwd_hc_post(hc_streams, ffn_out, residual2, post2, n_hc, n_embd) != 0) { arena.free_all(); return -1; }
    }

    float *final_collapsed = arena.alloc(n_embd);
    if (hy4_fwd_hc_head(arena, final_collapsed, hc_streams, hc_head_fn_dev, hc_head_base_dev, hc_head_scale_dev,
                        n_hc, n_embd, m->hc_eps) != 0) { arena.free_all(); return -1; }

    float *final_normed = arena.alloc(n_embd);
    if (hy4_fwd_rms_norm(final_normed, final_collapsed, output_norm_dev, n_embd, m->rms_eps) != 0) {
        arena.free_all(); return -1;
    }

    float *logits_dev = arena.alloc(m->n_vocab);
    if (hy4_fwd_gemv_weight(logits_dev, final_normed, output_w, n_embd, m->n_vocab) != 0) {
        arena.free_all(); return -1;
    }

    uint32_t n_copy = m->n_vocab < logits_cap ? m->n_vocab : logits_cap;
    HY4_FWD_CHECK(cudaMemcpy(logits_out, logits_dev, n_copy * sizeof(float), cudaMemcpyDeviceToHost));

    arena.free_all();
    return 0;
}
