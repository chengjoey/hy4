/* hy4_cuda_profile.h - read-only end-to-end phase profiler.
 *
 * WHY: the window-sync phase proved (173 s vs 173 s) that removing 1232 per-expert-use
 * synchronisations changes nothing. The remaining ~170 s had never been
 * measured - HY4_STREAM_TIMING only covers expert loading (2.64 s) and
 * HY4_PREFILL_PROGRESS prints layer numbers, not times. This module
 * measures the flat, non-nested phases of a forward so the NEXT
 * optimisation is chosen from data instead of a guess.
 *
 * DESIGN CONTRACT ( When off each probe is ONE
 *    read of `hy4_profile_enabled_flag` plus a branch.
 *  - Every scope records host wall (clock_gettime) AND a cudaEvent pair
 *    on stream 0. cpu_ms - gpu_ms exposes host blocking / pread / D2H
 *    syncs that GPU-only profiling would hide.
 *  - NO cudaStreamSynchronize / cudaEventSynchronize is added to the hot
 *    path. Events are resolved once, in hy4_profile_flush(), at the end
 *    of a forward when the logits D2H copy has already synchronised the
 *    default stream. atexit only prints plain numbers (no CUDA calls),
 *    so CUDA-context teardown order cannot corrupt the report.
 *  - No kernel, launch order, stream, allocation or arithmetic changes.
 *
 * This header is included by C (hy4.c, for init/report hooks) and C++
 * (the CUDA translation units). Only the C API is visible to C.
 */

#ifndef HY4_CUDA_PROFILE_H
#define HY4_CUDA_PROFILE_H

#ifdef __cplusplus
extern "C" {
#endif

/* Flat, NON-NESTED phases. Nested scopes would double-count cpu_ms. */
enum hy4_profile_phase {
    HY4_PROF_INIT = 0,          /* embedding upload + hc_streams init */
    HY4_PROF_UPLOAD_LAYER,      /* hy4_fwd_upload_layer: non-routed weight H2D */
    HY4_PROF_ATTN_ROUTER,       /* attention + norms + router (incl. D2H top-k) */
    HY4_PROF_MOE_LOAD,          /* begin_selected_load + pending_load_finish */
    HY4_PROF_MOE_EXPAND,        /* 3x device dequant into the 144 MiB window */
    HY4_PROF_MOE_GEMV,          /* per-expert GEMV + SwiGLU + AXPY + shared expert */
    HY4_PROF_FFN_POST,          /* decode_one_layer_post / HC post */
    HY4_PROF_HEAD,              /* hc_head + final RMS norm + lm_head + logits D2H */
    /* upload_layer was 98.1% of the run, so split it. These phases
     * REPLACE the outer HY4_PROF_UPLOAD_LAYER scope (never nested). */
    HY4_PROF_UPLOAD_DEQUANT,    /* hy4_dequant_tensor on the host, one tensor */
    HY4_PROF_UPLOAD_H2D,        /* cudaMalloc + synchronous cudaMemcpy H2D, one tensor */
    HY4_PROF_LAYER_FREE,        /* layer_arena.free_all()'s cudaFree batch */
    /* host-side cost of enqueuing a device dequant expand for one
     * non-routed tensor (the GPU work itself shows up in gpu_ms). */
    HY4_PROF_UPLOAD_EXPAND,
    /* HY4_PROFILE_SPLIT_H2D=1 REPLACES the single flat upl_h2d
     * scope with these two, also flat (never nested), so cpu_sum stays
     * non-double-counted. The non-routed-dequant phase measured upl_h2d at 6.95 s / 54% but did
     * not know how much of it was cudaMalloc vs the synchronous memcpy. */
    HY4_PROF_UPLOAD_MALLOC,     /* cudaMalloc for one device buffer */
    HY4_PROF_UPLOAD_MEMCPY,     /* synchronous cudaMemcpy H2D, one tensor */
    /* cross-step residency. Both are FLAT, bookkeeping-only probes
     * that never enclose upl_h2d / upl_expand (that would double-count
     * cpu_ms). `hit` counts a reused resident buffer, `fill` counts a
     * first-visit ownership transfer into the registry. */
    HY4_PROF_RESIDENT_HIT,
    HY4_PROF_RESIDENT_FILL,
    HY4_PROF_NPHASES
};

/* Directly readable flag: the only cost of a disabled probe. */
extern int hy4_profile_enabled_flag;
/* diagnostic: split upl_h2d into malloc / memcpy. Default 0 so the
 * the profiling phase / the non-routed-dequant phase coarse report is reproducible with the same binary. */
extern int hy4_profile_split_h2d_flag;

void hy4_profile_maybe_init(void);  /* idempotent; reads HY4_PROFILE once */
void hy4_profile_flush(void);       /* end-of-forward event resolution (CUDA ok) */
void hy4_profile_report(void);      /* atexit: printf only, no CUDA calls */
/* Print + reset the accumulators under `label` (between forwards only).
 * Used by the chat daemon's HY4_CHATD_PROFILE=1 prefill/decode split. */
void hy4_profile_checkpoint(const char *label);

/* Internal: used by the RAII guard below. Returns a sample index >= 0,
 * or -1 when disabled / event creation failed. */
int  hy4_profile_begin(int phase, double cpu_start_ms);
void hy4_profile_end(int sample_index, double cpu_end_ms);

#ifdef __cplusplus
}
#endif

#ifdef __cplusplus

#include <time.h>

namespace hy4_profile_detail {
static inline double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}
}

/* RAII scope. Constructing it when the flag is off costs one integer
 * load and a branch; no clock read, no event, no allocation. */
class hy4_profile_scope {
public:
    explicit hy4_profile_scope(int phase)
        : idx_(-1) {
        if (!hy4_profile_enabled_flag) return;
        const double t0 = hy4_profile_detail::now_ms();
        idx_ = hy4_profile_begin(phase, t0);
    }
    ~hy4_profile_scope() {
        if (idx_ < 0) return;
        hy4_profile_end(idx_, hy4_profile_detail::now_ms());
    }
private:
    int idx_;
    hy4_profile_scope(const hy4_profile_scope &);
    hy4_profile_scope &operator=(const hy4_profile_scope &);
};

/* Condition-gated scope. The upload-measurement phase uses it to turn the coarse upl_h2d scope
 * OFF while the fine-grained malloc/memcpy probes are ON, without
 * duplicating the entire upload function. When `enabled` is false the
 * object does nothing (not even a clock read). */
class hy4_profile_scope_if {
public:
    hy4_profile_scope_if(int phase, int enabled)
        : idx_(-1) {
        if (!enabled || !hy4_profile_enabled_flag) return;
        const double t0 = hy4_profile_detail::now_ms();
        idx_ = hy4_profile_begin(phase, t0);
    }
    ~hy4_profile_scope_if() {
        if (idx_ < 0) return;
        hy4_profile_end(idx_, hy4_profile_detail::now_ms());
    }
private:
    int idx_;
    hy4_profile_scope_if(const hy4_profile_scope_if &);
    hy4_profile_scope_if &operator=(const hy4_profile_scope_if &);
};

#define HY4_PROF_CAT2(a, b) a##b
#define HY4_PROF_CAT(a, b) HY4_PROF_CAT2(a, b)
#define HY4_PROF_SCOPE(phase) \
    hy4_profile_scope HY4_PROF_CAT(hy4_prof_scope_, __LINE__)(phase)
#define HY4_PROF_SCOPE_IF(phase, cond) \
    hy4_profile_scope_if HY4_PROF_CAT(hy4_prof_if_, __LINE__)(phase, (cond))

#endif /* __cplusplus */
#endif /* HY4_CUDA_PROFILE_H */
