/* hy4_cuda_profile.cu - read-only phase profiler implementation.
 *
 * See hy4_cuda_profile.h for the design contract. This is a DIAGNOSTIC
 * module: it never changes a kernel, a launch order, a stream, an
 * allocation or any floating-point result. All probes are compiled into
 * every CUDA translation unit but are inert unless HY4_PROFILE=1.
 */

#include "hy4_cuda_profile.h"

#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <vector>

int hy4_profile_enabled_flag = 0;
int hy4_profile_split_h2d_flag = 0;

namespace {

struct hy4_profile_sample {
    int          phase;
    cudaEvent_t  start;
    cudaEvent_t  end;
    double       cpu_start_ms;
    double       cpu_ms;
};

struct hy4_profile_stat {
    unsigned long long calls;
    double             cpu_ms;
    double             gpu_ms;
};

const char *const g_phase_names[HY4_PROF_NPHASES] = {
    "init", "upload_layer", "attn_router", "moe_load",
    "moe_expand", "moe_gemv", "ffn_post", "head",
    "upl_dequant", "upl_h2d", "layer_free", "upl_expand",
    "upl_malloc", "upl_memcpy", "upl_res_hit", "upl_res_fill"
};

std::vector<hy4_profile_sample> g_samples;
hy4_profile_stat                g_stats[HY4_PROF_NPHASES];

int    g_inited          = 0;
int    g_report_done     = 0;
int    g_event_warned    = 0;
double g_forward_first   = 0.0;   /* first scope start of the current forward */
double g_forward_last    = 0.0;   /* last scope end of the current forward   */
double g_span_ms         = 0.0;   /* sum of (last-first) over flushed forwards */
double g_cpu_sum_ms      = 0.0;   /* sum of every scope's host wall */
unsigned long long g_forward_calls = 0;
unsigned long long g_scope_calls   = 0;
unsigned long long g_unresolved    = 0;

/* `label` == NULL: the historical atexit report, byte-for-byte. A
 * non-NULL label (hy4_profile_checkpoint) adds a per-forward average line
 * after the table so a decode window reads directly as "ms per token". */
void print_table(const char *label) {
    double cpu_total = 0.0, gpu_total = 0.0;
    unsigned long long calls_total = 0;
    for (int p = 0; p < HY4_PROF_NPHASES; p++) {
        cpu_total   += g_stats[p].cpu_ms;
        gpu_total   += g_stats[p].gpu_ms;
        calls_total += g_stats[p].calls;
    }

    if (label)
        fprintf(stderr, "hy4: profile: === checkpoint [%s] ===\n", label);
    fprintf(stderr,
            "hy4: profile: HY4_PROFILE=1 forwards=%llu scopes=%llu "
            "cpu_sum=%.3f s gpu_sum=%.3f s span=%.3f s gap(host,unscoped)=%.3f s\n",
            g_forward_calls, calls_total,
            cpu_total / 1000.0, gpu_total / 1000.0, g_span_ms / 1000.0,
            (g_span_ms - cpu_total) / 1000.0);
    fprintf(stderr,
            "hy4: profile: %-14s %9s %12s %12s %12s %7s\n",
            "phase", "calls", "cpu_ms", "gpu_ms", "cpu-gpu_ms", "cpu%");
    for (int p = 0; p < HY4_PROF_NPHASES; p++) {
        const hy4_profile_stat &st = g_stats[p];
        if (!st.calls) continue;
        fprintf(stderr,
                "hy4: profile: %-14s %9llu %12.2f %12.2f %12.2f %6.1f%%\n",
                g_phase_names[p], st.calls, st.cpu_ms, st.gpu_ms,
                st.cpu_ms - st.gpu_ms,
                cpu_total > 0.0 ? 100.0 * st.cpu_ms / cpu_total : 0.0);
    }
    fprintf(stderr,
            "hy4: profile: %-14s %9llu %12.2f %12.2f %12.2f %6.1f%%\n",
            "TOTAL", calls_total, cpu_total, gpu_total,
            cpu_total - gpu_total, 100.0);
    if (g_unresolved)
        fprintf(stderr,
                "hy4: profile: %llu scopes were not flushed by a forward "
                "(non-session harness); their GPU time is not reported\n",
                g_unresolved);
    if (label && g_forward_calls) {
        const double n = (double)g_forward_calls;
        fprintf(stderr, "hy4: profile: [%s] per-forward: span=%.1f ms", label, g_span_ms / n);
        for (int p = 0; p < HY4_PROF_NPHASES; p++) {
            const hy4_profile_stat &st = g_stats[p];
            if (!st.calls) continue;
            fprintf(stderr, " %s=%.1f/%.1f", g_phase_names[p], st.cpu_ms / n, st.gpu_ms / n);
        }
        fprintf(stderr, " gap=%.1f (cpu/gpu ms)\n", (g_span_ms - cpu_total) / n);
    }
    fflush(stderr);
}

void report_impl(void) {
    if (g_report_done || !hy4_profile_enabled_flag) return;
    g_report_done = 1;
    print_table(NULL);
}

} /* namespace */

/* Print everything accumulated since the previous checkpoint under
 * `label`, then reset the accumulators. Must be called BETWEEN forwards
 * (every session forward flushes its own events first). No-op unless
 * HY4_PROFILE=1. The atexit report then covers only the tail after the
 * last checkpoint. */
extern "C" void hy4_profile_checkpoint(const char *label) {
    if (!hy4_profile_enabled_flag) return;
    hy4_profile_flush();
    print_table(label ? label : "unnamed");
    for (int p = 0; p < HY4_PROF_NPHASES; p++) {
        g_stats[p].calls = 0;
        g_stats[p].cpu_ms = 0.0;
        g_stats[p].gpu_ms = 0.0;
    }
    g_span_ms = 0.0;
    g_cpu_sum_ms = 0.0;
    g_forward_calls = 0;
    g_scope_calls = 0;
    g_unresolved = 0;
}

extern "C" void hy4_profile_maybe_init(void) {
    if (g_inited) return;
    g_inited = 1;
    const char *s = getenv("HY4_PROFILE");
    if (!s || !*s || atoi(s) == 0) return;
    hy4_profile_enabled_flag = 1;
    /* diagnostic sub-phases are opt-in on top of HY4_PROFILE=1.
     * Unset => the exact profiling phase / the non-routed-dequant phase coarse phase table. */
    const char *sp = getenv("HY4_PROFILE_SPLIT_H2D");
    hy4_profile_split_h2d_flag = (sp && *sp && atoi(sp) != 0) ? 1 : 0;
    atexit(report_impl);
}

extern "C" int hy4_profile_begin(int phase, double cpu_start_ms) {
    if (!hy4_profile_enabled_flag || phase < 0 || phase >= HY4_PROF_NPHASES) return -1;
    if (g_forward_first == 0.0) g_forward_first = cpu_start_ms;

    hy4_profile_sample s;
    s.phase = phase;
    s.start = NULL;
    s.end = NULL;
    s.cpu_start_ms = cpu_start_ms;
    s.cpu_ms = 0.0;
    if (cudaEventCreate(&s.start) != cudaSuccess) {
        if (!g_event_warned) {
            g_event_warned = 1;
            fprintf(stderr, "hy4: profile: cudaEventCreate failed; GPU times unavailable\n");
        }
        return -1;
    }
    if (cudaEventCreate(&s.end) != cudaSuccess) {
        cudaEventDestroy(s.start);
        if (!g_event_warned) {
            g_event_warned = 1;
            fprintf(stderr, "hy4: profile: cudaEventCreate failed; GPU times unavailable\n");
        }
        return -1;
    }
    /* Asynchronous: does NOT block the host and does NOT serialise the
     * default stream. All kernels in the engine use stream 0. */
    cudaEventRecord(s.start, 0);
    g_samples.push_back(s);
    return (int)g_samples.size() - 1;
}

extern "C" void hy4_profile_end(int sample_index, double cpu_end_ms) {
    if (sample_index < 0 || (size_t)sample_index >= g_samples.size()) return;
    hy4_profile_sample &s = g_samples[(size_t)sample_index];
    cudaEventRecord(s.end, 0);
    s.cpu_ms = cpu_end_ms - s.cpu_start_ms;
    if (cpu_end_ms > g_forward_last) g_forward_last = cpu_end_ms;
}

extern "C" void hy4_profile_flush(void) {
    /* Idempotent: session forwards already flush; the main()-level
     * fallback must not count a second, empty forward. */
    if (!hy4_profile_enabled_flag || g_samples.empty()) return;
    g_forward_calls++;
    /* Called at the END of a forward, after the logits D2H copy has
     * already synchronised stream 0. cudaEventSynchronize here is a
     * completed-event no-op, not a new pipeline stall. */
    for (size_t i = 0; i < g_samples.size(); i++) {
        hy4_profile_sample &s = g_samples[i];
        float gpu_ms = 0.0f;
        if (cudaEventSynchronize(s.end) == cudaSuccess &&
            cudaEventElapsedTime(&gpu_ms, s.start, s.end) == cudaSuccess) {
            g_stats[s.phase].gpu_ms += (double)gpu_ms;
        } else {
            g_unresolved++;
        }
        g_stats[s.phase].calls++;
        g_stats[s.phase].cpu_ms += s.cpu_ms;
        g_cpu_sum_ms += s.cpu_ms;
        g_scope_calls++;
        cudaEventDestroy(s.start);
        cudaEventDestroy(s.end);
    }
    g_samples.clear();
    if (g_forward_last > g_forward_first)
        g_span_ms += g_forward_last - g_forward_first;
    g_forward_first = 0.0;
    g_forward_last = 0.0;
}

extern "C" void hy4_profile_report(void) {
    /* No CUDA calls at atexit: CUDA-context teardown order is not
     * guaranteed to run after this handler. Every forward flushes its
     * own events; report_impl only prints accumulated plain numbers. */
    report_impl();
}
