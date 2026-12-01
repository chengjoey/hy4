/* hy4_cuda_resident.cu - cross-step residency registry.
 *
 *
 * This TU builds the STATIC admission table from the model's own GGUF
 * tensor metadata (it does NOT read any external census JSON). The residency phase was
 * an inert skeleton; the residency phase wired hy4_fwd_upload_tensor() to lookup/admit,
 * the residency phase added the unified VRAM guard.
 *
 * Scope discipline (mirrors the inert layout):
 *   - HY4_STREAM_RESIDENT unset -> one getenv-cached integer read, no
 *     planning, no allocation, no change to any forward path.
 *   - HY4_STREAM_RESIDENT=1 -> plan + selftest + session hooks; admitted
 *     device buffers are retained across decode steps and released when
 *     the LAST live session closes (or at atexit as a leak-check net).
 *
 * The field list below is a MIRROR of hy4_fwd_upload_layer()'s
 * HY4_FWD_UPLOAD calls in hy4_cuda_kernels.cuh. It deliberately excludes
 * the three routed-expert tensors (they are consumed by the already
 * cross-step resident streaming cache, never uploaded by that function in
 * streamed mode). `hy4_resident_selftest()` prints the resulting census
 * count/bytes so a real-weight run can be checked against the non-routed-dequant phase's
 * independent Python scan (1897 tensors / 17.883 GiB H2D).
 */

#include "hy4_cuda_resident.h"
#include "hy4_cpu.h"
#include "hy4_gguf.h"
#include "hy4_cuda_dequant.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

const double kDefaultBudgetGib = 5.5;
const uint64_t kMaxBudgetBytes = 16ull * 1024 * 1024 * 1024;
const uint64_t kMiB = 1024ull * 1024;
/* Residency guard constants (see docs/HARDWARE.md):
 * 8563 MiB is the MEASURED non-routed-dequant phase peak with the default 4 GiB expert cap;
 * 512 MiB is the reserved headroom. */
const int64_t kBaselinePeakMiB = 8563;
const int64_t kFusedQgemvPeakMiB = 7360; /* measured 7297 MiB at 4 GiB expert cap with HY4_FUSED_QGEMV=1 */
const int64_t kBaselineExpertCapMiB = 4096;
const int64_t kHeadroomMiB = 512;

/* Guard V2 (default OFF, the 13 multi-step residency-ON
 * points all sit ABOVE the prediction by 24..98 MiB (max +98 at 2.0 GiB);
 * the same +34..+96 band appears in the residency phase at N=4 and N=8, so the residual is
 * NOT n_predict-dependent. 98 MiB worst case + 30 MiB margin = 128.
 * The 0.5 GiB point has one 9787 MiB sampler spike (+712, second highest
 * 9137, exit=0, no clamp); it is a single-sample transient, NOT a sizing
 * input. Enabling this only changes the guard's baseline input; all
 * arithmetic, upload, dequant and admission paths are untouched. */
const int64_t kMultiStepDeltaMiB = 128;

struct Candidate {
    const hy4_gguf_tensor *t;
    uint64_t h2d;       /* bytes copied H2D per forward, for this tensor */
    int      tier;      /* 1 = host-fallback (dequant cost), 2 = raw, 3 = F32 */
    int      want_raw;  /* 1 -> keep RAW bytes resident, 0 -> keep F32 */
};

struct Entry {
    void    *dev;
    int      want_raw;
    uint64_t bytes;
};

int      g_config_done = 0;
int      g_enabled = 0;
int      g_stats_print = 0;
int      g_guard_v2 = 0;      /* default OFF => bit-identical to the budget-sweep phase guard */
int      g_persist_across_sessions = 0; /* 1 in --chat-daemon or HY4_RESIDENT_PERSIST=1 */
int      g_fadv_dontneed = 1;           /* HY4_PINNED_FADV_DONTNEED, default 1 */
int      g_resident_routers = 1;        /* HY4_RESIDENT_ROUTERS, default 1 when fused QGEMV active */
uint64_t g_budget = 0;
int      g_layer_dequant = 0;

const void *g_planned_model = NULL;
int         g_plan_valid = 0;
int         g_sessions = 0;

std::vector<Candidate>              g_census;
std::unordered_set<const void *>    g_admitted;
std::unordered_map<const void *, Entry> g_resident;
std::unordered_map<const void *, Entry> g_global_resident;

uint64_t g_resident_bytes = 0;
uint64_t g_plan_bytes = 0;
uint64_t g_census_h2d = 0;
uint64_t g_census_f32 = 0;
uint64_t g_tier1_bytes = 0;
int      g_tier1_count = 0;
uint64_t g_hits = 0, g_misses = 0, g_hit_bytes = 0;
int      g_report_done = 0;
int      g_guard_done = 0;

/* --------------------------------------------------------------------- */

static void release_impl(void) {
    for (auto &kv : g_resident) cudaFree(kv.second.dev);
    for (auto &kv : g_global_resident) cudaFree(kv.second.dev);
    g_resident.clear();
    g_global_resident.clear();
    g_admitted.clear();
    g_census.clear();
    g_resident_bytes = 0;
    g_plan_bytes = 0;
    g_census_h2d = 0;
    g_census_f32 = 0;
    g_tier1_bytes = 0;
    g_tier1_count = 0;
    g_planned_model = NULL;
    g_plan_valid = 0;
}

static void release_at_exit(void) { release_impl(); }

static void drop_file_range_cache(int fd, uint64_t file_off, uint64_t bytes) {
#ifdef __linux__
    if (!g_fadv_dontneed || fd < 0 || bytes < 8192) return;
    /* Round inward to 4 KiB page boundaries so shared boundary pages with
     * an adjacent tensor (e.g. a routed expert) are never evicted. */
    const uint64_t off_up = (file_off + 4095ull) & ~4095ull;
    const uint64_t end_dn = (file_off + bytes) & ~4095ull;
    if (end_dn > off_up) {
        (void)posix_fadvise(fd, (off_t)off_up, (off_t)(end_dn - off_up),
                            POSIX_FADV_DONTNEED);
    }
#else
    (void)fd; (void)file_off; (void)bytes;
#endif
}

static void config(void) {
    if (g_config_done) return;
    g_config_done = 1;
    const char *s = getenv("HY4_STREAM_RESIDENT");
    g_enabled = (s && *s && atoi(s) != 0) ? 1 : 0;
    const char *p = getenv("HY4_RESIDENT_STATS");
    g_stats_print = (p && *p && atoi(p) != 0) ? 1 : 0;
    const char *v2 = getenv("HY4_RESIDENT_GUARD_V2");
    g_guard_v2 = (v2 && *v2 && atoi(v2) != 0) ? 1 : 0;
    const char *chatd = getenv("HY4_CHATD");
    const char *pers  = getenv("HY4_RESIDENT_PERSIST");
    if (pers && *pers) g_persist_across_sessions = (atoi(pers) != 0) ? 1 : 0;
    else               g_persist_across_sessions = (chatd && *chatd && atoi(chatd) != 0) ? 1 : 0;
    const char *fadv  = getenv("HY4_PINNED_FADV_DONTNEED");
    if (fadv && *fadv) g_fadv_dontneed = (atoi(fadv) != 0) ? 1 : 0;
    const char *rr    = getenv("HY4_RESIDENT_ROUTERS");
    if (rr && *rr)     g_resident_routers = (atoi(rr) != 0) ? 1 : 0;
    else               g_resident_routers = hy4_cuda_fused_qgemv_enabled() ? 1 : 0;

    double gib = kDefaultBudgetGib;
    const char *b = getenv("HY4_RESIDENT_GIB");
    if (b && *b) {
        double v = atof(b);
        if (v > 0.0) gib = v;
    }
    uint64_t bytes = (uint64_t)(gib * 1024.0 * 1024.0 * 1024.0);
    if (bytes > kMaxBudgetBytes) bytes = kMaxBudgetBytes;
    g_budget = bytes;

    /* Safety net for compute-sanitizer --leak-check full. Registered on
     * the FIRST plan, i.e. after the CUDA runtime's own atexit handler,
     * so LIFO ordering runs this one while the context is still alive. */
    atexit(release_at_exit);
}

/* Same eligibility arithmetic as hy4_fwd_upload_tensor() (the non-routed-dequant phase): a tensor
 * is uploaded as RAW + expanded on device only when a device kernel
 * exists AND its byte geometry matches the 256-element superblock.
 * Everything else falls back to host dequant + F32 upload. */
static void census_add(const hy4_gguf_tensor *t, std::vector<Candidate> &v,
                       bool router_prio = false) {
    if (!t || t->elements == 0) return;
    Candidate c;
    c.t = t;
    int device_ok = 0;
    if (g_layer_dequant && t->type != HY4_TENSOR_F32) {
        const int bb = hy4_cuda_dequant_block_bytes(t->type);
        device_ok = (bb > 0 && t->bytes > 0 &&
                     t->elements % HY4_CUDA_DEQUANT_QK_K == 0 &&
                     t->bytes == (t->elements / HY4_CUDA_DEQUANT_QK_K) *
                                 (uint64_t)bb);
    }
    c.want_raw = device_ok ? 1 : 0;
    c.h2d = device_ok ? t->bytes : (uint64_t)t->elements * sizeof(float);
    if (!device_ok && t->type != HY4_TENSOR_F32)
        c.tier = 1;  /* host-fallback: residency also removes CPU dequant */
    else if (router_prio && g_resident_routers)
        c.tier = 2;  /* MoE router + FFN HC/norm (~524 MiB total): enables cross-layer speculation */
    else if (device_ok)
        c.tier = 3;  /* compressed RAW */
    else
        c.tier = 4;  /* small F32 tensors, lowest priority */
    v.push_back(c);
}

static bool cand_less(const Candidate &a, const Candidate &b) {
    if (a.tier != b.tier) return a.tier < b.tier;
    if (a.h2d != b.h2d) return a.h2d > b.h2d;
    return (uintptr_t)a.t < (uintptr_t)b.t;  /* deterministic tie-break */
}

static void print_plan(void) {
    const double G = 1024.0 * 1024.0 * 1024.0;
    fprintf(stderr,
            "hy4: resident plan: budget=%.3f GiB census=%zu tensors "
            "h2d=%llu bytes (%.6f GiB / %.1f MiB) f32=%.6f GiB\n",
            (double)g_budget / G, g_census.size(),
            (unsigned long long)g_census_h2d, (double)g_census_h2d / G,
            (double)g_census_h2d / (1024.0 * 1024.0),
            (double)g_census_f32 / G);
    fprintf(stderr,
            "hy4: resident plan: admitted=%zu tensors %llu bytes (%.6f GiB, "
            "%.1f%% of H2D), tier1=%d tensors %.6f GiB\n",
            g_admitted.size(), (unsigned long long)g_plan_bytes,
            (double)g_plan_bytes / G,
            g_census_h2d ? 100.0 * (double)g_plan_bytes / (double)g_census_h2d : 0.0,
            g_tier1_count, (double)g_tier1_bytes / G);
}

/* printed once, when the last session closes. Note that the hit
 * RATE by tensor count is deliberately low (~4%): the static plan admits
 * the largest 78 of 1897 tensors, but those hold 30.8% of all H2D BYTES.
 * The byte figure is the one that predicts the wall-time win. */
static void print_stats(void) {
    if (g_report_done) return;
    g_report_done = 1;
    const double G = 1024.0 * 1024.0 * 1024.0;
    const uint64_t lookups = g_hits + g_misses;
    fprintf(stderr,
            "hy4: resident stats: lookups=%llu hits=%llu hit_rate=%.2f%% "
            "hit_bytes=%.3f GiB entries=%zu live=%.6f GiB "
            "plan=%.6f GiB budget=%.6f GiB\n",
            (unsigned long long)lookups, (unsigned long long)g_hits,
            lookups ? 100.0 * (double)g_hits / (double)lookups : 0.0,
            (double)g_hit_bytes / G, g_resident.size(),
            (double)g_resident_bytes / G, (double)g_plan_bytes / G,
            (double)g_budget / G);
}

#define RES_ADD(field) census_add(L->field, g_census)

}  /* namespace */

extern "C" int hy4_resident_enabled(void) {
    config();
    return g_enabled;
}

extern "C" void hy4_resident_plan(const void *model) {
    config();
    if (!g_enabled || !model) return;
    if (g_plan_valid && g_planned_model == model) return;  /* idempotent */

    /* fallback: parity harnesses never call configure_streaming_cache(),
     * so run the guard here with the DEFAULT 4 GiB expert cap. The generate
     * path calls it explicitly with the real cap first; the guard is
     * one-shot, so this is a no-op there. */
    if (!g_guard_done) hy4_resident_vram_guard(4ull * 1024 * 1024 * 1024);
    if (!g_enabled) return;

    g_layer_dequant = hy4_cuda_dequant_layer_upload_enabled();
    if (!g_layer_dequant) {
        fprintf(stderr, "hy4: resident: DISABLED - HY4_STREAM_LAYER_DEQUANT=1 "
                        "is required (the host-dequant path has a different "
                        "H2D census)\n");
        g_enabled = 0;
        return;
    }

    release_impl();
    const hy4_cpu_model *m = (const hy4_cpu_model *)model;
    for (uint32_t il = 0; il < m->n_layer; il++) {
        const hy4_cpu_layer *L = &m->layers[il];
        /* COMMON - same 18 fields, same order as hy4_fwd_upload_layer. */
        RES_ADD(attn_norm);      RES_ADD(attn_sinks);
        RES_ADD(wq_a);           RES_ADD(wq_a_norm);       RES_ADD(wq_b);
        RES_ADD(wkv_a_mqa);      RES_ADD(wkv_a_norm);
        RES_ADD(wk_b);           RES_ADD(wv_b);            RES_ADD(wo);
        RES_ADD(attn_gate);
        RES_ADD(hc_attn_fn);     RES_ADD(hc_attn_base);    RES_ADD(hc_attn_scale);
        census_add(L->hc_ffn_fn, g_census, !L->is_dense);
        census_add(L->hc_ffn_base, g_census, !L->is_dense);
        census_add(L->hc_ffn_scale, g_census, !L->is_dense);
        census_add(L->ffn_norm, g_census, !L->is_dense);
        /* DSA indexer: only "full" layers upload these five. */
        if (L->indexer_q_b) {
            RES_ADD(indexer_q_b);       RES_ADD(indexer_k);
            RES_ADD(indexer_k_norm_w);  RES_ADD(indexer_k_norm_b);
            RES_ADD(indexer_proj);
        }
        /* Dense FFN vs MoE shared-expert / router tensors. The three
         * ROUTED-expert tensors are intentionally NOT here. */
        if (L->is_dense) {
            RES_ADD(ffn_gate); RES_ADD(ffn_down); RES_ADD(ffn_up);
        } else {
            census_add(L->ffn_gate_inp, g_census, true);
            census_add(L->exp_probs_b,  g_census, true);
            RES_ADD(ffn_gate_shexp); RES_ADD(ffn_up_shexp);
            RES_ADD(ffn_down_shexp);
        }
    }
#undef RES_ADD

    for (const Candidate &c : g_census) {
        g_census_h2d += c.h2d;
        g_census_f32 += (uint64_t)c.t->elements * sizeof(float);
        if (c.tier == 1) { g_tier1_bytes += c.h2d; g_tier1_count++; }
    }

    std::vector<Candidate> ranked = g_census;
    std::sort(ranked.begin(), ranked.end(), cand_less);

    uint64_t used = 0;
    for (const Candidate &c : ranked) {
        if (used + c.h2d > g_budget) continue;
        g_admitted.insert((const void *)c.t);
        used += c.h2d;
    }
    g_plan_bytes = used;
    g_planned_model = model;
    g_plan_valid = 1;

    if (g_stats_print) {
        print_plan();
        (void)hy4_resident_selftest();
    }
}

extern "C" void hy4_resident_session_enter(const void *model) {
    config();
    hy4_resident_plan(model);
    g_sessions++;
}

extern "C" void hy4_resident_session_leave(void) {
    if (g_sessions > 0) g_sessions--;
    if (g_sessions == 0 && !g_persist_across_sessions) {
        if (g_stats_print) print_stats();
        hy4_resident_release();
    }
}

extern "C" int hy4_resident_persists(void) {
    config();
    return g_persist_across_sessions;
}

extern "C" int hy4_resident_global_lookup(const void *tensor, int want_raw,
                                          void **dev_out) {
    config();
    if (!g_enabled || !g_persist_across_sessions || !tensor) return 0;
    auto it = g_global_resident.find(tensor);
    if (it != g_global_resident.end() && it->second.want_raw == want_raw) {
        if (dev_out) *dev_out = it->second.dev;
        return 1;
    }
    return 0;
}

extern "C" int hy4_resident_global_admit(const void *tensor, int want_raw,
                                         void *dev, uint64_t bytes) {
    config();
    if (!g_enabled || !g_persist_across_sessions || !tensor || !dev || !bytes) return 0;
    if (g_global_resident.count(tensor)) return 0;
    Entry e;
    e.dev = dev;
    e.want_raw = want_raw;
    e.bytes = bytes;
    g_global_resident[tensor] = e;
    return 1;
}

extern "C" void hy4_tensor_drop_page_cache(const void *model, const void *tensor) {
    config();
    if (!g_fadv_dontneed || !model || !tensor) return;
    const hy4_cpu_model *m = (const hy4_cpu_model *)model;
    const hy4_gguf_tensor *t = (const hy4_gguf_tensor *)tensor;
    int fd = -1;
    uint64_t foff = 0;
    hy4_gguf_tensor_file_location(&m->gguf, t, &fd, &foff);
    drop_file_range_cache(fd, foff, t->bytes);
}

extern "C" int hy4_resident_lookup(const void *tensor, int want_raw,
                                   void **dev_out) {
    if (!g_enabled || !g_plan_valid || !tensor) return 0;
    auto it = g_resident.find(tensor);
    if (it != g_resident.end() && it->second.want_raw == want_raw) {
        if (dev_out) *dev_out = it->second.dev;
        g_hits++;
        g_hit_bytes += it->second.bytes;
        return 1;
    }
    g_misses++;
    return 0;
}

extern "C" int hy4_resident_should_keep(const void *tensor) {
    if (!g_enabled || !g_plan_valid || !tensor) return 0;
    if (!g_admitted.count(tensor)) return 0;
    return g_resident.count(tensor) ? 0 : 1;
}

/* Non-counting peek (used by the layer prefetcher; must not skew stats). */
extern "C" int hy4_resident_is_resident(const void *tensor) {
    if (!g_enabled || !g_plan_valid || !tensor) return 0;
    return g_resident.count(tensor) ? 1 : 0;
}

extern "C" int hy4_resident_vram_guard(uint64_t expert_cache_cap_bytes) {
    config();
    if (!g_enabled) return 0;
    if (g_guard_done) return 0;   /* the explicit call already ran */
    g_guard_done = 1;

    size_t free_now = 0, total = 0;
    if (cudaMemGetInfo(&free_now, &total) != cudaSuccess || total == 0) {
        fprintf(stderr, "hy4: resident VRAM guard: cudaMemGetInfo failed - "
                        "DISABLING residency (fail-closed)\n");
        g_enabled = 0;
        return 1;
    }

    /* with the default-OFF switch this is exactly kBaselinePeakMiB,
     * so the guard's decisions AND its diagnostic text are the budget-sweep phase build. */
    const int64_t base_peak  = hy4_cuda_fused_qgemv_enabled() ? kFusedQgemvPeakMiB : kBaselinePeakMiB;
    const int64_t baseline   = base_peak +
                               (g_guard_v2 ? kMultiStepDeltaMiB : 0);
    const char   *v2_tag     = g_guard_v2 ? " guard=v2" : "";
    const int64_t total_mib  = (int64_t)(total / kMiB);
    const int64_t free_mib   = (int64_t)(free_now / kMiB);
    const int64_t expert_mib = (int64_t)(expert_cache_cap_bytes / kMiB);
    const int64_t delta      = expert_mib - kBaselineExpertCapMiB;
    int64_t       budget_mib = (int64_t)(g_budget / kMiB);
    const int64_t limit      = total_mib - kHeadroomMiB;
    const int64_t peak       = baseline + delta + budget_mib;

    fprintf(stderr,
            "hy4: resident VRAM guard: total=%lld MiB free=%lld MiB "
            "baseline=%lld MiB expert_cap=%lld MiB (delta=%+lld) "
            "resident=%lld MiB -> peak~=%lld MiB limit=%lld MiB%s\n",
            (long long)total_mib, (long long)free_mib,
            (long long)baseline, (long long)expert_mib,
            (long long)delta, (long long)budget_mib,
            (long long)peak, (long long)limit, v2_tag);

    if (peak <= limit) return 0;
    const int64_t allowed = limit - baseline - delta;
    if (allowed <= 0) {
        fprintf(stderr, "hy4: resident VRAM guard: no room for ANY resident "
                        "bytes - DISABLING residency\n");
        g_enabled = 0;
        return 1;
    }
    fprintf(stderr,
            "hy4: resident VRAM guard: clamping HY4_RESIDENT_GIB %.3f -> "
            "%.3f GiB to keep %lld MiB headroom\n",
            (double)budget_mib / 1024.0, (double)allowed / 1024.0,
            (long long)kHeadroomMiB);
    g_budget = (uint64_t)allowed * kMiB;
    g_plan_valid = 0;   /* force a replan under the clamped budget */
    return 0;
}

extern "C" int hy4_resident_admit(const void *tensor, int want_raw,
                                  void *dev, uint64_t bytes) {
    if (!g_enabled || !g_plan_valid || !tensor || !dev || bytes == 0) return 0;
    if (!g_admitted.count(tensor)) return 0;      /* outside the static set */
    if (g_resident.count(tensor)) return 0;       /* already retained */
    if (g_resident_bytes + bytes > g_budget) return 0;
    Entry e;
    e.dev = dev;
    e.want_raw = want_raw;
    e.bytes = bytes;
    g_resident[tensor] = e;   /* caller MUST have detached dev from its arena */
    g_resident_bytes += bytes;
    return 1;
}

extern "C" void hy4_resident_release(void) {
    config();
    release_impl();
}

extern "C" void hy4_resident_stats(uint64_t *hits, uint64_t *misses,
                                   uint64_t *resident_bytes) {
    if (hits) *hits = g_hits;
    if (misses) *misses = g_misses;
    if (resident_bytes) *resident_bytes = g_resident_bytes;
}

extern "C" int hy4_resident_selftest(void) {
    int rc = 0;
    const char *tag = "hy4: resident selftest:";

    /* 1. no duplicate tensor identities in the census. */
    std::unordered_set<const void *> seen;
    for (const Candidate &c : g_census) {
        if (!seen.insert((const void *)c.t).second) {
            fprintf(stderr, "%s FAIL duplicate census tensor %p\n", tag,
                    (const void *)c.t);
            rc = 1;
            break;
        }
    }

    /* 2. plan respects the byte budget. */
    if (g_plan_bytes > g_budget) {
        fprintf(stderr, "%s FAIL plan %.3f GiB exceeds budget %.3f GiB\n",
                tag, (double)g_plan_bytes / (1 << 30),
                (double)g_budget / (1 << 30));
        rc = 1;
    }

    /* 3. every admitted tensor is in the census. */
    for (const void *p : g_admitted) {
        if (!seen.count(p)) {
            fprintf(stderr, "%s FAIL admitted tensor %p not in census\n", tag, p);
            rc = 1;
            break;
        }
    }

    /* 4. TIER 1 is complete whenever the budget can hold it (the 1.266 GiB
     *    Q6_K cliff from the residency phase plan). */
    if (g_budget >= g_tier1_bytes) {
        int got = 0;
        for (const Candidate &c : g_census)
            if (c.tier == 1 && g_admitted.count((const void *)c.t)) got++;
        if (got != g_tier1_count) {
            fprintf(stderr, "%s FAIL tier1 admitted %d/%d\n", tag,
                    got, g_tier1_count);
            rc = 1;
        }
    }

    /* 5. want_raw agrees with the resident form of every live entry. */
    for (const auto &kv : g_resident) {
        bool found = false;
        for (const Candidate &c : g_census) {
            if ((const void *)c.t == kv.first) {
                found = true;
                if (c.want_raw != kv.second.want_raw) {
                    fprintf(stderr, "%s FAIL want_raw mismatch for %p\n",
                            tag, kv.first);
                    rc = 1;
                }
                break;
            }
        }
        if (!found) {
            fprintf(stderr, "%s FAIL resident entry %p not in census\n",
                    tag, kv.first);
            rc = 1;
        }
    }

    if (rc == 0)
        fprintf(stderr,
                "%s ALL PASS (census=%zu unique, admitted=%zu <= budget, "
                "tier1=%d, forms consistent)\n",
                tag, g_census.size(), g_admitted.size(), g_tier1_count);
    return rc;
}

/* =====================================================================
 * Pinned HOST mirror of non-routed layer weights (HY4_PINNED_WEIGHTS=1).
 * See hy4_cuda_resident.h. Chunked bump allocator over cudaMallocHost:
 * few, large page-locked allocations (pinning is the slow part), one
 * memcpy per tensor on its first visit, then a hash lookup per upload.
 * Buffers live until process exit (the OS reclaims them); no CUDA call
 * is made at atexit, so context-teardown order cannot bite.
 * ===================================================================== */
namespace {

const uint64_t kPinChunkBytes = 512ull * 1024 * 1024;
const uint64_t kPinAlign = 256;

int      g_pin_config_done = 0;
int      g_pin_enabled = 0;
int      g_pin_failed = 0;          /* a cudaMallocHost failed: stop trying */
uint64_t g_pin_budget = 0;
uint64_t g_pin_used = 0;            /* bytes handed out (incl. padding) */
uint64_t g_pin_reserved = 0;        /* bytes pinned via cudaMallocHost */
uint64_t g_pin_tensors = 0, g_pin_hits = 0, g_pin_bypass = 0;
double   g_pin_fill_s = 0.0;        /* host wall spent pinning + copying */
uint8_t *g_pin_chunk = NULL;
uint64_t g_pin_chunk_off = 0, g_pin_chunk_cap = 0;
std::unordered_map<const void *, const void *> g_pin_map;
std::vector<void *> g_pin_blocks;   /* every cudaMallocHost, for release */

double pin_now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

void pin_config(void) {
    if (g_pin_config_done) return;
    g_pin_config_done = 1;
    const char *s = getenv("HY4_PINNED_WEIGHTS");
    g_pin_enabled = (s && *s && atoi(s) != 0) ? 1 : 0;
    double gib = 24.0;
    const char *b = getenv("HY4_PINNED_WEIGHTS_GIB");
    if (b && *b && atof(b) > 0.0) gib = atof(b);
    g_pin_budget = (uint64_t)(gib * 1024.0 * 1024.0 * 1024.0);
    if (g_pin_enabled)
        fprintf(stderr, "hy4: pinned weights: enabled budget=%.1f GiB chunk=%llu MiB\n",
                gib, (unsigned long long)(kPinChunkBytes / kMiB));
}

/* Returns `bytes` of page-locked memory, or NULL (budget / failure). */
uint8_t *pin_take(uint64_t bytes) {
    const uint64_t need = (bytes + kPinAlign - 1) / kPinAlign * kPinAlign;
    if (g_pin_failed || g_pin_used + need > g_pin_budget) return NULL;
    static int atexit_done = 0;
    if (!atexit_done) { atexit_done = 1; atexit(hy4_pinned_release); }
    if (need > kPinChunkBytes) {           /* large tensor: its own block */
        void *p = NULL;
        if (cudaMallocHost(&p, (size_t)need) != cudaSuccess) {
            cudaGetLastError();
            g_pin_failed = 1;
            fprintf(stderr, "hy4: pinned weights: cudaMallocHost(%llu) failed, "
                            "falling back to pageable uploads\n",
                    (unsigned long long)need);
            return NULL;
        }
        g_pin_reserved += need;
        g_pin_blocks.push_back(p);
        g_pin_used += need;
        return (uint8_t *)p;
    }
    if (!g_pin_chunk || g_pin_chunk_off + need > g_pin_chunk_cap) {
        uint64_t cap = kPinChunkBytes;
        if (g_pin_reserved + cap > g_pin_budget) cap = g_pin_budget - g_pin_reserved;
        if (cap < need) return NULL;
        void *p = NULL;
        if (cudaMallocHost(&p, (size_t)cap) != cudaSuccess) {
            cudaGetLastError();
            g_pin_failed = 1;
            fprintf(stderr, "hy4: pinned weights: cudaMallocHost(%llu) failed, "
                            "falling back to pageable uploads\n",
                    (unsigned long long)cap);
            return NULL;
        }
        g_pin_reserved += cap;
        g_pin_blocks.push_back(p);
        g_pin_chunk = (uint8_t *)p;
        g_pin_chunk_off = 0;
        g_pin_chunk_cap = cap;
    }
    uint8_t *r = g_pin_chunk + g_pin_chunk_off;
    g_pin_chunk_off += need;
    g_pin_used += need;
    return r;
}

}  /* namespace */

extern "C" int hy4_pinned_enabled(void) {
    pin_config();
    return g_pin_enabled;
}

extern "C" const void *hy4_pinned_mirror(const void *key, const void *src,
                                         uint64_t bytes) {
    return hy4_pinned_mirror_tensor(NULL, key, src, bytes);
}

extern "C" const void *hy4_pinned_mirror_tensor(const void *model,
                                                const void *tensor,
                                                const void *src,
                                                uint64_t bytes) {
    config();
    pin_config();
    if (!g_pin_enabled || !tensor || !src || bytes == 0) return src;
    auto it = g_pin_map.find(tensor);
    if (it != g_pin_map.end()) {
        g_pin_hits++;
        return it->second;
    }
    const double t0 = pin_now();
    uint8_t *dst = pin_take(bytes);
    if (!dst) {
        g_pin_bypass++;
        return src;
    }
    memcpy(dst, src, (size_t)bytes);
    if (model) hy4_tensor_drop_page_cache(model, tensor);
    g_pin_fill_s += pin_now() - t0;
    g_pin_map.emplace(tensor, (const void *)dst);
    g_pin_tensors++;
    return dst;
}

/* Frees every pinned block. NOT called when a session closes: the chat
 * daemon closes its session after every request and must keep the ~15 GiB
 * mirror across turns. Registered with atexit on the first pinned
 * allocation; that runs before the CUDA runtime's own teardown (LIFO), so
 * compute-sanitizer --leak-check sees no leak. */
extern "C" void hy4_pinned_release(void) {
    for (void *p : g_pin_blocks) cudaFreeHost(p);
    g_pin_blocks.clear();
    g_pin_map.clear();
    g_pin_chunk = NULL;
    g_pin_chunk_off = g_pin_chunk_cap = 0;
    g_pin_used = g_pin_reserved = 0;
}

extern "C" void hy4_pinned_stats_print(const char *label) {
    pin_config();
    if (!g_pin_enabled) return;
    const double G = 1024.0 * 1024.0 * 1024.0;
    fprintf(stderr,
            "hy4: pinned weights [%s]: tensors=%llu used=%.3f GiB reserved=%.3f GiB "
            "hits=%llu bypass=%llu fill_wall=%.2fs failed=%d\n",
            label ? label : "-", (unsigned long long)g_pin_tensors,
            (double)g_pin_used / G, (double)g_pin_reserved / G,
            (unsigned long long)g_pin_hits, (unsigned long long)g_pin_bypass,
            g_pin_fill_s, g_pin_failed);
    fflush(stderr);
}

/* =====================================================================
 * Device block cache for hy4_fwd_arena (HY4_DEVPOOL=1). See header.
 * Size classes: 256 B granularity up to 1 MiB, 64 KiB granularity above,
 * so the identical per-layer requests of successive decode steps hit
 * exactly. Main thread in practice; a mutex keeps it safe regardless.
 * ===================================================================== */
#include <mutex>

namespace {

int      g_dp_config_done = 0;
int      g_dp_enabled = 0;
/* Largest block size cached on free (default 384 MiB, overridden by
 * HY4_DEVPOOL_MAX_CLASS_MIB; 0 = unlimited, old behaviour). In the
 * official Hy4 GGUF, layer 0's dense FFN expands into 3 x 432 MiB F32
 * buffers once per token; parking 1.27 GiB of single-layer blocks in
 * g_dp_free pushes the T4 over VRAM when layers 1..77 allocate their
 * ~1.66 GiB working set, triggering TWO full-pool OOM trims (device
 * sync + ~2,800 fresh cudaMallocs) on EVERY token. Skipping the cache
 * for >384 MiB blocks keeps the 77 MoE layers' hot pool intact. */
uint64_t g_dp_max_cache_bytes = 384ull * 1024 * 1024;
std::mutex g_dp_mu;
std::unordered_map<uint64_t, std::vector<void *>> g_dp_free;   /* class -> blocks */
std::unordered_map<void *, uint64_t> g_dp_out;                   /* live ptr -> class */
uint64_t g_dp_cached_bytes = 0, g_dp_live_bytes = 0, g_dp_total_bytes = 0;
uint64_t g_dp_peak_total = 0;
uint64_t g_dp_hits = 0, g_dp_mallocs = 0, g_dp_frees = 0, g_dp_trims = 0;
uint64_t g_dp_bypass_frees = 0;

void dp_config(void) {
    if (g_dp_config_done) return;
    g_dp_config_done = 1;
    const char *s = getenv("HY4_DEVPOOL");
    g_dp_enabled = (s && *s && atoi(s) != 0) ? 1 : 0;
    const char *mc = getenv("HY4_DEVPOOL_MAX_CLASS_MIB");
    if (mc && *mc) {
        long long v = atoll(mc);
        g_dp_max_cache_bytes = v > 0 ? (uint64_t)v * kMiB : 0;
    }
    if (g_dp_enabled)
        fprintf(stderr, "hy4: devpool: enabled (max_cache=%llu MiB)\n",
                (unsigned long long)(g_dp_max_cache_bytes / kMiB));
}

uint64_t dp_class(uint64_t bytes) {
    if (bytes == 0) bytes = 1;
    const uint64_t g = bytes <= (1ull << 20) ? 256ull : (64ull << 10);
    return (bytes + g - 1) / g * g;
}

/* Caller holds g_dp_mu. Free cached blocks largest-class-first until
 * at least `need` bytes are released (or everything if need == 0). */
void dp_evict_locked(uint64_t need) {
    if (need == 0) {
        for (auto &kv : g_dp_free)
            for (void *p : kv.second) cudaFree(p);
        g_dp_total_bytes -= g_dp_cached_bytes;
        g_dp_free.clear();
        g_dp_cached_bytes = 0;
        g_dp_trims++;
        return;
    }
    std::vector<uint64_t> classes;
    classes.reserve(g_dp_free.size());
    for (const auto &kv : g_dp_free)
        if (!kv.second.empty()) classes.push_back(kv.first);
    std::sort(classes.begin(), classes.end(), std::greater<uint64_t>());
    uint64_t freed = 0;
    for (uint64_t c : classes) {
        auto it = g_dp_free.find(c);
        if (it == g_dp_free.end()) continue;
        while (!it->second.empty() && freed < need) {
            cudaFree(it->second.back());
            it->second.pop_back();
            g_dp_cached_bytes -= c;
            g_dp_total_bytes -= c;
            freed += c;
        }
        if (it->second.empty()) g_dp_free.erase(it);
        if (freed >= need) break;
    }
    g_dp_trims++;
}

void dp_trim_locked(void) { dp_evict_locked(0); }

}  /* namespace */

extern "C" int hy4_devpool_enabled(void) {
    dp_config();
    return g_dp_enabled;
}

extern "C" void *hy4_devpool_alloc(uint64_t bytes) {
    dp_config();
    void *dev = NULL;
    if (!g_dp_enabled) {
        return cudaMalloc(&dev, (size_t)bytes) == cudaSuccess ? dev : NULL;
    }
    const uint64_t cls = dp_class(bytes);
    std::lock_guard<std::mutex> lk(g_dp_mu);
    auto it = g_dp_free.find(cls);
    if (it != g_dp_free.end() && !it->second.empty()) {
        dev = it->second.back();
        it->second.pop_back();
        g_dp_cached_bytes -= cls;
        g_dp_hits++;
    } else {
        if (cudaMalloc(&dev, (size_t)cls) != cudaSuccess) {
            cudaGetLastError();
            /* Evict largest cached blocks first to fit `cls`; if still
             * short, fall back to a full trim. */
            if (g_dp_cached_bytes > 0) {
                dp_evict_locked(cls);
                dev = NULL;
                if (cudaMalloc(&dev, (size_t)cls) != cudaSuccess) {
                    cudaGetLastError();
                    if (g_dp_cached_bytes > 0) dp_trim_locked();
                    dev = NULL;
                    if (cudaMalloc(&dev, (size_t)cls) != cudaSuccess) {
                        cudaGetLastError();
                        return NULL;
                    }
                }
            } else {
                return NULL;
            }
        }
        g_dp_mallocs++;
        g_dp_total_bytes += cls;
        if (g_dp_total_bytes > g_dp_peak_total) g_dp_peak_total = g_dp_total_bytes;
    }
    g_dp_out[dev] = cls;
    g_dp_live_bytes += cls;
    return dev;
}

extern "C" void hy4_devpool_free(void *dev) {
    if (!dev) return;
    dp_config();
    if (!g_dp_enabled) { cudaFree(dev); return; }
    std::lock_guard<std::mutex> lk(g_dp_mu);
    auto it = g_dp_out.find(dev);
    if (it == g_dp_out.end()) { cudaFree(dev); return; }   /* not ours */
    const uint64_t cls = it->second;
    g_dp_out.erase(it);
    g_dp_live_bytes -= cls;
    if (g_dp_max_cache_bytes && cls > g_dp_max_cache_bytes) {
        /* Huge single-layer block (e.g. layer 0 dense FFN 432 MiB F32):
         * release immediately instead of letting it sit idle and force
         * an OOM trim across all 77 MoE layers' hot pool. */
        cudaFree(dev);
        g_dp_total_bytes -= cls;
        g_dp_bypass_frees++;
        g_dp_frees++;
        return;
    }
    g_dp_free[cls].push_back(dev);
    g_dp_cached_bytes += cls;
    g_dp_frees++;
}

extern "C" void hy4_devpool_forget(void *dev) {
    if (!dev) return;
    dp_config();
    if (!g_dp_enabled) return;
    std::lock_guard<std::mutex> lk(g_dp_mu);
    auto it = g_dp_out.find(dev);
    if (it == g_dp_out.end()) return;
    g_dp_live_bytes -= it->second;
    g_dp_total_bytes -= it->second;   /* now owned (and freed) elsewhere */
    g_dp_out.erase(it);
}

extern "C" void hy4_devpool_trim(void) {
    dp_config();
    if (!g_dp_enabled) return;
    std::lock_guard<std::mutex> lk(g_dp_mu);
    dp_trim_locked();
}

extern "C" void hy4_devpool_stats_print(const char *label) {
    dp_config();
    if (!g_dp_enabled) return;
    std::lock_guard<std::mutex> lk(g_dp_mu);
    const double G = 1024.0 * 1024.0 * 1024.0;
    fprintf(stderr,
            "hy4: devpool [%s]: hits=%llu mallocs=%llu frees=%llu trims=%llu "
            "bypass=%llu live=%.3f GiB cached=%.3f GiB total=%.3f GiB peak_total=%.3f GiB classes=%zu\n",
            label ? label : "-", (unsigned long long)g_dp_hits,
            (unsigned long long)g_dp_mallocs, (unsigned long long)g_dp_frees,
            (unsigned long long)g_dp_trims, (unsigned long long)g_dp_bypass_frees,
            (double)g_dp_live_bytes / G,
            (double)g_dp_cached_bytes / G, (double)g_dp_total_bytes / G,
            (double)g_dp_peak_total / G, g_dp_free.size());
    fflush(stderr);
}

/* =====================================================================
 * Next-layer async weight prefetch (HY4_LAYER_PREFETCH=1). See header.
 * ===================================================================== */
namespace {

struct PfEntry {
    void       *dev;
    uint64_t    bytes;
    cudaEvent_t done;
};

int  g_pf_config_done = 0;
int  g_pf_enabled = 0;
cudaStream_t g_pf_stream = NULL;
cudaEvent_t  g_pf_fence_ev = NULL;
std::unordered_map<const void *, PfEntry> g_pf;
uint64_t g_pf_begun = 0, g_pf_taken = 0, g_pf_dropped = 0, g_pf_failed = 0;
uint64_t g_pf_bytes = 0;

void pf_config(void) {
    if (g_pf_config_done) return;
    g_pf_config_done = 1;
    const char *s = getenv("HY4_LAYER_PREFETCH");
    g_pf_enabled = (s && *s && atoi(s) != 0) ? 1 : 0;
    if (g_pf_enabled) fprintf(stderr, "hy4: layer prefetch: enabled\n");
}

}  /* namespace */

extern "C" int hy4_prefetch_enabled(void) {
    pf_config();
    return g_pf_enabled;
}

/* Order every subsequent prefetch copy after ALL work already enqueued on
 * stream 0. Required because prefetch targets come from the devpool, whose
 * blocks are recycled as soon as the host frees them - stream-0 kernels
 * queued earlier may still be reading such a block. One event per layer. */
extern "C" void hy4_prefetch_fence(void) {
    pf_config();
    if (!g_pf_enabled) return;
    if (!g_pf_stream &&
        cudaStreamCreateWithFlags(&g_pf_stream, cudaStreamNonBlocking) != cudaSuccess) {
        cudaGetLastError();
        g_pf_enabled = 0;
        return;
    }
    if (!g_pf_fence_ev &&
        cudaEventCreateWithFlags(&g_pf_fence_ev, cudaEventDisableTiming) != cudaSuccess) {
        cudaGetLastError();
        g_pf_enabled = 0;
        return;
    }
    if (cudaEventRecord(g_pf_fence_ev, 0) != cudaSuccess ||
        cudaStreamWaitEvent(g_pf_stream, g_pf_fence_ev, 0) != cudaSuccess) {
        cudaGetLastError();
        g_pf_enabled = 0;   /* fail closed: no unordered prefetch ever */
    }
}

extern "C" int hy4_prefetch_begin(const void *key, const void *src, uint64_t bytes) {
    pf_config();
    if (!g_pf_enabled || !key || !src || !bytes) return 0;
    if (g_pf.count(key)) return 0;
    if (!g_pf_stream &&
        cudaStreamCreateWithFlags(&g_pf_stream, cudaStreamNonBlocking) != cudaSuccess) {
        cudaGetLastError();
        g_pf_enabled = 0;
        return 0;
    }
    void *dev = hy4_devpool_alloc(bytes);
    if (!dev) { g_pf_failed++; return 0; }
    PfEntry e;
    e.dev = dev;
    e.bytes = bytes;
    e.done = NULL;
    if (cudaEventCreateWithFlags(&e.done, cudaEventDisableTiming) != cudaSuccess ||
        cudaMemcpyAsync(dev, src, (size_t)bytes, cudaMemcpyHostToDevice, g_pf_stream) != cudaSuccess ||
        cudaEventRecord(e.done, g_pf_stream) != cudaSuccess) {
        cudaGetLastError();
        if (e.done) { cudaStreamSynchronize(g_pf_stream); cudaEventDestroy(e.done); }
        hy4_devpool_free(dev);
        g_pf_failed++;
        return 0;
    }
    g_pf.emplace(key, e);
    g_pf_begun++;
    g_pf_bytes += bytes;
    return 1;
}

extern "C" void *hy4_prefetch_take(const void *key, uint64_t bytes) {
    if (!g_pf_enabled || !key) return NULL;
    auto it = g_pf.find(key);
    if (it == g_pf.end()) return NULL;
    PfEntry e = it->second;
    g_pf.erase(it);
    if (e.bytes != bytes || cudaStreamWaitEvent(0, e.done, 0) != cudaSuccess) {
        cudaGetLastError();
        cudaEventSynchronize(e.done);
        cudaEventDestroy(e.done);
        hy4_devpool_free(e.dev);
        g_pf_dropped++;
        return NULL;
    }
    cudaEventDestroy(e.done);   /* deferred by the driver until it completes */
    g_pf_taken++;
    return e.dev;
}

extern "C" void hy4_prefetch_drop_all(void) {
    if (g_pf.empty()) return;
    if (g_pf_stream) cudaStreamSynchronize(g_pf_stream);
    for (auto &kv : g_pf) {
        cudaEventDestroy(kv.second.done);
        hy4_devpool_free(kv.second.dev);
        g_pf_dropped++;
    }
    g_pf.clear();
}

extern "C" void hy4_prefetch_release(void) {
    hy4_prefetch_drop_all();
    if (g_pf_fence_ev) { cudaEventDestroy(g_pf_fence_ev); g_pf_fence_ev = NULL; }
    if (g_pf_stream)   { cudaStreamDestroy(g_pf_stream);  g_pf_stream = NULL; }
}

extern "C" void hy4_prefetch_stats_print(const char *label) {
    pf_config();
    if (!g_pf_enabled) return;
    fprintf(stderr,
            "hy4: layer prefetch [%s]: begun=%llu taken=%llu dropped=%llu failed=%llu "
            "bytes=%.3f GiB pending=%zu\n",
            label ? label : "-", (unsigned long long)g_pf_begun,
            (unsigned long long)g_pf_taken, (unsigned long long)g_pf_dropped,
            (unsigned long long)g_pf_failed, (double)g_pf_bytes / (1024.0 * 1024.0 * 1024.0),
            g_pf.size());
    fflush(stderr);
}

/* =====================================================================
 * Parallel non-routed weight warmup (HY4_WARMUP_NONROUTED=1).
 * Pre-populates persistent GPU residency + pinned host mirror via
 * multi-threaded pread() and drops duplicate GGUF page-cache pages.
 * ===================================================================== */
namespace {

int warm_pread_full(int fd, uint8_t *dst, uint64_t bytes, uint64_t off) {
    uint64_t done = 0;
    while (done < bytes) {
        const size_t chunk = (bytes - done) > (1ull << 30) ? (1u << 30) : (size_t)(bytes - done);
        ssize_t got = pread(fd, dst + done, chunk, (off_t)(off + done));
        if (got < 0) {
            if (errno == EINTR) continue;
            return 0;
        }
        if (got == 0) return 0;
        done += (uint64_t)got;
    }
    return 1;
}

/* -1 = host-fallback, 0 = F32, 1 = compressed raw device-dequant */
int warm_tensor_mode(const hy4_gguf_tensor *t, int layer_dequant) {
    if (!t || t->elements == 0) return -1;
    if (t->type == HY4_TENSOR_F32) return 0;
    if (!layer_dequant) return -1;
    const int bb = hy4_cuda_dequant_block_bytes(t->type);
    if (bb > 0 && t->bytes > 0 &&
        t->elements % HY4_CUDA_DEQUANT_QK_K == 0 &&
        t->bytes == (t->elements / HY4_CUDA_DEQUANT_QK_K) * (uint64_t)bb) {
        return 1;
    }
    return -1;
}

struct WarmPinJob {
    const hy4_gguf_tensor *t;
    int      fd;
    uint64_t off;
    uint64_t bytes;
    uint8_t *dst;
    int      ok;
};

struct WarmGpuJob {
    const hy4_gguf_tensor *t;
    int      fd;
    uint64_t off;
    uint64_t bytes;
    int      want_raw;
    int      is_global;
};

}  /* namespace */

extern "C" void hy4_nonrouted_warmup(const void *model) {
    const char *w = getenv("HY4_WARMUP_NONROUTED");
    if (!w || !*w || atoi(w) == 0 || !model) return;

    config();
    pin_config();
    const hy4_cpu_model *m = (const hy4_cpu_model *)model;
    const int layer_dequant = hy4_cuda_dequant_layer_upload_enabled();
    if (g_enabled) hy4_resident_plan(model);

    const double t0 = pin_now();
    uint32_t n_threads = 16;
    const char *th_env = getenv("HY4_STREAM_THREADS");
    if (th_env && *th_env && atoi(th_env) > 0) {
        int v = atoi(th_env);
        n_threads = (uint32_t)(v > 32 ? 32 : v);
    }

    /* Collect every non-routed per-layer tensor in upload order. */
    std::vector<const hy4_gguf_tensor *> all_layers;
    all_layers.reserve((size_t)m->n_layer * 28);
    for (uint32_t il = 0; il < m->n_layer; il++) {
        const hy4_cpu_layer *L = &m->layers[il];
        const hy4_gguf_tensor *common[] = {
            L->attn_norm, L->attn_sinks, L->wq_a, L->wq_a_norm, L->wq_b,
            L->wkv_a_mqa, L->wkv_a_norm, L->wk_b, L->wv_b, L->wo, L->attn_gate,
            L->hc_attn_fn, L->hc_attn_base, L->hc_attn_scale,
            L->hc_ffn_fn, L->hc_ffn_base, L->hc_ffn_scale, L->ffn_norm
        };
        for (const hy4_gguf_tensor *t : common) if (t) all_layers.push_back(t);
        if (L->indexer_q_b) {
            const hy4_gguf_tensor *idx[] = {
                L->indexer_q_b, L->indexer_k, L->indexer_k_norm_w,
                L->indexer_k_norm_b, L->indexer_proj
            };
            for (const hy4_gguf_tensor *t : idx) if (t) all_layers.push_back(t);
        }
        if (L->is_dense) {
            if (L->ffn_gate) all_layers.push_back(L->ffn_gate);
            if (L->ffn_down) all_layers.push_back(L->ffn_down);
            if (L->ffn_up)   all_layers.push_back(L->ffn_up);
        } else {
            if (L->ffn_gate_inp)   all_layers.push_back(L->ffn_gate_inp);
            if (L->exp_probs_b)    all_layers.push_back(L->exp_probs_b);
            if (L->ffn_gate_shexp) all_layers.push_back(L->ffn_gate_shexp);
            if (L->ffn_up_shexp)   all_layers.push_back(L->ffn_up_shexp);
            if (L->ffn_down_shexp) all_layers.push_back(L->ffn_down_shexp);
        }
    }

    std::vector<WarmPinJob> pin_jobs;
    std::vector<WarmGpuJob> gpu_jobs;
    uint64_t pin_bytes_sum = 0, res_bytes_sum = 0, glob_bytes_sum = 0;

    for (const hy4_gguf_tensor *t : all_layers) {
        const int mode = warm_tensor_mode(t, layer_dequant);
        if (mode < 0) continue;
        const uint64_t bytes = (mode == 0) ? (uint64_t)t->elements * sizeof(float) : t->bytes;
        int fd = -1; uint64_t foff = 0;
        hy4_gguf_tensor_file_location(&m->gguf, t, &fd, &foff);
        if (fd < 0 || !bytes) continue;

        if (g_enabled && g_persist_across_sessions && g_plan_valid &&
            g_admitted.count((const void *)t)) {
            if (!g_resident.count((const void *)t)) {
                gpu_jobs.push_back(WarmGpuJob{t, fd, foff, bytes, mode, 0});
            }
            continue;
        }
        if (g_pin_enabled && !g_pin_map.count((const void *)t)) {
            uint8_t *dst = pin_take(bytes);
            if (dst) {
                g_pin_map.emplace((const void *)t, (const void *)dst);
                g_pin_tensors++;
                pin_jobs.push_back(WarmPinJob{t, fd, foff, bytes, dst, 0});
                pin_bytes_sum += bytes;
            }
        }
    }

    /* Global output.weight: admit to cross-session global residency when
     * fused QGEMV + device dequant can consume its raw bytes directly. */
    if (g_enabled && g_persist_across_sessions && m->output_tensor &&
        !g_global_resident.count((const void *)m->output_tensor)) {
        const int mode = warm_tensor_mode(m->output_tensor, layer_dequant);
        const int fused = (mode == 1) && hy4_cuda_fused_qgemv_enabled() &&
                          hy4_cuda_dequant_gemv_supported(m->output_tensor->type, m->n_embd);
        if (mode == 0 || fused) {
            const uint64_t bytes = (mode == 0)
                ? (uint64_t)m->output_tensor->elements * sizeof(float)
                : m->output_tensor->bytes;
            int fd = -1; uint64_t foff = 0;
            hy4_gguf_tensor_file_location(&m->gguf, m->output_tensor, &fd, &foff);
            if (fd >= 0 && bytes > 0)
                gpu_jobs.push_back(WarmGpuJob{m->output_tensor, fd, foff, bytes, mode, 1});
        }
    }

    fprintf(stderr,
            "hy4: non-routed warmup: reading %.2f GiB pinned (%zu tensors) + "
            "%.2f GiB GPU-resident (%zu tensors) across %u threads...\n",
            (double)pin_bytes_sum / (1024.0 * 1024.0 * 1024.0), pin_jobs.size(),
            (double)([&]() { uint64_t s = 0; for (const auto &j : gpu_jobs) s += j.bytes; return s; }()) /
                (1024.0 * 1024.0 * 1024.0),
            gpu_jobs.size(), n_threads);
    fflush(stderr);

    /* 1. Fill pinned host mirror directly via parallel pread(). */
    if (!pin_jobs.empty()) {
        const double p0 = pin_now();
        std::atomic<size_t> next_i{0};
        const size_t nw = pin_jobs.size() < n_threads ? pin_jobs.size() : n_threads;
        std::vector<std::thread> ths;
        ths.reserve(nw);
        for (size_t w_i = 0; w_i < nw; w_i++) {
            ths.emplace_back([&]() {
                while (true) {
                    size_t i = next_i.fetch_add(1);
                    if (i >= pin_jobs.size()) break;
                    WarmPinJob &j = pin_jobs[i];
                    j.ok = warm_pread_full(j.fd, j.dst, j.bytes, j.off);
                    if (j.ok) drop_file_range_cache(j.fd, j.off, j.bytes);
                }
            });
        }
        for (std::thread &th : ths) th.join();
        g_pin_fill_s += pin_now() - p0;
        for (const WarmPinJob &j : pin_jobs) {
            if (!j.ok) {
                g_pin_map.erase((const void *)j.t);
                if (g_pin_tensors > 0) g_pin_tensors--;
            }
        }
    }

    /* 2. Fill GPU-resident tensors + global output.weight. */
    const size_t kBatch = 8;
    size_t idx = 0;
    size_t res_done = 0;
    while (idx < gpu_jobs.size()) {
        /* Large tensor (>128 MiB, e.g. 752 MiB output.weight): chunked parallel pread. */
        if (gpu_jobs[idx].bytes > (128ull << 20)) {
            const WarmGpuJob &gj = gpu_jobs[idx++];
            uint8_t *hbuf = (uint8_t *)malloc((size_t)gj.bytes);
            if (!hbuf) continue;
            const uint64_t kChunk = 32ull << 20;
            const size_t n_chunks = (size_t)((gj.bytes + kChunk - 1) / kChunk);
            std::atomic<size_t> c_next{0};
            std::atomic<int> c_ok{1};
            const size_t nw = n_chunks < n_threads ? n_chunks : n_threads;
            std::vector<std::thread> ths;
            ths.reserve(nw);
            for (size_t w_i = 0; w_i < nw; w_i++) {
                ths.emplace_back([&]() {
                    while (true) {
                        size_t c = c_next.fetch_add(1);
                        if (c >= n_chunks) break;
                        const uint64_t off = (uint64_t)c * kChunk;
                        const uint64_t len = (gj.bytes - off) < kChunk ? (gj.bytes - off) : kChunk;
                        if (!warm_pread_full(gj.fd, hbuf + off, len, gj.off + off))
                            c_ok.store(0);
                    }
                });
            }
            for (std::thread &th : ths) th.join();
            if (c_ok.load()) {
                void *dev = NULL;
                if (cudaMalloc(&dev, (size_t)gj.bytes) == cudaSuccess) {
                    if (cudaMemcpy(dev, hbuf, (size_t)gj.bytes, cudaMemcpyHostToDevice) == cudaSuccess) {
                        int took = gj.is_global
                            ? hy4_resident_global_admit((const void *)gj.t, gj.want_raw, dev, gj.bytes)
                            : hy4_resident_admit((const void *)gj.t, gj.want_raw, dev, gj.bytes);
                        if (took) {
                            if (gj.is_global) glob_bytes_sum += gj.bytes;
                            else { res_bytes_sum += gj.bytes; res_done++; }
                            drop_file_range_cache(gj.fd, gj.off, gj.bytes);
                        } else {
                            cudaFree(dev);
                        }
                    } else {
                        cudaFree(dev);
                    }
                }
            }
            free(hbuf);
            continue;
        }

        size_t end = idx;
        while (end < gpu_jobs.size() && (end - idx) < kBatch &&
               gpu_jobs[end].bytes <= (128ull << 20)) {
            end++;
        }
        const size_t nb = end - idx;
        std::vector<uint8_t *> hbufs(nb, NULL);
        std::vector<int> oks(nb, 0);
        std::vector<std::thread> ths;
        ths.reserve(nb);
        for (size_t k = 0; k < nb; k++) {
            const WarmGpuJob &gj = gpu_jobs[idx + k];
            hbufs[k] = (uint8_t *)malloc((size_t)gj.bytes);
            ths.emplace_back([&, k]() {
                if (!hbufs[k]) return;
                const WarmGpuJob &j = gpu_jobs[idx + k];
                oks[k] = warm_pread_full(j.fd, hbufs[k], j.bytes, j.off);
            });
        }
        for (std::thread &th : ths) th.join();
        for (size_t k = 0; k < nb; k++) {
            const WarmGpuJob &gj = gpu_jobs[idx + k];
            if (oks[k] && hbufs[k]) {
                void *dev = NULL;
                if (cudaMalloc(&dev, (size_t)gj.bytes) == cudaSuccess) {
                    if (cudaMemcpy(dev, hbufs[k], (size_t)gj.bytes, cudaMemcpyHostToDevice) == cudaSuccess) {
                        int took = gj.is_global
                            ? hy4_resident_global_admit((const void *)gj.t, gj.want_raw, dev, gj.bytes)
                            : hy4_resident_admit((const void *)gj.t, gj.want_raw, dev, gj.bytes);
                        if (took) {
                            if (gj.is_global) glob_bytes_sum += gj.bytes;
                            else { res_bytes_sum += gj.bytes; res_done++; }
                            drop_file_range_cache(gj.fd, gj.off, gj.bytes);
                        } else {
                            cudaFree(dev);
                        }
                    } else {
                        cudaFree(dev);
                    }
                }
            }
            free(hbufs[k]);
        }
        idx = end;
    }

    const double G = 1024.0 * 1024.0 * 1024.0;
    fprintf(stderr,
            "hy4: non-routed warmup done in %.2fs: pinned=%.2f GiB (%llu tensors) "
            "resident=%.2f GiB (%zu tensors) global=%.2f GiB\n",
            pin_now() - t0, (double)g_pin_used / G,
            (unsigned long long)g_pin_tensors,
            (double)res_bytes_sum / G, res_done,
            (double)glob_bytes_sum / G);
    fflush(stderr);
}
