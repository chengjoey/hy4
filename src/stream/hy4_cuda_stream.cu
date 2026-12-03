/* hy4_cuda_stream.cu - routed-expert SSD/RAM streaming cache, implementing
 * hy4_gpu.h's hy4_gpu_stream_expert_cache_* contract. Ported from ds4_cuda.cu's design (cuda_stream_selected_cache,
 * ds4_cuda.cu:29015-29510: cuda_stream_selected_cache_begin_load, the
 * prefetch background thread, LRU-by-timestamp slot eviction keyed by
 * absolute gate-tensor byte offset) - see docs/HARDWARE.md's 2026-11-07
 * benchmark section for why this exists at all (disk O_DIRECT random-read
 * at expert-tensor granularity: ~164 MiB/s; one cold 3-tensor expert load
 * takes ~450ms, several times a decode step's likely compute time - the
 * cache hit rate across consecutive decode steps is what makes this
 * engine usable, not the H2D copy itself, which is NOT the bottleneck
 * here (pinned H2D measured at ~10.8 GiB/s, ~66x faster than disk)).
 *
 * DELIBERATELY SIMPLER than ds4's version for this first pass:
 *  - No O_DIRECT path, no TP/multi-GPU slot sharding, no read-order
 *    sorting/merging of adjacent misses, no MXFP4/quantized dequant on
 *    load (buffered pread of raw bytes only, matching whatever quant
 *    format hy4_cpu.c's F32-only scope already assumes). Add these once
 *    real (quantized, 200GB+) Hy4 weights are actually being streamed
 *    (the real-weight bring-up) and a real bottleneck is measured, not
 *    speculatively now.
 *  - hy4_gpu_stream_expert_cache_prefetch(current, next) preloads
 *    next->n_total_expert many experts (ids 0..n_total_expert-1) exactly
 *    as the hy4_gpu.h/ds4_gpu.h contract's "current, next" table-pair
 *    signature literally describes - it does NOT take an explicit
 *    next-layer selected-id list (the router hasn't run for "next" yet
 *    when this is called in a real engine's layer-pipelined schedule).
 *    This is only practical when n_total_expert is small (true for this
 *    module's synthetic-data validation); a real 256-expert/layer Hy4
 *    deployment will need the contract extended with an explicit
 *    predicted-id list once the real-weight bring-up wires real per-layer routing into
 *    the prefetch call site - noted here rather than silently designed
 *    around.
 *
 * Correctness-and-basic-timing validation only at this stage (per this
 * project's own task scope): exercised against synthetic (not real GGUF)
 * expert data via hy4 --stream-test, not yet wired into any real MoE
 * forward pass (hy4_gpu_moe_routed_ffn_tensor has no implementation yet
 * either - see hy4_gpu.h). */

#include "hy4_gpu.h"
#include "hy4_cuda_dequant.cuh"
#include "hy4_dequant.h" /* hy4_dequant_row_dispatch - the dequant-in-streaming fix, 2026-11-07 */
#include "hy4_stream_layout.h" /* compressed raw-byte cache geometry (layout only, no load-path change) */
#include "hy4_expert_pack.h"
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/uio.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <ctime>
#include <fcntl.h>
#include <functional>
#include <mutex>
#include <pthread.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

struct hy4_gpu_tensor {
    void    *dev_ptr;
    uint64_t bytes;
};

/* ---------------------------------------------------------------------------
 * Global cache state.
 * --------------------------------------------------------------------------- */

/* fix (2026-11-08): `abs_offset` is RELATIVE TO ITS OWN
 * SHARD (hy4_gguf.c:537, `t->abs_offset = tensor_data_pos + rel_offset`),
 * and this real 39-shard GGUF reuses the SAME (gate,up,down) offset
 * triple for many different layers - e.g. layers 36/5/69/38/7/71/... all
 * start at 931136064/1862271552/576 in their respective shard files.
 * Keying the cache on the gate offset alone is therefore WRONG: a hit can
 * silently hand layer A's weights to layer B. The old 28-slot cache
 * usually evicted the colliding layer before it could be hit (which is
 * why the F32-window phase baselines stayed bit-exact), but the ~393 slots
 * keep enough history to expose it. Each slot now carries its shard fd
 * and owner layer, and the lookup key mixes both. */
struct hy4_stream_slot {
    uint64_t gate, up, down; /* byte offsets WITHIN this tensor's own shard file */
    uint64_t used;           /* LRU timestamp; 0 == empty */
    int      gate_fd;        /* shard identity (abs_offset is shard-relative) */
    uint32_t layer;          /* owner layer - cross-layer hits are never valid */
    bool     speculated;     /* true when populated by cross-layer speculation and not yet hit */
};

/* TEST ONLY (never advertised in usage): reproduce the pre- raw-loader phase offset-only
 * cache key so the historical F32-window phase logits dumps can be reproduced
 * and attributed to that bug. Do not enable for real inference. */
static bool g_legacy_cache_key = false;

static inline uint64_t stream_slot_key(uint64_t gate, int fd, uint32_t layer) {
    if (g_legacy_cache_key) return gate;
    uint64_t h = gate;
    h ^= (uint64_t)(uint32_t)fd * 0x9E3779B97F4A7C15ull;
    h ^= (uint64_t)layer * 0xC2B2AE3D27D4EB4Full;
    return h;
}

static int      g_model_fd = -1;
static uint32_t g_cache_budget = 0;       /* configured slot count (hy4_gpu_set_streaming_expert_cache_budget) */
static uint64_t g_cache_expert_bytes = 0; /* informational only in this simplified version */

static std::vector<hy4_stream_slot> g_slots;
static std::unordered_map<uint64_t, uint32_t> g_slot_by_gate; /* key: stream_slot_key(gate, shard fd, layer) */
static uint64_t g_clock = 1; /* monotonically increasing LRU stamp; 0 reserved for "empty" */

static uint64_t g_gate_expert_bytes = 0, g_down_expert_bytes = 0; /* ON-DISK bytes per expert (file-offset math/identity only) */
/* Added 2026-11-07 (the dequant-in-streaming fix,
 * see hy4_gpu_stream_expert_table's comment in hy4_gpu.h for the full
 * why): the device cache's actual per-slot BYTE STRIDE for gate/up/down
 * is the DEQUANTIZED F32 size (g_gate_elements/g_down_elements * 4),
 * which generally differs from g_gate_expert_bytes/g_down_expert_bytes
 * above (the ON-DISK size) for any real (non-F32) quantized GGUF -
 * confirmed the hard way by a real GPU MMU fault (Xid 31) when this
 * distinction did not exist and slots were sized/strided by on-disk
 * bytes while being treated as F32 data by every consumer kernel. */
static uint32_t g_gate_type = 0, g_down_type = 0;
static uint64_t g_gate_elements = 0, g_down_elements = 0; /* F32 element count per expert */
static hy4_gpu_tensor *g_gate_cache = NULL, *g_up_cache = NULL, *g_down_cache = NULL;
static hy4_gpu_tensor *g_slot_selected_ids = NULL; /* [n_selected] int32, slot indices, device memory */
static uint32_t g_slot_selected_capacity = 0;
static std::vector<int32_t> g_last_slot_selected;

/* ---------------------------------------------------------------------------
 * COMPRESSED cache layout, INERT and OPT-IN.
 *
 * the compressed-cache work has the full GPU-dequant design. This first
 * phase only establishes the LAYOUT later phases will consume:
 * three raw quantized-byte device regions whose slot stride is the exact
 * on-disk bytes per expert (aligned), plus a read-only
 * hy4_stream_cache_layout describing both this region and the existing
 * F32 region. Nothing in the load path writes here yet.
 *
 * Scope discipline (user's explicit constraint for this phase): the F32
 * cache above, begin_selected_load, the parallel workers,
 * 9's pinned pool, prefetch, and EVERY consumer kernel are untouched.
 * The F32 region therefore remains the sole source of weights, so all
 * existing parity results stay structurally bit-exact.
 *
 * Both regions coexist during the layout-only phase, so the raw region is off by default
 * (HY4_STREAM_RAW_CACHE=1) and capped by its own VRAM budget
 * (HY4_STREAM_RAW_CACHE_GIB, default 1) rather than following the F32
 * slot count. The raw-loader phase retires the F32 region before raising the slot count.
 * --------------------------------------------------------------------------- */
static hy4_gpu_tensor *g_raw_gate_cache = NULL, *g_raw_up_cache = NULL, *g_raw_down_cache = NULL;
static hy4_stream_cache_layout g_layout;              /* zeroed by release; valid==0 means unsupported tier */
static bool     g_raw_cache_enabled = false;
static bool     g_raw_cache_config_done = false;
static uint64_t g_raw_cache_budget = 0;              /* bytes, default 1 GiB */

/* ---------------------------------------------------------------------------
 * RAW HOST LOADER.
 *
 * With HY4_STREAM_RAW_LOADER=1 the loader stops dequantizing on the CPU:
 * it pread()s the exact on-disk bytes of each expert part and H2D-copies
 * them into the compressed region; the device dequant + the F32 window
 * materialise them on the GPU. The 144 MiB/slot F32 cache allocation is
 * therefore RETIRED entirely, and the same VRAM budget now buys ~13x more
 * resident slots (via hy4_gpu_set_streaming_expert_cache_budget_bytes).
 *
 * The switch is opt-in: with it off this file is byte-for-byte the F32-window phase
 * code (F32 cache allocated, host dequant, companion raw region inert).
 *
 * RACE DISCIPLINE: prefetch's pthread mutates g_slots, so the window must
 * never read it. g_raw_keys is a SEPARATE snapshot written ONLY on the
 * main thread (at each loader commit and at prefetch_finish(false)); the
 * window validates its expert_id against it before expanding.
 * --------------------------------------------------------------------------- */
static bool     g_raw_loader_mode = true;        /* HY4_STREAM_RAW_LOADER env */
static bool     g_raw_loader_active = false;     /* effective for this cache generation */
static bool     g_raw_loader_config_done = false;
static uint64_t g_cache_budget_bytes = 0;       /* raw-loader VRAM cap, in bytes */
struct hy4_stream_raw_key { uint64_t gate, up, down; int valid; };
static std::vector<hy4_stream_raw_key> g_raw_keys;

/* ---------------------------------------------------------------------------
 * opt-in UNIFIED-STRIDE expert-cache
 * reuse. DEFAULT OFF. A layer whose `down` type alternates Q2_K / IQ2_XS
 * currently tears down and re-cudaMallocs the whole ~4 GiB raw region
 * (the O(pos) structural finding). This branch keeps ONE device
 * region sized for the WORST per-slot cost and the LARGER down stride,
 * and on a type switch only recomputes g_layout + drops every logical
 * slot. All byte sizes come from hy4_stream_layout.h's geometry, never
 * from a literal.
 * --------------------------------------------------------------------------- */
static bool     g_cache_reuse_mode = false;      /* HY4_STREAM_CACHE_REUSE env */
static bool     g_cache_reuse_active = false;    /* effective for this generation */
static uint32_t g_reuse_capacity = 0;           /* pinned slot count (worst bps) */
static uint64_t g_reuse_down_stride = 0;        /* unified max down raw_stride */
static uint64_t g_reuse_on_disk_down_max = 0;   /* max on-disk down bytes for host pin pool */
static uint64_t g_reuse_gate_stride = 0;        /* gate/up raw_stride */
static bool     g_transcode_q4k_mode = false;   /* HY4_STREAM_TRANSCODE_Q4K / HY4_FAST */
static bool     g_transcode_q4k_active = false;
static uint8_t *g_transcode_dev = NULL;
static uint64_t g_transcode_cap = 0;
static bool     g_prefill_protect_pagecache = false; /* HY4_PREFILL_PROTECT_PAGECACHE / HY4_FAST */
static std::vector<int32_t> g_prefill_keep_ids;
static bool     g_prefill_keep_active = false;

/* opt-in stable F32-window / pinned-staging allocation.
 * DEFAULT OFF. Effective ONLY together with HY4_STREAM_CACHE_REUSE=1
 * (fail-closed: reuse must also have successfully computed a unified
 * down stride). With the env unset/0 every new branch is a no-op and
 * the code path is byte-for-byte the default path. This predicate
 * is shared with hy4_cuda_window.cu (extern "C", no header edit) so the
 * two translation units can never disagree about the active mode. */
static bool g_stable_alloc_mode = false;         /* HY4_STREAM_STABLE_ALLOC env */

/* opt-in, DEFAULT OFF. On a
 * down-type switch, KEEP the already-loaded expert slots instead of
 * invalidating ALL of them. With the env unset/0 this branch is a no-op
 * and the code path is byte-for-byte the default path. Safety comes
 * from THREE independent guards that already exist:
 *   (1) stream_slot_key() mixes shard fd + layer;
 *   (2) begin_selected_load() re-validates gate_fd/layer/up/down on a hit;
 *   (3) hy4_cuda_window.cu re-validates the raw slot key on EVERY expand
 *       and returns -7 rather than silently expanding wrong weights.
 * A slot holding another down type's bytes can therefore never be
 * consumed as if it held the current type's bytes. */
static bool g_keep_slots_mode = false;           /* HY4_STREAM_KEEP_SLOTS env */

extern "C" int hy4_gpu_stream_expert_cache_stable_alloc_active(void) {
    return g_stable_alloc_mode && g_cache_reuse_active &&
           g_reuse_down_stride > 0;
}

static void stream_raw_loader_config(void) {
    if (g_raw_loader_config_done) return;
    g_raw_loader_config_done = true;
    const char *s = getenv("HY4_STREAM_RAW_LOADER");
    g_raw_loader_mode = (!s || !*s) ? true : (atoi(s) != 0);
    /* opt-in, default OFF. Reading it here keeps the
     * switch in ONE translation unit; hy4.c / Makefile stay untouched. */
    const char *reuse = getenv("HY4_STREAM_CACHE_REUSE");
    g_cache_reuse_mode = (reuse && *reuse && atoi(reuse) != 0);
    /* opt-in, default OFF. One-shot env read, one marker line. */
    const char *sa = getenv("HY4_STREAM_STABLE_ALLOC");
    g_stable_alloc_mode = (sa && *sa && atoi(sa) != 0);
    if (g_stable_alloc_mode)
        fprintf(stderr, "hy4: ST39A STABLE_CFG mode=1\n");
    /* one-shot env read, ONE marker line, DEFAULT OFF. */
    const char *ks = getenv("HY4_STREAM_KEEP_SLOTS");
    g_keep_slots_mode = (ks && *ks && atoi(ks) != 0);
    if (g_keep_slots_mode)
        fprintf(stderr, "hy4: ST61A KEEP_SLOTS_CFG mode=1\n");
    const char *fast_env = getenv("HY4_FAST");
    const bool fast_on = (fast_env && *fast_env && atoi(fast_env) != 0);
    const char *tc = getenv("HY4_STREAM_TRANSCODE_Q4K");
    g_transcode_q4k_mode = (tc && *tc && atoi(tc) != 0);
    if (g_transcode_q4k_mode)
        fprintf(stderr, "hy4: stream Q6_K->Q4_K slot transcoding: enabled\n");
    const char *ppc = getenv("HY4_PREFILL_PROTECT_PAGECACHE");
    g_prefill_protect_pagecache = (ppc && *ppc) ? (atoi(ppc) != 0) : fast_on;
    const char *legacy = getenv("HY4_STREAM_LEGACY_CACHE_KEY");
    g_legacy_cache_key = (legacy && *legacy && atoi(legacy) != 0);
    if (g_legacy_cache_key)
        fprintf(stderr, "hy4: WARNING: HY4_STREAM_LEGACY_CACHE_KEY=1 reproduces the "
                        "pre-P3 offset-only cache key (may return another shard's "
                        "weights). DIAGNOSTIC ONLY.\n");
    if (!g_raw_loader_mode) return;
    /* The raw loader REQUIRES the compressed region and the window.
     * Force both on (overriding any stale =0) before either module reads
     * its own env for the first time, so one switch is enough. */
    setenv("HY4_STREAM_RAW_CACHE", "1", 1);
    setenv("HY4_STREAM_WINDOW", "1", 1);
}

static void stream_raw_key_publish(uint32_t slot, uint64_t gate, uint64_t up, uint64_t down) {
    if (!g_raw_loader_active || slot >= g_raw_keys.size()) return;
    g_raw_keys[slot] = hy4_stream_raw_key{gate, up, down, 1};
}

extern "C" int hy4_gpu_stream_expert_cache_raw_loader_active(void) {
    return g_raw_loader_active ? 1 : 0;
}

extern "C" int hy4_gpu_stream_expert_cache_raw_slot_key(
        uint32_t slot, uint64_t *gate, uint64_t *up, uint64_t *down) {
    if (slot >= g_raw_keys.size() || !g_raw_keys[slot].valid) return 0;
    if (gate) *gate = g_raw_keys[slot].gate;
    if (up)   *up   = g_raw_keys[slot].up;
    if (down) *down = g_raw_keys[slot].down;
    return 1;
}

extern "C" void hy4_gpu_set_streaming_expert_cache_budget_bytes(uint64_t bytes) {
    g_cache_budget_bytes = bytes;
}

static cudaStream_t g_upload_stream = NULL;
static cudaEvent_t  g_stream0_fence = NULL;
static bool         g_need_stream0_fence = false;
/* Double-buffered pinned staging ring, same shape as ds4's 2-slot ring
 * (ds4_cuda.cu's g_stream_prefetch.stage[2]) - read into one half while
 * the other half's prior H2D copy is still in flight. */
enum { HY4_STREAM_RING = 2 };
static void      *g_stage[HY4_STREAM_RING] = {NULL, NULL};
static uint64_t    g_stage_bytes = 0;
static cudaEvent_t g_stage_event[HY4_STREAM_RING] = {NULL, NULL};

/* ---------------------------------------------------------------------------
 * FIXED pinned-host staging pool for the parallel expert loader
 * PARALLEL quantized expert loader.
 *
 * the workers dequantize each expert into three plain malloc()'d
 * F32 buffers (48/48/48 MiB) and the main thread then does three
 * SYNCHRONOUS cudaMemcpy() calls per expert. T4 measurements
 * (bench/hy4_h2d_bench.cu, 144 MiB = one expert):
 *     pageable + sync   =  3.97 GiB/s
 *     pinned + async    = 10.85 GiB/s
 * and a 50 ms CPU busy loop issued between the async copies and the
 * stream sync is completely hidden behind the DMA. At the old rate the
 * H2D phase was 40.81 s out of a 78.85 s load phase (the parallel loader's
 * HY4_STREAM_TIMING) - i.e. ~52% of expert loading.
 *
 * So each worker now writes into a cudaMallocHost()'d entry instead, and
 * H2D becomes three cudaMemcpyAsync() on g_upload_stream followed by a
 * cudaEventRecord(). A pool entry may only be overwritten after its
 * event has completed. With HY4_STREAM_PINNED_GROUPS=2 consecutive
 * batches use alternating halves of the pool, so batch b+1's worker
 * pread+dequant overlaps batch b's H2D; with the default 1 group the
 * event wait serialises them but pinned bandwidth still applies.
 *
 * The pool is T x groups entries (T = HY4_STREAM_THREADS), each 3 x F32
 * part; at T=16/groups=1 that is 2.25 GiB of LOCKED host memory (measured
 * allocatable against this box's 64 GB cgroup: 51.97 -> 54.23 GiB).
 * groups=2 doubles it to 4.5 GiB, which is why the default is 1. If any
 * cudaMallocHost fails we permanently fall back to the pageable
 * path rather than failing the run. HY4_STREAM_PINNED=0 forces that
 * fallback as an exact A/B baseline.
 *
 * This is a HOST-STAGING change only: the device cache still holds plain
 * F32 matrices, dequant is still hy4_dequant_row_dispatch on the CPU, and
 * every consumer kernel is untouched. Numerical identity is therefore
 * structural, not a matter of tolerance.
 * --------------------------------------------------------------------------- */

struct hy4_stream_pin_buf {
    /* an entry holds either three DEQUANTIZED F32 parts
     * (144 MiB/expert, the F32-window phase baseline) or three RAW on-disk byte parts
     * (~10.9 MiB/expert). Same cudaMallocHost pool, different sizes. */
    void        *g, *u, *d;
    cudaEvent_t  ev;         /* recorded after this entry's three H2D copies */
    bool         in_flight;  /* ev recorded; entry must not be overwritten yet */
};

static std::vector<hy4_stream_pin_buf> g_pin_pool;
static uint64_t g_pin_gu_bytes = 0, g_pin_dn_bytes = 0;

/* Always called BEFORE g_upload_stream is destroyed, and only after all
 * queued copies have completed (otherwise a DMA could still be reading
 * host pages we are about to unpin). */
static void stream_pin_pool_release(void) {
    if (g_upload_stream) cudaStreamSynchronize(g_upload_stream);
    for (hy4_stream_pin_buf &b : g_pin_pool) {
        if (b.g)  cudaFreeHost(b.g);
        if (b.u)  cudaFreeHost(b.u);
        if (b.d)  cudaFreeHost(b.d);
        if (b.ev) cudaEventDestroy(b.ev);
    }
    g_pin_pool.clear();
    g_pin_gu_bytes = g_pin_dn_bytes = 0;
}

/* ---------------------------------------------------------------------------
 * lifecycle of the INERT compressed region. These four
 * functions are the ONLY new code in this translation unit; none of them
 * is called from the load path except the single hook at the end of
 * stream_ensure_cache_sized(). No weight bytes are written to the raw
 * region here (the selftest below writes 16 sentinel bytes per region).
 * --------------------------------------------------------------------------- */

static const char *stream_quant_name(uint32_t type) {
    switch (type) {
    case HY4_TENSOR_F32:    return "F32";
    case HY4_TENSOR_Q8_0:   return "Q8_0";
    case HY4_TENSOR_Q2_K:   return "Q2_K";
    case HY4_TENSOR_Q4_K:   return "Q4_K";
    case HY4_TENSOR_Q5_K:   return "Q5_K";
    case HY4_TENSOR_Q6_K:   return "Q6_K";
    case HY4_TENSOR_IQ2_XS: return "IQ2_XS";
    case HY4_TENSOR_BF16:   return "BF16";
    default:                return "unknown";
    }
}

static void stream_raw_cache_release(void) {
    if (g_raw_gate_cache) { if (g_raw_gate_cache->dev_ptr) cudaFree(g_raw_gate_cache->dev_ptr); free(g_raw_gate_cache); g_raw_gate_cache = NULL; }
    if (g_raw_up_cache)   { if (g_raw_up_cache->dev_ptr)   cudaFree(g_raw_up_cache->dev_ptr);   free(g_raw_up_cache);   g_raw_up_cache = NULL; }
    if (g_raw_down_cache) { if (g_raw_down_cache->dev_ptr) cudaFree(g_raw_down_cache->dev_ptr); free(g_raw_down_cache); g_raw_down_cache = NULL; }
    if (g_transcode_dev)  { cudaFree(g_transcode_dev); g_transcode_dev = NULL; }
    g_transcode_cap = 0;
    g_transcode_q4k_active = false;
    memset(&g_layout, 0, sizeof(g_layout));
}

static hy4_stream_part_spec stream_effective_down_spec(
        const hy4_gpu_stream_expert_table *table, bool want_transcode) {
    hy4_stream_part_spec ds;
    memset(&ds, 0, sizeof(ds));
    if (!table) return ds;
    ds.elements = table->down_elements;
    if (want_transcode && table->gate_type == HY4_TENSOR_IQ2_XS &&
        table->down_type == HY4_TENSOR_Q6_K &&
        table->down_elements > 0 &&
        table->down_elements % HY4_CUDA_DEQUANT_QK_K == 0) {
        ds.type = HY4_TENSOR_Q4_K;
        ds.on_disk_bytes = (table->down_elements / HY4_CUDA_DEQUANT_QK_K) *
                           (uint64_t)HY4_CUDA_DEQUANT_Q4_K_BLOCK_BYTES;
    } else {
        ds.type = table->down_type;
        ds.on_disk_bytes = table->down_expert_bytes;
    }
    return ds;
}

static int stream_transcode_buf_ensure(uint64_t bytes) {
    if (bytes == 0) return 0;
    if (g_transcode_dev && g_transcode_cap >= bytes) return 1;
    if (g_transcode_dev) {
        if (g_upload_stream) cudaStreamSynchronize(g_upload_stream);
        cudaFree(g_transcode_dev);
        g_transcode_dev = NULL;
        g_transcode_cap = 0;
    }
    if (cudaMalloc((void **)&g_transcode_dev, (size_t)bytes) != cudaSuccess) {
        g_transcode_dev = NULL;
        return 0;
    }
    g_transcode_cap = bytes;
    return 1;
}

static void stream_raw_cache_config(void) {
    if (g_raw_cache_config_done) return;
    g_raw_cache_config_done = true;
    const char *s = getenv("HY4_STREAM_RAW_CACHE");
    g_raw_cache_enabled = (s && *s && atoi(s) != 0);
    double gib = 1.0; /* default 1 GiB: the layout-only phase keeps BOTH regions resident */
    const char *b = getenv("HY4_STREAM_RAW_CACHE_GIB");
    if (b && *b) { double v = atof(b); if (v > 0.0) gib = v; }
    g_raw_cache_budget = (uint64_t)(gib * 1024.0 * 1024.0 * 1024.0);
}

/* Verifies the LAST slot of a region is really addressable at
 * slot*raw_stride, i.e. that the allocation matches the layout rather
 * than being silently too small. Pure allocation check - no weights. */
static int stream_raw_region_selftest(const hy4_gpu_tensor *t, uint64_t stride,
                                       uint32_t slots) {
    if (!t || !t->dev_ptr || !stride || !slots) return 0;
    if (t->bytes < (uint64_t)(slots - 1) * stride + 16) return 0;
    const unsigned char pat[16] = {0xa5, 0x3c, 0x71, 0xe2, 0x0f, 0x9d, 0x44, 0xb8,
                                   0x2a, 0x6e, 0xc1, 0x07, 0x93, 0x5b, 0xd0, 0x1f};
    unsigned char got[16];
    char *last = (char *)t->dev_ptr + (uint64_t)(slots - 1) * stride;
    if (cudaMemcpy(last, pat, sizeof(pat), cudaMemcpyHostToDevice) != cudaSuccess) return 0;
    if (cudaMemcpy(got, last, sizeof(pat), cudaMemcpyDeviceToHost) != cudaSuccess) return 0;
    return memcmp(got, pat, sizeof(pat)) == 0;
}

static int stream_raw_cache_ensure(const hy4_gpu_stream_expert_table *table,
                                    uint32_t capacity) {
    stream_raw_cache_config();

    /* Only element counts + on-disk byte counts are available here;
     * rows/cols stay 0 (shape unknown) - see hy4_stream_part_spec. */
    hy4_stream_part_spec gs, ds;
    memset(&gs, 0, sizeof(gs));
    gs.type = table->gate_type; gs.elements = table->gate_elements;
    gs.on_disk_bytes = table->gate_expert_bytes;
    const bool want_tc = g_raw_loader_active && g_transcode_q4k_mode &&
                         table->gate_type == HY4_TENSOR_IQ2_XS &&
                         (table->down_type == HY4_TENSOR_Q4_K || table->down_type == HY4_TENSOR_Q6_K);
    ds = stream_effective_down_spec(table, want_tc);

    uint32_t raw_slots = 0;
    if (g_raw_cache_enabled) {
        hy4_stream_cache_layout probe;
        if (hy4_stream_cache_layout_compute(&probe, &gs, &ds, capacity, 0)) {
            /* the F32 cache is retired, so the compressed
             * region owns EVERY slot (its slot count was itself derived
             * from the VRAM cap / raw_bytes_per_slot). In the layout-only phase it is a
             * small opt-in companion capped by its own GiB budget. */
            raw_slots = g_raw_loader_active
                    ? capacity
                    : hy4_stream_slots_for_budget(g_raw_cache_budget,
                                                  probe.raw_bytes_per_slot, capacity);
        }
    }
    if (!hy4_stream_cache_layout_compute(&g_layout, &gs, &ds, capacity, raw_slots)) {
        memset(&g_layout, 0, sizeof(g_layout));
        if (g_raw_cache_enabled)
            fprintf(stderr, "hy4: raw cache layout unsupported for gate_type=%u down_type=%u; "
                            "raw region disabled, F32 path unchanged\n",
                    table->gate_type, table->down_type);
        return 0; /* NOT an error in the layout-only phase: the F32 path is still fully valid */
    }

    /* Stride-reuse opt-in ONLY: pin the down slot stride to the
     * UNIFIED max so one device region can serve BOTH down types. The
     * exact per-expert pread/H2D length (raw_bytes) and down_type still
     * vary per layer; every consumer indexes slot * raw_stride, so this
     * must be fixed. OFF: this whole block is a no-op. */
    if (g_cache_reuse_active && g_reuse_down_stride) {
        g_layout.down.raw_stride = g_reuse_down_stride;
        g_layout.raw_bytes_per_slot = g_layout.gate.raw_stride +
                                      g_layout.up.raw_stride +
                                      g_layout.down.raw_stride;
        g_layout.raw_total_bytes = (uint64_t)g_layout.raw_slot_count *
                                   g_layout.raw_bytes_per_slot;
    }

    if (!raw_slots) return 1; /* layout described, no compressed region allocated */

    g_raw_gate_cache = (hy4_gpu_tensor *)malloc(sizeof(hy4_gpu_tensor));
    g_raw_up_cache   = (hy4_gpu_tensor *)malloc(sizeof(hy4_gpu_tensor));
    g_raw_down_cache = (hy4_gpu_tensor *)malloc(sizeof(hy4_gpu_tensor));
    if (!g_raw_gate_cache || !g_raw_up_cache || !g_raw_down_cache) {
        fprintf(stderr, "hy4: raw cache: host descriptor alloc failed; F32 path unchanged\n");
        stream_raw_cache_release();
        return 0;
    }
    g_raw_gate_cache->dev_ptr = NULL; g_raw_gate_cache->bytes = (uint64_t)raw_slots * g_layout.gate.raw_stride;
    g_raw_up_cache->dev_ptr   = NULL; g_raw_up_cache->bytes   = (uint64_t)raw_slots * g_layout.up.raw_stride;
    g_raw_down_cache->dev_ptr = NULL; g_raw_down_cache->bytes = (uint64_t)raw_slots * g_layout.down.raw_stride;

    if (cudaMalloc(&g_raw_gate_cache->dev_ptr, (size_t)g_raw_gate_cache->bytes) != cudaSuccess ||
        cudaMalloc(&g_raw_up_cache->dev_ptr,   (size_t)g_raw_up_cache->bytes)   != cudaSuccess ||
        cudaMalloc(&g_raw_down_cache->dev_ptr, (size_t)g_raw_down_cache->bytes) != cudaSuccess) {
        fprintf(stderr, "hy4: raw cache: cudaMalloc failed for %u slots (%.2f GiB); "
                        "F32 path unchanged\n", raw_slots,
                (double)g_layout.raw_total_bytes / (1024.0 * 1024.0 * 1024.0));
        stream_raw_cache_release();
        return 0;
    }
    if (!stream_raw_region_selftest(g_raw_gate_cache, g_layout.gate.raw_stride, raw_slots) ||
        !stream_raw_region_selftest(g_raw_up_cache,   g_layout.up.raw_stride,   raw_slots) ||
        !stream_raw_region_selftest(g_raw_down_cache, g_layout.down.raw_stride, raw_slots)) {
        fprintf(stderr, "hy4: raw cache: slot-stride selftest failed; F32 path unchanged\n");
        stream_raw_cache_release();
        return 0;
    }
    if (want_tc) {
        const uint64_t tc_need = g_reuse_on_disk_down_max > table->down_expert_bytes
                                 ? g_reuse_on_disk_down_max : table->down_expert_bytes;
        if (!stream_transcode_buf_ensure(tc_need)) {
            fprintf(stderr, "hy4: raw cache: Q6_K->Q4_K staging alloc failed\n");
            stream_raw_cache_release();
            return 0;
        }
        g_transcode_q4k_active = true;
    }
    fprintf(stderr,
            "hy4: raw cache layout: gate/up=%s (%uB/%uelem) down=%s (%uB/%uelem); "
            "raw=%.2f MiB/slot vs F32=%.2f MiB/slot (%.2fx); "
            "region=%u slots %.2f GiB, stride selftest=OK%s\n",
            stream_quant_name(g_layout.gate_type), g_layout.gate.block_bytes,
            g_layout.gate.block_elems,
            stream_quant_name(g_layout.down_type), g_layout.down.block_bytes,
            g_layout.down.block_elems,
            (double)g_layout.raw_bytes_per_slot / (1024.0 * 1024.0),
            (double)g_layout.f32_bytes_per_slot / (1024.0 * 1024.0),
            g_layout.compression, raw_slots,
            (double)g_layout.raw_total_bytes / (1024.0 * 1024.0 * 1024.0),
            g_raw_loader_active ? " (raw loader: F32 cache retired)" : "");
    return 1;
}

static void stream_cache_release_device_memory(void) {
    /* release the single-expert window before the raw/F32
     * regions it references. One lifecycle hook only - the load path is
     * still byte-for-byte the layout-only phase code (the scope discipline). */
    hy4_gpu_stream_expert_cache_window_release();
    stream_raw_cache_release(); /* free the compressed region together with the F32 one */
    /* the F32 descriptors are still allocated (slot_pointers'
     * non-NULL contract) but their dev_ptr is NULL when the F32 region is
     * retired, so cudaFree must be skipped for them. */
    if (g_gate_cache) { if (g_gate_cache->dev_ptr) cudaFree(g_gate_cache->dev_ptr); free(g_gate_cache); g_gate_cache = NULL; }
    if (g_up_cache)   { if (g_up_cache->dev_ptr)   cudaFree(g_up_cache->dev_ptr);   free(g_up_cache);   g_up_cache = NULL; }
    if (g_down_cache) { if (g_down_cache->dev_ptr) cudaFree(g_down_cache->dev_ptr); free(g_down_cache); g_down_cache = NULL; }
    if (g_slot_selected_ids) { cudaFree(g_slot_selected_ids->dev_ptr); free(g_slot_selected_ids); g_slot_selected_ids = NULL; }
    g_slot_selected_capacity = 0;
    g_slots.clear();
    g_slot_by_gate.clear();
    g_raw_keys.clear();
    g_raw_loader_active = false;
    g_clock = 1;
    g_gate_expert_bytes = g_down_expert_bytes = 0;
    g_gate_type = g_down_type = 0;
    g_gate_elements = g_down_elements = 0;
}

/* Releases the pinned staging ring + its upload stream (NOT called by
 * stream_ensure_cache_sized's resize path - that path only needs to
 * grow/shrink to a new chunk size, which stream_stage_pool_alloc
 * already handles internally; this is for full teardown, e.g.
 * hy4_gpu_stream_expert_cache_release_resident or process exit). Fixes
 * a real 32 MiB leak (2 ring buffers x the then-current chunk size)
 * caught by `compute-sanitizer --tool memcheck --leak-check full`
 * against --stream-test: stream_stage_pool_alloc only freed-then-
 * reallocated the ring when GROWING it, with nothing ever calling the
 * equivalent teardown on exit. */
static void stream_stage_pool_release(void) {
    stream_pin_pool_release(); /* drain in-flight async H2D before destroying the shared stream */
    for (int i = 0; i < HY4_STREAM_RING; i++) {
        if (g_stage[i]) { cudaFreeHost(g_stage[i]); g_stage[i] = NULL; }
        if (g_stage_event[i]) { cudaEventDestroy(g_stage_event[i]); g_stage_event[i] = NULL; }
    }
    g_stage_bytes = 0;
    if (g_stream0_fence) { cudaEventDestroy(g_stream0_fence); g_stream0_fence = NULL; }
    g_need_stream0_fence = false;
    if (g_upload_stream) { cudaStreamDestroy(g_upload_stream); g_upload_stream = NULL; }
}

/* Order async H2D copies on g_upload_stream (cudaStreamNonBlocking) AFTER
 * all previously enqueued stream-0 compute kernels whenever an occupied slot
 * is being overwritten (e.g. across multi-group batched prefill or KEEP_SLOTS). */
static int stream_fence_upload_after_stream0(void) {
    if (!g_upload_stream) {
        if (cudaStreamCreateWithFlags(&g_upload_stream, cudaStreamNonBlocking) != cudaSuccess) return 0;
    }
    if (!g_stream0_fence) {
        if (cudaEventCreateWithFlags(&g_stream0_fence, cudaEventDisableTiming) != cudaSuccess) return 0;
    }
    if (cudaEventRecord(g_stream0_fence, 0) != cudaSuccess ||
        cudaStreamWaitEvent(g_upload_stream, g_stream0_fence, 0) != cudaSuccess) {
        return 0;
    }
    g_need_stream0_fence = false;
    return 1;
}

static int stream_stage_pool_alloc(uint64_t bytes) {
    if (g_stage_bytes >= bytes) return 1;
    for (int i = 0; i < HY4_STREAM_RING; i++) {
        if (g_stage[i]) { cudaFreeHost(g_stage[i]); g_stage[i] = NULL; }
        if (g_stage_event[i]) { cudaEventDestroy(g_stage_event[i]); g_stage_event[i] = NULL; }
    }
    if (!g_upload_stream) {
        if (cudaStreamCreateWithFlags(&g_upload_stream, cudaStreamNonBlocking) != cudaSuccess) return 0;
    }
    for (int i = 0; i < HY4_STREAM_RING; i++) {
        if (cudaMallocHost(&g_stage[i], (size_t)bytes) != cudaSuccess) return 0;
        if (cudaEventCreateWithFlags(&g_stage_event[i], cudaEventDisableTiming) != cudaSuccess) return 0;
    }
    g_stage_bytes = bytes;
    return 1;
}

/* Synchronous pread of `bytes` at `offset` from `fd` into `dst`'s
 * device memory, double-buffered against the previous chunk's
 * still-in-flight H2D copy. Buffered I/O only - see module header for
 * why O_DIRECT is deferred to the real-weight bring-up. F32-only fast path: `bytes`
 * on-disk already ARE the F32 bytes to upload, no dequant needed.
 * `fd` is the tensor's OWN per-shard fd (hy4_gpu_stream_expert_table's
 * gate_fd/up_fd/down_fd, the multi-shard
 * streaming fix, 2026-11-07), NOT the single global g_model_fd a
 * multi-shard real GGUF's different tensors may need different fds
 * for - see hy4_gpu_stream_expert_table's comment in hy4_gpu.h. */
static int stream_read_to_device(int fd, char *dst, uint64_t offset, uint64_t bytes, uint64_t *chunk_idx) {
    const uint64_t chunk = (uint64_t)8 << 20; /* 8 MiB, matches ds4's prefetch ring chunk size */
    if (!stream_stage_pool_alloc(chunk)) return 0;

    uint64_t copied = 0;
    while (copied < bytes) {
        uint64_t n = bytes - copied < chunk ? bytes - copied : chunk;
        int ring = (int)(*chunk_idx % HY4_STREAM_RING);
        if (*chunk_idx >= HY4_STREAM_RING) {
            if (cudaEventSynchronize(g_stage_event[ring]) != cudaSuccess) return 0;
        }
        ssize_t got = pread(fd, g_stage[ring], (size_t)n, (off_t)(offset + copied));
        if (got < 0 || (uint64_t)got != n) {
            fprintf(stderr, "hy4: stream read failed at offset %llu (%zd/%llu bytes): %s\n",
                    (unsigned long long)(offset + copied), got, (unsigned long long)n, strerror(errno));
            return 0;
        }
        if (cudaMemcpyAsync(dst + copied, g_stage[ring], (size_t)n, cudaMemcpyHostToDevice, g_upload_stream) != cudaSuccess)
            return 0;
        if (cudaEventRecord(g_stage_event[ring], g_upload_stream) != cudaSuccess) return 0;
        copied += n;
        (*chunk_idx)++;
    }
    return 1;
}

/* Dequant-aware counterpart of stream_read_to_device above, for any
 * quant `type` hy4_dequant_supported() accepts (
 * 4's dequant-in-streaming fix, 2026-11-07 - see hy4_gpu_stream_expert_table's
 * comment in hy4_gpu.h for the full motivation). Reads `on_disk_bytes`
 * raw quantized bytes at `offset` into a host buffer in its entirety
 * (NOT chunked like the F32 fast path above - a real expert tensor's
 * on-disk size is a few hundred KiB to a few MiB, well within a single
 * pread/malloc, and dequantizing requires the WHOLE block-structured
 * tensor in hand before producing any output element, unlike the
 * byte-for-byte streaming copy the F32 path can chunk), dequantizes it
 * into a second host buffer of `n_elements` floats, then H2D-copies
 * THAT (synchronously - this path is not chunked/double-buffered
 * against the F32 path's ring; a dedicated per-type streaming decoder
 * would be a reasonable future optimization once this is a measured
 * bottleneck, not before). `dst` must hold >= n_elements*4 device
 * bytes. type==HY4_TENSOR_F32 is NOT expected to reach this function
 * (callers route F32 through stream_read_to_device's zero-copy-shaped
 * fast path instead, see stream_read_expert_part below) but is handled
 * correctly regardless (dispatches to a memcpy, same as
 * hy4_dequant_row_dispatch's own F32 case). `fd` is the tensor's own
 * per-shard fd, same reasoning as stream_read_to_device's `fd`
 * parameter above. */
static int stream_read_dequant_to_device(int fd, char *dst, uint64_t offset, uint64_t on_disk_bytes,
                                          uint32_t type, uint64_t n_elements) {
    std::vector<uint8_t> raw(on_disk_bytes);
    ssize_t got = pread(fd, raw.data(), (size_t)on_disk_bytes, (off_t)offset);
    if (got < 0 || (uint64_t)got != on_disk_bytes) {
        fprintf(stderr, "hy4: stream dequant read failed at offset %llu (%zd/%llu bytes): %s\n",
                (unsigned long long)offset, got, (unsigned long long)on_disk_bytes, strerror(errno));
        return 0;
    }
    std::vector<float> f32(n_elements);
    if (!hy4_dequant_row_dispatch(type, raw.data(), f32.data(), n_elements)) {
        fprintf(stderr, "hy4: stream dequant: unsupported ggml type %u\n", type);
        return 0;
    }
    if (cudaMemcpy(dst, f32.data(), (size_t)n_elements * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
        fprintf(stderr, "hy4: stream dequant: H2D copy failed\n");
        return 0;
    }
    return 1;
}

/* Routes one expert-part's load (gate, up, or down) to whichever of
 * the two functions above is correct for `type` - the single call site
 * every caller below should use instead of picking between
 * stream_read_to_device/stream_read_dequant_to_device by hand (that
 * hand-picking is exactly how this bug got introduced in the first
 * place: the original code only ever called the F32-shaped one).
 * `fd` is this part's own per-shard fd (passed through unchanged to
 * whichever function handles it). `chunk_idx` is only consumed/
 * advanced by the F32 path (the dequant path has no chunking, see
 * stream_read_dequant_to_device's comment). */
static int stream_read_expert_part(int fd, char *dst, uint64_t offset, uint64_t on_disk_bytes,
                                    uint32_t type, uint64_t n_elements, uint64_t *chunk_idx) {
    if (type == HY4_TENSOR_F32) return stream_read_to_device(fd, dst, offset, on_disk_bytes, chunk_idx);
    return stream_read_dequant_to_device(fd, dst, offset, on_disk_bytes, type, n_elements);
}

/* ONE expert part as-is, with NO dequantization. `bytes` is
 * the EXACT on-disk byte count (layout.raw_bytes, not the aligned stride);
 * the destination is the compressed region at slot * raw_stride. Padding
 * bytes are never copied and never read by hy4_cuda_dequant_expand, which
 * consumes exactly the block-structured byte count. */
static int stream_read_raw_part(int fd, void *dev_dst, uint64_t offset, uint64_t bytes) {
    std::vector<uint8_t> raw(bytes);
    ssize_t got = pread(fd, raw.data(), (size_t)bytes, (off_t)offset);
    if (got < 0 || (uint64_t)got != bytes) {
        fprintf(stderr, "hy4: raw loader read failed at offset %llu (%zd/%llu bytes): %s\n",
                (unsigned long long)offset, got, (unsigned long long)bytes, strerror(errno));
        return 0;
    }
    return cudaMemcpy(dev_dst, raw.data(), (size_t)bytes, cudaMemcpyHostToDevice) == cudaSuccess;
}

static void *stream_raw_slot_ptr(const hy4_gpu_tensor *t, uint32_t slot, uint64_t stride) {
    return (char *)t->dev_ptr + (uint64_t)slot * stride;
}

/* ---------------------------------------------------------------------------
 * parallel host-side pread + dequant for QUANTIZED expert loads.
 *
 * Measured on the T4 box (bench/hy4_dequant_bench.cpp, 2026-11-08): one
 * real 6144x2048 IQ2_XS expert PART is 3,637,248 bytes on disk ->
 * 48 MiB F32 (12,582,912 elements), and a single-threaded
 * hy4_dequant_row_dispatch takes 47.73 ms. A 2-token real-weight prefill
 * performs ~1155 expert loads x 3 parts, i.e. ~165 s of pure
 * single-threaded dequant inside a ~535 s wall time. The box has 32
 * cores (cgroup cpu.cfs_quota_us = 3200000 / 100000 = 32) and the
 * per-256-element-block dequant is embarrassingly parallel with NO shared
 * mutable state (16 threads measured 9.73x, bit-exact). Meanwhile the
 * original miss loop below was strictly serial: pread -> dequant ->
 * synchronous H2D, one expert at a time, so neither disk latency nor CPU
 * dequant ever overlapped.
 *
 * This replaces ONLY the quantized (non-F32) miss loop with a bounded
 * batch-parallel version: T experts at a time do pread+dequant on worker
 * threads, then the main thread issues their H2D copies and commits their
 * cache slots. Host memory stays bounded at T x (3 x 48 MiB) (~2.3 GiB
 * at the default T=16) even for a long prompt's expert union. F32 (the
 * synthetic test GGUF) keeps the original chunked-ring path untouched;
 * HY4_STREAM_THREADS=1 restores the exact serial path as an A/B baseline.
 * HY4_STREAM_THREADS=8 halves the host buffer at a ~7% wall-time cost
 * (measured on the T4, 2026-11-08). HY4_STREAM_TIMING=1 prints an atexit
 * breakdown.
 * --------------------------------------------------------------------------- */

static uint64_t stream_now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000ull + (uint64_t)ts.tv_nsec / 1000ull;
}

static uint32_t g_stream_threads = 16;  /* HY4_STREAM_THREADS, 1 == serial baseline */
static bool     g_stream_timing = false;
static bool     g_stream_config_done = false;
static bool     g_stream_pinned = true;      /* HY4_STREAM_PINNED=0 -> pageable synchronous baseline */
static bool     g_pinned_alloc_ok = true;    /* permanently false once a cudaMallocHost fails */
static uint32_t g_stream_pin_groups = 1;     /* HY4_STREAM_PINNED_GROUPS>=2 -> dequant/H2D overlap */
static uint32_t g_pin_groups_used = 0;       /* effective value (0 == pageable path) */
static bool     g_stream_force_parallel = false; /* TEST ONLY: let F32 synthetic GGUF exercise the quant loader */
static bool     g_stream_thread_pool = true;     /* HY4_STREAM_THREAD_POOL=0 -> spawn per batch */
static bool     g_stream_pipelined_h2d = true;   /* HY4_STREAM_PIPELINED_H2D=0 -> barrier before H2D */
static uint64_t g_t_load_us = 0;      /* whole miss-handling phase, main thread only */
static std::atomic<uint64_t> g_t_pread_us(0);
static std::atomic<uint64_t> g_t_dequant_us(0);
static uint64_t g_t_h2d_us = 0;         /* pageable: synchronous cudaMemcpy wall */
static uint64_t g_t_h2d_enqueue_us = 0; /* pinned: main-thread cudaMemcpyAsync enqueue wall */
static uint64_t g_t_pin_wait_us = 0;    /* pinned: cudaEventSynchronize back-pressure wall */
static uint64_t g_t_h2d_sync_us = 0;    /* pinned: final cudaStreamSynchronize wall */
/* HY4_EXPERT_POLICY=lfu_cyc (default lru): frequency + cyclic-layer
 * victim choice in begin_selected_load. See the comment there. */
static bool     g_policy_config_done = false;
static bool     g_policy_lfu_cyc = false;
static uint32_t g_cycle_layers = 0;
static std::unordered_map<uint64_t, uint64_t> g_expert_freq;
static void stream_policy_config(void) {
    if (g_policy_config_done) return;
    g_policy_config_done = true;
    const char *p = getenv("HY4_EXPERT_POLICY");
    g_policy_lfu_cyc = (p && strcmp(p, "lfu_cyc") == 0);
    if (g_policy_lfu_cyc) fprintf(stderr, "hy4: expert cache policy: lfu_cyc\n");
}
static uint64_t g_t_jobs = 0, g_t_batches = 0, g_t_load_calls = 0;
static uint64_t g_t_req_experts = 0, g_t_miss_experts = 0, g_t_miss_bytes = 0;
static uint64_t g_t_spec_issued = 0, g_t_spec_hits = 0, g_t_spec_sync_us = 0;
static std::atomic<uint64_t> g_t_l2_hits(0);
static std::atomic<uint64_t> g_t_pack_reads(0);
static uint64_t g_last_begin_stamp = 0;
static size_t   g_pin_group_cursor = 0;

/* NOTE on units: g_t_pread_us/g_t_dequant_us are summed across WORKER
 * THREADS (CPU time), so with T>1 they can legitimately exceed the
 * load_wall figure - divide by T for a rough wall estimate. All the
 * h2d_* / pin_wait figures are main-thread WALL time. With pinned
 * staging the DMA is asynchronous, so its real wall cost is spread over
 * pin_wait (back-pressure while the next batch waits for a pool entry)
 * and h2d_sync (draining the last batch); h2d_wall alone is then just
 * the enqueue time and is NOT comparable to the h2d_wall. */
static void stream_timing_report(void) {
    fprintf(stderr,
            "hy4: stream load timing: threads=%u pinned=%u groups=%u calls=%llu jobs=%llu batches=%llu "
            "load_wall=%.2fs h2d_wall=%.2fs h2d_enqueue=%.2fs h2d_sync=%.2fs pin_wait=%.2fs "
            "worker_cpu_sum(pread=%.2fs dequant=%.2fs)\n",
            g_stream_threads, g_pinned_alloc_ok && g_stream_pinned ? 1u : 0u,
            g_pin_groups_used, (unsigned long long)g_t_load_calls,
            (unsigned long long)g_t_jobs, (unsigned long long)g_t_batches,
            (double)g_t_load_us / 1e6,
            (double)g_t_h2d_us / 1e6,
            (double)g_t_h2d_enqueue_us / 1e6,
            (double)g_t_h2d_sync_us / 1e6,
            (double)g_t_pin_wait_us / 1e6,
            (double)g_t_pread_us.load() / 1e6,
            (double)g_t_dequant_us.load() / 1e6);
}

/* Chat-daemon profiling: print the routed-expert loader counters
 * accumulated since the previous checkpoint under `label`, then reset
 * them. Main thread, between forwards. No-op unless HY4_STREAM_TIMING is
 * set. The atexit stream_timing_report() then covers only the tail. */
static void stream_load_config(void);
extern "C" void hy4_stream_timing_checkpoint(const char *label) {
    stream_load_config();
    if (!g_stream_timing) return;
    const double MiB = 1024.0 * 1024.0;
    fprintf(stderr,
            "hy4: stream checkpoint [%s]: calls=%llu experts_requested=%llu misses=%llu "
            "hit_rate=%.1f%% l2_hits=%llu pack_reads=%llu spec_issued=%llu spec_hits=%llu spec_wait=%.2fs "
            "miss_read=%.1f MiB load_wall=%.2fs pread_cpu_sum=%.2fs "
            "h2d_enqueue=%.2fs h2d_sync=%.2fs pin_wait=%.2fs eff_read=%.1f MiB/s\n",
            label ? label : "unnamed",
            (unsigned long long)g_t_load_calls,
            (unsigned long long)g_t_req_experts,
            (unsigned long long)g_t_miss_experts,
            g_t_req_experts ? 100.0 * (double)(g_t_req_experts - g_t_miss_experts) /
                              (double)g_t_req_experts : 0.0,
            (unsigned long long)g_t_l2_hits.load(),
            (unsigned long long)g_t_pack_reads.load(),
            (unsigned long long)g_t_spec_issued,
            (unsigned long long)g_t_spec_hits,
            (double)g_t_spec_sync_us / 1e6,
            (double)g_t_miss_bytes / MiB,
            (double)g_t_load_us / 1e6,
            (double)g_t_pread_us.load() / 1e6,
            (double)g_t_h2d_enqueue_us / 1e6,
            (double)g_t_h2d_sync_us / 1e6,
            (double)g_t_pin_wait_us / 1e6,
            g_t_load_us ? ((double)g_t_miss_bytes / MiB) / ((double)g_t_load_us / 1e6) : 0.0);
    fflush(stderr);
    g_t_load_us = 0; g_t_pread_us = 0; g_t_dequant_us = 0;
    g_t_h2d_us = 0; g_t_h2d_enqueue_us = 0; g_t_pin_wait_us = 0; g_t_h2d_sync_us = 0;
    g_t_jobs = 0; g_t_batches = 0; g_t_load_calls = 0;
    g_t_req_experts = 0; g_t_miss_experts = 0; g_t_miss_bytes = 0;
    g_t_spec_issued = 0; g_t_spec_hits = 0; g_t_spec_sync_us = 0;
    g_t_l2_hits.store(0);
    g_t_pack_reads.store(0);
}

static void stream_load_config(void) {
    if (g_stream_config_done) return;
    g_stream_config_done = true;
    const char *s = getenv("HY4_STREAM_THREADS");
    if (s && *s) {
        int t = atoi(s);
        if (t > 0) g_stream_threads = (uint32_t)(t > 64 ? 64 : t);
    } else {
        g_stream_threads = 16;
    }
    const char *p = getenv("HY4_STREAM_PINNED");
    if (p && *p && atoi(p) == 0) g_stream_pinned = false;
    const char *g = getenv("HY4_STREAM_PINNED_GROUPS");
    if (g && *g) {
        int v = atoi(g);
        if (v >= 1) g_stream_pin_groups = (uint32_t)(v > 4 ? 4 : v);
    } else if (g_raw_loader_mode) {
        /* In compressed raw mode, 2 groups of 16 entries cost only ~512 MiB
         * of locked host memory (vs 4.5 GiB in legacy F32 mode) and overlap
         * batch b+1's preads with batch b's DMA + speculative prefetch. */
        g_stream_pin_groups = 2;
    }
    /* Validation aid (NOT a production switch): the synthetic GGUF is
     * F32, which otherwise takes the original batched-expert-prefill work serial chunked
     * ring and never touches the parallel + pinned loader.
     * Forcing it through the quantized loader lets the whole synthetic
     * parity suite and compute-sanitizer cover those code paths too.
     * hy4_dequant_row_dispatch's F32 case is a memcpy, so the bytes
     * arriving on the device are identical. */
    const char *tp = getenv("HY4_STREAM_THREAD_POOL");
    if (tp && *tp && atoi(tp) == 0) g_stream_thread_pool = false;
    const char *ph = getenv("HY4_STREAM_PIPELINED_H2D");
    if (ph && *ph && atoi(ph) == 0) g_stream_pipelined_h2d = false;
    g_stream_force_parallel = getenv("HY4_STREAM_FORCE_PARALLEL") != NULL;
    g_stream_timing = getenv("HY4_STREAM_TIMING") != NULL;
    if (g_stream_timing) atexit(stream_timing_report);
}

/* Forward-declared here for hy4_stream_worker_pool. */
struct hy4_stream_job;
static void stream_load_job_run(hy4_stream_job &j, const hy4_gpu_stream_expert_table *table,
                                hy4_stream_pin_buf *pin);

/* Persistent worker pool for expert pread (+ optional host dequant).
 * Avoids ~29,000 pthread_create/join cycles per 47 tokens and supports
 * per-job completion signalling so the main thread can enqueue each
 * expert's async H2D as soon as its pread finishes (overlapping PCIe
 * DMA with the slower remaining preads in the same batch).
 * All CUDA calls stay strictly on the main thread. */
struct hy4_stream_worker_pool {
    std::mutex mu;
    std::condition_variable cv_work;
    std::condition_variable cv_done;
    std::vector<std::thread> workers;
    bool stop = false;
    uint64_t gen = 0;

    /* Current batch state (written under mu before gen++). */
    hy4_stream_job *jobs = NULL;
    size_t n_jobs = 0;
    const hy4_gpu_stream_expert_table *table = NULL;
    hy4_stream_pin_buf *pin_base = NULL;
    std::atomic<size_t> next_idx{0};
    size_t completed = 0;
    std::vector<size_t> ready_queue;

    void ensure(size_t n_threads) {
        if (workers.size() >= n_threads) return;
        std::lock_guard<std::mutex> lk(mu);
        stop = false;
        while (workers.size() < n_threads) {
            workers.emplace_back([this]() { this->worker_loop(); });
        }
    }

    void shutdown() {
        {
            std::lock_guard<std::mutex> lk(mu);
            if (workers.empty()) return;
            stop = true;
            gen++;
        }
        cv_work.notify_all();
        for (std::thread &t : workers) if (t.joinable()) t.join();
        workers.clear();
    }

    void worker_loop();
};

static hy4_stream_worker_pool g_worker_pool;
static bool g_worker_pool_atexit = false;

static void stream_worker_pool_atexit(void) { g_worker_pool.shutdown(); }

/* allocate/validate the fixed pinned staging pool. `entries` is
 * T x groups; each entry holds the three dequantized F32 parts of ONE
 * expert. Any allocation failure permanently disables pinned staging so
 * the caller falls back to the pageable path instead of aborting
 * a multi-minute real-weight run. */
static int stream_pin_pool_ensure(size_t entries, uint64_t gu_bytes, uint64_t dn_bytes) {
    if (!g_pinned_alloc_ok) return 0;
    if (g_pin_pool.size() >= entries &&
        g_pin_gu_bytes == gu_bytes && g_pin_dn_bytes == dn_bytes) return 1;

    stream_pin_pool_release(); /* drains g_upload_stream before unpinning */
    if (!g_upload_stream) {
        if (cudaStreamCreateWithFlags(&g_upload_stream, cudaStreamNonBlocking) != cudaSuccess) return 0;
    }
    g_pin_pool.assign(entries, hy4_stream_pin_buf{NULL, NULL, NULL, NULL, false});
    for (size_t i = 0; i < entries; i++) {
        hy4_stream_pin_buf &b = g_pin_pool[i];
        if (cudaMallocHost((void **)&b.g, (size_t)gu_bytes) != cudaSuccess ||
            cudaMallocHost((void **)&b.u, (size_t)gu_bytes) != cudaSuccess ||
            cudaMallocHost((void **)&b.d, (size_t)dn_bytes) != cudaSuccess ||
            cudaEventCreateWithFlags(&b.ev, cudaEventDisableTiming) != cudaSuccess) {
            fprintf(stderr, "hy4: stream pinned staging: cudaMallocHost failed for %zu entries "
                            "(%.2f GiB); falling back to pageable H2D\n",
                    entries, (double)entries * (2.0 * gu_bytes + dn_bytes) / (1024.0 * 1024.0 * 1024.0));
            stream_pin_pool_release();
            g_pinned_alloc_ok = false;
            return 0;
        }
    }
    g_pin_gu_bytes = gu_bytes;
    g_pin_dn_bytes = dn_bytes;
    fprintf(stderr, "hy4: stream pinned staging: %zu entries, %.2f GiB locked host memory\n",
            entries, (double)entries * (2.0 * gu_bytes + dn_bytes) / (1024.0 * 1024.0 * 1024.0));
    return 1;
}

/* One parallel worker's output: the three DEQUANTIZED F32 host buffers
 * for one expert, plus the timing split. malloc (not std::vector) on
 * purpose - vector's value-initialisation would memset 3 x 48 MiB per
 * job, and dequant overwrites every element anyway. Pinned staging: when `pin`
 * is non-NULL the buffers are borrowed from the pinned pool instead
 * (`owned == 0`), so the caller must NOT free them. */
struct hy4_stream_job {
    uint32_t uniq_idx, victim;
    int32_t  expert_id;
    uint64_t gate, up, down;
    void *g, *u, *d;          /* F32 dequant output OR raw bytes */
    int ok;
    int owned; /* 1 == malloc()'d pageable fallback, caller frees after H2D */
    int drop_pagecache; /* 1 == reclaim cold one-shot prefill pages after pread */
};

/* ---------------------------------------------------------------------------
 * AoS packed routed-expert sidecar (.hy4pack, opt-in via HY4_EXPERT_PACK=PATH).
 * Turns 3 random pread() seeks (gate/up/down) into ONE contiguous preadv().
 * --------------------------------------------------------------------------- */
static bool     g_pack_init_done = false;
static int      g_pack_fd = -1;
static uint32_t g_pack_n_layers = 0;
static uint32_t g_pack_n_experts = 0;
static std::vector<hy4_pack_entry> g_pack_entries;

static void stream_pack_release(void) {
    if (g_pack_fd >= 0) { close(g_pack_fd); g_pack_fd = -1; }
    g_pack_entries.clear();
    g_pack_n_layers = 0;
    g_pack_n_experts = 0;
    g_pack_init_done = false;
}

static void stream_pack_init(void) {
    if (g_pack_init_done) return;
    g_pack_init_done = true;
    const char *path = getenv("HY4_EXPERT_PACK");
    if (!path || !*path) return;
    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        fprintf(stderr, "hy4: HY4_EXPERT_PACK=%s open failed: %s\n", path, strerror(errno));
        return;
    }
    hy4_pack_header hdr;
    if (pread(fd, &hdr, sizeof(hdr), 0) != (ssize_t)sizeof(hdr) ||
        memcmp(hdr.magic, HY4_PACK_MAGIC, 8) != 0 ||
        hdr.version != HY4_PACK_VERSION ||
        hdr.n_layers == 0 || hdr.n_experts == 0 ||
        hdr.table_entries != (uint64_t)hdr.n_layers * (uint64_t)hdr.n_experts) {
        fprintf(stderr, "hy4: HY4_EXPERT_PACK=%s invalid header\n", path);
        close(fd);
        return;
    }
    std::vector<hy4_pack_entry> entries((size_t)hdr.table_entries);
    const size_t tbytes = entries.size() * sizeof(hy4_pack_entry);
    ssize_t got = pread(fd, entries.data(), tbytes, (off_t)hdr.table_offset);
    if (got != (ssize_t)tbytes) {
        fprintf(stderr, "hy4: HY4_EXPERT_PACK=%s short table read\n", path);
        close(fd);
        return;
    }
    g_pack_fd = fd;
    g_pack_n_layers = hdr.n_layers;
    g_pack_n_experts = hdr.n_experts;
    g_pack_entries.swap(entries);
    fprintf(stderr, "hy4: AoS expert pack enabled: %s (%u layers x %u experts)\n",
            path, g_pack_n_layers, g_pack_n_experts);
}

static int stream_pack_try_preadv(uint32_t layer, int32_t expert_id,
                                  uint64_t raw_gu, uint64_t raw_d,
                                  void *dst_g, void *dst_u, void *dst_d,
                                  int drop_pagecache, uint64_t *pread_us_out) {
    if (g_pack_fd < 0 || expert_id < 0) return -1;
    if (layer >= g_pack_n_layers || (uint32_t)expert_id >= g_pack_n_experts) return -1;
    const hy4_pack_entry &e = g_pack_entries[(size_t)layer * g_pack_n_experts + (size_t)expert_id];
    if (e.offset == 0 || e.gate_bytes != raw_gu || e.up_bytes != raw_gu || e.down_bytes != raw_d)
        return -1;
    const uint64_t total = 2ull * raw_gu + raw_d;
    struct iovec iov[3];
    iov[0].iov_base = dst_g; iov[0].iov_len = (size_t)raw_gu;
    iov[1].iov_base = dst_u; iov[1].iov_len = (size_t)raw_gu;
    iov[2].iov_base = dst_d; iov[2].iov_len = (size_t)raw_d;
    uint64_t t0 = stream_now_us();
    uint64_t done = 0;
    int idx = 0;
    while (done < total) {
        ssize_t r = preadv(g_pack_fd, &iov[idx], 3 - idx, (off_t)(e.offset + done));
        if (r <= 0) {
            if (r < 0 && errno == EINTR) continue;
            fprintf(stderr, "hy4: pack preadv failed at L%u E%d off=%llu: %s\n",
                    layer, expert_id, (unsigned long long)(e.offset + done), strerror(errno));
            return 0;
        }
        done += (uint64_t)r;
        uint64_t adv = (uint64_t)r;
        while (idx < 3 && adv >= iov[idx].iov_len) {
            adv -= iov[idx].iov_len;
            idx++;
        }
        if (idx < 3 && adv > 0) {
            iov[idx].iov_base = (uint8_t *)iov[idx].iov_base + adv;
            iov[idx].iov_len -= (size_t)adv;
        }
    }
    if (pread_us_out) *pread_us_out += stream_now_us() - t0;
#ifdef __linux__
    if (drop_pagecache) {
        (void)posix_fadvise(g_pack_fd, (off_t)e.offset, (off_t)total, POSIX_FADV_DONTNEED);
    }
#else
    (void)drop_pagecache;
#endif
    g_t_pack_reads.fetch_add(1);
    return 1;
}

/* ---------------------------------------------------------------------------
 * Host RAM L2 Compressed Expert Cache (HY4_HOST_EXPERT_CACHE_GIB).
 * Explicit frequency-weighted cyclic (lfu_cyc) host-RAM tier sitting between
 * GPU VRAM L1 and disk/pack storage. Stores exact raw on-disk bytes (0-ULP).
 * --------------------------------------------------------------------------- */
struct hy4_l2_slot {
    uint64_t key;
    uint64_t gate, up, down;
    uint64_t gu_bytes, dn_bytes;
    uint32_t layer;
    int      gate_fd;
    uint64_t freq;
    uint64_t clock;
    uint32_t refcount;
    bool     valid;
    uint8_t *buf;
    uint64_t cap;
};

struct hy4_host_l2_cache {
    std::mutex mu;
    bool       init_done = false;
    bool       enabled = false;
    uint64_t   budget_bytes = 0;
    uint64_t   used_bytes = 0;
    uint64_t   clock = 0;
    std::vector<hy4_l2_slot> slots;
    std::unordered_map<uint64_t, uint32_t> by_key;

    static uint64_t detect_ram_limit_bytes() {
        uint64_t phys = 0;
        long pages = sysconf(_SC_PHYS_PAGES);
        long ps = sysconf(_SC_PAGE_SIZE);
        if (pages > 0 && ps > 0) phys = (uint64_t)pages * (uint64_t)ps;
#ifdef __linux__
        uint64_t cg = 0;
        const char *paths[2] = {
            "/sys/fs/cgroup/memory/memory.limit_in_bytes",
            "/sys/fs/cgroup/memory.max"
        };
        for (int i = 0; i < 2; i++) {
            FILE *fp = fopen(paths[i], "r");
            if (!fp) continue;
            char line[64] = {0};
            if (fgets(line, sizeof(line), fp)) {
                unsigned long long v = 0;
                if (sscanf(line, "%llu", &v) == 1 && v > 0 && v < (1ull << 50)) {
                    cg = (uint64_t)v;
                }
            }
            fclose(fp);
            if (cg > 0) break;
        }
        if (cg > 0 && (phys == 0 || cg < phys)) return cg;
#endif
        return phys;
    }

    void init() {
        std::lock_guard<std::mutex> lk(mu);
        if (init_done) return;
        init_done = true;
        double gib = 0.0;
        const char *env = getenv("HY4_HOST_EXPERT_CACHE_GIB");
        if (env && *env) {
            gib = atof(env);
        }
        if (gib <= 0.0) { enabled = false; return; }
        budget_bytes = (uint64_t)(gib * 1024.0 * 1024.0 * 1024.0);
        enabled = true;
        fprintf(stderr, "hy4: host RAM L2 expert cache: enabled (%.2f GiB budget, lfu_cyc)\n", gib);
    }

    void release() {
        std::lock_guard<std::mutex> lk(mu);
        for (auto &sl : slots) { free(sl.buf); sl.buf = NULL; }
        slots.clear();
        by_key.clear();
        used_bytes = 0;
        clock = 0;
        enabled = false;
        init_done = false;
    }

    bool has_key(uint64_t key) {
        if (!enabled) return false;
        std::lock_guard<std::mutex> lk(mu);
        auto it = by_key.find(key);
        return it != by_key.end() && it->second < slots.size() && slots[it->second].valid;
    }

    int try_read(uint64_t key, int gate_fd, uint32_t layer,
                 uint64_t gate, uint64_t up, uint64_t down,
                 uint64_t raw_gu, uint64_t raw_d,
                 void *dst_g, void *dst_u, void *dst_d) {
        if (!enabled) return 0;
        uint32_t idx = UINT32_MAX;
        uint8_t *ptr = NULL;
        {
            std::lock_guard<std::mutex> lk(mu);
            auto it = by_key.find(key);
            if (it == by_key.end()) return 0;
            idx = it->second;
            hy4_l2_slot &sl = slots[idx];
            if (!sl.valid || sl.gate != gate || sl.up != up || sl.down != down ||
                sl.gate_fd != gate_fd || sl.layer != layer ||
                sl.gu_bytes != raw_gu || sl.dn_bytes != raw_d || !sl.buf) {
                return 0;
            }
            sl.refcount++;
            sl.freq++;
            sl.clock = ++clock;
            ptr = sl.buf;
        }
        memcpy(dst_g, ptr, (size_t)raw_gu);
        memcpy(dst_u, ptr + raw_gu, (size_t)raw_gu);
        memcpy(dst_d, ptr + 2ull * raw_gu, (size_t)raw_d);
        {
            std::lock_guard<std::mutex> lk(mu);
            if (idx < slots.size() && slots[idx].refcount > 0) slots[idx].refcount--;
        }
        g_t_l2_hits.fetch_add(1);
        return 1;
    }

    void insert(uint64_t key, int gate_fd, uint32_t layer,
                uint64_t gate, uint64_t up, uint64_t down,
                uint64_t raw_gu, uint64_t raw_d,
                const void *src_g, const void *src_u, const void *src_d) {
        if (!enabled) return;
        const uint64_t need = 2ull * raw_gu + raw_d;
        if (need == 0 || need > budget_bytes) return;
        uint32_t idx = UINT32_MAX;
        uint8_t *ptr = NULL;
        {
            std::lock_guard<std::mutex> lk(mu);
            if (by_key.count(key)) return;
            if (used_bytes + need <= budget_bytes) {
                uint8_t *nb = (uint8_t *)malloc((size_t)need);
                if (!nb) return;
                hy4_l2_slot sl;
                memset(&sl, 0, sizeof(sl));
                sl.buf = nb;
                sl.cap = need;
                sl.refcount = 1;
                sl.valid = false;
                idx = (uint32_t)slots.size();
                slots.push_back(sl);
                used_bytes += need;
                ptr = nb;
            } else {
                const uint32_t N = g_cycle_layers ? g_cycle_layers : 78u;
                uint64_t best_score = 0;
                uint32_t victim = UINT32_MAX;
                for (uint32_t i = 0; i < slots.size(); i++) {
                    const hy4_l2_slot &sl = slots[i];
                    if (sl.refcount > 0) continue;
                    uint64_t score;
                    if (!sl.valid) {
                        score = UINT64_MAX;
                    } else {
                        const uint64_t dist = (uint64_t)((sl.layer + N - (layer % N) - 1u) % N);
                        const uint64_t fcap = sl.freq > 0xFFFFFFFFull ? 0xFFFFFFFFull : sl.freq;
                        score = ((uint64_t)(sl.freq < 2u) << 62) | (dist << 32) |
                                (uint64_t)(0xFFFFFFFFull - fcap);
                    }
                    if (victim == UINT32_MAX || score > best_score) {
                        best_score = score;
                        victim = i;
                        if (score == UINT64_MAX) break;
                    }
                }
                if (victim == UINT32_MAX) return;
                hy4_l2_slot &sl = slots[victim];
                if (sl.valid) by_key.erase(sl.key);
                sl.valid = false;
                if (sl.cap < need) {
                    uint8_t *nb = (uint8_t *)realloc(sl.buf, (size_t)need);
                    if (!nb) return;
                    used_bytes += (need - sl.cap);
                    sl.buf = nb;
                    sl.cap = need;
                }
                sl.refcount = 1;
                idx = victim;
                ptr = sl.buf;
            }
        }
        memcpy(ptr, src_g, (size_t)raw_gu);
        memcpy(ptr + raw_gu, src_u, (size_t)raw_gu);
        memcpy(ptr + 2ull * raw_gu, src_d, (size_t)raw_d);
        {
            std::lock_guard<std::mutex> lk(mu);
            if (idx < slots.size()) {
                hy4_l2_slot &sl = slots[idx];
                sl.key = key;
                sl.gate = gate; sl.up = up; sl.down = down;
                sl.gu_bytes = raw_gu; sl.dn_bytes = raw_d;
                sl.layer = layer; sl.gate_fd = gate_fd;
                sl.freq = 1;
                sl.clock = ++clock;
                sl.valid = true;
                by_key[key] = idx;
                if (sl.refcount > 0) sl.refcount--;
            }
        }
    }
};

static hy4_host_l2_cache g_host_l2;

static int stream_pread_checked(int fd, uint8_t *dst, uint64_t offset, uint64_t bytes) {
    ssize_t got = pread(fd, dst, (size_t)bytes, (off_t)offset);
    if (got < 0 || (uint64_t)got != bytes) {
        fprintf(stderr, "hy4: stream parallel read failed at offset %llu (%zd/%llu bytes): %s\n",
                (unsigned long long)offset, got, (unsigned long long)bytes, strerror(errno));
        return 0;
    }
    return 1;
}

static void stream_load_job_run(hy4_stream_job &j, const hy4_gpu_stream_expert_table *table,
                                hy4_stream_pin_buf *pin) {
    const uint64_t n_gu = table->gate_elements, n_d = table->down_elements;
    const uint64_t raw_gu = table->gate_expert_bytes, raw_d = table->down_expert_bytes;
    const bool raw_mode = g_raw_loader_active;
    /* In raw mode each host buffer holds exactly ONE part's on-disk bytes;
     * in the F32-window phase baseline it holds one part's dequantized F32 matrix. */
    const uint64_t part_gu = raw_mode ? raw_gu : n_gu * sizeof(float);
    const uint64_t part_dn = raw_mode ? raw_d  : n_d  * sizeof(float);
    j.ok = 0;
    if (pin) {
        j.g = pin->g; j.u = pin->u; j.d = pin->d; j.owned = 0;
    } else {
        j.g = malloc((size_t)part_gu);
        j.u = malloc((size_t)part_gu);
        j.d = malloc((size_t)part_dn);
        j.owned = 1;
    }

    uint64_t pread_us = 0, dequant_us = 0;
    if (raw_mode) {
        /* three INDEPENDENT raw buffers (no shared scratch
         * to overwrite), and NO hy4_dequant_row_dispatch at all. The GPU
         * does that work later, once, per expert use. */
        if (!j.g || !j.u || !j.d) {
            fprintf(stderr, "hy4: raw loader: host buffer alloc failed\n");
            if (j.owned) { free(j.g); free(j.u); free(j.d); }
            j.g = j.u = j.d = NULL;
            return;
        }
        const uint64_t l2_key = stream_slot_key(j.gate, table->gate_fd, table->layer);
        if (g_host_l2.try_read(l2_key, table->gate_fd, table->layer,
                               j.gate, j.up, j.down, raw_gu, raw_d,
                               j.g, j.u, j.d)) {
            j.ok = 1;
            return;
        }
        const bool drop_os_pc = (j.drop_pagecache != 0);
        int pack_rc = stream_pack_try_preadv(table->layer, j.expert_id, raw_gu, raw_d,
                                             j.g, j.u, j.d, drop_os_pc ? 1 : 0, &pread_us);
        if (pack_rc >= 0) {
            j.ok = pack_rc;
        } else {
            auto raw_part = [&](int fd, uint64_t off, uint64_t n, void *dst) -> int {
                uint64_t a = stream_now_us();
                if (!stream_pread_checked(fd, (uint8_t *)dst, off, n)) return 0;
                pread_us += stream_now_us() - a;
#ifdef __linux__
                if (drop_os_pc) {
                    const uint64_t ps = 4096ull;
                    const uint64_t a_off = (off + ps - 1ull) & ~(ps - 1ull);
                    const uint64_t e_off = (off + n) & ~(ps - 1ull);
                    if (e_off > a_off)
                        (void)posix_fadvise(fd, (off_t)a_off, (off_t)(e_off - a_off), POSIX_FADV_DONTNEED);
                }
#endif
                return 1;
            };
            j.ok = raw_part(table->gate_fd, j.gate, raw_gu, j.g) &&
                   raw_part(table->up_fd,   j.up,   raw_gu, j.u) &&
                   raw_part(table->down_fd, j.down, raw_d,  j.d);
        }
        if (j.ok && !j.drop_pagecache && g_host_l2.enabled) {
            g_host_l2.insert(l2_key, table->gate_fd, table->layer,
                             j.gate, j.up, j.down, raw_gu, raw_d,
                             j.g, j.u, j.d);
        }
    } else {
        const uint64_t raw_max = raw_gu > raw_d ? raw_gu : raw_d;
        uint8_t *raw = (uint8_t *)malloc((size_t)raw_max);
        if (!j.g || !j.u || !j.d || !raw) {
            fprintf(stderr, "hy4: stream parallel load: host buffer alloc failed\n");
            if (j.owned) { free(j.g); free(j.u); free(j.d); }
            free(raw);
            j.g = j.u = j.d = NULL;
            return;
        }
        /* `raw` is reused for all three parts, so each part MUST be
         * dequantized into its own F32 buffer before the next pread. */
        auto part = [&](int fd, uint64_t off, uint64_t raw_n, uint32_t type,
                        uint64_t n_el, void *dst) -> int {
            uint64_t a = stream_now_us();
            if (!stream_pread_checked(fd, raw, off, raw_n)) return 0;
            uint64_t b = stream_now_us();
            if (!hy4_dequant_row_dispatch(type, raw, (float *)dst, n_el)) return 0;
            uint64_t c = stream_now_us();
            pread_us += b - a;
            dequant_us += c - b;
            return 1;
        };
        j.ok = part(table->gate_fd, j.gate, raw_gu, table->gate_type, n_gu, j.g) &&
               part(table->up_fd,   j.up,   raw_gu, table->gate_type, n_gu, j.u) &&
               part(table->down_fd, j.down, raw_d,  table->down_type, n_d,  j.d);
        free(raw);
    }
    g_t_pread_us.fetch_add(pread_us);
    g_t_dequant_us.fetch_add(dequant_us);
}

void hy4_stream_worker_pool::worker_loop() {
    uint64_t seen = 0;
    for (;;) {
        {
            std::unique_lock<std::mutex> lk(mu);
            cv_work.wait(lk, [&]() { return stop || gen != seen; });
            if (stop) return;
            seen = gen;
        }
        for (;;) {
            size_t k;
            {
                std::lock_guard<std::mutex> lk(mu);
                if (next_idx >= n_jobs) break;
                k = next_idx++;
            }
            stream_load_job_run(jobs[k], table, pin_base ? &pin_base[k] : NULL);
            {
                std::lock_guard<std::mutex> lk(mu);
                ready_queue.push_back(k);
                completed++;
            }
            cv_done.notify_one();
        }
    }
}

/* ---------------------------------------------------------------------------
 * Public contract (hy4_gpu.h).
 * --------------------------------------------------------------------------- */

extern "C" int hy4_gpu_set_model_fd(int fd) {
    g_model_fd = fd;
    return 0;
}

extern "C" uint32_t hy4_gpu_stream_expert_cache_configured_count(void) { return g_cache_budget; }
extern "C" uint32_t hy4_gpu_stream_expert_cache_current_count(void) { return (uint32_t)g_slots.size(); }

static void stream_raw_loader_config(void);
static int stream_reuse_geometry(const hy4_gpu_stream_expert_table *table,
                                 uint64_t *gate_stride_out,
                                 uint64_t *down_max_out,
                                 uint64_t *worst_bps_out,
                                 uint64_t *on_disk_down_max_out = NULL);

extern "C" uint32_t hy4_gpu_stream_expert_cache_capacity_for_table(
        const hy4_gpu_stream_expert_table *table) {
    stream_raw_loader_config();
    if (!table || !g_raw_loader_mode || !g_cache_budget_bytes)
        return g_cache_budget;
    if (g_cache_reuse_mode) {
        uint64_t gs = 0, ds = 0, worst = 0;
        if (stream_reuse_geometry(table, &gs, &ds, &worst, NULL) && worst) {
            uint64_t n = g_cache_budget_bytes / worst;
            if (n > 4096) n = 4096;
            if (n > 0) return (uint32_t)n;
        }
    }
    hy4_stream_part_spec gs, ds;
    memset(&gs, 0, sizeof(gs));
    gs.type = table->gate_type; gs.elements = table->gate_elements;
    gs.on_disk_bytes = table->gate_expert_bytes;
    const bool want_tc = g_raw_loader_mode && g_transcode_q4k_mode &&
                         table->gate_type == HY4_TENSOR_IQ2_XS &&
                         (table->down_type == HY4_TENSOR_Q4_K || table->down_type == HY4_TENSOR_Q6_K);
    ds = stream_effective_down_spec(table, want_tc);
    hy4_stream_cache_layout probe;
    if (hy4_stream_cache_layout_compute(&probe, &gs, &ds, 1, 0) &&
        probe.raw_bytes_per_slot) {
        uint64_t n = g_cache_budget_bytes / probe.raw_bytes_per_slot;
        if (n > 4096) n = 4096;
        if (n > 0) return (uint32_t)n;
    }
    return g_cache_budget;
}

extern "C" void hy4_gpu_set_streaming_expert_cache_budget(uint32_t experts) { g_cache_budget = experts; }
extern "C" void hy4_gpu_set_streaming_expert_cache_expert_bytes(uint64_t bytes) { g_cache_expert_bytes = bytes; }

extern "C" void hy4_gpu_stream_expert_cache_reset_route_hotness(void) {
    for (auto &slot : g_slots) slot.used = 0;
    g_slot_by_gate.clear();
    g_clock = 1;
}

static struct {
    bool active = false;
    hy4_gpu_stream_expert_table table;
    std::vector<hy4_stream_job> jobs;
    size_t group_base = 0;
    uint64_t gu_bytes = 0, dn_bytes = 0;
    uint64_t stamp = 0;
} g_speculate;

static void stream_speculate_finish(bool cancel, bool *queued_h2d_out = NULL);

extern "C" void hy4_gpu_stream_expert_cache_release_resident(void) {
    stream_speculate_finish(true, NULL);
    hy4_gpu_stream_expert_cache_prefetch_finish(true); /* cancel + fully tear down any in-flight background load first */
    if (g_upload_stream) cudaStreamSynchronize(g_upload_stream);
    stream_cache_release_device_memory();
    stream_stage_pool_release();
    g_host_l2.release();
    stream_pack_release();
    hy4_cuda_dequant_scratch_release();
}

extern "C" void hy4_gpu_stream_expert_cache_slot_pointers(
        hy4_gpu_tensor **gate_out, hy4_gpu_tensor **up_out,
        hy4_gpu_tensor **down_out, hy4_gpu_tensor **slot_selected_ids_out) {
    if (gate_out) *gate_out = g_gate_cache;
    if (up_out) *up_out = g_up_cache;
    if (down_out) *down_out = g_down_cache;
    if (slot_selected_ids_out) *slot_selected_ids_out = g_slot_selected_ids;
}

/* read-only introspection (see hy4_gpu.h). The returned
 * layout pointer aliases g_layout and is invalidated by
 * hy4_gpu_stream_expert_cache_release_resident()/a cache resize. */
extern "C" const hy4_stream_cache_layout *hy4_gpu_stream_expert_cache_layout(void) {
    return g_layout.valid ? &g_layout : NULL;
}

extern "C" void hy4_gpu_stream_expert_cache_raw_pointers(
        hy4_gpu_tensor **gate_out, hy4_gpu_tensor **up_out,
        hy4_gpu_tensor **down_out) {
    if (gate_out) *gate_out = g_raw_gate_cache;
    if (up_out)   *up_out   = g_raw_up_cache;
    if (down_out) *down_out = g_raw_down_cache;
}

/* The two routed `down` types a model alternates between: IQ2_XS/Q2_K in
 * the Hy4-preview IQ2_XS GGUF, Q4_K/Q6_K in the official Hy4-IQ2 GGUF.
 * Slots are sized for the larger of the pair, so a switch inside the
 * family can keep the device regions. Unknown types: no reuse. */
static int stream_reuse_down_family(uint32_t down_type, uint32_t out[2]) {
    uint32_t a, b;
    if (down_type == HY4_TENSOR_Q2_K || down_type == HY4_TENSOR_IQ2_XS) {
        a = HY4_TENSOR_Q2_K; b = HY4_TENSOR_IQ2_XS;
    } else if (down_type == HY4_TENSOR_Q4_K || down_type == HY4_TENSOR_Q6_K) {
        a = HY4_TENSOR_Q4_K; b = HY4_TENSOR_Q6_K;
    } else {
        return 0;
    }
    if (out) { out[0] = a; out[1] = b; }
    return 1;
}

/* derive BOTH down geometries from the model's element
 * count and hy4_stream_layout.h's registered block geometry. NO byte
 * literal is introduced. The current type's derived on-disk size MUST
 * equal table->down_expert_bytes, otherwise this tier is not the one
 * the stride-cache study survey described and reuse is refused (fail-closed). */
static int stream_reuse_geometry(const hy4_gpu_stream_expert_table *table,
                                 uint64_t *gate_stride_out,
                                 uint64_t *down_max_out,
                                 uint64_t *worst_bps_out,
                                 uint64_t *on_disk_down_max_out) {
    if (!table || !table->gate_elements || !table->down_elements) return 0;
    hy4_stream_part_spec gs;
    memset(&gs, 0, sizeof(gs));
    gs.type = table->gate_type; gs.elements = table->gate_elements;
    gs.on_disk_bytes = table->gate_expert_bytes;
    hy4_stream_part_layout gp;
    if (!hy4_stream_part_layout_compute(&gp, &gs)) return 0;

    uint64_t down_max = 0, on_disk_down_max = 0, worst_bps = 0;
    uint32_t types[2];
    if (!stream_reuse_down_family(table->down_type, types)) return 0;
    const bool tc_q4k = g_transcode_q4k_mode && g_raw_loader_mode &&
                        table->gate_type == HY4_TENSOR_IQ2_XS &&
                        (table->down_type == HY4_TENSOR_Q4_K || table->down_type == HY4_TENSOR_Q6_K);
    for (int i = 0; i < 2; i++) {
        uint32_t be = 0, bb = 0;
        if (!hy4_stream_block_geometry(types[i], &be, &bb)) return 0;
        if (!be || !bb || table->down_elements % (uint64_t)be) return 0;
        uint64_t blocks = table->down_elements / (uint64_t)be;
        if (blocks > UINT64_MAX / (uint64_t)bb) return 0;
        uint64_t on_disk = blocks * (uint64_t)bb;
        hy4_stream_part_spec ds;
        memset(&ds, 0, sizeof(ds));
        ds.type = types[i]; ds.elements = table->down_elements;
        ds.on_disk_bytes = on_disk;
        hy4_stream_part_layout dp;
        if (!hy4_stream_part_layout_compute(&dp, &ds)) return 0;
        if (types[i] == table->down_type && on_disk != table->down_expert_bytes)
            return 0;
        if (dp.raw_stride > on_disk_down_max) on_disk_down_max = dp.raw_stride;
        if (tc_q4k && types[i] == HY4_TENSOR_Q6_K) continue; /* stored as Q4_K in VRAM */
        if (dp.raw_stride > down_max) down_max = dp.raw_stride;
        uint64_t bps = gp.raw_stride * 2 + dp.raw_stride;
        if (bps > worst_bps) worst_bps = bps;
    }
    if (!down_max || !on_disk_down_max || !worst_bps || !gate_stride_out ||
        !down_max_out || !worst_bps_out) return 0;
    *gate_stride_out  = gp.raw_stride;
    *down_max_out     = down_max;
    *worst_bps_out    = worst_bps;
    if (on_disk_down_max_out) *on_disk_down_max_out = on_disk_down_max;
    return 1;
}

/* Recompute the fail-closed whitelist for this cache generation. */
static void stream_reuse_prepare(const hy4_gpu_stream_expert_table *table,
                                 uint32_t min_slots) {
    g_cache_reuse_active = false;
    g_reuse_capacity = 0;
    g_reuse_down_stride = 0;
    g_reuse_on_disk_down_max = 0;
    g_reuse_gate_stride = 0;
    if (!g_cache_reuse_mode || !g_raw_loader_mode || !g_cache_budget_bytes) return;
    if (!table || table->gate_type != HY4_TENSOR_IQ2_XS) return;
    if (!stream_reuse_down_family(table->down_type, NULL)) return;
    uint64_t gs = 0, ds = 0, worst = 0, od_max = 0;
    if (!stream_reuse_geometry(table, &gs, &ds, &worst, &od_max)) return;
    uint64_t n = g_cache_budget_bytes / worst;
    if (n > 4096) n = 4096;
    if (!n || n < (uint64_t)min_slots) return;
    g_reuse_gate_stride = gs;
    g_reuse_down_stride = ds;
    g_reuse_on_disk_down_max = od_max;
    g_reuse_capacity = (uint32_t)n;
    g_cache_reuse_active = true;
}

/* On a down-type switch, KEEP the three device regions and invalidate
 * every logical slot. Returns 1 ONLY when it actually handled the call;
 * 0 means the original path must run (including the very first alloc). */
static int stream_reuse_try_retype(const hy4_gpu_stream_expert_table *table,
                                   uint32_t min_slots) {
    if (!g_cache_reuse_active || !g_raw_loader_active) return 0;
    if (min_slots > g_reuse_capacity || !table) return 0;
    if (!g_raw_gate_cache || !g_raw_gate_cache->dev_ptr ||
        !g_raw_up_cache   || !g_raw_up_cache->dev_ptr ||
        !g_raw_down_cache || !g_raw_down_cache->dev_ptr) return 0;
    if (!g_gate_cache || !g_up_cache || !g_down_cache) return 0;
    if (g_down_type == table->down_type &&
        g_gate_type == table->gate_type &&
        g_down_elements == table->down_elements &&
        g_gate_elements == table->gate_elements) return 0;

    const uint32_t capacity = g_reuse_capacity;
    hy4_stream_part_spec gs, ds;
    memset(&gs, 0, sizeof(gs));
    gs.type = table->gate_type; gs.elements = table->gate_elements;
    gs.on_disk_bytes = table->gate_expert_bytes;
    const bool want_tc = g_raw_loader_active && g_transcode_q4k_mode &&
                         table->gate_type == HY4_TENSOR_IQ2_XS &&
                         (table->down_type == HY4_TENSOR_Q4_K || table->down_type == HY4_TENSOR_Q6_K);
    ds = stream_effective_down_spec(table, want_tc);

    hy4_stream_cache_layout L;
    if (!hy4_stream_cache_layout_compute(&L, &gs, &ds, capacity, capacity)) return 0;
    L.down.raw_stride = g_reuse_down_stride;
    L.raw_bytes_per_slot = L.gate.raw_stride + L.up.raw_stride + L.down.raw_stride;
    L.raw_total_bytes = (uint64_t)capacity * L.raw_bytes_per_slot;
    if (L.gate.raw_stride != g_reuse_gate_stride ||
        L.up.raw_stride   != g_reuse_gate_stride) return 0;
    if (g_raw_gate_cache->bytes < (uint64_t)capacity * L.gate.raw_stride ||
        g_raw_up_cache->bytes   < (uint64_t)capacity * L.up.raw_stride ||
        g_raw_down_cache->bytes < (uint64_t)capacity * L.down.raw_stride) return 0;

    /* No cudaFree / cudaMalloc here. Every previously loaded expert is
     * of the OLD type, so it MUST be forgotten before the next expand. */
    /* KEEP the 144 MiB F32 window on a down-type
     * switch. hy4_window_layout_id_of() normalises the type-dependent
     * fields, dequant_expand fully overwrites all three buffers on
     * EVERY use, raw device pointers are re-fetched per expand, and
     * g_win_keys is only a size bound under the raw loader (A38-4).
     * OFF: the original unconditional release runs, byte-for-byte. */
    const int kept = hy4_gpu_stream_expert_cache_stable_alloc_active() != 0;
    if (!kept)
        hy4_gpu_stream_expert_cache_window_release();
    /* keep the already-loaded slots across
     * a down-type switch. OFF => the FOUR original invalidation lines run
     * byte-for-byte unchanged. ON => only the layout/type metadata below
     * changes; every live slot stays, and is re-validated on each hit by
     * the three guards documented at g_keep_slots_mode. */
    const int keep_slots = kept && g_keep_slots_mode;
    const bool quiet_chatd = getenv("HY4_CHATD") != NULL && getenv("HY4_STREAM_VERBOSE") == NULL;
    static int chatd_retype_logged = 0;
    if (!keep_slots) {
        g_slots.assign(capacity, hy4_stream_slot{0, 0, 0, 0, -1, UINT32_MAX, false});
        g_raw_keys.assign(capacity, hy4_stream_raw_key{0, 0, 0, 0});
        g_slot_by_gate.clear();
        g_clock = 1;
        g_need_stream0_fence = true;
    } else if (!quiet_chatd || chatd_retype_logged < 2) {
        fprintf(stderr, "hy4: ST61A KEEP_SLOTS slots_kept=%zu entries=%zu\n",
                g_slots.size(), g_slot_by_gate.size());
    }
    g_layout = L;

    g_gate_expert_bytes = table->gate_expert_bytes;
    g_down_expert_bytes = table->down_expert_bytes;
    g_gate_type = table->gate_type;
    g_down_type = table->down_type;
    g_gate_elements = table->gate_elements;
    g_down_elements = table->down_elements;

    if (!quiet_chatd || chatd_retype_logged < 2) {
        chatd_retype_logged++;
        fprintf(stderr,
                "hy4: ST33A REUSE down=%s slots=%u stride=%llu "
                "region_kept=1 slots_cleared=%d window_released=%d\n",
                stream_quant_name(table->down_type), capacity,
                (unsigned long long)g_reuse_down_stride, keep_slots ? 0 : 1, kept ? 0 : 1);
        if (kept)
            fprintf(stderr,
                    "hy4: ST39A STABLE window_kept=1 pin_pool_kept=1 dn_cap=%llu\n",
                    (unsigned long long)g_reuse_down_stride);
    }
    return 1;
}

static int stream_ensure_cache_sized(const hy4_gpu_stream_expert_table *table, uint32_t min_slots) {
    stream_raw_loader_config(); /* one-shot env read + forced compressed-layout/window prereqs */

    /* Stride-reuse opt-in ONLY. With the env unset/0 NEITHER helper is
     * called and the code below is byte-for-byte the default path. */
    if (g_cache_reuse_mode) {
        stream_reuse_prepare(table, min_slots);
        if (stream_reuse_try_retype(table, min_slots)) return 1;
    }
    if (g_gate_cache && g_gate_elements == table->gate_elements &&
        g_down_elements == table->down_elements &&
        g_gate_type == table->gate_type && g_down_type == table->down_type &&
        g_slots.size() >= min_slots) {
        return 1; /* already sized correctly, nothing to do */
    }
    stream_cache_release_device_memory();

    uint32_t capacity = g_cache_budget > min_slots ? g_cache_budget : min_slots;
    if (capacity == 0) capacity = min_slots;

    /* when the loader uploads COMPRESSED bytes, the VRAM cap
     * is divided by the compressed per-slot cost, not the F32 one. The
     * byte budget is set only by configure_streaming_cache(); slot-based
     * callers (--stream-test) keep their exact old semantics. */
    g_raw_loader_active = g_raw_loader_mode;
    if (g_raw_loader_active && g_cache_budget_bytes) {
        hy4_stream_part_spec gs, ds;
        memset(&gs, 0, sizeof(gs));
        gs.type = table->gate_type; gs.elements = table->gate_elements;
        gs.on_disk_bytes = table->gate_expert_bytes;
        const bool want_tc = g_transcode_q4k_mode &&
                             table->gate_type == HY4_TENSOR_IQ2_XS &&
                             (table->down_type == HY4_TENSOR_Q4_K || table->down_type == HY4_TENSOR_Q6_K);
        ds = stream_effective_down_spec(table, want_tc);
        hy4_stream_cache_layout probe;
        if (hy4_stream_cache_layout_compute(&probe, &gs, &ds, min_slots, 0) &&
            probe.raw_bytes_per_slot) {
            uint64_t n = g_cache_budget_bytes / probe.raw_bytes_per_slot;
            if (n > 4096) n = 4096; /* defensive cap: 4096 * 10.9 MiB = 43 GiB */
            uint32_t raw_cap = (uint32_t)n;
            capacity = raw_cap > min_slots ? raw_cap : min_slots;
        }
    }

    /* Stride-reuse opt-in ONLY: pin the slot count to the WORST
     * per-slot cost. OFF: no-op, the original block above is unchanged. */
    if (g_cache_reuse_active && g_cache_budget_bytes)
        capacity = g_reuse_capacity;

    /* slot_pointers() has a non-NULL contract with both MoE kernels and
     * --stream-test, so these three DESCRIPTORS always exist. In the raw-loader phase the
     * F32 device allocation behind them is retired (dev_ptr == NULL) and
     * the window is the only legal weight source. */
    g_gate_cache = (hy4_gpu_tensor *)malloc(sizeof(hy4_gpu_tensor));
    g_up_cache = (hy4_gpu_tensor *)malloc(sizeof(hy4_gpu_tensor));
    g_down_cache = (hy4_gpu_tensor *)malloc(sizeof(hy4_gpu_tensor));
    if (!g_gate_cache || !g_up_cache || !g_down_cache) { stream_cache_release_device_memory(); return 0; }
    memset(g_gate_cache, 0, sizeof(hy4_gpu_tensor));
    memset(g_up_cache,   0, sizeof(hy4_gpu_tensor));
    memset(g_down_cache, 0, sizeof(hy4_gpu_tensor));

    if (g_raw_loader_active) {
        fprintf(stderr,
                "hy4: stream expert cache: %u RAW slots (%.2f GiB compressed budget), "
                "F32 cache RETIRED\n",
                capacity, (double)g_cache_budget_bytes / (1024.0 * 1024.0 * 1024.0));
    } else {
        /* Device slot stride is the DEQUANTIZED F32 size (elements*4), NOT
         * table->gate_expert_bytes/down_expert_bytes (the ON-DISK size) -
         * see hy4_gpu_stream_expert_table's comment in hy4_gpu.h and this
         * file's g_gate_elements/g_down_elements declaration for why these
         * generally differ for a real quantized GGUF. Every consumer
         * kernel reads these slots as plain F32 GEMV weight matrices. */
        g_gate_cache->bytes = (uint64_t)capacity * table->gate_elements * sizeof(float);
        g_up_cache->bytes = (uint64_t)capacity * table->gate_elements * sizeof(float);
        g_down_cache->bytes = (uint64_t)capacity * table->down_elements * sizeof(float);

        if (cudaMalloc(&g_gate_cache->dev_ptr, (size_t)g_gate_cache->bytes) != cudaSuccess ||
            cudaMalloc(&g_up_cache->dev_ptr, (size_t)g_up_cache->bytes) != cudaSuccess ||
            cudaMalloc(&g_down_cache->dev_ptr, (size_t)g_down_cache->bytes) != cudaSuccess) {
            fprintf(stderr, "hy4: stream expert cache: cudaMalloc failed for %u slots (%.2f GiB gate+up+down)\n",
                    capacity, (double)(g_gate_cache->bytes * 2 + g_down_cache->bytes) / (1024.0 * 1024.0 * 1024.0));
            stream_cache_release_device_memory();
            return 0;
        }
        fprintf(stderr, "hy4: stream expert cache: %u slots, %.2f GiB\n", capacity,
                (double)(g_gate_cache->bytes * 2 + g_down_cache->bytes) / (1024.0 * 1024.0 * 1024.0));
    }

    g_slots.assign(capacity, hy4_stream_slot{0, 0, 0, 0, -1, UINT32_MAX, false});
    g_raw_keys.assign(capacity, hy4_stream_raw_key{0, 0, 0, 0});
    g_gate_expert_bytes = table->gate_expert_bytes;
    g_down_expert_bytes = table->down_expert_bytes;
    g_gate_type = table->gate_type;
    g_down_type = table->down_type;
    g_gate_elements = table->gate_elements;
    g_down_elements = table->down_elements;

    /* Describe the compressed layout for this table and
     * allocate the region. In the layout-only phase failure only disables the inert
     * companion; in the raw-loader phase the compressed region IS the cache, so failure is
     * a hard error rather than a silent fallback to retired F32 weights. */
    const int raw_ok = stream_raw_cache_ensure(table, capacity);
    if (g_raw_loader_active && (!raw_ok || !g_layout.valid || !g_layout.raw_slot_count ||
                                !g_raw_gate_cache || !g_raw_gate_cache->dev_ptr ||
                                !g_raw_up_cache || !g_raw_up_cache->dev_ptr ||
                                !g_raw_down_cache || !g_raw_down_cache->dev_ptr)) {
        fprintf(stderr, "hy4: raw loader: compressed region unavailable; aborting "
                        "(no F32 cache is allocated in this mode)\n");
        stream_cache_release_device_memory();
        return 0;
    }
    return 1;
}

static int stream_ensure_selected_ids_sized(uint32_t n) {
    if (g_slot_selected_ids && g_slot_selected_capacity >= n) return 1;
    if (g_slot_selected_ids) { cudaFree(g_slot_selected_ids->dev_ptr); free(g_slot_selected_ids); g_slot_selected_ids = NULL; }
    g_slot_selected_ids = (hy4_gpu_tensor *)malloc(sizeof(hy4_gpu_tensor));
    if (!g_slot_selected_ids) return 0;
    g_slot_selected_ids->bytes = (uint64_t)n * sizeof(int32_t);
    if (cudaMalloc(&g_slot_selected_ids->dev_ptr, (size_t)g_slot_selected_ids->bytes) != cudaSuccess) {
        free(g_slot_selected_ids);
        g_slot_selected_ids = NULL;
        return 0;
    }
    g_slot_selected_capacity = n;
    return 1;
}

extern "C" int hy4_gpu_stream_expert_cache_begin_selected_load(
        const hy4_gpu_stream_expert_table *table,
        const int32_t                     *selected_ids,
        uint32_t                            n_selected) {
    /* Validates the table's own per-tensor fds (the real-weight bring-up's
     * multi-shard streaming fix, 2026-11-07) - g_model_fd is no longer
     * consulted here at all; see hy4_gpu_stream_expert_table's comment
     * in hy4_gpu.h for why a single global fd cannot be correct for a
     * real multi-shard GGUF. */
    if (!table || !selected_ids || !n_selected) return 0;
    if (table->gate_fd < 0 || table->up_fd < 0 || table->down_fd < 0) return 0;
    if (table->gate_expert_bytes == 0 || table->down_expert_bytes == 0) return 0;

    stream_load_config();
    const bool can_merge_spec =
        g_speculate.active && g_raw_loader_active && g_cache_reuse_active &&
        g_stream_thread_pool && g_stream_pinned && g_pinned_alloc_ok &&
        g_speculate.table.layer == table->layer &&
        g_speculate.table.gate_fd == table->gate_fd &&
        g_speculate.gu_bytes == table->gate_expert_bytes &&
        g_speculate.dn_bytes == table->down_expert_bytes &&
        (g_speculate.jobs.size() + (size_t)n_selected <= g_stream_threads);

    bool spec_queued_h2d = false;
    if (!can_merge_spec) {
        stream_speculate_finish(false, &spec_queued_h2d);
    }

    /* Deduplicate (several selected tokens in a batch may pick the same
     * expert) - mirrors ds4's expert_to_slot/unique construction. */
    std::vector<int32_t> unique;
    std::vector<int32_t> remap(n_selected);
    std::unordered_map<int32_t, int32_t> expert_to_unique;
    for (uint32_t i = 0; i < n_selected; i++) {
        int32_t expert = selected_ids[i];
        if (expert < 0 || (uint32_t)expert >= table->n_total_expert) {
            fprintf(stderr, "hy4: stream expert id %d outside 0..%u at layer %u\n",
                    expert, table->n_total_expert, table->layer);
            return 0;
        }
        auto it = expert_to_unique.find(expert);
        if (it == expert_to_unique.end()) {
            expert_to_unique[expert] = (int32_t)unique.size();
            remap[i] = (int32_t)unique.size();
            unique.push_back(expert);
        } else {
            remap[i] = it->second;
        }
    }

    if (!stream_ensure_cache_sized(table, (uint32_t)unique.size())) return 0;
    if (!stream_ensure_selected_ids_sized(n_selected)) return 0;

    if (g_clock >= UINT64_MAX - (uint64_t)unique.size() - 1) hy4_gpu_stream_expert_cache_reset_route_hotness();
    uint64_t stamp = ++g_clock;
    g_last_begin_stamp = stamp;

    /* HY4_EXPERT_POLICY=lfu_cyc: count every (layer, expert) request for
     * the frequency-aware victim choice below. Bookkeeping only. */
    stream_policy_config();
    if (g_policy_lfu_cyc) {
        if (table->layer + 1 > g_cycle_layers) g_cycle_layers = table->layer + 1;
        for (size_t i = 0; i < unique.size(); i++) {
            uint64_t gate = table->gate_offset + (uint64_t)unique[i] * table->gate_expert_bytes;
            g_expert_freq[stream_slot_key(gate, table->gate_fd, table->layer)]++;
        }
    }

    std::vector<int32_t> slot_for_unique(unique.size(), -1);
    /* Protect every hit first - a miss must not evict a slot this same
     * call already needs (mirrors ds4's two-pass hit-then-miss order). */
    for (size_t i = 0; i < unique.size(); i++) {
        uint64_t gate = table->gate_offset + (uint64_t)unique[i] * table->gate_expert_bytes;
        const uint64_t key = stream_slot_key(gate, table->gate_fd, table->layer);
        auto it = g_slot_by_gate.find(key);
        if (it != g_slot_by_gate.end()) {
            hy4_stream_slot &slot = g_slots[it->second];
            uint64_t up = table->up_offset + (uint64_t)unique[i] * table->gate_expert_bytes;
            uint64_t down = table->down_offset + (uint64_t)unique[i] * table->down_expert_bytes;
            if (slot.gate != gate || slot.up != up || slot.down != down ||
                (!g_legacy_cache_key &&
                 (slot.gate_fd != table->gate_fd || slot.layer != table->layer))) {
                slot.used = 0; slot.speculated = false; g_slot_by_gate.erase(it);
            } else {
                if (slot.speculated) {
                    g_t_spec_hits++;
                    slot.speculated = false;
                }
                slot_for_unique[i] = (int32_t)it->second;
                slot.used = stamp;
                continue;
            }
        }
        if (can_merge_spec) {
            uint64_t up = table->up_offset + (uint64_t)unique[i] * table->gate_expert_bytes;
            uint64_t down = table->down_offset + (uint64_t)unique[i] * table->down_expert_bytes;
            for (const hy4_stream_job &sj : g_speculate.jobs) {
                if (sj.gate == gate && sj.up == up && sj.down == down) {
                    g_t_spec_hits++;
                    slot_for_unique[i] = (int32_t)sj.victim;
                    g_slots[sj.victim].used = stamp;
                    break;
                }
            }
        }
    }

    /* reserve a victim slot for EVERY miss up front (used=stamp
     * makes it invisible to the next victim scan, exactly as the original
     * per-iteration commit did), then either fill them serially (F32 /
     * HY4_STREAM_THREADS=1 baseline) or in bounded parallel batches.
     * Slot CONTENTS and the gate->slot map are committed only after that
     * expert's pread+dequant+H2D succeeded, so a failed load can never
     * leave a slot that claims to hold valid F32 weights. */
    struct hy4_stream_miss { uint32_t uniq_idx, victim; int32_t expert_id; uint64_t gate, up, down; };
    std::vector<hy4_stream_miss> misses;
    misses.reserve(unique.size());

    /* lfu_cyc victim order, computed ONCE per call over the slots this call
     * does not use (used < stamp): empty slots first; then entries
     * requested only once so far; within each group the entry whose layer
     * is visited farthest in the future (decode walks the layers
     * cyclically, so the layer just finished is a full token away); then
     * the less frequent one. Plain LRU evicts exactly the layer needed
     * next whenever a token's 616 experts exceed the slot count (0% hits
     * measured); this keeps a stable, frequency-weighted working set.
     * Only WHICH slot is reused changes - never the bytes a slot holds. */
    std::vector<std::pair<uint64_t, uint32_t>> lfu_order;
    size_t lfu_next = 0;
    if (g_policy_lfu_cyc) {
        size_t n_miss = 0;
        for (size_t i = 0; i < unique.size(); i++) if (slot_for_unique[i] < 0) n_miss++;
        if (n_miss) {
            const uint32_t N = g_cycle_layers ? g_cycle_layers : 1;
            lfu_order.reserve(g_slots.size());
            const uint64_t protect_stamp = can_merge_spec ? g_speculate.stamp : stamp;
            for (uint32_t j = 0; j < g_slots.size(); j++) {
                const hy4_stream_slot &sl = g_slots[j];
                if (sl.used >= protect_stamp) continue;
                uint64_t score;
                if (sl.used == 0 || sl.layer >= N) {
                    score = UINT64_MAX;
                } else {
                    auto f = g_expert_freq.find(stream_slot_key(sl.gate, sl.gate_fd, sl.layer));
                    const uint64_t freq = f == g_expert_freq.end() ? 0 : f->second;
                    const uint64_t dist = (uint64_t)((sl.layer + N - table->layer - 1) % N);
                    score = ((uint64_t)(freq < 2) << 62) | (dist << 32) |
                            (uint64_t)(0xFFFFFFFFull - (freq > 0xFFFFFFFFull ? 0xFFFFFFFFull : freq));
                }
                lfu_order.push_back(std::make_pair(score, j));
            }
            std::sort(lfu_order.begin(), lfu_order.end(),
                      [](const std::pair<uint64_t, uint32_t> &a,
                         const std::pair<uint64_t, uint32_t> &b) {
                          return a.first != b.first ? a.first > b.first : a.second < b.second;
                      });
        }
    }

    bool any_evicted = false;
    for (size_t i = 0; i < unique.size(); i++) {
        if (slot_for_unique[i] >= 0) continue;
        uint32_t victim = UINT32_MAX;
        if (g_policy_lfu_cyc) {
            const uint64_t protect_stamp = can_merge_spec ? g_speculate.stamp : stamp;
            while (lfu_next < lfu_order.size() && victim == UINT32_MAX) {
                const uint32_t j = lfu_order[lfu_next++].second;
                if (g_slots[j].used < protect_stamp) victim = j;
            }
        } else {
            uint64_t oldest = can_merge_spec ? g_speculate.stamp : stamp;
            for (uint32_t j = 0; j < g_slots.size(); j++) {
                if (g_slots[j].used < oldest) { oldest = g_slots[j].used; victim = j; if (!oldest) break; }
            }
        }
        if (victim == UINT32_MAX) {
            fprintf(stderr, "hy4: stream expert cache exhausted (%zu slots, %zu unique requested)\n",
                    g_slots.size(), unique.size());
            return 0;
        }
        hy4_stream_slot &slot = g_slots[victim];
        if (slot.used) {
            any_evicted = true;
            g_slot_by_gate.erase(stream_slot_key(slot.gate, slot.gate_fd, slot.layer));
        }
        slot.used = stamp;                       /* reserve */
        slot.gate = slot.up = slot.down = 0;    /* not committed yet */
        slot.gate_fd = -1; slot.layer = UINT32_MAX; slot.speculated = false;
        hy4_stream_miss m;
        m.uniq_idx = (uint32_t)i; m.victim = victim; m.expert_id = unique[i];
        m.gate = table->gate_offset + (uint64_t)unique[i] * table->gate_expert_bytes;
        m.up   = table->up_offset   + (uint64_t)unique[i] * table->gate_expert_bytes;
        m.down = table->down_offset + (uint64_t)unique[i] * table->down_expert_bytes;
        misses.push_back(m);
    }
    /* Chat-daemon profiling (HY4_STREAM_TIMING): cache effectiveness.
     * Bookkeeping only - read by hy4_stream_timing_checkpoint(). */
    g_t_req_experts  += unique.size();
    g_t_miss_experts += misses.size();
    g_t_miss_bytes   += (uint64_t)misses.size() *
                        (2ull * table->gate_expert_bytes + table->down_expert_bytes);

    stream_load_config();
    stream_pack_init();
    g_host_l2.init();
    const uint64_t load_t0 = stream_now_us();
    const bool quant_types = table->gate_type != HY4_TENSOR_F32 &&
                             table->down_type != HY4_TENSOR_F32;
    const bool parallel = g_stream_threads > 1 &&
                          (quant_types || g_stream_force_parallel);
    int failed = 0;
    bool pinned_used = false; /* this call queued async H2D that must be drained */

#ifdef __linux__
    if (!misses.empty()) {
        static std::unordered_map<uint64_t, uint8_t> fadv_done;
        const uint64_t fk = ((uint64_t)table->layer << 32) ^ (uint32_t)table->gate_fd;
        if (!fadv_done.count(fk)) {
            fadv_done[fk] = 1;
            const uint64_t gu_all = (uint64_t)table->n_total_expert * table->gate_expert_bytes;
            const uint64_t dn_all = (uint64_t)table->n_total_expert * table->down_expert_bytes;
            (void)posix_fadvise(table->gate_fd, (off_t)table->gate_offset, (off_t)gu_all, POSIX_FADV_RANDOM);
            (void)posix_fadvise(table->up_fd,   (off_t)table->up_offset,   (off_t)gu_all, POSIX_FADV_RANDOM);
            (void)posix_fadvise(table->down_fd, (off_t)table->down_offset, (off_t)dn_all, POSIX_FADV_RANDOM);
        }
    }
#endif

    if (can_merge_spec) {
        /* Non-blocking merged speculation + miss wave: append this layer's
         * remaining misses straight into the in-flight worker pool so all
         * spec and miss preads run concurrently with ZERO spec_wait barrier. */
        const size_t n_spec = g_speculate.jobs.size();
        const size_t n_miss = misses.size();
        const size_t total = n_spec + n_miss;
        const size_t group_base = g_speculate.group_base;
        const uint64_t gu_bytes = g_layout.gate.raw_bytes;
        const uint64_t dn_bytes = table->down_expert_bytes;
        const bool tc_q4k = g_transcode_q4k_active && table->down_type == HY4_TENSOR_Q6_K;
        if (tc_q4k && !stream_transcode_buf_ensure(dn_bytes)) {
            stream_speculate_finish(true, NULL);
            return 0;
        }
        if (n_miss > 0 && (any_evicted || g_need_stream0_fence)) {
            if (!stream_fence_upload_after_stream0()) {
                stream_speculate_finish(true, NULL);
                return 0;
            }
        }
        for (size_t k = 0; k < n_miss; k++) {
            hy4_stream_pin_buf &pb = g_pin_pool[group_base + n_spec + k];
            if (!pb.in_flight) continue;
            uint64_t w0 = stream_now_us();
            cudaError_t ce = cudaEventSynchronize(pb.ev);
            g_t_pin_wait_us += stream_now_us() - w0;
            if (ce != cudaSuccess) { failed = 1; break; }
            pb.in_flight = false;
        }
        if (!failed && n_miss > 0) {
            if (misses.size() > 1) {
                std::sort(misses.begin(), misses.end(),
                          [](const hy4_stream_miss &a, const hy4_stream_miss &b) {
                              return a.gate != b.gate ? a.gate < b.gate : a.uniq_idx < b.uniq_idx;
                          });
            }
            for (size_t k = 0; k < n_miss; k++) {
                hy4_stream_job j;
                j.uniq_idx = misses[k].uniq_idx;
                j.victim   = misses[k].victim;
                j.expert_id = misses[k].expert_id;
                j.gate = misses[k].gate; j.up = misses[k].up; j.down = misses[k].down;
                j.g = j.u = j.d = NULL; j.ok = 0; j.owned = 0; j.drop_pagecache = 0;
                g_speculate.jobs.push_back(j);
            }
            {
                std::lock_guard<std::mutex> lk(g_worker_pool.mu);
                g_worker_pool.n_jobs = total;
                g_worker_pool.gen++;
            }
            g_worker_pool.cv_work.notify_all();
        }
        const size_t drain_n = failed ? n_spec : total;
        size_t consumed = 0;
        std::vector<size_t> local_ready;
        local_ready.reserve(drain_n);
        while (consumed < drain_n) {
            local_ready.clear();
            {
                std::unique_lock<std::mutex> lk(g_worker_pool.mu);
                g_worker_pool.cv_done.wait(lk, [&]() {
                    return !g_worker_pool.ready_queue.empty();
                });
                local_ready.swap(g_worker_pool.ready_queue);
            }
            for (size_t idx : local_ready) {
                consumed++;
                if (failed) continue;
                hy4_stream_job &j = g_speculate.jobs[idx];
                if (!j.ok || j.victim >= g_slots.size()) {
                    if (idx >= n_spec || (j.victim < g_slots.size() && g_slots[j.victim].used == stamp))
                        failed = 1;
                    if (j.victim < g_slots.size()) {
                        hy4_stream_slot &sl = g_slots[j.victim];
                        sl.used = 0; sl.gate = sl.up = sl.down = 0;
                        sl.gate_fd = -1; sl.layer = UINT32_MAX; sl.speculated = false;
                    }
                    continue;
                }
                char *gdst = (char *)stream_raw_slot_ptr(g_raw_gate_cache, j.victim, g_layout.gate.raw_stride);
                char *udst = (char *)stream_raw_slot_ptr(g_raw_up_cache,   j.victim, g_layout.up.raw_stride);
                char *ddst = (char *)stream_raw_slot_ptr(g_raw_down_cache, j.victim, g_layout.down.raw_stride);
                uint64_t h0 = stream_now_us();
                bool copy_ok =
                    cudaMemcpyAsync(gdst, j.g, (size_t)gu_bytes, cudaMemcpyHostToDevice, g_upload_stream) == cudaSuccess &&
                    cudaMemcpyAsync(udst, j.u, (size_t)gu_bytes, cudaMemcpyHostToDevice, g_upload_stream) == cudaSuccess;
                if (copy_ok) {
                    if (tc_q4k) {
                        copy_ok = cudaMemcpyAsync(g_transcode_dev, j.d, (size_t)dn_bytes, cudaMemcpyHostToDevice, g_upload_stream) == cudaSuccess &&
                                  hy4_cuda_dequant_transcode_q6k_to_q4k(g_transcode_dev, (uint8_t *)ddst, table->down_elements, g_upload_stream) == 0;
                    } else {
                        copy_ok = cudaMemcpyAsync(ddst, j.d, (size_t)dn_bytes, cudaMemcpyHostToDevice, g_upload_stream) == cudaSuccess;
                    }
                }
                if (copy_ok) {
                    hy4_stream_pin_buf &pb = g_pin_pool[group_base + idx];
                    copy_ok = cudaEventRecord(pb.ev, g_upload_stream) == cudaSuccess;
                    if (copy_ok) pb.in_flight = true;
                }
                g_t_h2d_enqueue_us += stream_now_us() - h0;
                if (!copy_ok) { failed = 1; continue; }
                hy4_stream_slot &slot = g_slots[j.victim];
                slot.gate = j.gate; slot.up = j.up; slot.down = j.down;
                slot.gate_fd = table->gate_fd; slot.layer = table->layer;
                slot.speculated = false;
                if (idx >= n_spec) {
                    slot.used = stamp;
                    slot_for_unique[j.uniq_idx] = (int32_t)j.victim;
                } else {
                    if (slot.used < stamp) slot.used = g_speculate.stamp;
                }
                g_slot_by_gate[stream_slot_key(j.gate, table->gate_fd, table->layer)] = j.victim;
                stream_raw_key_publish(j.victim, j.gate, j.up, j.down);
            }
        }
        g_speculate.active = false;
        g_speculate.jobs.clear();
        pinned_used = true;
        g_pin_groups_used = (uint32_t)g_stream_pin_groups;
        g_t_jobs += total;
        g_t_batches++;
    } else if (!parallel) {
        if (!misses.empty() && !g_raw_loader_active && table->gate_type == HY4_TENSOR_F32 &&
            (any_evicted || g_need_stream0_fence)) {
            if (!stream_fence_upload_after_stream0()) return 0;
        }
        /* Byte-for-byte the original serial path (chunked-ring F32 uploads
         * or one-shot dequant+H2D), OR the raw-byte upload. */
        uint64_t chunk_idx = 0;
        for (const hy4_stream_miss &ms : misses) {
            int loaded;
            if (g_raw_loader_active) {
                /* Device buffer offsets use the ALIGNED RAW stride, and
                 * the copy length is the EXACT on-disk byte count (or Q6_K->Q4_K transcode). */
                const bool tc_q4k = g_transcode_q4k_active && table->down_type == HY4_TENSOR_Q6_K;
                void *ddst = stream_raw_slot_ptr(g_raw_down_cache, ms.victim, g_layout.down.raw_stride);
                loaded = stream_read_raw_part(table->gate_fd,
                             stream_raw_slot_ptr(g_raw_gate_cache, ms.victim, g_layout.gate.raw_stride),
                             ms.gate, g_layout.gate.raw_bytes) &&
                         stream_read_raw_part(table->up_fd,
                             stream_raw_slot_ptr(g_raw_up_cache, ms.victim, g_layout.up.raw_stride),
                             ms.up, g_layout.up.raw_bytes);
                if (loaded) {
                    if (tc_q4k) {
                        loaded = stream_transcode_buf_ensure(table->down_expert_bytes) &&
                                 stream_read_raw_part(table->down_fd, g_transcode_dev, ms.down, table->down_expert_bytes) &&
                                 hy4_cuda_dequant_transcode_q6k_to_q4k(g_transcode_dev, (uint8_t *)ddst, table->down_elements, 0) == 0 &&
                                 cudaStreamSynchronize(0) == cudaSuccess;
                    } else {
                        loaded = stream_read_raw_part(table->down_fd, ddst, ms.down, g_layout.down.raw_bytes);
                    }
                }
            } else {
                /* Device buffer offsets use the DEQUANTIZED F32 stride
                 * (table->gate_elements/down_elements * 4), NOT
                 * table->gate_expert_bytes/down_expert_bytes (the ON-DISK
                 * stride used for `gate`/`up`/`down` above, which are file
                 * offsets, not device offsets) - see
                 * stream_ensure_cache_sized's identical distinction. */
                loaded = stream_read_expert_part(table->gate_fd, (char *)g_gate_cache->dev_ptr + (uint64_t)ms.victim * table->gate_elements * sizeof(float),
                                                 ms.gate, table->gate_expert_bytes, table->gate_type, table->gate_elements, &chunk_idx) &&
                         stream_read_expert_part(table->up_fd, (char *)g_up_cache->dev_ptr + (uint64_t)ms.victim * table->gate_elements * sizeof(float),
                                                 ms.up, table->gate_expert_bytes, table->gate_type, table->gate_elements, &chunk_idx) &&
                         stream_read_expert_part(table->down_fd, (char *)g_down_cache->dev_ptr + (uint64_t)ms.victim * table->down_elements * sizeof(float),
                                                 ms.down, table->down_expert_bytes, table->down_type, table->down_elements, &chunk_idx);
            }
            if (!loaded) {
                failed = 1;
                break;
            }
            hy4_stream_slot &slot = g_slots[ms.victim];
            slot.gate = ms.gate; slot.up = ms.up; slot.down = ms.down; slot.used = stamp;
            slot.gate_fd = table->gate_fd; slot.layer = table->layer;
            g_slot_by_gate[stream_slot_key(ms.gate, table->gate_fd, table->layer)] = ms.victim;
            stream_raw_key_publish(ms.victim, ms.gate, ms.up, ms.down);
            slot_for_unique[ms.uniq_idx] = (int32_t)ms.victim;
        }
    } else {
        const size_t T = g_stream_threads;
        /* the pinned pool and the H2D copies now carry RAW
         * on-disk bytes (~10.9 MiB/expert) instead of 144 MiB of F32.
         * The layout validated these against the table's byte counts. */
        const uint64_t gu_bytes = g_raw_loader_active ? g_layout.gate.raw_bytes
                                                      : table->gate_elements * sizeof(float);
        const uint64_t dn_bytes = g_raw_loader_active ? table->down_expert_bytes
                                                      : table->down_elements * sizeof(float);
        const bool tc_q4k = g_raw_loader_active && g_transcode_q4k_active &&
                            table->down_type == HY4_TENSOR_Q6_K;
        if (tc_q4k && !stream_transcode_buf_ensure(dn_bytes)) return 0;
        const uint64_t pin_dn_max = g_reuse_on_disk_down_max ? g_reuse_on_disk_down_max : g_reuse_down_stride;
        const uint64_t pin_dn_cap =
            (hy4_gpu_stream_expert_cache_stable_alloc_active() && pin_dn_max)
                ? pin_dn_max : dn_bytes;
        const bool want_pinned = g_stream_pinned && g_pinned_alloc_ok;
        const size_t groups = want_pinned ? g_stream_pin_groups : 1;
        if (want_pinned && !stream_pin_pool_ensure(groups * T, gu_bytes, pin_dn_cap)) {
            /* ensure() permanently cleared g_pinned_alloc_ok, so the
             * rest of this run uses the exact parallel-loader work pageable path. */
        }
        const bool pinned = g_stream_pinned && g_pinned_alloc_ok;
        pinned_used = pinned;
        g_pin_groups_used = pinned ? (uint32_t)groups : 0;
        if (pinned && !misses.empty() && (any_evicted || g_need_stream0_fence)) {
            if (!stream_fence_upload_after_stream0()) return 0;
        }

        /* Sort misses by ascending file offset so multi-expert loads (especially
         * batched prefill) sweep monotonically forward across the GGUF file.
         * Victim slots and uniq_idx are already fixed, so device contents and
         * slot_for_unique remapping are 100% invariant to load order. */
        if (misses.size() > 1) {
            std::sort(misses.begin(), misses.end(),
                      [](const hy4_stream_miss &a, const hy4_stream_miss &b) {
                          return a.gate != b.gate ? a.gate < b.gate : a.uniq_idx < b.uniq_idx;
                      });
        }

        for (size_t b = 0; b < misses.size() && !failed; b += T) {
            const size_t e = b + T < misses.size() ? b + T : misses.size();
            const size_t n = e - b;
            const size_t group_base = pinned ? ((g_pin_group_cursor++) % groups) * T : 0;

            /* A pinned entry may only be overwritten once its previous
             * H2D copies have completed. With >= 2 groups these events
             * belong to TWO batches ago, so the wait is normally ~0 and
             * this batch's pread+dequant overlaps the previous batch's
             * DMA. With 1 group it is a real back-pressure wait, but
             * pinned bandwidth still applies. */
            if (pinned) {
                for (size_t k = 0; k < n; k++) {
                    hy4_stream_pin_buf &pb = g_pin_pool[group_base + k];
                    if (!pb.in_flight) continue;
                    uint64_t w0 = stream_now_us();
                    cudaError_t ce = cudaEventSynchronize(pb.ev);
                    g_t_pin_wait_us += stream_now_us() - w0;
                    if (ce != cudaSuccess) {
                        fprintf(stderr, "hy4: stream pinned staging: event sync failed: %s\n",
                                cudaGetErrorString(ce));
                        failed = 1;
                        break;
                    }
                    pb.in_flight = false;
                }
                if (failed) break;
            }

            const bool can_drop_pc = g_raw_loader_active && g_prefill_protect_pagecache &&
                                     g_prefill_keep_active;
            std::vector<hy4_stream_job> jobs(n);
            for (size_t k = 0; k < n; k++) {
                hy4_stream_job &j = jobs[k];
                j.uniq_idx = misses[b + k].uniq_idx; j.victim = misses[b + k].victim;
                j.expert_id = misses[b + k].expert_id;
                j.gate = misses[b + k].gate; j.up = misses[b + k].up; j.down = misses[b + k].down;
                j.g = j.u = j.d = NULL; j.ok = 0; j.owned = 0; j.drop_pagecache = 0;
                if (can_drop_pc) {
                    const int32_t eid = unique[j.uniq_idx];
                    bool kept = false;
                    for (int32_t ke : g_prefill_keep_ids) if (ke == eid) { kept = true; break; }
                    if (!kept) {
                        auto f = g_expert_freq.find(stream_slot_key(j.gate, table->gate_fd, table->layer));
                        if (f == g_expert_freq.end() || f->second <= 1u) j.drop_pagecache = 1;
                    }
                }
            }

            /* Enqueue H2D + commit slot for one finished job k (main thread only). */
            auto enqueue_and_commit = [&](size_t k) {
                hy4_stream_job &j = jobs[k];
                if (!j.ok) { failed = 1; return; }
                char *gdst, *udst, *ddst;
                if (g_raw_loader_active) {
                    /* Compressed region: ALIGNED stride, exact raw_bytes
                     * copy length. The padding between slots is untouched
                     * and never consumed by the dequant kernel. */
                    gdst = (char *)stream_raw_slot_ptr(g_raw_gate_cache, j.victim, g_layout.gate.raw_stride);
                    udst = (char *)stream_raw_slot_ptr(g_raw_up_cache,   j.victim, g_layout.up.raw_stride);
                    ddst = (char *)stream_raw_slot_ptr(g_raw_down_cache, j.victim, g_layout.down.raw_stride);
                } else {
                    gdst = (char *)g_gate_cache->dev_ptr + (uint64_t)j.victim * gu_bytes;
                    udst = (char *)g_up_cache->dev_ptr   + (uint64_t)j.victim * gu_bytes;
                    ddst = (char *)g_down_cache->dev_ptr + (uint64_t)j.victim * dn_bytes;
                }
                uint64_t h0 = stream_now_us();
                int copy_ok;
                if (pinned) {
                    copy_ok = cudaMemcpyAsync(gdst, j.g, (size_t)gu_bytes, cudaMemcpyHostToDevice, g_upload_stream) == cudaSuccess &&
                              cudaMemcpyAsync(udst, j.u, (size_t)gu_bytes, cudaMemcpyHostToDevice, g_upload_stream) == cudaSuccess;
                    if (copy_ok) {
                        if (tc_q4k) {
                            copy_ok = cudaMemcpyAsync(g_transcode_dev, j.d, (size_t)dn_bytes, cudaMemcpyHostToDevice, g_upload_stream) == cudaSuccess &&
                                      hy4_cuda_dequant_transcode_q6k_to_q4k(g_transcode_dev, (uint8_t *)ddst, table->down_elements, g_upload_stream) == 0;
                        } else {
                            copy_ok = cudaMemcpyAsync(ddst, j.d, (size_t)dn_bytes, cudaMemcpyHostToDevice, g_upload_stream) == cudaSuccess;
                        }
                    }
                    if (copy_ok) {
                        hy4_stream_pin_buf &pb = g_pin_pool[group_base + k];
                        copy_ok = cudaEventRecord(pb.ev, g_upload_stream) == cudaSuccess;
                        if (copy_ok) pb.in_flight = true;
                    }
                } else {
                    copy_ok = cudaMemcpy(gdst, j.g, (size_t)gu_bytes, cudaMemcpyHostToDevice) == cudaSuccess &&
                              cudaMemcpy(udst, j.u, (size_t)gu_bytes, cudaMemcpyHostToDevice) == cudaSuccess;
                    if (copy_ok) {
                        if (tc_q4k) {
                            copy_ok = cudaMemcpy(g_transcode_dev, j.d, (size_t)dn_bytes, cudaMemcpyHostToDevice) == cudaSuccess &&
                                      hy4_cuda_dequant_transcode_q6k_to_q4k(g_transcode_dev, (uint8_t *)ddst, table->down_elements, 0) == 0 &&
                                      cudaStreamSynchronize(0) == cudaSuccess;
                        } else {
                            copy_ok = cudaMemcpy(ddst, j.d, (size_t)dn_bytes, cudaMemcpyHostToDevice) == cudaSuccess;
                        }
                    }
                }
                const uint64_t hdt = stream_now_us() - h0;
                if (pinned) g_t_h2d_enqueue_us += hdt;
                else        g_t_h2d_us += hdt;
                if (!copy_ok) {
                    fprintf(stderr, "hy4: stream parallel load: H2D failed for expert slot %u\n", j.victim);
                    failed = 1;
                    return;
                }
                hy4_stream_slot &slot = g_slots[j.victim];
                slot.gate = j.gate; slot.up = j.up; slot.down = j.down; slot.used = stamp;
                slot.gate_fd = table->gate_fd; slot.layer = table->layer; slot.speculated = false;
                g_slot_by_gate[stream_slot_key(j.gate, table->gate_fd, table->layer)] = j.victim;
                stream_raw_key_publish(j.victim, j.gate, j.up, j.down);
                slot_for_unique[j.uniq_idx] = (int32_t)j.victim;
            };

            if (g_stream_thread_pool) {
                if (!g_worker_pool_atexit) {
                    g_worker_pool_atexit = true;
                    atexit(stream_worker_pool_atexit);
                }
                g_worker_pool.ensure(T);
                {
                    std::lock_guard<std::mutex> lk(g_worker_pool.mu);
                    g_worker_pool.jobs = jobs.data();
                    g_worker_pool.n_jobs = n;
                    g_worker_pool.table = table;
                    g_worker_pool.pin_base = pinned ? &g_pin_pool[group_base] : NULL;
                    g_worker_pool.next_idx.store(0);
                    g_worker_pool.completed = 0;
                    g_worker_pool.ready_queue.clear();
                    g_worker_pool.ready_queue.reserve(n);
                    g_worker_pool.gen++;
                }
                g_worker_pool.cv_work.notify_all();

                if (pinned && g_stream_pipelined_h2d) {
                    /* Pipelined: enqueue each expert's async H2D the moment
                     * its pread finishes, while the remaining workers are
                     * still reading from disk. All slots are independent and
                     * the caller still synchronises g_upload_stream below. */
                    size_t consumed = 0;
                    std::vector<size_t> local_ready;
                    local_ready.reserve(n);
                    while (consumed < n) {
                        local_ready.clear();
                        {
                            std::unique_lock<std::mutex> lk(g_worker_pool.mu);
                            g_worker_pool.cv_done.wait(lk, [&]() {
                                return !g_worker_pool.ready_queue.empty();
                            });
                            local_ready.swap(g_worker_pool.ready_queue);
                        }
                        for (size_t k : local_ready) {
                            enqueue_and_commit(k);
                            consumed++;
                        }
                    }
                } else {
                    {
                        std::unique_lock<std::mutex> lk(g_worker_pool.mu);
                        g_worker_pool.cv_done.wait(lk, [&]() {
                            return g_worker_pool.completed == n;
                        });
                    }
                    for (size_t k = 0; k < n; k++) enqueue_and_commit(k);
                }
            } else {
                std::vector<std::thread> th;
                th.reserve(n);
                for (size_t k = 0; k < n; k++)
                    th.emplace_back(stream_load_job_run, std::ref(jobs[k]), table,
                                    pinned ? &g_pin_pool[group_base + k] : NULL);
                for (std::thread &x : th) x.join();
                for (size_t k = 0; k < n; k++) enqueue_and_commit(k);
            }
            for (hy4_stream_job &j : jobs) if (j.owned) { free(j.g); free(j.u); free(j.d); }
            g_t_jobs += n;
            g_t_batches++;
        }
    }

    if ((pinned_used && !misses.empty()) || spec_queued_h2d) {
        /* Drain the last batch's DMA (plus any speculative H2Ds enqueued at
         * the top of this call) before any slot can be consumed. */
        uint64_t s0 = stream_now_us();
        cudaError_t se = cudaStreamSynchronize(g_upload_stream);
        g_t_h2d_sync_us += stream_now_us() - s0;
        if (se != cudaSuccess) {
            fprintf(stderr, "hy4: stream pinned staging: H2D stream sync failed: %s\n",
                    cudaGetErrorString(se));
            failed = 1;
        }
    }

    g_t_load_us += stream_now_us() - load_t0;
    g_t_load_calls++;
    if (failed) {
        /* Un-reserve every slot that never received committed content. */
        for (const hy4_stream_miss &ms : misses) {
            if (slot_for_unique[ms.uniq_idx] >= 0) continue;
            hy4_stream_slot &slot = g_slots[ms.victim];
            slot.used = 0; slot.gate = slot.up = slot.down = 0;
            slot.gate_fd = -1; slot.layer = UINT32_MAX;
        }
        return 0;
    }

    g_last_slot_selected.resize(n_selected);
    for (uint32_t i = 0; i < n_selected; i++) g_last_slot_selected[i] = slot_for_unique[remap[i]];
    if (cudaMemcpyAsync(g_slot_selected_ids->dev_ptr, g_last_slot_selected.data(),
                        (size_t)n_selected * sizeof(int32_t), cudaMemcpyHostToDevice, g_upload_stream) != cudaSuccess) {
        return 0;
    }

    return 1;
}

extern "C" int hy4_gpu_stream_expert_pending_load_finish(void) {
    if (!g_upload_stream) return 1; /* nothing was ever queued */
    cudaError_t err = cudaStreamSynchronize(g_upload_stream);
    if (err != cudaSuccess) {
        fprintf(stderr, "hy4: stream expert load finish failed: %s\n", cudaGetErrorString(err));
        return 0;
    }
    return 1;
}

extern "C" int hy4_gpu_stream_expert_cache_last_slots(int32_t *out, uint32_t n_out) {
    if (!out || n_out != (uint32_t)g_last_slot_selected.size()) return 0;
    if (n_out > 0) memcpy(out, g_last_slot_selected.data(), (size_t)n_out * sizeof(int32_t));
    return 1;
}

/* ---------------------------------------------------------------------------
 * Prefetch: background pthread, preloads next->n_total_expert experts
 * (see module header's note on this contract-as-written vs a real
 * router-driven id list) into reserved slots, double-buffered pinned
 * staging on its own stream so it overlaps with whatever the caller
 * does on the main thread/stream after this call returns.
 * --------------------------------------------------------------------------- */

struct hy4_stream_prefetch_slot { uint32_t index; hy4_stream_slot value; };

static struct {
    pthread_t thread;
    bool active = false, ok = false;
    hy4_gpu_stream_expert_table table;
    std::vector<hy4_stream_prefetch_slot> reserved;
    /* Three SEPARATE dup'd fds, one per tensor part (
     * the multi-shard streaming fix, 2026-11-07) - gate/up/down
     * can each live in a DIFFERENT shard file for a real multi-shard
     * GGUF (table.gate_fd/up_fd/down_fd, see hy4_gpu_stream_expert_table's
     * comment in hy4_gpu.h), so a single shared fd (this field used to
     * be just `int fd`) is wrong in general - only correct for the
     * synthetic single-shard test file, where all three happen to
     * alias the same fd. */
    int gate_fd = -1, up_fd = -1, down_fd = -1;
    cudaStream_t stream = NULL;
    void *stage[HY4_STREAM_RING] = {NULL, NULL};
    cudaEvent_t ready[HY4_STREAM_RING] = {NULL, NULL};
    uint64_t stage_bytes = 0;
} g_prefetch;

/* Dequant-aware part load for the prefetch thread - mirrors
 * stream_read_dequant_to_device's logic but uses THIS thread's own
 * dup'd fd/stream (separate from the synchronous path's own fds/
 * g_upload_stream) since this runs concurrently with the main thread
 * (the dequant-in-streaming fix, 2026-11-07).
 * Not chunked/ring-buffered like the F32 path below - see
 * stream_read_dequant_to_device's comment for why a whole-tensor
 * pread+dequant+single H2D is fine at real expert-tensor sizes. */
static int prefetch_read_dequant_part(int fd, void *dev_dst, uint64_t offset, uint64_t on_disk_bytes,
                                       uint32_t type, uint64_t n_elements) {
    auto &p = g_prefetch;
    std::vector<uint8_t> raw(on_disk_bytes);
    ssize_t got = pread(fd, raw.data(), (size_t)on_disk_bytes, (off_t)offset);
    if (got < 0 || (uint64_t)got != on_disk_bytes) return 0;
    std::vector<float> f32(n_elements);
    if (!hy4_dequant_row_dispatch(type, raw.data(), f32.data(), n_elements)) return 0;
    return cudaMemcpyAsync(dev_dst, f32.data(), (size_t)n_elements * sizeof(float),
                           cudaMemcpyHostToDevice, p.stream) == cudaSuccess;
}

static void *prefetch_thread_main(void *) {
    auto &p = g_prefetch;
    const uint64_t chunk = (uint64_t)8 << 20;
    p.ok = true;
    /* chunk_idx is the ring-buffer generation counter and MUST persist
     * across every F32-path part/slot in this job, not reset per part:
     * each part here is small (<= one 8 MiB chunk), so resetting it to
     * 0 per part made the "chunk_idx >= HY4_STREAM_RING -> wait before
     * reuse" check never fire, letting a later part's pread() overwrite
     * stage[0] while an earlier part's cudaMemcpyAsync from that SAME
     * buffer was still in flight - a real data race that
     * hy4_gpu_stream_expert_cache_prefetch's --stream-test step4
     * caught (corrupted bytes in the prefetched slots). Unused by the
     * dequant path (prefetch_read_dequant_part), which has no ring. */
    uint64_t chunk_idx = 0;
    for (const auto &r : p.reserved) {
        /* the prefetch thread writes the COMPRESSED region
         * and never dequantizes. Its stride is the aligned raw stride,
         * not the F32 elements*4 stride. In the layout-only phase this is unchanged. */
        const uint64_t g_stride = g_raw_loader_active ? g_layout.gate.raw_stride : p.table.gate_elements * sizeof(float);
        const uint64_t u_stride = g_raw_loader_active ? g_layout.up.raw_stride   : p.table.gate_elements * sizeof(float);
        const uint64_t d_stride = g_raw_loader_active ? g_layout.down.raw_stride : p.table.down_elements * sizeof(float);
        char *g_base = (char *)(g_raw_loader_active ? g_raw_gate_cache->dev_ptr : g_gate_cache->dev_ptr);
        char *u_base = (char *)(g_raw_loader_active ? g_raw_up_cache->dev_ptr   : g_up_cache->dev_ptr);
        char *d_base = (char *)(g_raw_loader_active ? g_raw_down_cache->dev_ptr : g_down_cache->dev_ptr);
        /* Device destination offsets use the DEQUANTIZED F32 stride
         * (gate_elements/down_elements * 4), matching
         * stream_ensure_cache_sized's slot layout - see that
         * function's comment and hy4_gpu_stream_expert_table's comment
         * in hy4_gpu.h. `bytes`/`type`/`n_elements` per part describe
         * what to READ (on-disk) and PRODUCE (F32 elements), not a
         * single uniform byte count any more once gate/up/down can be
         * quantized differently from each other. */
        struct { int fd; uint64_t off, bytes; uint32_t type; uint64_t n_elements; char *dst; } parts[3] = {
            {p.gate_fd, r.value.gate, p.table.gate_expert_bytes, p.table.gate_type, p.table.gate_elements,
             g_base + (uint64_t)r.index * g_stride},
            {p.up_fd,   r.value.up,   p.table.gate_expert_bytes, p.table.gate_type, p.table.gate_elements,
             u_base + (uint64_t)r.index * u_stride},
            {p.down_fd, r.value.down, p.table.down_expert_bytes, p.table.down_type, p.table.down_elements,
             d_base + (uint64_t)r.index * d_stride},
        };
        for (int part = 0; part < 3 && p.ok; part++) {
            if (!g_raw_loader_active && parts[part].type != HY4_TENSOR_F32) {
                /* Quantized part (the F32-window phase baseline): one whole-tensor
                 * pread+dequant+H2D, no chunking (see
                 * prefetch_read_dequant_part/stream_read_dequant_to_device).
                 * In the raw-loader phase the GPU dequantizes later, so EVERY part - F32
                 * or quantized - is just a byte-for-byte streaming copy. */
                if (!prefetch_read_dequant_part(parts[part].fd, parts[part].dst, parts[part].off, parts[part].bytes,
                                                parts[part].type, parts[part].n_elements)) {
                    p.ok = false;
                }
                continue;
            }
            /* F32 part / the raw-loader phase raw part: original chunked/double-buffered
             * streaming copy - on-disk bytes already ARE the bytes to
             * upload, byte-for-byte, so this can still stream in small
             * pieces overlapped with H2D the way dequant path
             * above cannot (it needs the whole tensor before producing
             * any output element). */
            uint64_t copied = 0;
            while (copied < parts[part].bytes) {
                uint64_t n = parts[part].bytes - copied < chunk ? parts[part].bytes - copied : chunk;
                int ring = (int)(chunk_idx % HY4_STREAM_RING);
                if (chunk_idx >= HY4_STREAM_RING && cudaEventSynchronize(p.ready[ring]) != cudaSuccess) { p.ok = false; break; }
                ssize_t got = pread(parts[part].fd, p.stage[ring], (size_t)n, (off_t)(parts[part].off + copied));
                if (got < 0 || (uint64_t)got != n) { p.ok = false; break; }
                if (cudaMemcpyAsync(parts[part].dst + copied, p.stage[ring], (size_t)n,
                                    cudaMemcpyHostToDevice, p.stream) != cudaSuccess) { p.ok = false; break; }
                if (cudaEventRecord(p.ready[ring], p.stream) != cudaSuccess) { p.ok = false; break; }
                copied += n;
                chunk_idx++;
            }
        }
        if (!p.ok) break;
    }
    if (cudaStreamSynchronize(p.stream) != cudaSuccess) p.ok = false;
    return NULL;
}

extern "C" void hy4_gpu_stream_expert_cache_prefetch_finish(bool cancel) {
    if (cancel) stream_speculate_finish(true, NULL);
    auto &p = g_prefetch;
    if (p.active) {
        pthread_join(p.thread, NULL);
        p.active = false;
    }
    bool publish = p.ok && !cancel;
    for (const auto &r : p.reserved) {
        hy4_stream_slot &slot = g_slots[r.index];
        slot.used = 0;
        if (publish) {
            g_slot_by_gate[stream_slot_key(r.value.gate, r.value.gate_fd, r.value.layer)] = r.index;
            slot = r.value;
            slot.used = 1; /* look-ahead only; a real router hit promotes it later - mirrors ds4 */
            /* the prefetch thread wrote compressed bytes into
             * this slot. Publish the key on the MAIN thread so the window
             * can validate without ever reading the prefetch-owned g_slots. */
            stream_raw_key_publish(r.index, r.value.gate, r.value.up, r.value.down);
        }
    }
    p.reserved.clear();
    if (p.gate_fd >= 0) { close(p.gate_fd); p.gate_fd = -1; }
    if (p.up_fd >= 0) { close(p.up_fd); p.up_fd = -1; }
    if (p.down_fd >= 0) { close(p.down_fd); p.down_fd = -1; }
    if (cancel) {
        for (int i = 0; i < HY4_STREAM_RING; i++) {
            if (p.ready[i]) { cudaEventDestroy(p.ready[i]); p.ready[i] = NULL; }
            if (p.stage[i]) { cudaFreeHost(p.stage[i]); p.stage[i] = NULL; }
        }
        if (p.stream) { cudaStreamDestroy(p.stream); p.stream = NULL; }
        p.stage_bytes = 0;
    }
}

extern "C" int hy4_gpu_stream_expert_cache_prefetch(
        const hy4_gpu_stream_expert_table *current,
        const hy4_gpu_stream_expert_table *next) {
    hy4_gpu_stream_expert_cache_prefetch_finish(false);
    if (!current || !next || !g_gate_cache) return 0;
    if (g_raw_loader_active &&
        (!g_raw_gate_cache || !g_raw_gate_cache->dev_ptr ||
         !g_raw_up_cache   || !g_raw_up_cache->dev_ptr ||
         !g_raw_down_cache || !g_raw_down_cache->dev_ptr)) return 0;
    if (next->gate_fd < 0 || next->up_fd < 0 || next->down_fd < 0) return 0;
    if (current->gate_expert_bytes != next->gate_expert_bytes ||
        current->down_expert_bytes != next->down_expert_bytes ||
        next->gate_expert_bytes != g_gate_expert_bytes ||
        next->down_expert_bytes != g_down_expert_bytes ||
        next->gate_elements != g_gate_elements ||
        next->down_elements != g_down_elements) return 0;
    if (g_slots.size() < (uint64_t)current->n_total_expert + next->n_total_expert) return 0;

    auto &p = g_prefetch;
    p.table = *next;
    p.ok = false;

    if (!p.stream) {
        if (cudaStreamCreateWithFlags(&p.stream, cudaStreamNonBlocking) != cudaSuccess) return 0;
        uint64_t chunk = (uint64_t)8 << 20;
        for (int i = 0; i < HY4_STREAM_RING; i++) {
            if (cudaMallocHost(&p.stage[i], (size_t)chunk) != cudaSuccess) return 0;
            if (cudaEventCreateWithFlags(&p.ready[i], cudaEventDisableTiming) != cudaSuccess) return 0;
        }
        p.stage_bytes = chunk;
    }
    /* Three separate dup()s (the multi-shard
     * streaming fix, 2026-11-07) - next->gate_fd/up_fd/down_fd may
     * already be three DIFFERENT fds (different shards) for a real
     * multi-shard GGUF; dup()ing each independently (rather than one
     * shared fd) keeps that distinction intact for the background
     * thread. For the synthetic single-shard test file these three
     * source fds happen to be equal, but dup() still produces three
     * distinct fd numbers, which prefetch_finish's three separate
     * close() calls correctly tear down without a double-close. */
    p.gate_fd = dup(next->gate_fd);
    p.up_fd = dup(next->up_fd);
    p.down_fd = dup(next->down_fd);
    if (p.gate_fd < 0 || p.up_fd < 0 || p.down_fd < 0) {
        if (p.gate_fd >= 0) close(p.gate_fd);
        if (p.up_fd >= 0) close(p.up_fd);
        if (p.down_fd >= 0) close(p.down_fd);
        p.gate_fd = p.up_fd = p.down_fd = -1;
        return 0;
    }

    /* Victims: any slot not currently backing `current`'s or `next`'s
     * expert ranges, oldest-used first (mirrors ds4's victim selection
     * in ds4_gpu_stream_expert_cache_prefetch). */
    std::vector<uint32_t> victims;
    for (uint32_t j = 0; j < g_slots.size(); j++) {
        uint64_t g = g_slots[j].gate;
        /* Shard-relative offsets repeat across layers, so the range test
         * is only meaningful when the slot belongs to THAT layer/shard. */
        bool in_current = g_slots[j].used && g_slots[j].gate_fd == current->gate_fd &&
            g_slots[j].layer == current->layer && g >= current->gate_offset &&
            (g - current->gate_offset) % (current->gate_expert_bytes ? current->gate_expert_bytes : 1) == 0 &&
            (g - current->gate_offset) / (current->gate_expert_bytes ? current->gate_expert_bytes : 1) < current->n_total_expert;
        bool in_next = g_slots[j].used && g_slots[j].gate_fd == next->gate_fd &&
            g_slots[j].layer == next->layer && g >= next->gate_offset &&
            (g - next->gate_offset) % (next->gate_expert_bytes ? next->gate_expert_bytes : 1) == 0 &&
            (g - next->gate_offset) / (next->gate_expert_bytes ? next->gate_expert_bytes : 1) < next->n_total_expert;
        if (!in_current && !in_next) victims.push_back(j);
    }
    std::sort(victims.begin(), victims.end(), [](uint32_t a, uint32_t b) { return g_slots[a].used < g_slots[b].used; });

    p.reserved.clear();
    p.reserved.reserve(next->n_total_expert);
    for (uint32_t e = 0; e < next->n_total_expert; e++) {
        hy4_stream_slot value = {
            next->gate_offset + (uint64_t)e * next->gate_expert_bytes,
            next->up_offset + (uint64_t)e * next->gate_expert_bytes,
            next->down_offset + (uint64_t)e * next->down_expert_bytes, UINT64_MAX,
            next->gate_fd, next->layer};
        if (g_slot_by_gate.count(stream_slot_key(value.gate, value.gate_fd, value.layer)))
            continue; /* already cached */
        if (p.reserved.size() >= victims.size()) { hy4_gpu_stream_expert_cache_prefetch_finish(true); return 0; }
        uint32_t idx = victims[p.reserved.size()];
        p.reserved.push_back({idx, value});
        if (g_slots[idx].used)
            g_slot_by_gate.erase(stream_slot_key(g_slots[idx].gate, g_slots[idx].gate_fd, g_slots[idx].layer));
        g_slots[idx] = value;
    }
    if (p.reserved.empty()) { hy4_gpu_stream_expert_cache_prefetch_finish(false); return 0; }

    if (pthread_create(&p.thread, NULL, prefetch_thread_main, NULL) != 0) {
        hy4_gpu_stream_expert_cache_prefetch_finish(true);
        return 0;
    }
    p.active = true;
    return 1;
}

/* ---------------------------------------------------------------------------
 * Cross-layer router-driven speculative expert prefetch (main-thread metadata
 * + background worker-pool pread + async H2D commit on finish).
 * --------------------------------------------------------------------------- */
static void stream_speculate_finish(bool cancel, bool *queued_h2d_out) {
    if (queued_h2d_out) *queued_h2d_out = false;
    if (!g_speculate.active) return;

    const uint64_t w0 = stream_now_us();
    const size_t n = g_speculate.jobs.size();
    {
        std::unique_lock<std::mutex> lk(g_worker_pool.mu);
        g_worker_pool.cv_done.wait(lk, [&]() {
            return g_worker_pool.completed == n;
        });
    }
    g_t_spec_sync_us += stream_now_us() - w0;
    g_speculate.active = false;

    const bool can_commit = !cancel && g_raw_loader_active && g_cache_reuse_active &&
                            g_raw_gate_cache && g_raw_gate_cache->dev_ptr &&
                            g_raw_up_cache   && g_raw_up_cache->dev_ptr &&
                            g_raw_down_cache && g_raw_down_cache->dev_ptr;
    bool any_h2d = false;
    for (size_t k = 0; k < n; k++) {
        hy4_stream_job &j = g_speculate.jobs[k];
        if (!can_commit || !j.ok || j.victim >= g_slots.size()) {
            if (j.victim < g_slots.size()) {
                hy4_stream_slot &sl = g_slots[j.victim];
                sl.used = 0; sl.gate = sl.up = sl.down = 0;
                sl.gate_fd = -1; sl.layer = UINT32_MAX; sl.speculated = false;
            }
            continue;
        }
        char *gdst = (char *)stream_raw_slot_ptr(g_raw_gate_cache, j.victim, g_reuse_gate_stride);
        char *udst = (char *)stream_raw_slot_ptr(g_raw_up_cache,   j.victim, g_reuse_gate_stride);
        char *ddst = (char *)stream_raw_slot_ptr(g_raw_down_cache, j.victim, g_reuse_down_stride);
        const bool tc_q4k = g_transcode_q4k_active && g_speculate.table.down_type == HY4_TENSOR_Q6_K;
        const uint64_t h0 = stream_now_us();
        bool copy_ok =
            cudaMemcpyAsync(gdst, j.g, (size_t)g_speculate.gu_bytes, cudaMemcpyHostToDevice, g_upload_stream) == cudaSuccess &&
            cudaMemcpyAsync(udst, j.u, (size_t)g_speculate.gu_bytes, cudaMemcpyHostToDevice, g_upload_stream) == cudaSuccess;
        if (copy_ok) {
            if (tc_q4k) {
                copy_ok = stream_transcode_buf_ensure(g_speculate.dn_bytes) &&
                          cudaMemcpyAsync(g_transcode_dev, j.d, (size_t)g_speculate.dn_bytes, cudaMemcpyHostToDevice, g_upload_stream) == cudaSuccess &&
                          hy4_cuda_dequant_transcode_q6k_to_q4k(g_transcode_dev, (uint8_t *)ddst, g_speculate.table.down_elements, g_upload_stream) == 0;
            } else {
                copy_ok = cudaMemcpyAsync(ddst, j.d, (size_t)g_speculate.dn_bytes, cudaMemcpyHostToDevice, g_upload_stream) == cudaSuccess;
            }
        }
        if (copy_ok) {
            hy4_stream_pin_buf &pb = g_pin_pool[g_speculate.group_base + k];
            copy_ok = cudaEventRecord(pb.ev, g_upload_stream) == cudaSuccess;
            if (copy_ok) pb.in_flight = true;
        }
        g_t_h2d_enqueue_us += stream_now_us() - h0;
        if (!copy_ok) {
            hy4_stream_slot &sl = g_slots[j.victim];
            sl.used = 0; sl.gate = sl.up = sl.down = 0;
            sl.gate_fd = -1; sl.layer = UINT32_MAX; sl.speculated = false;
            continue;
        }
        any_h2d = true;
        hy4_stream_slot &sl = g_slots[j.victim];
        sl.gate = j.gate; sl.up = j.up; sl.down = j.down;
        sl.used = g_speculate.stamp;
        sl.gate_fd = g_speculate.table.gate_fd;
        sl.layer = g_speculate.table.layer;
        sl.speculated = true;
        g_slot_by_gate[stream_slot_key(j.gate, sl.gate_fd, sl.layer)] = j.victim;
        stream_raw_key_publish(j.victim, j.gate, j.up, j.down);
    }
    g_speculate.jobs.clear();
    if (queued_h2d_out) *queued_h2d_out = any_h2d;
}

extern "C" int hy4_gpu_stream_expert_cache_speculate(
        const hy4_gpu_stream_expert_table *current,
        const hy4_gpu_stream_expert_table *next,
        const int32_t                     *predicted_ids,
        uint32_t                           n_predicted) {
    stream_speculate_finish(false, NULL);
    stream_load_config();
    stream_policy_config();
    if (!current || !next || !predicted_ids || !n_predicted) return 0;
    if (!g_raw_loader_active || !g_cache_reuse_active || !g_keep_slots_mode ||
        !hy4_gpu_stream_expert_cache_stable_alloc_active()) return 0;
    if (!g_stream_thread_pool || g_stream_threads <= 1 || !g_stream_pinned || !g_pinned_alloc_ok) return 0;
    if (!g_raw_gate_cache || !g_raw_gate_cache->dev_ptr ||
        !g_raw_up_cache   || !g_raw_up_cache->dev_ptr   ||
        !g_raw_down_cache || !g_raw_down_cache->dev_ptr) return 0;
    if (next->gate_fd < 0 || next->up_fd < 0 || next->down_fd < 0) return 0;
    if (next->gate_type != HY4_TENSOR_IQ2_XS || !stream_reuse_down_family(next->down_type, NULL)) return 0;
    const uint64_t od_dn_max = g_reuse_on_disk_down_max ? g_reuse_on_disk_down_max : g_reuse_down_stride;
    if (!next->gate_expert_bytes || !next->down_expert_bytes ||
        next->gate_expert_bytes > g_reuse_gate_stride ||
        next->down_expert_bytes > od_dn_max) return 0;

    const size_t T = g_stream_threads;
    std::vector<int32_t> miss_eids;
    miss_eids.reserve(n_predicted);
    for (uint32_t i = 0; i < n_predicted && miss_eids.size() < T; i++) {
        const int32_t e = predicted_ids[i];
        if (e < 0 || (uint32_t)e >= next->n_total_expert) continue;
        bool dup = false;
        for (int32_t prev : miss_eids) if (prev == e) { dup = true; break; }
        if (dup) continue;
        const uint64_t gate = next->gate_offset + (uint64_t)e * next->gate_expert_bytes;
        const uint64_t up   = next->up_offset   + (uint64_t)e * next->gate_expert_bytes;
        const uint64_t down = next->down_offset + (uint64_t)e * next->down_expert_bytes;
        auto it = g_slot_by_gate.find(stream_slot_key(gate, next->gate_fd, next->layer));
        if (it != g_slot_by_gate.end()) {
            const hy4_stream_slot &sl = g_slots[it->second];
            if (sl.gate == gate && sl.up == up && sl.down == down &&
                sl.gate_fd == next->gate_fd && sl.layer == next->layer) {
                continue; /* already resident in VRAM */
            }
        }
        miss_eids.push_back(e);
    }
    if (miss_eids.empty()) return 0;
    std::sort(miss_eids.begin(), miss_eids.end());

    const size_t groups = g_stream_pin_groups;
    if (!stream_pin_pool_ensure(groups * T, g_reuse_gate_stride > next->gate_expert_bytes
                                            ? next->gate_expert_bytes : g_reuse_gate_stride,
                                od_dn_max)) {
        return 0;
    }

    /* Candidate victims: never touch current->layer, next->layer, or any slot
     * stamped at or after g_last_begin_stamp. */
    std::vector<std::pair<uint64_t, uint32_t>> cand;
    cand.reserve(g_slots.size());
    const uint32_t N = g_cycle_layers > next->layer + 1 ? g_cycle_layers : next->layer + 1;
    for (uint32_t j = 0; j < g_slots.size(); j++) {
        const hy4_stream_slot &sl = g_slots[j];
        if (sl.used != 0) {
            if (sl.used >= g_last_begin_stamp) continue;
            if (sl.layer == current->layer || sl.layer == next->layer) continue;
        }
        uint64_t score;
        if (sl.used == 0) {
            score = UINT64_MAX;
        } else if (g_policy_lfu_cyc) {
            auto f = g_expert_freq.find(stream_slot_key(sl.gate, sl.gate_fd, sl.layer));
            const uint64_t freq = f == g_expert_freq.end() ? 0 : f->second;
            const uint64_t dist = (uint64_t)((sl.layer + N - next->layer - 1) % N);
            /* Prefer freq<2 slots first (bit 62), then farthest-layer / lowest-freq
             * slots (identical to begin_selected_load's lfu_cyc victim order), so
             * cross-layer speculation stays active after the cache warms up. */
            score = ((uint64_t)(freq < 2) << 62) | (dist << 32) |
                    (uint64_t)(0xFFFFFFFFull - (freq > 0xFFFFFFFFull ? 0xFFFFFFFFull : freq));
        } else {
            score = UINT64_MAX - 1ull - sl.used;
        }
        cand.push_back(std::make_pair(score, j));
    }
    if (cand.empty()) return 0;
    std::sort(cand.begin(), cand.end(),
              [](const std::pair<uint64_t, uint32_t> &a, const std::pair<uint64_t, uint32_t> &b) {
                  return a.first != b.first ? a.first > b.first : a.second < b.second;
              });

    const size_t n_take = miss_eids.size() < cand.size() ? miss_eids.size() : cand.size();
    if (n_take == 0) return 0;

    const size_t group_base = ((g_pin_group_cursor++) % groups) * T;
    for (size_t k = 0; k < n_take; k++) {
        hy4_stream_pin_buf &pb = g_pin_pool[group_base + k];
        if (!pb.in_flight) continue;
        uint64_t w0 = stream_now_us();
        if (cudaEventSynchronize(pb.ev) != cudaSuccess) return 0;
        g_t_pin_wait_us += stream_now_us() - w0;
        pb.in_flight = false;
    }

    if (g_clock >= UINT64_MAX - 4) hy4_gpu_stream_expert_cache_reset_route_hotness();
    const uint64_t spec_stamp = ++g_clock;

    bool any_evicted = false;
    g_speculate.table = *next;
    g_speculate.gu_bytes = next->gate_expert_bytes;
    g_speculate.dn_bytes = next->down_expert_bytes;
    g_speculate.group_base = group_base;
    g_speculate.stamp = spec_stamp;
    g_speculate.jobs.clear();
    g_speculate.jobs.reserve(T);
    g_speculate.jobs.resize(n_take, hy4_stream_job{0, 0, -1, 0, 0, 0, NULL, NULL, NULL, 0, 0, 0});

    for (size_t k = 0; k < n_take; k++) {
        const uint32_t victim = cand[k].second;
        const int32_t e = miss_eids[k];
        hy4_stream_slot &sl = g_slots[victim];
        if (sl.used) {
            any_evicted = true;
            g_slot_by_gate.erase(stream_slot_key(sl.gate, sl.gate_fd, sl.layer));
        }
        sl.used = spec_stamp;
        sl.gate = sl.up = sl.down = 0;
        sl.gate_fd = -1; sl.layer = UINT32_MAX; sl.speculated = false;
        if (victim < g_raw_keys.size()) g_raw_keys[victim].valid = 0;

        hy4_stream_job &j = g_speculate.jobs[k];
        j.uniq_idx = (uint32_t)k;
        j.victim   = victim;
        j.expert_id = e;
        j.gate     = next->gate_offset + (uint64_t)e * next->gate_expert_bytes;
        j.up       = next->up_offset   + (uint64_t)e * next->gate_expert_bytes;
        j.down     = next->down_offset + (uint64_t)e * next->down_expert_bytes;
    }
    if (any_evicted || g_need_stream0_fence) {
        if (!stream_fence_upload_after_stream0()) {
            for (const hy4_stream_job &j : g_speculate.jobs) g_slots[j.victim].used = 0;
            g_speculate.jobs.clear();
            return 0;
        }
    }

    if (!g_worker_pool_atexit) {
        g_worker_pool_atexit = true;
        atexit(stream_worker_pool_atexit);
    }
    g_worker_pool.ensure(T);
    {
        std::lock_guard<std::mutex> lk(g_worker_pool.mu);
        g_worker_pool.jobs = g_speculate.jobs.data();
        g_worker_pool.n_jobs = n_take;
        g_worker_pool.table = &g_speculate.table;
        g_worker_pool.pin_base = &g_pin_pool[group_base];
        g_worker_pool.next_idx.store(0);
        g_worker_pool.completed = 0;
        g_worker_pool.ready_queue.clear();
        g_worker_pool.ready_queue.reserve(n_take);
        g_worker_pool.gen++;
    }
    g_speculate.active = true;
    g_t_spec_issued += n_take;
    g_worker_pool.cv_work.notify_all();
    return 1;
}

extern "C" uint32_t hy4_gpu_stream_expert_cache_slot_down_type(
        const hy4_gpu_stream_expert_table *table) {
    if (!table) return 0;
    if (g_transcode_q4k_active && table->down_type == HY4_TENSOR_Q6_K)
        return HY4_TENSOR_Q4_K;
    return table->down_type;
}

extern "C" uint32_t hy4_gpu_stream_expert_cache_has_batch(
        const hy4_gpu_stream_expert_table *table,
        const int32_t                     *expert_ids,
        uint32_t                           n_ids,
        uint8_t                           *hit_out) {
    if (!hit_out || !n_ids) return 0;
    memset(hit_out, 0, n_ids);
    if (!table || !expert_ids || g_slots.empty()) return 0;
    if (!table->gate_expert_bytes || !table->down_expert_bytes) return 0;

    const bool spec_for_table = g_speculate.active &&
                                g_speculate.table.layer == table->layer &&
                                g_speculate.table.gate_fd == table->gate_fd;
    uint32_t hits = 0;
    for (uint32_t i = 0; i < n_ids; i++) {
        const int32_t e = expert_ids[i];
        if (e < 0 || (uint32_t)e >= table->n_total_expert) continue;
        const uint64_t gate = table->gate_offset + (uint64_t)e * table->gate_expert_bytes;
        const uint64_t up   = table->up_offset   + (uint64_t)e * table->gate_expert_bytes;
        const uint64_t down = table->down_offset + (uint64_t)e * table->down_expert_bytes;
        auto it = g_slot_by_gate.find(stream_slot_key(gate, table->gate_fd, table->layer));
        if (it != g_slot_by_gate.end() && it->second < g_slots.size()) {
            const hy4_stream_slot &sl = g_slots[it->second];
            if (sl.gate == gate && sl.up == up && sl.down == down &&
                (g_legacy_cache_key || (sl.gate_fd == table->gate_fd && sl.layer == table->layer))) {
                hit_out[i] = 1;
                hits++;
                continue;
            }
        }
        if (spec_for_table) {
            bool matched_spec = false;
            for (const hy4_stream_job &sj : g_speculate.jobs) {
                if (sj.gate == gate && sj.up == up && sj.down == down) {
                    hit_out[i] = 1;
                    hits++;
                    matched_spec = true;
                    break;
                }
            }
            if (matched_spec) continue;
        }
        if (g_host_l2.has_key(stream_slot_key(gate, table->gate_fd, table->layer))) {
            hit_out[i] = 2; /* Host RAM L2 hit: 0 disk I/O */
            hits++;
        }
    }
    return hits;
}

extern "C" void hy4_gpu_stream_expert_cache_set_prefill_keep_mask(
        const int32_t *keep_ids,
        uint32_t       n_keep) {
    g_prefill_keep_ids.clear();
    if (keep_ids && n_keep > 0) {
        g_prefill_keep_ids.assign(keep_ids, keep_ids + n_keep);
        g_prefill_keep_active = true;
    } else {
        g_prefill_keep_active = false;
    }
}

extern "C" void hy4_gpu_stream_expert_cache_fadvise(
        const hy4_gpu_stream_expert_table *table,
        const int32_t                     *predicted_ids,
        uint32_t                           n_predicted) {
#ifdef __linux__
    if (!table || !predicted_ids || !n_predicted) return;
    if (table->gate_fd < 0 || table->up_fd < 0 || table->down_fd < 0) return;
    if (!table->gate_expert_bytes || !table->down_expert_bytes) return;
    stream_pack_init();
    for (uint32_t i = 0; i < n_predicted; i++) {
        const int32_t e = predicted_ids[i];
        if (e < 0 || (uint32_t)e >= table->n_total_expert) continue;
        const uint64_t gate = table->gate_offset + (uint64_t)e * table->gate_expert_bytes;
        const uint64_t key  = stream_slot_key(gate, table->gate_fd, table->layer);
        if (g_slot_by_gate.count(key) || g_host_l2.has_key(key)) continue;
        if (g_pack_fd >= 0 && table->layer < g_pack_n_layers && (uint32_t)e < g_pack_n_experts) {
            const hy4_pack_entry &pe = g_pack_entries[(size_t)table->layer * g_pack_n_experts + (size_t)e];
            if (pe.offset > 0 && pe.gate_bytes == table->gate_expert_bytes &&
                pe.down_bytes == table->down_expert_bytes) {
                const uint64_t total = (uint64_t)pe.gate_bytes + pe.up_bytes + pe.down_bytes;
                (void)posix_fadvise(g_pack_fd, (off_t)pe.offset, (off_t)total, POSIX_FADV_WILLNEED);
                continue;
            }
        }
        const uint64_t up   = table->up_offset   + (uint64_t)e * table->gate_expert_bytes;
        const uint64_t down = table->down_offset + (uint64_t)e * table->down_expert_bytes;
        (void)posix_fadvise(table->gate_fd, (off_t)gate, (off_t)table->gate_expert_bytes, POSIX_FADV_WILLNEED);
        (void)posix_fadvise(table->up_fd,   (off_t)up,   (off_t)table->gate_expert_bytes, POSIX_FADV_WILLNEED);
        (void)posix_fadvise(table->down_fd, (off_t)down, (off_t)table->down_expert_bytes, POSIX_FADV_WILLNEED);
    }
#else
    (void)table; (void)predicted_ids; (void)n_predicted;
#endif
}
