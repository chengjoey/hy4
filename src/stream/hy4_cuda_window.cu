/* hy4_cuda_window.cu - single-expert F32 window.
 *
 * the compressed-cache design. This is a
 * NEW, self-contained module. It is the ONLY place that reads the layout-only phase's
 * compressed device region and the ONLY caller of the device-dequant phase's
 * hy4_cuda_dequant_expand() inside the engine.
 *
 * WHAT IT DOES
 * ------------
 * For each routed expert, immediately before its three GEMVs, it
 *   (1) lazily pread()s that expert's three RAW quantized parts from the
 *       layer table's per-tensor fds and H2D-copies them into the raw
 *       device region at the SAME slot index the F32 loader uses;
 *   (2) calls hy4_cuda_dequant_expand() three times (gate/up/down, each
 *       with its own per-layer type) into one fixed F32 window;
 *   (3) hands the three window pointers back to the MoE kernels, which
 *       use batch_offset = 0 instead of slot * elements.
 *
 * hy4_gemv_kernel, hy4_fwd_gemv, SwiGLU and AXPY are NOT modified.
 * Numerical identity is therefore structural: the device-dequant phase proved the device
 * dequant bit-identical to the host dequant that fills the F32 cache.
 *
 * WHAT IT DELIBERATELY DOES NOT DO (scope discipline)
 * --------------------------------------------------
 * It does NOT touch begin_selected_load, the parallel workers,
 * the pinned pool, prefetch, stream_read_expert_part, hy4.c or
 * hy4_cuda_session.cu. The raw-loader phase is the phase that switches the host loader to
 * raw bytes and retires the F32 cache. During the F32-window phase the F32 cache is still
 * filled exactly as before and remains the A/B baseline; the raw bytes
 * are a COMPANION copy, not a replacement.
 *
 * RACE AVOIDANCE
 * --------------
 * Single-token decode starts next-layer prefetch on a background thread
 * while this layer's GEMVs are still running, and that thread mutates
 * g_slots in hy4_cuda_stream.cu. This module NEVER reads g_slots: it
 * recomputes the three file offsets from
 *   table->{gate,up,down}_offset + expert_id * *_expert_bytes
 * which is exactly begin_selected_load's formula. A per-slot key cache
 * keyed on that offset triple makes a cache hit cost ZERO extra I/O and
 * makes a slot holding a different expert invalidate automatically.
 *
 * VRAM
 * ----
 * One expert: 3 x 48 MiB = 144 MiB on real weights (less for the F32
 * synthetic GGUF). Allocated lazily on first use, freed at cache
 * teardown. The layout-only phase keeps both caches resident (~4 GiB F32 + ~0.3 GiB raw
 * + 144 MiB window against ~14.9 GiB free on the T4).
 *
 * Opt-in: HY4_STREAM_WINDOW=1 AND HY4_STREAM_RAW_CACHE=1. If the raw
 * region is not allocated, or layout->raw_slot_count < slot_count, the
 * window path refuses to activate rather than indexing past the region.
 */

#include "hy4_gpu.h"
#include "hy4_cuda_dequant.cuh"
#include "hy4_gguf.h"          /* HY4_TENSOR_* type codes */

#include <cuda_runtime.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <vector>

/* ONE shared predicate, defined in hy4_cuda_stream.cu, so the
 * window-side normalisation and the pinned-side capacity decision can
 * never diverge. No header edit, no second independent env read. */
extern "C" int hy4_gpu_stream_expert_cache_stable_alloc_active(void);

/* ---------------------------------------------------------------------------
 * Configuration. Read once, lazily, on the first window_active() call
 * (which happens AFTER the first begin_selected_load, so the layout is
 * already published).
 * --------------------------------------------------------------------------- */

static bool g_win_config_done  = false;
static bool g_win_requested    = false;   /* HY4_STREAM_WINDOW */
static bool g_win_active       = false;   /* all prerequisites satisfied */
static bool g_win_warned       = false;
/* Window-sync switches. Both default to the
 * optimised path. P3_SYNC=1 restores the EXACT raw-loader phase behaviour (the
 * per-use cudaStreamSynchronize(0)) so a single binary can run a strict
 * A/B. STATS=1 prints the expand/sync counters at process exit. */
static bool g_win_p3_sync      = false;   /* HY4_STREAM_WINDOW_P3_SYNC */
static bool g_win_stats        = false;   /* HY4_STREAM_WINDOW_STATS */

static void hy4_window_config(void) {
    if (g_win_config_done) return;
    g_win_config_done = true;
    const char *p3  = getenv("HY4_STREAM_WINDOW_P3_SYNC");
    const char *st  = getenv("HY4_STREAM_WINDOW_STATS");
    g_win_p3_sync = (p3 && *p3 && atoi(p3) != 0);
    g_win_stats   = (st && *st && atoi(st) != 0);
    const char *s = getenv("HY4_STREAM_WINDOW");
    /* makes the window MANDATORY: the F32 cache is retired,
     * so there is no fallback weight source. The raw loader forces
     * HY4_STREAM_WINDOW=1 itself, but checking the loader here too keeps
     * the invariant local and makes a stale env impossible to miss. */
    g_win_requested = (s && *s && atoi(s) != 0) ||
                      hy4_gpu_stream_expert_cache_raw_loader_active() != 0;
}

static void hy4_window_warn(const char *why) {
    if (g_win_warned) return;
    g_win_warned = true;
    fprintf(stderr,
            "hy4: stream F32 window requested but unavailable (%s); "
            "using the F32 cache path\n", why);
}

/* ---------------------------------------------------------------------------
 * Window buffers + per-slot raw-byte key cache.
 * --------------------------------------------------------------------------- */

struct hy4_window_slot_key {
    uint64_t gate, up, down;   /* absolute file offsets identifying the raw bytes */
    int      valid;
};

static float   *g_win_gate = NULL, *g_win_up = NULL, *g_win_down = NULL;
static std::vector<hy4_window_slot_key> g_win_keys;

/* counters (
 *
 * A "window identity" shortcut was implemented and then REMOVED after
 * code review: abs_offset is SHARD-RELATIVE (the exact root cause of the
 * the raw-loader phase cache-key bug), so (slot, gate/up/down offsets) does NOT uniquely
 * identify an expert across layers. Two different layers in different
 * shards can produce the identical offset triple, and the raw-slot key
 * check compares only those offsets - it cannot tell the two shards
 * apart. A shortcut could therefore silently reuse the PREVIOUS LAYER's
 * expanded F32 weights. Synthetic stats also showed it hit only 1-3.5%
 * of uses (the batched loop is token-outer, so the same slot is rarely
 * consecutive). The window-sync phase is deliberately reduced to the pure, risk-free
 * change: drop the redundant same-stream synchronisation. */
static uint64_t g_win_expand_calls = 0;
static uint64_t g_win_sync_calls   = 0;

/* Identifies the layout generation. When any of these change (a cache
 * resize, or a layer whose down type switches between IQ2_XS and Q2_K),
 * the window buffers and every key are rebuilt. */
struct hy4_window_layout_id {
    uint32_t slot_count, raw_slot_count;
    uint32_t gate_type, down_type;
    uint64_t gate_stride, down_stride;
    uint64_t gate_elements, down_elements;
};
static hy4_window_layout_id g_win_layout_id;
static bool                 g_win_layout_seen = false;

static void hy4_window_release_buffers(void) {
    if (g_win_gate) { cudaFree(g_win_gate); g_win_gate = NULL; }
    if (g_win_up)   { cudaFree(g_win_up);   g_win_up   = NULL; }
    if (g_win_down) { cudaFree(g_win_down); g_win_down = NULL; }
    g_win_keys.clear();
    g_win_layout_seen = false;
    /* Force window_active() to re-verify the raw region on the next call:
     * a cache resize may have released and rebuilt the raw regions. */
    g_win_active = false;
    memset(&g_win_layout_id, 0, sizeof(g_win_layout_id));
}

/* Public teardown hook. Called from hy4_cuda_stream.cu's
 * stream_cache_release_device_memory() (one line), and again at process
 * exit as a safety net. Idempotent. */
extern "C" void hy4_gpu_stream_expert_cache_window_release(void) {
    hy4_window_release_buffers();
}

namespace {
struct hy4_window_atexit {
    ~hy4_window_atexit() {
        if (g_win_stats)
            fprintf(stderr,
                    "hy4: window stats: expand_calls=%llu sync_calls=%llu p3_sync=%d\n",
                    (unsigned long long)g_win_expand_calls,
                    (unsigned long long)g_win_sync_calls,
                    (int)g_win_p3_sync);
        hy4_window_release_buffers();
    }
};
static hy4_window_atexit g_win_atexit;
}

static int hy4_window_layout_id_of(const hy4_stream_cache_layout *L,
                                   hy4_window_layout_id *id) {
    if (!L || !L->valid || !id) return 0;
    memset(id, 0, sizeof(*id));
    id->slot_count     = L->slot_count;
    id->raw_slot_count = L->raw_slot_count;
    id->gate_type      = L->gate_type;
    id->down_type      = L->down_type;
    id->gate_stride    = L->gate.raw_stride;
    id->down_stride    = L->down.raw_stride;
    id->gate_elements  = L->gate.elements;
    id->down_elements  = L->down.elements;
    /* on a down-type switch ONLY these three fields
     * change. The F32 window size (f32_bytes = elements*4) and the key
     * count (raw_slot_count) do NOT, and dequant_expand fully overwrites
     * all three buffers on every use, so the buffers can be kept.
     * Normalising them makes memcmp() succeed across a type switch and
     * avoids 3x cudaFree + 3x cudaMalloc of 144 MiB. OFF: untouched. */
    if (hy4_gpu_stream_expert_cache_stable_alloc_active()) {
        id->down_type   = 0;
        id->gate_stride = 0;
        id->down_stride = 0;
    }
    return 1;
}

static int hy4_window_ensure(const hy4_stream_cache_layout *L) {
    hy4_window_layout_id id;
    if (!hy4_window_layout_id_of(L, &id)) return 0;

    if (g_win_layout_seen &&
        memcmp(&g_win_layout_id, &id, sizeof(id)) == 0 &&
        g_win_gate && g_win_up && g_win_down &&
        (uint32_t)g_win_keys.size() == L->raw_slot_count) {
        return 1; /* nothing changed */
    }

    /* A per-layer type switch (Q2_K down vs IQ2_XS down) or a cache
     * resize invalidates EVERYTHING: window sizes, strides and keys. */
    hy4_window_release_buffers();

    const uint64_t gb = L->gate.f32_bytes, ub = L->up.f32_bytes, db = L->down.f32_bytes;
    if (!gb || !ub || !db) return 0;
    if (cudaMalloc((void **)&g_win_gate, (size_t)gb) != cudaSuccess ||
        cudaMalloc((void **)&g_win_up,   (size_t)ub) != cudaSuccess ||
        cudaMalloc((void **)&g_win_down, (size_t)db) != cudaSuccess) {
        fprintf(stderr, "hy4: F32 window cudaMalloc failed (%.2f MiB); "
                        "window path disabled\n",
                (double)(gb + ub + db) / (1024.0 * 1024.0));
        hy4_window_release_buffers();
        return 0;
    }
    g_win_keys.assign(L->raw_slot_count, hy4_window_slot_key{0, 0, 0, 0});
    g_win_layout_id = id;
    g_win_layout_seen = true;
    fprintf(stderr,
            "hy4: F32 window: %.2f MiB (gate/up %.2f, down %.2f), "
            "%u raw slots, gate/up=%s down=%s\n",
            (double)(gb + ub + db) / (1024.0 * 1024.0),
            (double)gb / (1024.0 * 1024.0), (double)db / (1024.0 * 1024.0),
            L->raw_slot_count,
            hy4_cuda_dequant_type_name(L->gate_type),
            hy4_cuda_dequant_type_name(L->down_type));
    return 1;
}

/* ---------------------------------------------------------------------------
 * Activation check. Every prerequisite is verified against the layout-only phase's
 * read-only accessors; nothing here writes to the existing cache.
 * --------------------------------------------------------------------------- */

extern "C" int hy4_gpu_stream_expert_cache_window_active(void) {
    hy4_window_config();
    if (!g_win_requested) return 0;
    if (g_win_active) return 1;

    const hy4_stream_cache_layout *L = hy4_gpu_stream_expert_cache_layout();
    if (!L || !L->valid) { hy4_window_warn("no valid cache layout yet"); return 0; }
    if (!L->raw_slot_count) {
        hy4_window_warn("HY4_STREAM_RAW_CACHE=1 is required (no raw region allocated)");
        return 0;
    }
    if (L->raw_slot_count < L->slot_count) {
        hy4_window_warn("raw region has fewer slots than the F32 cache");
        return 0;
    }
    hy4_gpu_tensor *rg = NULL, *ru = NULL, *rd = NULL;
    hy4_gpu_stream_expert_cache_raw_pointers(&rg, &ru, &rd);
    if (!rg || !ru || !rd ||
        !hy4_gpu_tensor_dev_ptr(rg) || !hy4_gpu_tensor_dev_ptr(ru) ||
        !hy4_gpu_tensor_dev_ptr(rd)) {
        hy4_window_warn("HY4_STREAM_RAW_CACHE=1 is required");
        return 0;
    }
    if (hy4_gpu_tensor_bytes(rg) < (uint64_t)L->raw_slot_count * L->gate.raw_stride ||
        hy4_gpu_tensor_bytes(ru) < (uint64_t)L->raw_slot_count * L->up.raw_stride  ||
        hy4_gpu_tensor_bytes(rd) < (uint64_t)L->raw_slot_count * L->down.raw_stride) {
        hy4_window_warn("raw region is smaller than its layout");
        return 0;
    }
    if (hy4_cuda_dequant_tables_init() != 0) {
        hy4_window_warn("IQ2_XS constant table upload failed");
        return 0;
    }
    if (!hy4_window_ensure(L)) {
        hy4_window_warn("F32 window allocation failed");
        return 0;
    }
    g_win_active = true;
    return 1;
}

/* ---------------------------------------------------------------------------
 * Lazy raw companion upload: pread the exact on-disk bytes (NOT the
 * aligned stride) from each tensor's own per-shard fd, then H2D-copy
 * them into the raw region at slot * raw_stride.
 * --------------------------------------------------------------------------- */

static int hy4_window_pread_checked(int fd, uint8_t *dst, uint64_t offset,
                                     uint64_t bytes) {
    ssize_t got = pread(fd, dst, (size_t)bytes, (off_t)offset);
    if (got < 0 || (uint64_t)got != bytes) {
        fprintf(stderr, "hy4: window raw pread failed at offset %llu (%zd/%llu bytes): %s\n",
                (unsigned long long)offset, got, (unsigned long long)bytes,
                strerror(errno));
        return 0;
    }
    return 1;
}

static int hy4_window_upload_raw(const hy4_gpu_stream_expert_table *table,
                                  const hy4_stream_cache_layout *L,
                                  uint32_t slot,
                                  uint64_t gate_off, uint64_t up_off, uint64_t down_off,
                                  uint8_t *rg, uint8_t *ru, uint8_t *rd) {
    /* The layout was computed from THIS table's byte/element counts; a
     * mismatch means someone passed a different layer's table. Refuse
     * rather than read the wrong bytes. */
    if (L->gate.raw_bytes != table->gate_expert_bytes ||
        L->up.raw_bytes   != table->gate_expert_bytes ||
        L->down.raw_bytes != table->down_expert_bytes ||
        L->gate.elements  != table->gate_elements ||
        L->down.elements  != table->down_elements ||
        L->gate_type      != table->gate_type ||
        L->down_type      != table->down_type) {
        fprintf(stderr, "hy4: window: table/layout mismatch at layer %u\n", table->layer);
        return 0;
    }
    if (table->gate_fd < 0 || table->up_fd < 0 || table->down_fd < 0) return 0;

    uint64_t max_bytes = L->gate.raw_bytes;
    if (L->up.raw_bytes   > max_bytes) max_bytes = L->up.raw_bytes;
    if (L->down.raw_bytes > max_bytes) max_bytes = L->down.raw_bytes;
    /* A real expert part is a few MiB; the synthetic F32 GGUF's is even
     * smaller. Refuse absurd sizes rather than attempting a huge host
     * allocation (the layout already validated them against the table). */
    if (!max_bytes || max_bytes > (uint64_t)512 << 20) return 0;

    std::vector<uint8_t> host((size_t)max_bytes);
    uint8_t *h = host.data();
    if (!hy4_window_pread_checked(table->gate_fd, h, gate_off, L->gate.raw_bytes) ||
        cudaMemcpy(rg + (uint64_t)slot * L->gate.raw_stride, h,
                   (size_t)L->gate.raw_bytes, cudaMemcpyHostToDevice) != cudaSuccess) return 0;
    if (!hy4_window_pread_checked(table->up_fd, h, up_off, L->up.raw_bytes) ||
        cudaMemcpy(ru + (uint64_t)slot * L->up.raw_stride, h,
                   (size_t)L->up.raw_bytes, cudaMemcpyHostToDevice) != cudaSuccess) return 0;
    if (!hy4_window_pread_checked(table->down_fd, h, down_off, L->down.raw_bytes) ||
        cudaMemcpy(rd + (uint64_t)slot * L->down.raw_stride, h,
                   (size_t)L->down.raw_bytes, cudaMemcpyHostToDevice) != cudaSuccess) return 0;
    return 1;
}

/* ---------------------------------------------------------------------------
 * The one entry point the MoE kernels call, once per expert use.
 * --------------------------------------------------------------------------- */

extern "C" int hy4_gpu_stream_expert_cache_expand_slot(
        const hy4_gpu_stream_expert_table *table,
        uint32_t slot, int32_t expert_id,
        float **window_gate_out, float **window_up_out, float **window_down_out) {
    if (!table || !window_gate_out || !window_up_out || !window_down_out) return -1;
    if (expert_id < 0 || (uint32_t)expert_id >= table->n_total_expert) return -1;
    if (!hy4_gpu_stream_expert_cache_window_active()) return -1;

    const hy4_stream_cache_layout *L = hy4_gpu_stream_expert_cache_layout();
    if (!L || !L->valid || slot >= L->raw_slot_count) return -2;  /* never index OOB */
    if (!hy4_window_ensure(L)) return -3;

    hy4_gpu_tensor *rg_t = NULL, *ru_t = NULL, *rd_t = NULL;
    hy4_gpu_stream_expert_cache_raw_pointers(&rg_t, &ru_t, &rd_t);
    uint8_t *rg = (uint8_t *)hy4_gpu_tensor_dev_ptr(rg_t);
    uint8_t *ru = (uint8_t *)hy4_gpu_tensor_dev_ptr(ru_t);
    uint8_t *rd = (uint8_t *)hy4_gpu_tensor_dev_ptr(rd_t);
    if (!rg || !ru || !rd || !g_win_gate || !g_win_up || !g_win_down) return -1;

    /* EXACTLY begin_selected_load's offset formula. g_slots is owned by
     * the prefetch background thread and is deliberately never read. */
    const uint64_t gate_off = table->gate_offset + (uint64_t)expert_id * table->gate_expert_bytes;
    const uint64_t up_off   = table->up_offset   + (uint64_t)expert_id * table->gate_expert_bytes;
    const uint64_t down_off = table->down_offset + (uint64_t)expert_id * table->down_expert_bytes;

    if (slot >= (uint32_t)g_win_keys.size()) return -2;
    if (hy4_gpu_stream_expert_cache_raw_loader_active()) {
        /* the host loader ALREADY uploaded this expert's raw
         * bytes into this slot. There is no companion pread to do. Validate
         * the loader's main-thread-only key snapshot instead: if the slot
         * does not hold exactly the offsets this expert_id implies, refuse
         * rather than silently expanding somebody else's weights. */
        uint64_t kg = 0, ku = 0, kd = 0;
        if (!hy4_gpu_stream_expert_cache_raw_slot_key(slot, &kg, &ku, &kd) ||
            kg != gate_off || ku != up_off || kd != down_off) {
            fprintf(stderr,
                    "hy4: window: raw slot %u key mismatch (layer %u expert %d): "
                    "loader says %llu/%llu/%llu, expected %llu/%llu/%llu\n",
                    slot, table->layer, expert_id,
                    (unsigned long long)kg, (unsigned long long)ku, (unsigned long long)kd,
                    (unsigned long long)gate_off, (unsigned long long)up_off,
                    (unsigned long long)down_off);
            return -7;
        }
    } else {
        /* the raw region is an inert companion, so the window still
         * has to fetch the bytes itself (once per slot/expert change). */
        hy4_window_slot_key &k = g_win_keys[slot];
        if (!k.valid || k.gate != gate_off || k.up != up_off || k.down != down_off) {
            if (!hy4_window_upload_raw(table, L, slot, gate_off, up_off, down_off,
                                       rg, ru, rd)) return -4;
            k.gate = gate_off; k.up = up_off; k.down = down_off; k.valid = 1;
        }
    }

    /* Default stream 0: EVERY engine kernel (hy4_gemv_kernel at
     * hy4_cuda_kernels.cuh:128) launches on it too, so expand -> GEMV ->
     * next expand ordering is ALREADY guaranteed by CUDA. The F32-window phase/the raw-loader phase's
     * per-use cudaStreamSynchronize(0) therefore bought no correctness,
     * only a full host/GPU pipeline drain ~1151 times per real forward.
     * The window-sync phase replaces it with a NON-blocking launch-error check; the sync
     * remains available via HY4_STREAM_WINDOW_P3_SYNC=1 for a strict A/B. */
    g_win_expand_calls++;
    cudaStream_t s = 0;
    int rc = hy4_cuda_dequant_expand(L->gate_type,
                                     rg + (uint64_t)slot * L->gate.raw_stride,
                                     g_win_gate, table->gate_elements, s);
    if (rc == 0) rc = hy4_cuda_dequant_expand(L->up_type,
                                              ru + (uint64_t)slot * L->up.raw_stride,
                                              g_win_up, table->gate_elements, s);
    if (rc == 0) rc = hy4_cuda_dequant_expand(L->down_type,
                                              rd + (uint64_t)slot * L->down.raw_stride,
                                              g_win_down, table->down_elements, s);
    if (rc != 0) {
        fprintf(stderr, "hy4: window: dequant expand failed (rc=%d, type g=%s d=%s, layer %u)\n",
                rc, hy4_cuda_dequant_type_name(L->gate_type),
                hy4_cuda_dequant_type_name(L->down_type), table->layer);
        return -5;
    }
    if (g_win_p3_sync) {
        g_win_sync_calls++;
        if (cudaStreamSynchronize(s) != cudaSuccess) {
            fprintf(stderr, "hy4: window: dequant stream sync failed\n");
            return -6;
        }
    } else if (cudaPeekAtLastError() != cudaSuccess) {
        cudaError_t e = cudaGetLastError();
        fprintf(stderr, "hy4: window: dequant launch error (non-blocking check): %s\n",
                cudaGetErrorString(e));
        return -6;
    }

    *window_gate_out = g_win_gate;
    *window_up_out   = g_win_up;
    *window_down_out = g_win_down;
    return 0;
}

extern "C" int hy4_gpu_stream_expert_cache_raw_slot_ptrs(
        const hy4_gpu_stream_expert_table *table,
        uint32_t slot, int32_t expert_id,
        const uint8_t **gate_raw_out,
        const uint8_t **up_raw_out,
        const uint8_t **down_raw_out) {
    if (!table || !gate_raw_out || !up_raw_out || !down_raw_out) return -1;
    if (expert_id < 0 || (uint32_t)expert_id >= table->n_total_expert) return -1;
    if (!hy4_gpu_stream_expert_cache_raw_loader_active()) return -1;

    const hy4_stream_cache_layout *L = hy4_gpu_stream_expert_cache_layout();
    if (!L || !L->valid || !L->raw_slot_count || slot >= L->raw_slot_count) return -2;
    const uint32_t eff_down_type = hy4_gpu_stream_expert_cache_slot_down_type(table);
    if (L->gate_type != table->gate_type || L->down_type != eff_down_type ||
        L->gate.elements != table->gate_elements ||
        L->down.elements != table->down_elements) return -2;

    hy4_gpu_tensor *rg_t = NULL, *ru_t = NULL, *rd_t = NULL;
    hy4_gpu_stream_expert_cache_raw_pointers(&rg_t, &ru_t, &rd_t);
    if (!rg_t || !ru_t || !rd_t) return -1;
    const uint8_t *rg = (const uint8_t *)hy4_gpu_tensor_dev_ptr(rg_t);
    const uint8_t *ru = (const uint8_t *)hy4_gpu_tensor_dev_ptr(ru_t);
    const uint8_t *rd = (const uint8_t *)hy4_gpu_tensor_dev_ptr(rd_t);
    if (!rg || !ru || !rd) return -1;
    if (hy4_gpu_tensor_bytes(rg_t) < (uint64_t)L->raw_slot_count * L->gate.raw_stride ||
        hy4_gpu_tensor_bytes(ru_t) < (uint64_t)L->raw_slot_count * L->up.raw_stride   ||
        hy4_gpu_tensor_bytes(rd_t) < (uint64_t)L->raw_slot_count * L->down.raw_stride) {
        return -2;
    }

    const uint64_t gate_off = table->gate_offset + (uint64_t)expert_id * table->gate_expert_bytes;
    const uint64_t up_off   = table->up_offset   + (uint64_t)expert_id * table->gate_expert_bytes;
    const uint64_t down_off = table->down_offset + (uint64_t)expert_id * table->down_expert_bytes;

    uint64_t kg = 0, ku = 0, kd = 0;
    if (!hy4_gpu_stream_expert_cache_raw_slot_key(slot, &kg, &ku, &kd) ||
        kg != gate_off || ku != up_off || kd != down_off) {
        fprintf(stderr,
                "hy4: raw slot %u key mismatch (layer %u expert %d): "
                "loader says %llu/%llu/%llu, expected %llu/%llu/%llu\n",
                slot, table->layer, expert_id,
                (unsigned long long)kg, (unsigned long long)ku, (unsigned long long)kd,
                (unsigned long long)gate_off, (unsigned long long)up_off, (unsigned long long)down_off);
        return -7;
    }

    *gate_raw_out = rg + (uint64_t)slot * L->gate.raw_stride;
    *up_raw_out   = ru + (uint64_t)slot * L->up.raw_stride;
    *down_raw_out = rd + (uint64_t)slot * L->down.raw_stride;
    return 0;
}
