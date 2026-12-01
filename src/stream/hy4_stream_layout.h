/* hy4_stream_layout.h - geometry of the routed-expert
 * streaming cache, in BOTH of its representations:
 *
 *   (a) the CURRENT F32 device cache: three [slot_count][elements] float
 *       matrices, stride = elements * 4 (hy4_cuda_stream.cu);
 *   (b) the PLANNED compressed (raw quantized-byte) device cache: three
 *       [raw_slot_count][raw_stride] byte regions, stride = the exact
 *       on-disk bytes per expert rounded up to HY4_STREAM_RAW_ALIGN.
 *
 * This header is pure C, has NO CUDA runtime dependency and performs NO
 * I/O, so it can be included by the host loader (hy4_cuda_stream.cu),
 * by future device kernels, and by the standalone layout test
 * (tests/test_stream_layout.c). It describes LAYOUT ONLY: nothing here
 * loads, dequantizes, or copies weights. The layout-only phase deliberately leaves the
 * the parallel host load path and every consumer kernel untouched.
 *
 * Ground truth this was checked against (2026-11-08, T4, gguf.GGUFReader
 * on Hy4-preview-IQ2_XS-00001-of-00039.gguf, the compressed-cache work):
 *
 *   blk.1.ffn_gate_exps.weight  IQ2_XS  [6144,2048,256]  931,135,488 B
 *   blk.1.ffn_up_exps.weight    IQ2_XS  [6144,2048,256]  931,135,488 B
 *   blk.1.ffn_down_exps.weight  Q2_K    [2048,6144,256] 1,056,964,608 B
 *
 * => gate/up and down can differ even within ONE layer. Scanning all 39
 * shards: 68 of the 77 MoE layers are all-IQ2_XS, and 9 layers
 * (1,2,3,33,34,35,65,66,67) use Q2_K for down. Any GPU dequant must
 * dispatch IQ2_XS (74 B / 256 elements) and Q2_K (84 B / 256 elements)
 * PER LAYER; an IQ2_XS-only kernel would silently misread those 9
 * layers' down projections. The layout is therefore recomputed per
 * expert table (stream_ensure_cache_sized keys on both types).
 *
 * The GEMV convention (hy4_fwd_gemv / hy4_cpu_math.h hy4_matvec) is a
 * row-major [n_out][n_in] matrix: gate/up are [n_ff_exp][n_embd] and
 * down is [n_embd][n_ff_exp]. Both row lengths are whole multiples of
 * QK_K=256 for this model (6144 = 24*256, 2048 = 8*256), so every quant
 * block lies entirely inside ONE row - no cross-row stitching is needed.
 * hy4_stream_part_layout_compute() asserts that property whenever the
 * caller supplies rows/cols (the standalone layout test and the F32-window phase do); the
 * the layout-only phase host path only has element/byte counts, so it validates the byte
 * geometry and leaves blocks_per_row = 0.
 */

#ifndef HY4_STREAM_LAYOUT_H
#define HY4_STREAM_LAYOUT_H

#include <stdint.h>
#include <string.h>

#include "hy4_gguf.h" /* HY4_TENSOR_* type codes (ggml's on-disk numbering) */

/* Device slot stride alignment for the compressed region. The raw bytes
 * per expert of this model (3,637,248 / 4,128,768) are already 128-byte
 * multiples, so alignment is a no-op here, but other tiers/quant types
 * may not be. Keeping the padding in the LAYOUT (not in the pread source
 * length) is what lets the host copy the exact on-disk byte count into
 * an aligned destination slot. */
#define HY4_STREAM_RAW_ALIGN  128u
#define HY4_STREAM_QK_K       256u

/* One part = gate, up, or down for ONE expert. */
typedef struct hy4_stream_part_layout {
    uint32_t type;               /* HY4_TENSOR_* */
    uint64_t rows;               /* matrix rows (n_out) */
    uint64_t cols;               /* matrix columns / GEMV row length (n_in) */
    uint64_t elements;           /* rows * cols, == F32 element count per expert */
    uint32_t block_elems;        /* 1 (F32), 32 (Q8_0), 256 (_K/IQ2) */
    uint32_t block_bytes;        /* ggml block size in bytes */
    uint64_t blocks_per_row;     /* cols / block_elems; whole blocks only */
    uint64_t blocks_per_expert;  /* elements / block_elems */
    uint64_t raw_bytes;          /* EXACT on-disk/pread length per expert */
    uint64_t raw_stride;         /* device slot stride, raw_bytes aligned up */
    uint64_t f32_bytes;          /* elements * sizeof(float) */
} hy4_stream_part_layout;

/* Inputs for one part. `rows`/`cols` may BOTH be 0 when the caller does
 * not know the matrix shape: hy4_gpu_stream_expert_table carries only
 * per-expert element counts and on-disk byte counts, not n_embd/n_ff_exp,
 * and the layout-only phase must not modify that table or the code that builds it. In that
 * mode the layout still validates the byte geometry exactly and leaves
 * blocks_per_row = 0; tests/test_stream_layout.c supplies the real shape
 * to additionally assert that quant blocks never straddle a GEMV row.
 * The F32-window phase (which wires dequant kernels) will supply the real shape. */
typedef struct hy4_stream_part_spec {
    uint32_t type;               /* HY4_TENSOR_* */
    uint64_t elements;           /* F32 element count per expert */
    uint64_t on_disk_bytes;      /* exact pread length per expert */
    uint64_t rows, cols;         /* 0/0 == shape unknown */
} hy4_stream_part_spec;

typedef struct hy4_stream_cache_layout {
    uint32_t slot_count;         /* F32 region/LRU slot count */
    uint32_t raw_slot_count;     /* compressed region slot count (<= slot_count) */
    uint32_t gate_type, up_type, down_type;

    hy4_stream_part_layout gate;
    hy4_stream_part_layout up;    /* shares gate's shape/type/byte count */
    hy4_stream_part_layout down;

    uint64_t raw_source_bytes;   /* exact pread volume per expert, no padding */
    uint64_t raw_bytes_per_slot; /* sum of the three aligned raw strides */
    uint64_t f32_bytes_per_slot; /* sum of the three F32 parts */
    uint64_t raw_total_bytes;    /* raw_slot_count * raw_bytes_per_slot */
    uint64_t f32_total_bytes;    /* slot_count * f32_bytes_per_slot */
    double   compression;        /* f32_bytes_per_slot / raw_bytes_per_slot */
    int      valid;              /* 1 iff every check below passed */
} hy4_stream_cache_layout;

static inline uint64_t hy4_stream_align_up(uint64_t v, uint64_t a) {
    return a ? ((v + a - 1) / a) * a : v;
}

/* Block geometry, copied from hy4_dequant.h's *_BLOCK_BYTES (which were
 * themselves copied bit-for-bit from ggml-common.h). Keep these two
 * files in sync when a new quant type is added. Returns 0 (and leaves
 * the outputs untouched) for anything hy4_dequant_supported() rejects. */
static inline int hy4_stream_block_geometry(uint32_t type,
                                             uint32_t *block_elems,
                                             uint32_t *block_bytes) {
    uint32_t be = 0, bb = 0;
    switch (type) {
    case HY4_TENSOR_F32:    be = 1;   bb = 4;   break;
    case HY4_TENSOR_Q8_0:   be = 32;  bb = 34;  break; /* 2 + 32 */
    case HY4_TENSOR_Q2_K:   be = 256; bb = 84;  break; /* 16 + 64 + 2 + 2 */
    case HY4_TENSOR_Q4_K:   be = 256; bb = 144; break; /* 2 + 2 + 12 + 128 */
    case HY4_TENSOR_Q5_K:   be = 256; bb = 176; break; /* 2 + 2 + 12 + 32 + 128 */
    case HY4_TENSOR_Q6_K:   be = 256; bb = 210; break; /* 128 + 64 + 16 + 2 */
    case HY4_TENSOR_IQ2_XS: be = 256; bb = 74;  break; /* 2 + 64 + 8 */
    case HY4_TENSOR_BF16:   be = 1;   bb = 2;   break;
    default: return 0;
    }
    if (block_elems) *block_elems = be;
    if (block_bytes) *block_bytes = bb;
    return 1;
}

/* Computes one part's layout and VALIDATES it against the real on-disk
 * byte count. Rejects (returns 0) an unsupported type, a row length that
 * is not a whole number of quant blocks (blocks would straddle GEMV rows),
 * or an on-disk byte count inconsistent with the block geometry - that
 * last check is exactly the class of bug that caused the real GPU
 * MMU fault (Xid 31) when raw bytes were treated as F32. */
static inline int hy4_stream_part_layout_compute(hy4_stream_part_layout *p,
                                                  const hy4_stream_part_spec *spec) {
    if (!p || !spec) return 0;
    memset(p, 0, sizeof(*p));
    uint32_t be = 0, bb = 0;
    if (!hy4_stream_block_geometry(spec->type, &be, &bb)) return 0;
    if (!be || !bb) return 0;

    uint64_t elements = spec->elements;
    uint64_t rows = spec->rows, cols = spec->cols;
    if (rows && cols) {
        if (cols % (uint64_t)be != 0) return 0;   /* no cross-row blocks */
        if (rows > UINT64_MAX / cols) return 0;   /* overflow guard */
        uint64_t shape_elements = rows * cols;
        if (elements && elements != shape_elements) return 0;
        elements = shape_elements;
    } else if (rows || cols) {
        return 0;                                 /* partial shape is a bug */
    }
    if (!elements || elements % (uint64_t)be != 0) return 0;
    uint64_t blocks = elements / (uint64_t)be;
    if (blocks > UINT64_MAX / (uint64_t)bb) return 0;
    if (spec->on_disk_bytes != blocks * (uint64_t)bb) return 0;
    if (elements > UINT64_MAX / sizeof(float)) return 0;

    p->type              = spec->type;
    p->rows              = rows;
    p->cols              = cols;
    p->elements          = elements;
    p->block_elems       = be;
    p->block_bytes       = bb;
    p->blocks_per_row    = cols ? cols / (uint64_t)be : 0;
    p->blocks_per_expert = blocks;
    p->raw_bytes         = spec->on_disk_bytes;
    p->raw_stride        = hy4_stream_align_up(spec->on_disk_bytes, HY4_STREAM_RAW_ALIGN);
    p->f32_bytes         = elements * sizeof(float);
    return 1;
}

/* Computes the whole two-representation layout. `raw_slot_count` may be 0
 * (layout description only, no compressed region allocated). `up` reuses
 * gate's type/byte count because hy4_gpu_stream_expert_table carries a
 * single gate_expert_bytes/gate_type pair for gate AND up (they share the
 * same shape in docs/ARCHITECTURE.md). Returns 0 on any inconsistency;
 * callers must treat that as "this tier has no valid raw layout" and NOT
 * as a reason to change the existing F32 path. */
static inline int hy4_stream_cache_layout_compute(
        hy4_stream_cache_layout *L,
        const hy4_stream_part_spec *gate_spec,
        const hy4_stream_part_spec *down_spec,
        uint32_t slot_count, uint32_t raw_slot_count) {
    if (!L || !gate_spec || !down_spec) return 0;
    memset(L, 0, sizeof(*L));
    if (!slot_count || raw_slot_count > slot_count) return 0;

    /* up reuses gate's spec: docs/ARCHITECTURE.md gives gate and up the
     * same shape, and hy4_gpu_stream_expert_table carries a single
     * gate_expert_bytes/gate_type pair for both. */
    if (!hy4_stream_part_layout_compute(&L->gate, gate_spec)) return 0;
    if (!hy4_stream_part_layout_compute(&L->up, gate_spec)) return 0;
    if (!hy4_stream_part_layout_compute(&L->down, down_spec)) return 0;

    L->slot_count         = slot_count;
    L->raw_slot_count     = raw_slot_count;
    L->gate_type          = gate_spec->type;
    L->up_type            = gate_spec->type;
    L->down_type          = down_spec->type;
    L->raw_source_bytes   = L->gate.raw_bytes + L->up.raw_bytes + L->down.raw_bytes;
    L->raw_bytes_per_slot = L->gate.raw_stride + L->up.raw_stride + L->down.raw_stride;
    L->f32_bytes_per_slot = L->gate.f32_bytes + L->up.f32_bytes + L->down.f32_bytes;
    L->raw_total_bytes    = (uint64_t)raw_slot_count * L->raw_bytes_per_slot;
    L->f32_total_bytes    = (uint64_t)slot_count * L->f32_bytes_per_slot;
    L->compression        = L->raw_bytes_per_slot
            ? (double)L->f32_bytes_per_slot / (double)L->raw_bytes_per_slot : 0.0;
    L->valid = 1;
    return 1;
}

/* How many compressed slots fit in a VRAM budget. The layout-only phase uses this to keep
 * the opt-in raw region small while the F32 region is still resident. */
static inline uint32_t hy4_stream_slots_for_budget(uint64_t budget_bytes,
                                                    uint64_t bytes_per_slot,
                                                    uint32_t cap) {
    if (!bytes_per_slot) return 0;
    uint64_t n = budget_bytes / bytes_per_slot;
    if (n > (uint64_t)cap) n = (uint64_t)cap;
    return (uint32_t)n;
}

static inline uint64_t hy4_stream_raw_slot_offset(const hy4_stream_part_layout *p,
                                                   uint32_t slot) {
    return p ? (uint64_t)slot * p->raw_stride : 0;
}

#endif /* HY4_STREAM_LAYOUT_H */
