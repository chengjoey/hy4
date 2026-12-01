/* tests/test_stream_layout.c - compressed expert-cache layout unit test.
 *
 * Pure host-side C, no CUDA and no GGUF file needed: it feeds the layout
 * layer the REAL Hy4-preview-IQ2_XS metadata measured on the T4
 * (the compressed-cache work) plus a synthetic all-F32 case and a set of
 * deliberately invalid inputs. This is the executable counterpart of the
 * layout header's assertions - in particular it checks that quant blocks
 * never straddle a GEMV row, which the layout-only phase host path cannot check itself
 * because hy4_gpu_stream_expert_table carries no matrix shape.
 *
 * Build/run (part of `make test`):
 *   make tests/test_stream_layout && ./tests/test_stream_layout
 */

#include <stdio.h>
#include <stdint.h>

#include "hy4_stream_layout.h"

static int failures = 0;

#define CHECK(cond, what) do {                                           \
    if (!(cond)) {                                                       \
        fprintf(stderr, "FAIL: %s (line %d)\n", (what), __LINE__);       \
        failures++;                                                      \
    }                                                                    \
} while (0)

/* Measured 2026-11-08 from Hy4-preview-IQ2_XS-00001-of-00039.gguf:
 *   gate/up  IQ2_XS [6144,2048,256] 931,135,488 B -> 3,637,248 B/expert
 *   down     Q2_K   [2048,6144,256] 1,056,964,608 B -> 4,128,768 B/expert
 * GEMV row-major [n_out][n_in]: gate/up [2048][6144], down [6144][2048]. */
#define REAL_ELEMENTS      12582912ull
#define REAL_GATE_BYTES     3637248ull
#define REAL_DOWN_BYTES     4128768ull
#define REAL_RAW_PER_SLOT  11403264ull  /* 2*3,637,248 + 4,128,768 */
#define REAL_F32_PER_SLOT 150994944ull  /* 3 * 12,582,912 * 4 */

static void real_specs(hy4_stream_part_spec *gs, hy4_stream_part_spec *ds) {
    gs->type = HY4_TENSOR_IQ2_XS;
    gs->elements = REAL_ELEMENTS;
    gs->on_disk_bytes = REAL_GATE_BYTES;
    gs->rows = 2048; gs->cols = 6144;
    ds->type = HY4_TENSOR_Q2_K;
    ds->elements = REAL_ELEMENTS;
    ds->on_disk_bytes = REAL_DOWN_BYTES;
    ds->rows = 6144; ds->cols = 2048;
}

static void test_real_model(void) {
    hy4_stream_part_spec gs, ds;
    hy4_stream_cache_layout L;
    real_specs(&gs, &ds);

    CHECK(hy4_stream_cache_layout_compute(&L, &gs, &ds, 28, 0),
          "real model layout should be valid");
    CHECK(L.valid == 1 && L.slot_count == 28 && L.raw_slot_count == 0,
          "slot counts");
    CHECK(L.gate_type == HY4_TENSOR_IQ2_XS && L.up_type == HY4_TENSOR_IQ2_XS,
          "gate/up must be IQ2_XS");
    CHECK(L.down_type == HY4_TENSOR_Q2_K,
          "down must be Q2_K (the mixed-type fact an IQ2_XS-only kernel would miss)");
    CHECK(L.gate.block_elems == 256 && L.gate.block_bytes == 74,
          "IQ2_XS block geometry = 74 B / 256 elements");
    CHECK(L.down.block_elems == 256 && L.down.block_bytes == 84,
          "Q2_K block geometry = 84 B / 256 elements");
    CHECK(L.gate.blocks_per_row == 24 && L.up.blocks_per_row == 24 &&
          L.down.blocks_per_row == 8,
          "every quant block lies inside one GEMV row (6144/256, 2048/256)");
    CHECK(L.gate.blocks_per_expert == 49152 && L.down.blocks_per_expert == 49152,
          "49,152 blocks per expert part");
    CHECK(L.gate.raw_stride == REAL_GATE_BYTES &&
          L.up.raw_stride == REAL_GATE_BYTES &&
          L.down.raw_stride == REAL_DOWN_BYTES,
          "raw strides are already 128-byte aligned");
    CHECK(L.raw_source_bytes == REAL_RAW_PER_SLOT &&
          L.raw_bytes_per_slot == REAL_RAW_PER_SLOT,
          "10.875 MiB raw per expert slot");
    CHECK(L.f32_bytes_per_slot == REAL_F32_PER_SLOT,
          "144 MiB F32 per expert slot");
    CHECK(L.compression > 13.23 && L.compression < 13.25,
          "compression ~13.24x");
    CHECK(L.raw_total_bytes == 0 && L.f32_total_bytes == 28ull * REAL_F32_PER_SLOT,
          "totals with no raw region allocated");
    CHECK(hy4_stream_slots_for_budget(4ull << 30, L.raw_bytes_per_slot, 512) == 376,
          "4 GiB VRAM holds 376 raw slots (vs 28 F32 slots)");
    CHECK(hy4_stream_slots_for_budget(6ull << 30, L.raw_bytes_per_slot, 512) == 512,
          "budget is capped by the 512-slot default");
    CHECK(hy4_stream_raw_slot_offset(&L.gate, 3) == 3ull * REAL_GATE_BYTES &&
          hy4_stream_raw_slot_offset(&L.down, 3) == 3ull * REAL_DOWN_BYTES,
          "slot offset arithmetic");

    /* Same layout with a 1 GiB raw region: 1,073,741,824 / 11,403,264 = 94. */
    hy4_stream_cache_layout L2;
    CHECK(hy4_stream_cache_layout_compute(&L2, &gs, &ds, 28, 28),
          "layout with a raw region should be valid");
    CHECK(L2.raw_total_bytes == 28ull * REAL_RAW_PER_SLOT,
          "raw region total bytes");
    CHECK(L2.f32_total_bytes / (1024.0 * 1024.0 * 1024.0) > 3.9,
          "F32 region is ~3.94 GiB at 28 slots");

    printf("Q2_K-down layer: gate/up=IQ2_XS 74B/256, down=Q2_K 84B/256, "
           "raw=%.3f MiB/slot, F32=%.3f MiB/slot, compression=%.3fx, "
           "4GiB raw slots=376\n",
           (double)L.raw_bytes_per_slot / (1024.0 * 1024.0),
           (double)L.f32_bytes_per_slot / (1024.0 * 1024.0),
           L.compression);
}

/* The OTHER real layer type: 68 of the 77 MoE layers have IQ2_XS for
 * down as well, so the raw stride is 3 x 3,637,248 and not the Q2_K
 * variant above. Real logs alternate between these two layouts. */
static void test_all_iq2xs_layer(void) {
    hy4_stream_part_spec gs, ds;
    hy4_stream_cache_layout L;
    real_specs(&gs, &ds);
    ds.type = HY4_TENSOR_IQ2_XS;
    ds.on_disk_bytes = REAL_GATE_BYTES;
    CHECK(hy4_stream_cache_layout_compute(&L, &gs, &ds, 28, 0),
          "all-IQ2_XS layer layout should be valid");
    CHECK(L.down.block_bytes == 74 && L.down_type == HY4_TENSOR_IQ2_XS,
          "down is IQ2_XS on 68 layers");
    CHECK(L.raw_bytes_per_slot == 10911744ull,
          "raw = 3 x 3,637,248 = 10.41 MiB/slot");
    CHECK(L.compression > 13.83 && L.compression < 13.85,
          "all-IQ2_XS compression ~13.84x");
    CHECK(hy4_stream_slots_for_budget(4ull << 30, L.raw_bytes_per_slot, 512) == 393,
          "4 GiB VRAM holds 393 raw slots for an all-IQ2_XS layer");
    printf("all-IQ2_XS layer: raw=%.3f MiB/slot, compression=%.3fx, "
           "4GiB raw slots=393\n",
           (double)L.raw_bytes_per_slot / (1024.0 * 1024.0), L.compression);
}

/* The synthetic all-F32 GGUF used by --stream-test: raw bytes ARE the
 * F32 bytes, so compression must be exactly 1.0 and the block size 4/1. */
static void test_synthetic_f32(void) {
    hy4_stream_part_spec gs, ds;
    hy4_stream_cache_layout L;
    gs.type = HY4_TENSOR_F32;
    gs.elements = 2048; gs.on_disk_bytes = 2048 * 4;
    gs.rows = 32; gs.cols = 64;
    ds = gs;
    CHECK(hy4_stream_cache_layout_compute(&L, &gs, &ds, 8, 8),
          "synthetic F32 layout should be valid");
    CHECK(L.gate.block_elems == 1 && L.gate.block_bytes == 4,
          "F32 has no quant blocks");
    CHECK(L.raw_bytes_per_slot == L.f32_bytes_per_slot,
          "raw and F32 strides coincide for F32 weights");
    CHECK(L.compression == 1.0, "F32 compression is 1.0");
    CHECK(L.raw_total_bytes == L.f32_total_bytes,
          "F32 raw/F32 totals coincide");
    printf("synthetic F32: raw==F32 (%llu B/slot), compression=1.000x\n",
           (unsigned long long)L.raw_bytes_per_slot);
}

/* Shape-unknown mode: what hy4_cuda_stream.cu uses in the layout-only phase (the table has
 * no rows/cols). Byte geometry must still be validated exactly. */
static void test_shape_unknown(void) {
    hy4_stream_part_spec gs, ds;
    hy4_stream_cache_layout L;
    real_specs(&gs, &ds);
    gs.rows = gs.cols = ds.rows = ds.cols = 0;
    CHECK(hy4_stream_cache_layout_compute(&L, &gs, &ds, 28, 0),
          "shape-unknown layout should be valid");
    CHECK(L.gate.blocks_per_row == 0 && L.gate.raw_stride == REAL_GATE_BYTES,
          "unknown shape leaves blocks_per_row=0 but keeps exact strides");
    CHECK(L.raw_bytes_per_slot == REAL_RAW_PER_SLOT,
          "shape-unknown byte geometry matches the known-shape case");
    printf("shape-unknown (P0 host path): byte geometry identical, "
           "blocks_per_row=0\n");
}

static void test_invalid(void) {
    hy4_stream_part_spec gs, ds;
    hy4_stream_cache_layout L;

    /* A row length that is not a whole number of 256-element blocks. */
    real_specs(&gs, &ds);
    gs.cols = 6145;
    CHECK(!hy4_stream_cache_layout_compute(&L, &gs, &ds, 28, 0),
          "reject a GEMV row length that splits a quant block");

    /* Wrong on-disk byte count (the Xid-31 class of bug seen during real-weight bring-up). */
    real_specs(&gs, &ds);
    gs.on_disk_bytes = REAL_GATE_BYTES - 1;
    CHECK(!hy4_stream_cache_layout_compute(&L, &gs, &ds, 28, 0),
          "reject an on-disk byte count inconsistent with block geometry");

    /* Unsupported quant type (IQ2_XXS is parseable but not implemented). */
    real_specs(&gs, &ds);
    gs.type = HY4_TENSOR_IQ2_XXS;
    gs.on_disk_bytes = REAL_GATE_BYTES;
    CHECK(!hy4_stream_cache_layout_compute(&L, &gs, &ds, 28, 0),
          "reject unsupported quant types");

    /* A partially specified shape is a caller bug, not a layout. */
    real_specs(&gs, &ds);
    gs.cols = 0;
    CHECK(!hy4_stream_cache_layout_compute(&L, &gs, &ds, 28, 0),
          "reject partial shape");

    /* More raw slots than F32 slots, and a zero slot count. */
    real_specs(&gs, &ds);
    CHECK(!hy4_stream_cache_layout_compute(&L, &gs, &ds, 8, 9),
          "reject raw_slot_count > slot_count");
    CHECK(!hy4_stream_cache_layout_compute(&L, &gs, &ds, 0, 0),
          "reject zero slot count");
    {
        hy4_stream_part_layout part;
        CHECK(!hy4_stream_part_layout_compute(&part, NULL),
              "reject a NULL part spec");
    }
    printf("invalid inputs: 7 rejections as expected\n");
}

static void test_block_table(void) {
    uint32_t be = 0, bb = 0;
    const uint32_t types[] = {HY4_TENSOR_F32, HY4_TENSOR_Q8_0, HY4_TENSOR_Q2_K,
                              HY4_TENSOR_Q4_K, HY4_TENSOR_Q5_K, HY4_TENSOR_Q6_K,
                              HY4_TENSOR_IQ2_XS, HY4_TENSOR_BF16};
    const uint32_t want_be[] = {1, 32, 256, 256, 256, 256, 256, 1};
    const uint32_t want_bb[] = {4, 34, 84, 144, 176, 210, 74, 2}; /* hy4_dequant.h *_BLOCK_BYTES */
    for (size_t i = 0; i < sizeof(types) / sizeof(types[0]); i++) {
        CHECK(hy4_stream_block_geometry(types[i], &be, &bb),
              "all eight supported types have geometry");
        CHECK(be == want_be[i] && bb == want_bb[i],
              "block geometry matches hy4_dequant.h");
    }
    CHECK(!hy4_stream_block_geometry(HY4_TENSOR_IQ2_XXS, &be, &bb),
          "unsupported type has no geometry");
    printf("block table: F32/Q8_0/Q2_K/Q4_K/Q5_K/Q6_K/IQ2_XS/BF16 match hy4_dequant.h\n");
}

int main(void) {
    test_real_model();        /* Q2_K-down layers (9 of 77) */
    test_all_iq2xs_layer();   /* all-IQ2_XS layers (68 of 77) */
    test_synthetic_f32();
    test_shape_unknown();
    test_invalid();
    test_block_table();
    if (failures) {
        fprintf(stderr, "test_stream_layout: %d FAILURES\n", failures);
        return 1;
    }
    printf("test_stream_layout: ALL PASS\n");
    return 0;
}
