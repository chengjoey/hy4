# Multi-Row/Batched QGEMM, Tiled BF16 MLA, `KEEP_SLOTS` + `lfu_cyc` & Top-2 Router Speculation (`Hy4-IQ2.gguf`, 2026-11-27)

## Summary

Target: official single-file `Hy4-IQ2.gguf` (309.6 GiB, 78 layers) on the single
Tesla T4 (14,930 MiB usable VRAM, 59.60 GiB Kubernetes memory cgroup).

Controlled 16-token head-to-head A/B (`bench/decode_ab.sh`, `MAX_TOKENS=16`,
prompt `"用三句话介绍一下长城。"`, `P=30` prompt tokens):

- **Arm A (previous fused-QGEMV baseline)**:
  `HY4_PREFILL_BATCH_PROJ=0 HY4_STREAM_KEEP_SLOTS=0 HY4_EXPERT_POLICY=lru HY4_ROUTER_SPECULATE=0 HY4_RESIDENT_ROUTERS=0 HY4_EXPERT_CACHE_GIB=4.0 HY4_STREAM_PINNED_GROUPS=1`
- **Arm B (new `--chat-daemon` defaults)**:
  `HY4_PREFILL_BATCH_PROJ=1 HY4_STREAM_KEEP_SLOTS=1 HY4_EXPERT_POLICY=lfu_cyc HY4_ROUTER_SPECULATE=1 HY4_ROUTER_SPECULATE_TOPK=2 HY4_RESIDENT_ROUTERS=1 HY4_EXPERT_CACHE_GIB=5.2 HY4_STREAM_PINNED_GROUPS=2`

| Metric | Pre-Fused Baseline | Previous (`43526ec`, warm) | Arm A (this run) | Arm B (new defaults) |
|---|---:|---:|---:|---:|
| Full-vocab logits byte-identical | - | 12 / 12 | - | **16 / 16 (0 ULP)** |
| Decode overall (`s/token`) | 10.39 | 5.27 | 7.14 | **4.47** |
| Steady-state decode median (`s/token`) | 10.30 | 5.06 | 7.55 | **4.51** (min **4.15**) |
| Steady-state decode mean (`s/token`) | 10.42 | 5.19 | 7.49 | **4.72** |
| Per-token GPU `moe_gemv` | 1,084 ms (expand+gemv) | 512.3 ms | 426.5 ms | **336.6 ms** |
| Per-token `attn_router` host/GPU | 1,794 / 480 ms | 579.6 / 528.1 ms | 479.0 / 495.3 ms | **399.4 / 409.2 ms** |
| Per-token `upl_expand` GPU | 685.5 ms | 31.4 ms | **0.0 ms** | **0.0 ms** |
| Decode GPU expert-cache hit rate | 0.0% | 0.0% | 0.0% | **18.2%** (`1,684` hits / `9,240`) |
| Cross-layer router speculation hits | - | - | - | **95 / 99 (`96.0%` precision)** |
| Prefill wall time (`P=30`) | 313.0 s | 228.8 s | 213.4 s | **191.8 - 194.3 s** |
| Prefill non-expert overhead (`span - moe_load`) | 100.1 s | 40.9 s | 32.4 s | **26.6 s** |
| Prefill `attn_router` GPU | ~24 s | 16.53 s | 13.04 s | **8.62 s** |
| Prefill host sync `gap` | 68.9 s | 16.61 s | 11.90 s | **0.22 s** |
| Peak VRAM (`nvidia-smi`) | 14,469 MiB | 12,417 MiB | 12,387 MiB | **13,609 MiB** |

Note: both Arm A and Arm B in `ab_head2head_20261127` share the compile-time
kernel upgrades (hardware `cvt.f32.f16`, 4-row / multi-expert QGEMV, and tiled
BF16 MLA), which is why Arm A itself improved in `moe_gemv` (`512.3 -> 426.5 ms`),
`attn_router` (`528.1 -> 495.3 ms`), and `upl_expand` (`31.4 -> 0.0 ms`). Even
against the warmer `ab_qgemv_20261127` run (`eff_read = 2,031 MiB/s` vs `1,949
MiB/s` here), overall decode dropped **`5.27 -> 4.47 s/token`** (`-0.80 s/tok`)
and prefill dropped **`228.8 -> 191.8-194.3 s`** (`-34.5 to -37.0 s`).

## Changes (all 0-ULP bit-exact)

1. **4-row / Warp-Shuffle `hy4_cuda_dequant_gemv`, Multi-Token `hy4_cuda_dequant_gemm`, Multi-Expert MoE & Hardware `cvt.f32.f16`**:
   - Replaces the 25-instruction software FP16 bit loop with 1-cycle `cvt.f32.f16`
     for all 63,488 finite binary16 values while preserving exact Inf/NaN
     payloads (`65,536 / 65,536` `diff_bits=0` in `--selftest-half`).
   - Processes 4 output rows per CTA with a single `__syncthreads()` +
     `__shfl_down_sync` reduction reproducing `hy4_block_reduce_sum`'s exact
     pairwise addition tree, adds multi-token 8-way register-tiled QGEMM
     (`hy4_cuda_dequant_gemm_ptrs` / `_strided`), and fuses single-token MoE
     `gate + up` and `down` across all 8 selected experts.
2. **Coalesced `32x32` Shared-Memory Tiled BF16 MLA (`wk_b` / `wv_b`)**:
   - Consumes compressed `BF16` `attn_k_b` and `attn_v_b` directly via coalesced
     shared-memory tiles, eliminating `upl_expand` (`31.4 -> 0.0 ms/tok`),
     halving `wk_b`/`wv_b` DRAM reads (`56 -> 28 MiB/layer`), and fixing the
     former stride-768B / stride-2048B uncoalesced column loads.
3. **True Projection-Batched Prefill (`HY4_PREFILL_BATCH_PROJ=1`) & Static Host HC Params**:
   - Batches `hc_pre`, `wq_a`, `wq_b`, `wkv_a_mqa`, `indexer_*`, `attn_gate`,
     `wo`, `shexp`, and `router` across all prompt tokens via 0-ULP QGEMM,
     cutting prefill `gap` `16.61 -> 0.22 s` and `attn_router` GPU `16.53 -> 8.62 s`.
4. **Cross-Step Slot Retention (`HY4_STREAM_KEEP_SLOTS=1` + `lfu_cyc`, `317` slots at `5.2 GiB`) & Calibrated Top-2 Router Speculation (`HY4_ROUTER_SPECULATE=1`)**:
   - Retains occupied expert slots across `Q4_K <-> Q6_K` layer switches with
     strict `(gate, up, down, fd, layer)` key validation and stream-0 overwrite
     fencing (`0% -> 18.2%` decode GPU hit rate, `16/16` byte-identical logits).
   - Admits all 77 MoE layers' routers (`~524 MiB`) into VRAM residency and
     speculates the top-2 highest-confidence miss experts of `il+1` (`95/99 =
     96.0%` precision) into cold (`freq < 2`) slots during the ~14 ms GPU
     compute window (`HY4_ROUTER_SPECULATE_TOPK=8` + `L+2..L+3` `fadvise` was
     also tested: `75.8%` precision over 8 ranks evicted warm page-cache and
     `lfu_cyc` entries, slowing decode to `7.96 s/tok`, so conservative Top-2
     non-evicting speculation was chosen).
