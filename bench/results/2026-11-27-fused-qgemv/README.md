# Fused Quantized GEMV, Cgroup Page-Cache Reclamation & Startup Warmup (`Hy4-IQ2.gguf`, 2026-11-27)

## Summary

Target: official single-file `Hy4-IQ2.gguf` (309.6 GiB, 78 layers) on the single
Tesla T4 (14,930 MiB usable VRAM, 59.60 GiB Kubernetes memory cgroup).

Controlled A/B (`bench/decode_ab.sh`, `MAX_TOKENS=12`, prompt `"用三句话介绍一下长城。"`,
`P=30` prompt tokens):

- **Arm A (previous `--chat-daemon` baseline)**:
  `HY4_FUSED_QGEMV=0 HY4_WARMUP_NONROUTED=0 HY4_PINNED_FADV_DONTNEED=0 HY4_RESIDENT_GIB=3.0`
- **Arm B (new `--chat-daemon` defaults)**:
  `HY4_FUSED_QGEMV=1 HY4_WARMUP_NONROUTED=1 HY4_PINNED_FADV_DONTNEED=1 HY4_RESIDENT_GIB=5.0`

| Metric | Arm A | Arm B | Delta |
|---|---:|---:|---:|
| Full-vocab logits byte-identical (`12 x 120,832` F32) | - | **12 / 12** | **0 ULP diff** |
| Decode overall (`n_gen=12`) | 10.39 s/tok | **5.27 s/tok** | **1.97x** |
| Steady-state decode median (`j=1..10`) | 10.30 s/tok | **5.06 s/tok** | **2.04x** |
| Steady-state decode mean (`j=1..10`) | 10.42 s/tok | **5.19 s/tok** | **2.01x** |
| Peak VRAM (`nvidia-smi`) | 14,469 MiB | **12,417 MiB** | **-2,052 MiB** |
| `devpool` peak device memory | 7.614 GiB | **2.242 GiB** | **-5.372 GiB** |
| Per-token `moe_expand` GPU time | 653.7 ms | **0.0 ms** | **-653.7 ms** |
| Per-token `upl_expand` GPU time | 685.5 ms | **31.4 ms** | **-654.1 ms** |
| Per-token `attn_router` host wait | 1,794.2 ms | **579.6 ms** | **-1,214.6 ms** |
| Prefill wall time (`P=30`) | 313.0 s | **228.8 s** | **-84.2 s** |
| Prefill non-expert overhead (`span - moe_load`) | 100.1 s | **40.9 s** | **-59.2 s** |
| Pinned host mirror footprint | 13.734 GiB | **11.000 GiB** | **-2.734 GiB** |

Caveat on page-cache warmth: in `bench/decode_ab.sh`, Arm B runs after Arm A on
the same prompt, so part of the `moe_load` drop (`8.93 -> 4.61 s/tok`, effective
read `1,047 -> 2,031 MiB/s`) reflects warm OS page-cache hits that now fit inside
the 59.6 GiB cgroup because Arm B frees ~20 GiB of host RAM (lazy
`token_embd`/`output` F32 buffers `-5.53 GiB`, smaller pinned mirror `-2.73 GiB`,
and `POSIX_FADV_DONTNEED` dropping ~16.7 GiB of duplicate non-routed GGUF
page-cache pages). The GPU compute + VRAM improvements (`-1.21 s/tok` serialized
GPU overhead, `-59.2 s` prefill non-expert overhead, `-2,052 MiB` peak VRAM) are
purely architectural and independent of disk cache state.

## Changes (all bit-exact)

1. **Fused quantized GEMV (`HY4_FUSED_QGEMV=1`, default ON)**:
   `hy4_cuda_dequant_gemv()` dequantizes `IQ2_XS`, `Q2_K`, `Q4_K`, `Q6_K`,
   `Q8_0`, `BF16` and `F32` weights in registers using the exact per-element
   IEEE-754 rounding helpers, `__fmaf_rn` accumulation, and 256-thread shared
   tree reduction of `hy4_cuda_dequant_expand` + `hy4_gemv_kernel`. Eliminates
   the 144 MiB routed-expert F32 window (`88.7 GiB/token` global VRAM write+read),
   eliminates F32 expansion for all non-routed GEMV weights (leaving only
   `wk_b`/`wv_b`), and keeps `output.weight` in VRAM as 752 MiB raw `Q8_0`
   instead of 2,832 MiB F32. Checked by `tests/test_cuda_dequant --gemv-parity`
   (`diff_bits=0` across all 7 types).
2. **Lazy global `token_embd.weight` / `output.weight`**:
   `hy4_cpu_model_load` no longer eagerly dequantizes `token_embd.weight` and
   `output.weight` into 5.53 GiB of host F32 buffers; `hy4_cpu_token_embd_row`
   dequantizes just the active 24 KiB row on demand.
3. **Cross-session GPU residency retention (`HY4_RESIDENT_PERSIST`, auto ON in `--chat-daemon`)**:
   Fixes `hy4_resident_session_leave` releasing the entire GPU residency set
   at the end of each `/v1/chat` request, and retains `output.weight` across
   sessions alongside `HY4_RESIDENT_GIB=5.0` of per-layer weights.
4. **Cgroup page-cache reclamation (`HY4_PINNED_FADV_DONTNEED=1`) & parallel warmup (`HY4_WARMUP_NONROUTED=1`)**:
   Pre-populates GPU residency (`5.73 GiB`) + pinned host mirror (`11.00 GiB`)
   via 16-thread `pread()` at daemon startup (~45 s) and calls
   `posix_fadvise(..., POSIX_FADV_DONTNEED)` on inward-aligned pages so
   non-routed GGUF pages do not double-charge the 59.6 GiB cgroup.
5. **Prefill layer prefetch & `g_upload_stream` stream-0 fence**:
   Enables `hy4_fwd_prefetch_layer` inside `hy4_cuda_session_prefill` (`upl_h2d`
   GPU stall `10.98 s -> 8.6 ms`), orders routed-expert slot overwrites on
   `g_upload_stream` after stream 0 via a non-blocking CUDA event (fixing the
   multi-group / `KEEP_SLOTS` DMA race), and marks routed-expert file ranges
   `POSIX_FADV_RANDOM`.
