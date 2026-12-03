# Performance on the T4

All numbers come from the single T4 described in docs/HARDWARE.md, greedy
decode through `hy4 --chat-daemon`, measured with `bench/decode_profile.sh`
and `bench/decode_ab.sh`. Each `bench/results/<date-topic>/README.md` has
the exact switches, prompts and caveats for one round.

## Current state (official `Hy4-IQ2.gguf`, 309.6 GiB)

| Mode | Decode, warm page cache | First-turn prefill (30 tokens) | Peak VRAM |
|---|---|---|---|
| Default (logits bit-exact vs the unoptimised path) | ~4.5 s/token (best 4.15) | ~3.2-3.6 min | 13.3 GiB |
| `--fast` (relaxed precision) | ~3.3-3.5 s/token (best 2.83) | ~2.1 min | 13.3 GiB |
| `--fast` + `.hy4pack` + 12 GiB host expert cache | ~3.1 s/token (best 2.71) | ~2.4 min | 13.3 GiB |

Cold or shared storage is slower (roughly 6.5-9 s/token in the default
mode): decode is dominated by routed-expert reads. Every timing in
`bench/results/` is reported together with the effective read rate for
that reason; arms that ran second usually saw a warmer page cache.

The sections below are in chronological order. The first four were
measured on the Hy4-preview IQ2_XS weights (219 GiB, 39 shards); from
"Official `Hy4-IQ2.gguf`" on, everything is on the official release.

## Where a decode token goes (preview)

Per token the engine walks 78 layers. For each layer it uploads the
non-routed weights (~0.19 GiB, ~14.9 GiB per token in total), runs
attention + router, loads the 8 selected routed experts (~6.3 GiB per
token, compressed) and runs the expert GEMVs.

| Phase (per token) | Baseline | Now |
|---|---|---|
| Non-routed weight upload (host side) | 6.42 s | 0.03 s (hidden behind compute) |
| Per-layer `cudaFree` | 3.03 s | 0.002 s |
| Routed expert load | 2.89 s | ~3.6 s (page cache now shares RAM with the pinned mirror) |
| Waiting for the prefetch at attention | - | ~2.2 s |
| Attention / router / GEMV / other | 0.54 s | ~0.5 s |
| **Total** | **12.36 s** | **6.16 s** |

GPU compute itself is ~2.6 s/token; the rest is data movement.

## Optimisations (preview, all bit-exact)

| Change | Switch | Decode s/token | Check |
|---|---|---|---|
| Fast-disk model copy (random read 1756 vs 309 MiB/s) | `HY4_MODEL` / hy4chat.sh | ~13.4 -> 12.4 | - |
| Pinned host mirror of non-routed weights | `HY4_PINNED_WEIGHTS` | 11.16 -> 9.40 | 24/24 logits byte-identical |
| Device block pool (no per-layer cudaMalloc/cudaFree) | `HY4_DEVPOOL` | 9.04 -> 6.94 | 24/24 byte-identical, also vs baseline |
| Next-layer async prefetch on a copy stream | `HY4_LAYER_PREFETCH` | 7.10 -> 6.16 | 48/48 byte-identical |

Each was also checked with `compute-sanitizer` memcheck + leak-check
(and synccheck for the prefetch) on the synthetic GGUF.

## Negative result: routed-expert cache policy (preview)

Real 63-token trace (`HY4_EXPERT_TRACE`, `tools/expert_cache_sim.py`):
same expert as the previous token in the same layer 36.6%, seen in any
earlier token 78.7%, 114 of 256 experts used per layer. At the 376-slot
budget: LRU 0% hits, cyclic-layer 22%, `lfu_cyc` 27%, Belady bound 45%.

`HY4_EXPERT_POLICY=lfu_cyc` + `HY4_STREAM_KEEP_SLOTS=1` raised the GPU hit
rate to 18% but decode stayed at ~6.9 s/token (hits were experts already in
the page cache; only part of the H2D was saved) and the logits diverged
from the default path at token 36. Kept opt-in, off by default; the source
of the non-determinism is not yet identified. A 7 GiB expert cache pushed
VRAM to 14.8 GiB and became unusably slow.

## Prefill (preview)

30-35 prompt tokens take ~185-225 s: ~60% cold expert reads (~600 MiB/s
effective), ~25% non-routed uploads. Follow-up turns only prefill the new
suffix (prefix cache), e.g. 19 tokens in ~133 s.

## Official `Hy4-IQ2.gguf` (2026-11-26)

On the official single-file 309.6 GiB model (different quant layout and
78 layers), the largest problem was neither GEMV nor PCIe: layer 0's dense
FFN expands into three 432 MiB device buffers per token; caching those in
the block pool left no VRAM for the 77 MoE layers and caused **two full-pool
OOM trims per token** (~46 trims in 24 tokens, peak 14.9 GiB vs 14.58 GiB
usable). The fixes (devpool size cap, deferred dense FFN, worker pool with
pipelined H2D, raw-capacity/48-slot batched prefill with expert-outer
expansion, host-side slot readback) are all opt-in switches, now default ON.

Controlled A/B on 24 warm-cache tokens: decode median 9.93 -> 9.64 s/token,
H2D sync 19.89 -> 4.38 s, OOM trims 46 -> 1, peak VRAM 14,903 -> 13,715 MiB,
prefill GPU expansion 35.0 -> 17.6 s. Prefill wall time stayed ~310 s:
it is dominated by ~100 GiB of cold expert reads. All 24 logits steps were
byte-identical. Full data, switches and caveats:
`bench/results/2026-11-26-hy4-official-opt/README.md`.

A device-side HC gate kernel was also tried: it removed 3 small
synchronisations per layer, but device `expf` differs from host libm and
logits moved by ~2e-5, so it is **off by default** (`HY4_HC_PRE_HOST_SYNC=0`
opts in) and is not part of the bit-exact path.

Decode remains I/O bound: `moe_load` is ~7.4 s of an ~8.6 s forward, with
0% LRU hits at the tested cache budget.

## Fused Quantized GEMV & Cgroup Page-Cache Reclamation (2026-11-27)

Profiling the 2026-11-26 build showed two large remaining bottlenecks on the
official 309.6 GiB `Hy4-IQ2.gguf`:

1. **Serialized F32 expansion + bandwidth**: each decode token expanded 8x77
   routed experts into the 144 MiB F32 window (`88.7 GiB/token` written then
   re-read, `~1.11 s/token` GPU) plus ~1.18 GiB/layer of non-routed weights into
   `devpool` F32 buffers (`686 ms/token`), and uploaded `output.weight` as
   2,832 MiB F32 instead of 752 MiB `Q8_0`.
2. **59.6 GiB cgroup double-charging & cross-turn residency drop**: eager host
   F32 dequant of `token_embd`/`output` (`5.53 GiB`), `13.7 GiB` pinned mirror,
   and ~16.7 GiB of un-evicted GGUF `mmap` pages left <25 GiB of the pod's
   59.6 GiB memory cgroup for routed-expert page cache; additionally,
   `hy4_resident_session_leave()` freed GPU-resident weights after every
   `/v1/chat` turn, and `hy4_cuda_session_prefill()` lacked next-layer prefetch.

Fixes (all default ON in `--chat-daemon`, 0-ULP bit-exact):
- `hy4_cuda_dequant_gemv` (`HY4_FUSED_QGEMV=1`): register-fused quantized GEMV
  for `IQ2_XS`, `Q2_K`, `Q4_K`, `Q6_K`, `Q8_0`, `BF16` and `F32`, verified by
  `tests/test_cuda_dequant --gemv-parity` (`diff_bits=0`).
- Lazy `token_embd.weight` (24 KiB row on demand) + persistent raw `Q8_0`
  `output.weight` (`752 MiB`) + cross-session `HY4_RESIDENT_GIB=5.0` retention.
- 16-thread `pread` startup warmup (`HY4_WARMUP_NONROUTED=1`, ~45 s) +
  `POSIX_FADV_DONTNEED` (`HY4_PINNED_FADV_DONTNEED=1`) reclaiming ~20 GiB of
  cgroup RAM for OS routed-expert caching, plus prefill layer prefetch and a
  stream-0 -> `g_upload_stream` event fence.

Controlled 12-token A/B (`bench/results/2026-11-27-fused-qgemv/README.md`,
`P=30`, all **12/12 full-vocab logits dumps byte-identical**):
- Steady-state decode median: **10.30 -> 5.06 s/token** (overall 10.39 ->
  5.27 s/token; GPU `moe_expand` 654 -> 0 ms, `upl_expand` 686 -> 31 ms,
  `attn_router` host wait 1,794 -> 580 ms, `moe_load` 8.93 -> 4.61 s with warm
  page cache at 2,031 MiB/s).
- Peak VRAM: **14,469 -> 12,417 MiB** (`-2,052 MiB`, `devpool` peak 7.61 ->
  2.24 GiB, even with VRAM residency raised 3.0 -> 5.73 GiB).
- Prefill (`P=30`): **313.0 -> 228.8 s** (non-expert overhead 100.1 -> 40.9 s;
  `upl_h2d` GPU stall 10,976 -> 8.6 ms).

## Batched QGEMM, Tiled BF16 MLA, `KEEP_SLOTS` + `lfu_cyc` & Top-2 Router Speculation (2026-11-27)

Building on the fused QGEMV foundation (`bench/results/2026-11-27-speculative-qgemm/README.md`):

- **Hardware `cvt.f32.f16` + 4-row / multi-expert QGEMV + multi-token QGEMM**:
  1-cycle `cvt.f32.f16` (with Inf/NaN payload guard, `65,536/65,536` `diff_bits=0`),
  1-barrier warp-shuffle 4-row reduction, 8-token register-tiled QGEMM, and
  multi-expert `gate+up` / `down` fusion cut decode `moe_gemv` GPU time
  **512.3 -> 336.6 ms/token** (`1.52x`).
- **Coalesced `32x32` shared-memory tiled BF16 MLA (`wk_b` / `wv_b`)**:
  consumes `BF16` `attn_k_b`/`attn_v_b` directly without F32 expansion
  (`upl_expand` **31.4 -> 0.0 ms/token**) and fixes the former uncoalesced
  column strides (`attn_router` **579.6 -> 399.4 ms/token**).
- **Projection-batched prefill (`HY4_PREFILL_BATCH_PROJ=1`) + host static HC params**:
  collapses prefill `hc_pre` host-sync `gap` **16.61 -> 0.22 s**, `attn_router`
  GPU **16.53 -> 8.62 s**, and total `P=30` prefill wall time **313.0 -> 228.8 ->
  191.8-194.3 s** (non-expert prefill overhead **100.1 -> 26.6 s**, `3.76x`).
- **Bit-exact `KEEP_SLOTS=1` + `lfu_cyc` (`5.2 GiB` = 317 slots) + Top-2 router speculation**:
  with `g_upload_stream` fenced after stream 0 and full `(gate, up, down, fd, layer)`
  slot validation, `KEEP_SLOTS=1` + `lfu_cyc` + non-evicting Top-2 next-layer
  router speculation (**95 / 99 = 96.0% precision**) reaches **18.2% GPU cache
  hit rate** over 16 tokens (`25.8 GiB` fewer expert loads) while keeping all
  **16 / 16 full-vocab logits dumps byte-identical**:
  overall decode **4.47 s/token** (steady-state median **4.51 s/token**, min
  **4.15 s/token**; peak VRAM **13,609 MiB**).

## Relaxed-Precision `--fast` (`Q8_1 + __dp4a` + Adaptive MoE) & IMROPE Fix (2026-11-28)

For users who want maximum interactive throughput on a single T4 without
requiring 0-ULP bit-identity, `--fast` (`HY4_FAST=1`, opt-in; default remains
0-ULP bit-exact) bundles four orthogonal optimisations
(`bench/results/2026-11-28-fast-dp4a-imrope/README.md`):

- **Turing `sm_75` INT8 `__dp4a` quantized GEMV/GEMM (`HY4_FAST_QGEMV=1`)**:
  quantizes input activations once per matmul to `Q8_1` and accumulates
  `IQ2_XS`/`Q2_K`/`Q4_K`/`Q6_K`/`Q8_0` dot products with hardware `__dp4a`
  (`>0.99999` cosine similarity in `tests/test_cuda_dequant --fast-parity`).
- **Zero-sync GPU HC gates (`HY4_HC_PRE_HOST_SYNC=0`)**: removes per-layer
  host-sync stalls on Hyper-Connection gate computation.
- **Core-First + Zero-I/O Cache-Bonus adaptive MoE (`HY4_MOE_FAST=1`)**:
  admits top unbiased experts first (`min_k=5, top_p=0.85, min_rel_w=0.07` in
  decode; `pf_min_k=4, pf_top_p=0.78` with exact `n_used=8` on the final prompt
  token in prefill), then adds free VRAM-resident tail hits without triggering
  extra disk I/O.
- **Prefill OS page-cache protection (`HY4_PREFILL_PROTECT_PAGECACHE=1`)**:
  calls `POSIX_FADV_DONTNEED` on singleton interior-prompt misses so cold
  prefill reads do not evict the decode working set from the 59.6 GiB cgroup.
- **Automatic `IMROPE` / NeoX half-split RoPE (`m->rope_neox`)**: detects
  `hy_v4.rope.dimension_sections` on official `Hy4-IQ2.gguf` (fixing long-context
  coherence past `pos >= 65` while keeping `Hy4-preview` and synthetic GGUFs
  0-ULP unchanged).

Controlled back-to-back A/B (`P=30`, `N=24`, official `Hy4-IQ2.gguf`):
- **Prefill (`P=30`)**: **215.9 -> 128.5 s** (`1.68x`, expert reads `93.2 ->
  62.0 GiB`, GPU `moe_gemv` `18.89 -> 3.81 s`, `attn_router` `8.64 -> 4.41 s`).
- **Decode (`N=24`)**: overall **9.08 -> 3.49 s/token** (steady median **8.80 ->
  3.33 s/token**, min **2.83 s/token**; total GPU compute **1,145 -> 318 ms/tok**
  [`3.60x`]: `moe_gemv` `523.2 -> 95.3 ms`, `attn_router` `611.2 -> 218.8 ms`,
  `head` `11.0 -> 4.2 ms`; GPU cache hit rate **20.6% -> 29.0%**, peak VRAM
  `13,625 MiB`). Cold-start 2-turn E2E (`pos = 0 -> 267`, `205` generated
  tokens, natural EOS + `hit_k=116` prefix-cache reuse) sustained **4.66 s/token**
  on Turn 1 with `32.2%` GPU cache hit rate and 100% fluent Chinese + exact
  arithmetic (`17 × 23 = 391`).

## Host RAM L2 Cache, AoS `.hy4pack` Sidecar & Prompt Lookup Speculative Decoding (2026-12-01)

To push further against the 90%+ routed-expert I/O wall (`bench/results/2026-12-01-host-l2-pack-spec/README.md`),
three 0-ULP bit-exact opt-in capabilities were added:

- **Host RAM L2 compressed expert cache (`HY4_HOST_EXPERT_CACHE_GIB=N`)**:
  thread-safe `lfu_cyc` host-RAM tier sitting between GPU VRAM L1 (`317` slots)
  and disk/pack storage, complementing Linux OS page cache. With `12 GiB` on
  a 59.6 GiB pod, combined L1+L2 hit rate reached **37.3%** (`29.0%` L1 +
  `926` L2 hits), pushing `N=24` decode under `HY4_FAST=1` to **3.15 s/token**
  overall (**3.12 s/token** steady median, **2.71 s/token** min, `eff_read =
  1,811.5 MiB/s`, peak VRAM unchanged at `13,625 MiB`).
- **AoS packed routed-expert sidecar (`--pack-experts` + `HY4_EXPERT_PACK`)**:
  repacks all `19,712` routed experts (`292.10 GiB`) into contiguous 4K-aligned
  `(gate, up, down)` records read via a single `preadv()` syscall per miss
  (`tools/hy4chat.sh` auto-detects `${MODEL}.hy4pack`).
- **Lossless Prompt Lookup speculative decoding (`HY4_SPEC_LOOKUP=1`)**:
  multi-token batched verification + 0-ULP KV rewind (`--spec-parity max_abs=0`).
  On a 256-expert sparse MoE, verifying `1+K` tokens activates ~`3x` more unique
  experts per layer than 1 token, so defaults are set to high-precision
  `min_ngram=4, draft_k=3` (opt-in). On verbatim-copy / code-edit workloads,
  Prompt Lookup achieved **100.0% acceptance (`20/20`, `avg_step=3.86`)** and a
  **1.30x lossless speedup** (`12.17 -> 9.39 s/token`, best sweep `8.17 s/token`)
  even under cold storage.
- **Zero-blocking merged cross-layer speculation (2026-12-03)**:
  removed the `freq >= 2` victim block that stalled router speculation after
  token 3 and merged remaining layer misses directly into the in-flight worker
  pool (skipping early drain in `prefetch_finish(false)`). This raised active
  speculation from `159` -> **`2,099` calls** (`97.1%` precision at `TOPK=2`)
  while dropping `spec_wait` from `38.1-62.2 s` -> **`0.00 s`** (`-21%` to
  `-32%` decode wall time in the same midday storage window: `5.82-6.67` ->
  **`4.51 s/token`**, min **`2.76 s/token`** with `HY4_EXPERT_CACHE_GIB=6.0`
  [`366` slots, peak VRAM `14,337 MiB`] + `HY4_HOST_EXPERT_CACHE_GIB=12`).
- **Host L2 zero-disk cache-bonus + Core-First `min_k=4` in `--fast` (2026-12-03)**:
  extending `hy4_gpu_stream_expert_cache_has_batch()` to include Host RAM L2 hits
  (`0` disk I/O) and tightening `--fast` Core-First decode defaults to
  `min_k=4, top_p=0.80, min_rel_w=0.08` cut disk `pack_reads` by **`-19.5%`**
  (`7,117 -> 5,728`) and raised combined L1+L2 hit rate to **`63.7%-65.1%`**
  (`52.0%` GPU L1 + `13.0%` Host L2 over 100 tokens), delivering a further
  **`1.29x` decode speedup** under identical afternoon storage bandwidth
  (`7.01 -> 5.44 s/token` on `N=24`; `4.36 s/token` over `100` tokens, min
  **`2.73 s/token`**) while preserving fluent multi-turn Chinese through `pos=260`.
  *(Note: multi-layer `L+1/L+2` `POSIX_FADV_WILLNEED` readahead was also tested
  and rejected: on saturated ~500 MiB/s cloud block storage it competed with
  demand `preadv` and lowered `eff_read` from `887` to `597 MiB/s`.)*
