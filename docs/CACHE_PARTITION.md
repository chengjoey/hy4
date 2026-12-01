# Plan: partition the routed-expert cache by `down` type

Status: **phase 0 verdict = NO-GO; design only, never implemented**. The
proposal is kept as a record of the analysis. Section 0 reports the
2026-11-25 measurement that closed the gate: on the official Hy4 GGUF the
default LRU cache has a 0% decode hit rate WITH OR WITHOUT the partition,
and a static split slightly LOWERS the theoretical hit-rate ceiling. The
implementation phases below are therefore not being started.

Every number below was checked against this tree's own layout header and,
where noted, against the real `Hy4-IQ2.gguf` header on the GPU box.

## 0. Phase 0 measurement and verdict (2026-11-25)

**Data.** A real `HY4_EXPERT_TRACE` dump from one 48-token greedy decode on
the sha256-verified `Hy4-IQ2.gguf`: 47 complete tokens x 77 MoE layers =
3619 calls, 8 expert ids per call, 28952 requests. Trace and the GGUF-header
layer census are committed under `bench/results/2026-11-25-cache-partition/`.
Reproduce with:

```bash
python3 tools/dump_down_types.py "$HY4_MODEL_DIR" -o down_types.txt
HY4_EXPERT_TRACE=trace.txt ./hy4 --chat-daemon "$MODEL" PORT   # one greedy request
python3 tools/expert_cache_sim.py trace.txt \
    --down-types down_types.txt --slots 244,269 \
    --policies lru,cyclic,lfu_cyc,opt \
    --scan-ratios 0.2,0.3,0.4,0.4805,0.55,0.65,0.8
```

`tools/expert_cache_sim.py --selftest` verifies the geometry against
`src/stream/hy4_stream_layout.h` (244 unified / 269 partitioned slots).

**Runtime cross-check.** The daemon log recorded 1920 `ST33A REUSE` events
(40 type switches x 48 tokens, split 960/960), ALL with `slots_cleared=1`,
`KEEP_SLOTS` never active, `slots=244`, `stride=10321920`. Its decode
checkpoint reported `calls=3619 experts_requested=28952 misses=28952
hit_rate=0.0%`. The simulator's "today" row reproduces that 0.00% exactly,
which validates the replay against the real loader. (Prefill reported 48.0%
hits, but it uses expert-union batching, a different path outside this
model.)

**Result** (warm tokens, default LRU; OPT = Belady ceiling of that layout):

| mode | slots | LRU hit% | OPT hit% |
|---|---|---|---|
| today: unified + retype clear | 244 | 0.00 | 0.00 |
| unified, no clear | 244 | 0.00 | 34.29 |
| shared 269, no clear | 269 | 0.00 | 36.94 |
| partition 244 = 127/117 | 244 | 0.00 | 33.54 |
| partition 269 = 140/129 (proposed) | 269 | 0.00 | 36.21 |

- LRU gain over today's path: **+0.00 pp**. Removing all 1920 invalidations
  changes nothing.
- Belady ceiling: 36.94% -> 36.21%, i.e. **-0.73 pp**. Sweeping the segment
  ratio (0.20..0.80) never produced a non-zero LRU hit rate, and the best
  ceiling was 36.50% at 0.40, still below the single shared pool.
- Cross-checks: the preview 63-token trace with the official census gives
  -0.69 pp, and the official trace with a preview-shaped census gives
  -0.41 pp. The verdict is not an artefact of one prompt or one weight set.

**Why the proposal's premise fails.** Each decode token requests 616
experts, far more than 244/269 slots. Default LRU evicts exactly the layer
needed next - already recorded in `hy4_cuda_stream.cu:1397-1404` and
`docs/PERFORMANCE.md`. Cross-token reuse exists in the routing (36.0% of a
layer's experts repeat from the previous token, 78.4% have been seen
before), but a plain LRU pool of this size cannot retain it. The 40
per-forward retype clears are real but are NOT the hit-rate bottleneck;
that was the main assumption behind §1 and it is disproved by the
"unified, no clear" row. Splitting the pool into ~140/129 then removes some
reuse opportunities even for an optimal policy.

**Gate: FAIL.** The phase table requires a hit-rate verdict before phase 2,
and the simulator's explicit rule is "LRU gain > 0.5 pp AND no Belady-
ceiling loss": measured +0.00 pp gain and 0.73 pp ceiling cost. Phases 1-5
are NOT started, and no C/CUDA code was changed.

**Scope / reopening condition.** This is a VRAM-slot-reuse simulation, not a
decode-time measurement; the instrumented collection run reported 10.08
s/token, which is a single non-controlled observation and is deliberately
NOT added to `docs/PERFORMANCE.md`. The idea could be revisited only if a
cache policy that actually retains a cross-token working set is first made
bit-exact and deterministic (the `lfu_cyc` + `KEEP_SLOTS` attempt in
`docs/PERFORMANCE.md` is neither), or if the budget grows enough that the
slot count exceeds 616 - and only after a measured GPU hit-rate gain is
shown to reduce decode time. Note that a hit-rate gain alone did NOT speed
decode up in that earlier experiment, because those experts were already
warm in the host page cache.

## 1. Why

The official `tencent/Hy4` GGUF (`AngelSlim/Hy4-GGUF`, `Hy4-IQ2.gguf`) keeps
the routed `ffn_gate_exps` / `ffn_up_exps` experts in IQ2_XS, but quantises
`ffn_down_exps` as either Q4_K or Q6_K, layer by layer. The current cache
sizes EVERY slot for the LARGER of the pair so that one device region can
serve both types across a layer switch:

- `src/stream/hy4_cuda_stream.cu:1017-1028` registers the Q4_K/Q6_K "down
  family" next to preview's Q2_K/IQ2_XS pair;
- `stream_reuse_geometry()` (`:1035-1075`) derives both on-disk sizes from
  `hy4_stream_layout.h`'s block geometry and takes the MAX down stride;
- `stream_raw_cache_ensure()` (`:447-454`) pins `g_layout.down.raw_stride`
  to that unified max;
- the region is allocated as `raw_slots * stride` for gate/up/down
  (`:466-472`), and every consumer indexes `slot * raw_stride`
  (`:1493-1501`, `:1608-1610`; `hy4_cuda_window.cu:348-355`, `:427-435`).

Cost for one expert (12,582,912 elements = 49,152 blocks of 256):

| part | type | bytes |
|---|---|---|
| gate | IQ2_XS | 3,637,248 (3.4688 MiB) |
| up | IQ2_XS | 3,637,248 (3.4688 MiB) |
| down | Q4_K | 7,077,888 (6.7500 MiB) |
| down | Q6_K | 10,321,920 (9.8438 MiB) |

A Q4_K slot costs 13.6875 MiB but is charged 16.7812 MiB. With the 4 GiB
cap (`src/cli/hy4.c:1342`, `src/engine/hy4_engine.c:210`) that is 244 slots
instead of 299 if every slot were Q4_K; at the measured 37/77 type split the
unused padding averages ~9.6% of the budget.

Note the difference from the preview-era "two-region" idea rejected in
`docs/HARDWARE.md:1276-1277`: that proposal allocated TWO FULL 4 GiB regions
(7.99 GiB total). This plan splits ONE budget into two segments; total VRAM
does not grow.

### Model census (measured 2026-11-25)

A `gguf.GGUFReader` header scan of the sha256-verified `Hy4-IQ2.gguf` on the
GPU box gives 77 MoE layers: **40 Q4_K** `ffn_down_exps` and **37 Q6_K**
(Q6_K at layers 1-8 and 68-77, plus every third layer in between). The two
types alternate almost every layer, producing **40 adjacent-layer type
switches per forward**, versus 6 for the preview file
(`docs/HARDWARE.md:1269-1271`).

That second number motivated the proposal. In the current unified region,
`stream_reuse_try_retype()` (`:1101-1181`) runs on every one of those
switches and, with `HY4_STREAM_KEEP_SLOTS` off (the default), clears ALL
logical slots (`:1151-1155`) - so cross-layer reuse is repeatedly thrown
away. Partitioning would make a type change a segment selection rather than
a cache-generation change. Phase 0 (section 0) CONFIRMED all 1920 clears
but DISPROVED their importance: with the default LRU policy the decode hit
rate is 0% even when invalidation is removed entirely. This remains a
structural code-path observation, NOT an attribution of the 13.6 s/token
smoke-test figure in `README.md`.

## 2. Proposed layout

Keep the three existing device allocations and the global slot id space, but
treat the `down` region as two concatenated segments with different strides:

```
gate region : [ slot 0 .. N-1 ] * Gu          (Gu = 3,637,248, unchanged)
up   region : [ slot 0 .. N-1 ] * Gu          (unchanged)
down region : [ slot 0 .. n4-1 ] * D4  |  [ slot n4 .. N-1 ] * D6
                    Q4_K segment                    Q6_K segment
```

- `N = n4 + n6`; segment `p` owns global slots `[p.base, p.base + p.count)`.
- `down_offset(slot) = p.byte_base + (slot - p.base) * p.down_stride`.
- gate/up addressing stays `slot * Gu` and needs no change.
- The budget constraint becomes
  `N * 2 * Gu + n4 * D4 + n6 * D6 <= HY4_EXPERT_CACHE_GIB`.
- `p` is a fixed, read-only table computed once per cache generation; the
  prefetch thread can derive an offset without touching mutable state.

Put the arithmetic in `src/stream/hy4_stream_layout.h` as pure C helpers
(e.g. `hy4_stream_partition_compute()` / `hy4_stream_partition_down_offset()`),
so `tests/test_stream_layout.c` can verify it without CUDA - the same pattern
already used for block geometry and slot-budget math.

### Capacity model (4 GiB, exact byte arithmetic)

| Q6_K share of slots | N | n4 | n6 | vs unified 244 |
|---|---|---|---|---|
| 0% | 299 | 299 | 0 | +22.5% |
| 25% | 283 | 212 | 71 | +16.0% |
| **37/77 (measured `Hy4-IQ2.gguf`)** | **269** | **140** | **129** | **+10.2%** |
| 50% | 268 | 134 | 134 | +9.8% |
| 100% | 244 | 0 | 244 | +0.0% |

The measured ratio is 37/77, so the realistic slot gain is **+10.2%** (269
slots, n4=140, n6=129, 3.9854 GiB) - not the +19% a preview-shaped guess
would suggest. Keeping 244 slots instead would cost 3.6150 GiB, freeing
0.385 GiB. More slots is a necessary, not sufficient, condition for a
speed-up: partitioning also halves each LRU pool, so hit rate must be
checked with `HY4_EXPERT_TRACE` + `tools/expert_cache_sim.py`. Section 0
did exactly that and found the extra 25 slots buy **no** hits at all.

The arithmetic is verified against this tree's own `hy4_stream_layout.h`:
a throwaway pure-C probe (no CUDA, no repository change) reproduced
`gate/up 74 B/256 elem`, `Q4_K 144 B/256`, `Q6_K 210 B/256`,
`Q4_K slot 13.6875 MiB`, `Q6_K slot 16.7812 MiB`, `244` unified slots,
`299` all-Q4_K slots and the measured 37/77 split
`N=269, n4=140, n6=129, 3.9854 GiB` at 4 GiB. The 244 matches the observed
`README.md` / `docs/ARCHITECTURE.md` figure.

## 3. Correctness invariants

Partitioning makes a slot's `down` type part of its identity. Every one of
these is a hard check, not a convention:

1. `hy4_stream_slot` gains `down_type`. `begin_selected_load()`'s hit path
   (`:1367-1384`) rejects a hit whose `down_type` differs from
   `table->down_type`, in addition to the existing fd/layer/offset checks.
2. Victim selection (`:1443-1466`, and the `lfu_cyc` order at `:1408-1434`)
   is restricted to the CURRENT type's segment; a Q6_K miss can never evict
   a Q4_K slot, and vice versa. Each segment keeps its own LRU clock.
3. `g_raw_keys` (`:254-256`) gains `down_type`; `hy4_cuda_window.cu`'s
   expand-time key check (`:395-406`) also verifies it, returning `-7` on
   mismatch instead of dequantising another type's bytes.
4. `hy4_cuda_window.cu:427-435` must expand the `down` part using the
   SLOT's partition type and stride, not `L->down_type` / `L->down.raw_stride`
   (which describe the current layer). A new `extern "C"` accessor, e.g.
   `hy4_gpu_stream_expert_cache_down_slot(slot, &byte_off, &type, &raw_bytes)`,
   keeps this lookup in one translation unit; `hy4_window_upload_raw()`
   (`:317-357`) uses the same accessor for its P2 pread path.
5. `hy4_window_ensure()`'s size check (`:281-283`) changes from
   `raw_slot_count * L->down.raw_stride` to `n4*D4 + n6*D6`, and
   `stream_raw_region_selftest()` (`:389-403`) checks each segment's LAST
   slot instead of one global stride.
6. `hy4_window_layout_id` (`:144-150`) keeps normalising away `down_type`
   and the down stride when `stable_alloc` is active: the F32 window is
   `elements * 4` regardless of quant type, and `dequant_expand` overwrites
   it fully on every use. No extra cudaMalloc on a type switch.
7. A down-type switch no longer invalidates slots: `stream_reuse_try_retype()`
   becomes a metadata-only update. It must still re-derive `L->down` for the
   current layer (used by `hy4_window_upload_raw`'s table/layout check) while
   DEVICE geometry comes from the partition table. Any failure to derive the
   current layer's geometry falls back to the unified path.

## 4. Interaction with existing switches

- Partition mode REQUIRES `HY4_STREAM_CACHE_REUSE=1` (the mechanism that
  already keeps the device regions across a down-type switch). It becomes a
  third mode alongside the current unified-stride reuse, not a replacement
  for it, and is gated by a new opt-in env `HY4_STREAM_CACHE_PARTITION=1`
  (default OFF). With it off, every code path is byte-for-byte today's path.
- When partition mode is active, `g_reuse_down_stride` is NOT applied: each
  segment uses its natural stride. `stream_reuse_try_retype()` (`:1101-1181`)
  degrades to a metadata-only update - no cudaFree / cudaMalloc and NO slot
  invalidation - because a slot's segment already fixes its down type and
  checks 1/3 validate it on every hit and expand. The 40 type switches per
  forward therefore stop clearing the cache. `HY4_STREAM_KEEP_SLOTS` becomes
  redundant in this mode and must stay OFF in the A/B.
- `capacity` in `stream_ensure_cache_sized()` (`:1200-1229`) is derived from
  the partitioned budget equation, not `budget / worst_bps`.
- The pinned host staging pool keeps `pin_dn_cap = max(D4, D6) = D6`
  (`:1542-1544`); copy lengths still use the current layer's exact
  `raw_bytes`, so host memory does not change.
- `HY4_STREAM_LEGACY_CACHE_KEY` and `--stream-test` stay as they are.

### Fail-closed behaviour

Refuse partition mode (log one line, keep the existing unified region) when:
the down type is outside the registered families; gate type is not IQ2_XS;
on-disk sizes disagree with the derived block geometry; the configured
segment ratio leaves either segment below `2 * n_expert_used` slots; the
budget cannot hold the minimum; or any cudaMalloc / selftest fails. No silent
fallback to F32 weights.

### Segment sizing

Default ratio = the measured census, 37 Q6_K / 77 MoE layers = 0.4805,
clamped so both segments meet the slot floor; override with
`HY4_STREAM_PART_Q6_FRAC` for A/B experiments. A dynamic "borrow a free slot
from the other segment" scheme is deliberately OUT of scope for phase 1: it
would need stride conversion on every hit. Revisit only if the offline
simulator shows a static split starving one type.

## 5. Phased implementation and verification

| Phase | Work | Gate to pass |
|---|---|---|
| 0 (DONE 2026-11-25, verdict **NO-GO**) | Census: 40 Q4_K / 37 Q6_K MoE layers, 40 switches per forward; `HY4_EXPERT_TRACE` replay through `tools/expert_cache_sim.py` | 0% LRU hit rate in every layout; Belady ceiling -0.73 pp; gate FAIL (section 0). Phases 1-5 NOT started |
| 1 | Pure-C partition geometry in `hy4_stream_layout.h` + `tests/test_stream_layout.c` (both down families, budget edges, illegal ratios, offset bounds) | `make` layout test PASS, no CUDA change |
| 2 | Region allocation, partition accessor, slot `down_type`, victim scoping, loader H2D offsets in `hy4_cuda_stream.cu` | HOST-side selftests, no behaviour change with the env OFF |
| 3 | Window accessor, expand-time type/stride selection and key check in `hy4_cuda_window.cu` | `make dequant-parity`, `--stream-test`, logits 10/10 byte-identical on preview with env OFF |
| 4 | Opt-in env + fail-closed branch + marker log lines on the GPU box | `bench/decode_ab.sh` A/B (env OFF vs ON) on `Hy4-IQ2.gguf`: logits byte-identical, `host-fallback tensors=0`, `cache_lines` unchanged |
| 5 | Measure hit rate / cold+hot s/token; update README + ARCHITECTURE + ROADMAP only with controlled numbers | report, clearly labelled as benchmark or observation |

Explicitly NOT in scope: changing the GPU dequant kernels, the GGUF reader,
the default 4 GiB cap, the archived preview-era scripts, or re-labelling the
preview numbers in `docs/PERFORMANCE.md` / `docs/HARDWARE.md`.

## 6. Risks

- A static split halves each LRU pool (~140 and ~129 slots instead of one
  244-slot pool), which can lower cross-layer hit rate even though it adds
  slots. Phase 0 MEASURED this: the Belady ceiling drops 0.73 pp and the
  default-LRU hit rate stays 0%, so the risk is realised with no offsetting
  gain. The supposed counterweight - today's path clears the cache 40 times
  per forward - turned out not to matter, since "unified, no clear" is also
  0%. Neither observation is a measured speed-up.
- Slot ids are `int32` and cross into CUDA kernels via `g_slot_selected_ids`;
  the partition lookup must be O(1), static and race-free (prefetch mutates
  `g_slots` on another thread).
- `HY4_STREAM_KEEP_SLOTS=1` already has an unresolved non-determinism with
  `lfu_cyc` (see `docs/ROADMAP.md`); do not combine it with partition mode in
  phase 4's A/B.
- Extra slots do not automatically reduce decode time: on this machine the
  dominant cost is `pread` bandwidth, so the win may be small. Report the
  measurement, not the arithmetic.
