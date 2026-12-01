# 2026-11-25: phase-0 hit-rate simulation for the down-type cache partition

Evidence for the phase 0 verdict in `docs/CACHE_PARTITION.md` section 0.
This is a VRAM-slot-reuse study, NOT a decode benchmark; the collection run
was instrumented (`HY4_PROFILE`, `HY4_STREAM_TIMING`, `HY4_EXPERT_TRACE`) and
its 10.08 s/token figure is a single non-controlled observation. It is not
part of `docs/PERFORMANCE.md`.

## Inputs

Raw inputs are not checked in; regenerate them as shown below.

- `trace.txt`: `HY4_EXPERT_TRACE` dump from one 48-token greedy decode on
  the sha256-verified official `Hy4-IQ2.gguf`. 3619 lines = 47 complete
  tokens x 77 MoE layers, one `layer id x8` line per MoE call.
- `down_types.txt`: 77 rows, one `ffn_down_exps` quant type per blk id
  (1..77), from the GGUF header: 40 Q4_K / 37 Q6_K, 40 adjacent-layer
  switches per forward. Produced by `tools/dump_down_types.py`.

## Reproduce

```bash
python3 tools/dump_down_types.py "$HY4_MODEL_DIR" -o down_types.txt
# then one greedy request against `./hy4 --chat-daemon` with HY4_EXPERT_TRACE set
python3 tools/expert_cache_sim.py --selftest
python3 tools/expert_cache_sim.py trace.txt \
    --down-types down_types.txt --slots 244,269 \
    --policies lru,cyclic,lfu_cyc,opt \
    --scan-ratios 0.2,0.3,0.4,0.4805,0.55,0.65,0.8
```

## Result

Runtime cross-check from the daemon log: 1920 cache-reuse events (40 type
switches x 48 tokens), all with `slots_cleared=1`, `KEEP_SLOTS` never active,
`slots=244`, `stride=10321920`. Decode checkpoint:
`calls=3619 experts_requested=28952 misses=28952 hit_rate=0.0%`. The
simulator's "today" row reproduces that exactly.

| mode | slots | LRU hit% | Belady OPT hit% |
|---|---|---|---|
| today: unified + retype clear | 244 | 0.00 | 0.00 |
| unified, no clear | 244 | 0.00 | 34.29 |
| shared 269, no clear | 269 | 0.00 | 36.94 |
| partition 244 = 127/117 | 244 | 0.00 | 33.54 |
| partition 269 = 140/129 (proposed) | 269 | 0.00 | 36.21 |

Routing does contain reuse (36.0% of a layer's experts repeat from the
previous token, 78.4% were seen in some earlier token, 87.4 of 256 distinct
experts per layer over this trace), but 616 requests/token against 244/269
LRU slots leaves none of it resident. Removing all 1920 cache invalidations
does not help; splitting the pool lowers the theoretical ceiling by 0.73 pp.
The ratio sweep (0.20..0.80) never produced a non-zero LRU hit rate, and its
best ceiling (36.50% at 0.40) is still below the single shared pool.

**Verdict: NO-GO.** `tools/expert_cache_sim.py` prints an explicit phase-0
gate: `LRU gain=+0.00 pp, ceiling cost=0.73 pp -> FAIL`. No C/CUDA code was
changed and phases 1-5 of the proposal were not started.

## Sensitivity

The same gate was re-run with a preview 63-token trace (see
`bench/results/2026-11-25-decode-speedup/`) and the
official census (-0.69 pp ceiling), and with this trace and a preview-shaped
census (-0.41 pp). All three combinations fail.
