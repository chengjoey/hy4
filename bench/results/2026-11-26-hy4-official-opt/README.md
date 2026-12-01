# Official `Hy4-IQ2.gguf` optimisation round (2026-11-26)

All numbers were measured on the T4 with the official 309.6 GiB
`Hy4-IQ2.gguf`, greedy chat requests via `hy4 --chat-daemon`, using
`bench/decode_ab.sh` (same prompt, fresh daemon per arm, full logits dumped
and compared byte-for-byte). Raw daemon logs are not checked in.

## What changed (all opt-in switches now default ON, each has an OFF switch)

| Change | OFF switch | Effect |
|---|---|---|
| Devpool: never cache blocks > 384 MiB, evict largest-first on OOM | `HY4_DEVPOOL_MAX_CLASS_MIB=0` | Keeps the MoE hot pool intact; removes 2 OOM trims/token caused by layer 0's three 432 MiB dense-FFN buffers |
| Batched prefill: use real raw-slot capacity (244) instead of retired F32 cap (28), optional 48-slot groups | `HY4_PREFILL_RAW_SLOTS=0`, `HY4_PREFILL_GROUP_SLOTS=0` | 529 -> 253 load calls; lets pread of group k+1 overlap GPU work of group k |
| Batched prefill: expert-outer expansion | `HY4_PREFILL_EXPERT_OUTER=0` | Each unique expert is dequantized once per group instead of once per (token, k): GPU expand 35.0 s -> 17.6 s |
| Deferred dense FFN on single-token decode | `HY4_DEFER_DENSE_FFN=0` | Expand/free one 432 MiB tensor at a time (peak 1.27 GiB -> 432 MiB) |
| Persistent pread worker pool + per-job pipelined async H2D | `HY4_STREAM_THREAD_POOL=0`, `HY4_STREAM_PIPELINED_H2D=0` | H2D sync 19.9 s -> 4.4 s over 24 tokens; no per-batch thread churn |
| Host-side slot remap readback instead of D2H `cudaMemcpy` | automatic, old path is the fallback | Removes implicit stream-0 drain in MoE streamed kernels |
| Device-side HC gate kernel | `HY4_HC_PRE_HOST_SYNC=0` (default 1) | **Not bit-exact** (device `expf` differs from libm by ~2e-5); kept opt-in and OFF by default |

## Correctness gates

- ab3 (all ON including device HC kernel): top-1 identical on all 24 steps,
  but logits differ by max_abs 2.6e-5 -> **rejected**; default reverted to
  host-side libm path.
- ab4 (all ON, host HC path): `LOGITS steps=4 byte_identical=4`,
  generated text identical.
- A separate final-default run with **no `HY4_*` optimisation overrides**
  (rebuilt binary) produced 4/4 logits byte-identical to
  ab4/B, decode 5.63 s/token on an even warmer page cache, 1 devpool trim.
- T4 rebuild with the final defaults: synthetic `--prefill-parity` and
  `--session-parity` PASS, `compute-sanitizer` memcheck + leak-check report
  0 errors / 0 bytes leaked (both prefill and session paths).
- OFF switches reconstruct the legacy behaviour; both default and legacy
  synthetic parity pass.

## Performance (ab3, 24 generated tokens, both arms warm)

| Metric | A (all OFF) | B (all ON) |
|---|---|---|
| Steady-state s/token (median) | 9.93 | 9.64 |
| Decode wall s | 230.5 | 228.8 |
| Devpool OOM trims (decode) | 46 | 1 |
| Peak VRAM | 14,903 MiB (near 14,930 limit) | 13,715 MiB |
| H2D sync (decode) | 19.89 s | 4.38 s |
| Prefill GPU expand | 35.0 s | 17.6 s |
| Prefill wall | 310.9 s | 313.0 s |

ab4 (4 tokens, A ran before B so B saw warmer page cache): decode 10.50 ->
6.48 s/token and prefill 319.1 -> 303.6 s, but the read rate also changed
(844 -> 1557 MiB/s), so the wall-clock delta there is **not** attributed to
the code changes alone. The reliable wins are the VRAM headroom, the
elimination of OOM trims, the H2D sync reduction and the ~3x reduction in
prefill expert expansions; prefill remains dominated by cold expert reads.

## Remaining bottleneck

Decode is still ~7.4 s of ~8.6 s per forward spent in `moe_load` (8 experts
x 3 reads x 77 layers, ~6.3 GiB/token of compressed weights). Expert cache
hit rate is 0% under LRU at the tested budget, so the next useful lever is a
different working-set policy with a demonstrated hit-rate gain, not another
allocator tweak.
