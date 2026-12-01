# Host RAM L2 Expert Cache, AoS `.hy4pack` Sidecar & Prompt Lookup Speculative Decoding (2026-12-01)

Measured on a single Tesla T4 (16 GiB VRAM, `sm_75`, 59.6 GiB pod RAM cgroup) running the official `309.6 GiB` `Hy4-IQ2.gguf` (`AngelSlim/Hy4-GGUF`, 78 layers, 256 experts/layer) via `hy4 --chat-daemon` under `HY4_FAST=1`.

## 1. Summary of New Capabilities (all 0-ULP bit-exact & opt-in)

1. **Host RAM L2 Compressed Expert Cache (`HY4_HOST_EXPERT_CACHE_GIB=N`)**:
   - Explicit thread-safe `lfu_cyc` host-RAM tier storing raw on-disk `(gate, up, down)` bytes between GPU VRAM L1 (`317` slots) and disk/pack storage.
   - Complements Linux OS page cache (never evicts OS page cache globally; only cold singleton prefill misses call `POSIX_FADV_DONTNEED`) so hot decode experts stay pinned in host DRAM even across long prefill/multi-turn sweeps.
2. **AoS Packed Routed-Expert Sidecar (`--pack-experts` + `HY4_EXPERT_PACK=PATH`)**:
   - `./hy4 --pack-experts MODEL MODEL.hy4pack` packs all `77 x 256 = 19,712` routed experts (`292.10 GiB`) into contiguous 4096-byte-aligned `(gate, up, down)` records, replacing 3 random `pread()` seeks gigabytes apart with ONE contiguous `preadv()` syscall per expert miss.
   - `tools/hy4chat.sh` auto-detects `${MODEL}.hy4pack` when present next to the GGUF.
3. **Lossless Prompt Lookup Speculative Decoding (`HY4_SPEC_LOOKUP=1`)**:
   - Multi-token batched verification (`hy4_cuda_session_prefill_all` / `hy4_session_eval_batch`) + exact KV rewind (`hy4_session_rewind`), verified **0-ULP bit-exact** via `./hy4 --spec-parity` (`batch_all max_abs=0.000e+00`, `rewind max_abs=0.000e+00`).
   - Tuned for a 256-expert sparse MoE (`HY4_SPEC_MIN_NGRAM=4`, `HY4_SPEC_DRAFT_K=3`), because verifying `1+K` tokens widens the per-layer expert union (`~3x` more unique experts for 4 tokens), so high-precision n-gram matching is essential to avoid wasting MoE I/O on false positives.

## 2. Real-Weight Benchmarks (`Hy4-IQ2.gguf`, `HY4_FAST=1`)

### A/B/C: Standard 24-Token Decode (`"用三句话介绍一下长城。"`, `P=30`, `N=24`)

| Arm | Config | Prefill (`P=30`) | Decode Overall | Steady Median | Min Token | L1 GPU Hit | L2 Host Hit | `eff_read` | Peak VRAM |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **A** | GGUF only (`L2=0`) | `176.9 s` | `5.57 s/tok` | `5.79 s/tok` | `3.68 s/tok` | `29.0%` | `0` | `988.7 MiB/s` | `13,625 MiB` |
| **B** | Cold `.hy4pack` (`L2=0`, 1st read after pack `DONTNEED`) | `180.3 s` | `7.47 s/tok` | `7.54 s/tok` | `4.38 s/tok` | `29.0%` | `0` | `738.4 MiB/s` | `13,625 MiB` |
| **C** | **`.hy4pack` + `HY4_HOST_EXPERT_CACHE_GIB=12`** | **`143.6 s`** | **`3.15 s/tok`** | **`3.12 s/tok`** | **`2.71 s/tok`** | **`29.0%`** | **`926` (`+8.3%` -> `37.3%` L1+L2)** | **`1,811.5 MiB/s`** | **`13,625 MiB`** |

All three arms generated the exact same token sequence (`"长城是中国古代修建的军事防御工程，历经多个朝代逐步修筑、延伸，总长绵延万里，"`), confirming 0-ULP equivalence of `.hy4pack` and Host RAM L2.

### D: Prompt Lookup Speculative Decoding (`HY4_SPEC_LOOKUP=1`, Verbatim Copy, `P=66`, `N=30`)

Prompt: `"请原样复述下面这句话，不要增删任何字：\n长城是中国古代修建的军事防御工程，历经秦、汉、明等多个朝代逐步修筑与延伸，总长绵延万里。"`

- `CHATD SPEC_LOOKUP`: `attempts=7`, `drafted=20`, **`accepted=20` (`accept_rate=100.0%`, `avg_step=3.86` tokens/sweep)**, natural EOS (`pos=95 == eval_len=95`).
- Single-token cold baseline (`j=0..2`): `11.13–13.63 s/token` (mean `12.17 s/token`).
- Speculative 4-token sweeps (`spec_acc=3/3`): `32.67–39.33 s` for 4 tokens (**`8.17–9.83 s/token`**, overall **`9.39 s/token`** -> **`1.30x` lossless speedup** even under cold `643 MiB/s` storage).

## 3. Verification Gates

- `./hy4 --spec-parity tests/data/synthetic-hy4.gguf 1 6`: `batch_all max_abs=0.000e+00 rewind max_abs=0.000e+00 -> PASS`
- `HY4_STREAM_FORCE_PARALLEL=1 HY4_HOST_EXPERT_CACHE_GIB=0.05 HY4_EXPERT_PACK=/tmp/syn.hy4pack ./hy4 --stream-decode-parity tests/data/synthetic-hy4.gguf 1 6`: `PASS`
- `compute-sanitizer --tool memcheck --leak-check full` with Host L2 + `.hy4pack` + `--spec-parity`: `0 bytes leaked in 0 allocations`, `0 errors`.
