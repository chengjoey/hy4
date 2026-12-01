# `--fast` (`Q8_1 + __dp4a` + Adaptive MoE) & Official `Hy4-IQ2.gguf` IMROPE Fix (2026-11-28)

Measured on a single Tesla T4 (16 GiB VRAM, `sm_75`, 59.6 GiB pod RAM cgroup) running the official `309.6 GiB` `Hy4-IQ2.gguf` (`AngelSlim/Hy4-GGUF`, 78 layers) via `hy4 --chat-daemon` with `HY4_CHATD_PROFILE=1 HY4_PROFILE=1 HY4_STREAM_TIMING=1`.

## 1. Summary of Changes

1. **Automatic `IMROPE` / NeoX half-split RoPE (`m->rope_neox`)**:
   - Official `Hy4-IQ2.gguf` sets `hy_v4.rope.dimension_sections = [12, 10, 10, 0]` (`GGML_ROPE_TYPE_IMROPE`), storing rotary dimensions of `attn_q_b`, `attn_kv_a_mqa`, `indexer.attn_q_b`, and `indexer.attn_k` in NeoX half-split order `(x[ic], x[ic + n_rot/2])`, whereas `Hy4-preview` uses interleaved pairs `(x[2i], x[2i+1])`.
   - `hy4` now detects `hy_v4.rope.dimension_sections` automatically (overridable via `HY4_ROPE_NEOX=0|1`) on both CPU and CUDA (single-token decode and batched prefill), fixing long-context degradation past `pos >= 65` while remaining 0-ULP identical on `Hy4-preview` and synthetic GGUFs.
2. **Relaxed-precision `--fast` (`HY4_FAST=1`) mode** (default OFF; without `--fast`, all default paths remain 0-ULP bit-exact):
   - `HY4_FAST_QGEMV=1`: `Q8_1` activation quantization + Turing `sm_75` hardware INT8 `__dp4a` QGEMV, 8-token batched QGEMM, and multi-expert MoE kernels (`>0.99999` cosine similarity vs FP32 reference in `tests/test_cuda_dequant --fast-parity`).
   - `HY4_HC_PRE_HOST_SYNC=0`: zero-sync GPU Hyper-Connection gate kernels.
   - `HY4_MOE_FAST=1`: Core-First + Zero-I/O Cache-Bonus adaptive MoE routing (`min_k=5, top_p=0.85, min_rel_w=0.07` in decode; `pf_min_k=4, pf_top_p=0.78` with exact `n_used=8` on the final prompt token in prefill).
   - `HY4_PREFILL_PROTECT_PAGECACHE=1`: `POSIX_FADV_DONTNEED` on singleton interior-prompt misses during prefill to preserve the decode working set in OS page cache.
   - `HY4_STREAM_TRANSCODE_Q4K` (on-the-fly `Q6_K -> Q4_K` expert slot transcoding) was evaluated in a 3-arm orthogonal ablation and kept **OFF by default** even under `--fast` (opt-in only), because uniform 4-bit re-quantization degraded `imatrix`-calibrated `Q6_K` `ffn_down_exps` layers.

## 2. Back-to-Back Head-to-Head A/B (`P=30`, `N=24` tokens)

Prompt: `"用三句话介绍一下长城。"` (`reasoning="no_think"`, greedy, fresh daemon per arm):

| Metric | Arm A: Default 0-ULP (`HY4_FAST=0`) | Arm B: `--fast` (`HY4_FAST=1`) | Speedup / Delta |
|---|---:|---:|---:|
| **Prefill (`P=30`) wall time** | `215.9 s` | **`128.5 s`** | **`1.68x` (`-40.5%`)** |
| Prefill expert reads (`miss_read`) | `93,195.9 MiB` (`6,119` experts) | **`61,966.3 MiB`** (`4,072` experts) | `-33.5%` I/O |
| Prefill GPU `moe_gemv` | `18.89 s` | **`3.81 s`** | **`4.96x`** |
| Prefill GPU `attn_router` | `8.64 s` | **`4.41 s`** | **`1.96x`** |
| **Decode overall (`n_gen=24`)** | `9.08 s/token` (`217.8 s`) | **`3.49 s/token`** (`83.8 s`) | **`2.60x`** |
| **Decode steady-state median** | `8.80 s/token` | **`3.33 s/token`** | **`2.65x`** |
| **Decode min token** | `5.81 s/token` | **`2.83 s/token`** | **`2.05x`** |
| Decode GPU `moe_gemv` | `523.2 ms/tok` | **`95.3 ms/tok`** | **`5.49x`** |
| Decode GPU `attn_router` | `611.2 ms/tok` | **`218.8 ms/tok`** | **`2.79x`** |
| Decode GPU `head` (`output.weight`) | `11.0 ms/tok` | **`4.2 ms/tok`** | **`2.62x`** |
| **Decode total GPU compute** | `1,145.4 ms/tok` | **`318.3 ms/tok`** | **`3.60x`** |
| Decode GPU cache hit rate (`317` slots) | `20.6%` (`11,255` misses, `169.9 GiB`) | **`29.0%`** (`7,928` misses, `120.1 GiB`) | `+8.4 pp` / `-29.4%` I/O |
| Router speculation precision | `93 / 95` (`97.9%`) | **`156 / 159` (`98.1%`)** | `+0.2 pp` |
| Effective read bandwidth (`eff_read`) | `902.8 MiB/s` | `1,628.1 MiB/s` | warmer OS page cache |
| Peak VRAM (`nvidia-smi`) | `13,609 MiB` | **`13,625 MiB`** | `+16 MiB` |

*Caveat on `eff_read`*: Arm B ran immediately after Arm A and also benefited from `HY4_PREFILL_PROTECT_PAGECACHE=1` keeping more decode experts warm in the OS page cache (`1,628` vs `903 MiB/s`). In the cold-start multi-turn E2E run below (`eff_read = 1,170 MiB/s`), `--fast` still sustained **`4.66 s/token`** over 87 tokens with **`32.2%`** GPU cache hit rate.

## 3. Multi-Turn Long-Context Streaming Verification (`--fast`, `pos = 0 -> 267`)

Fresh daemon with `HY4_FAST=1`, `max_tokens=128`, `reasoning="no_think"`, peak VRAM `13,655 MiB`:

- **Turn 1** (`P=30`, `hit_k=0`, `prefill=130.6 s`, `n_gen=87`, `decode=4.66 s/token`, `pos=116`, natural `eos=True`, GPU cache hit rate `32.2%`, speculation `176/179 = 98.3%`):
  > 长城是中国古代修建的军事防御工程，历经多个朝代逐步修筑、延伸，总长绵延万里，依托山川险隘构筑起完整的防御体系。它不仅是古代农耕文明与游牧文明的交汇屏障，更沉淀着历代劳动人民的智慧与血汗，承载着丰富的历史记忆。如今，长城早已超越军事功能，成为中华文明的精神象征，也是全人类共同珍视的世界文化遗产。
- **Turn 2** (`P=150`, `hit_k=116` prefix-cache reuse, suffix `34` tokens, `prefill=139.7 s`, `n_gen=118`, `pos=267`, natural `eos=True`):
  - Prompt: `"它主要在哪些朝代大规模修筑？另外请直接心算 17 乘以 23 等于多少。"`
  > 长城的大规模修筑主要集中在**秦、汉、明**三个朝代：秦始皇统一后连接、延展战国旧长城，奠定万里长城基础；汉代为抵御匈奴向西大规模延伸，修筑规模达到历史顶峰；明代则重新选址、用砖石改建，形成了我们如今看到的大部分长城遗存。此外北魏、隋、金等朝代也有过较大规模增修，但体量与影响不及前三代。
  >
  > 17 × 23 = **391**（心算：17×20=340，17×3=51，340+51=391）

## 4. Verification Gates

- `make cpu && ./hy4-cpu-smoketest --daemon-selftest && ./hy4-cpu-smoketest --sse-selftest`: PASS
- `make dequant-parity` (both 0-ULP `--gemv-parity` and `--fast-parity`): ALL PASS
- `./hy4 --stream-decode-parity` & `--prefill-parity` (`neox=false` and `HY4_ROPE_NEOX=1`): ALL PASS (`prefill-parity max_abs=0.000e+00`)
- `compute-sanitizer --tool memcheck --leak-check full ./hy4 --fast --stream-decode-parity tests/data/synthetic-hy4.gguf 1 4`: `0 bytes leaked in 0 allocations`, `0 errors`.
