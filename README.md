# hy4

> **Personal experimental project.** Not affiliated with or endorsed by
> Tencent. It runs on one specific machine profile and is not production
> software; expect rough edges.

A small, native C/CUDA inference engine for **Tencent Hunyuan Hy4**
([`tencent/Hy4`](https://huggingface.co/tencent/Hy4), `hy_v4` text backbone,
770B-total / 49B-active MoE), built for one real machine: a
**single Tesla T4 (16 GB VRAM, PCIe Gen1), 125 GB RAM** cloud VM
(see [docs/HARDWARE.md](docs/HARDWARE.md)).

It follows [antirez/ds4](https://github.com/antirez/ds4)'s philosophy (one
self-contained codebase, mmap GGUF, hand-written CUDA, narrow engine API)
and borrows ideas from [Strata](https://github.com/Niko1221/Strata)'s
vendored `hy_v4` llama.cpp implementation,
which is also the numerical ground truth. It is not a general GGUF runner.

The official 309.6 GiB `Hy4-IQ2.gguf` is ~19x the VRAM, so **most weights
never live on the GPU**: non-routed weights are uploaded layer by layer
every token, routed experts are streamed from disk into a bounded cache,
and only the active layer is resident at any time.

## Models

| Weights | Status |
|---|---|
| [`tencent/Hy4`](https://huggingface.co/tencent/Hy4) as the official `Hy4-IQ2.gguf` ([AngelSlim/Hy4-GGUF](https://huggingface.co/AngelSlim/Hy4-GGUF), 309.6 GiB, one file) | **default**: the launcher, benchmarks and parity checks point here; all current numbers are measured on it |
| [`tencent/Hy4-preview`](https://huggingface.co/tencent/Hy4-preview) as IQ2_XS GGUF ([6block/Hy4-preview-GGUF](https://huggingface.co/6block/Hy4-preview-GGUF), 219 GiB, 39 shards) | supported; the first sections of docs/PERFORMANCE.md were measured on it |
| Hy4 vision tower (`mmproj`), DFly2 drafter | not supported |

`tencent/Hy4`'s `text_config` matches Hy4-preview's config on all 52 keys
both define except `architectures`; it adds `qk_norm: true` (no extra
tensors in the GGUF) and interleaved M-RoPE sections, which the engine
detects from `hy_v4.rope.dimension_sections` and maps to NeoX-style rotary
pairing. It drops the MTP layer, which this engine does not use. See
docs/ARCHITECTURE.md section 7.

### Getting the weights

```bash
tools/fetch_hy4_gguf.sh /path/to/models/hy4-iq2        # Hy4-IQ2.gguf, resumable, sha256-checked
hf download 6block/Hy4-preview-GGUF --include 'Hy4-preview-IQ2_XS-*' --local-dir /path/to/models/hy4-preview-iq2xs
```

`fetch_hy4_gguf.sh` pins the AngelSlim/Hy4-GGUF revision and downloads
1 GiB chunks over 8 parallel connections (a single connection to the Hub
is often only ~10-15 MB/s). Keep the result in `models/hy4-iq2`: that is
where `tools/model_path.sh` looks by default. The weights are under the
Tencent Hy License, not this repository's license.

## Status

- Streaming multi-turn chat works on the T4 with both weight sets; the
  default is now the official Hy4 release (`Hy4-IQ2.gguf`, with automatic
  `hy_v4.rope.dimension_sections` NeoX / `IMROPE` rotary pairing so long
  multi-turn conversations stay fluent past `pos > 250`).
- **Default 0-ULP bit-exact mode**: decode **~4.5 s/token** on warm page cache
  (hitting **4.15 s/token**; ~6.5–9 s/token under daytime cold/shared storage,
  peak VRAM **13.3 GiB** / 14.9 GiB usable), first-turn prefill **~3.2–3.6 min**
  (30 tokens, down from 5.2 min). Every default speed-up keeps the full logits
  **byte-identical** to the unoptimised path.
- **Relaxed-precision `--fast` (`HY4_FAST=1`) mode**: combines `Q8_1` +
  Turing `sm_75` INT8 `__dp4a` QGEMV/QGEMM, zero-sync GPU HC gates,
  Core-First + Zero-I/O Cache-Bonus adaptive MoE routing, and prefill
  page-cache protection. Cuts decode GPU compute **3.60x** (`1,145 -> 318 ms/tok`),
  cuts `P=30` prefill **1.68x** (`215.9 -> 128.5 s`, `-33.5%` expert reads),
  and reaches **3.33–3.49 s/token** (min **2.83 s/token**, `4.66 s/token` cold
  87-token turn, peak VRAM **13.3 GiB**). See [docs/PERFORMANCE.md](docs/PERFORMANCE.md)
  and `bench/results/2026-11-28-fast-dp4a-imrope/`.
- Single-token CPU / CUDA decode matches the llama.cpp `hy_v4` ground truth.

## Quick start (on the GPU machine)

```bash
make                      # builds ./hy4 (CUDA, sm_75)
tools/hy4chat.sh          # starts the chat daemon if needed, then chats (0-ULP default)
tools/hy4chat.sh --fast   # relaxed-precision fast mode (~1.7x prefill, ~2-2.6x decode)
tools/hy4chat.sh stop     # stop the daemon and free the GPU
```

By default the launcher loads the official single-file
`models/hy4-iq2/Hy4-IQ2.gguf` (see "Getting the weights"). It also accepts
a complete split GGUF (e.g. the 39 preview shards) and refuses to start on
a directory containing `*.part` or an incomplete shard set. Set
`HY4_MODEL_DIR` (a directory) or `HY4_MODEL` (one explicit file), or copy
`.hy4env.example` to `.hy4env` (git-ignored, machine-local) and edit it,
to use another model. `tools/model_path.sh` is the single place that
resolves the path for the launcher, benchmarks and parity checks. Over SSH:
`ssh -t YOUR_GPU_HOST /path/to/hy4/tools/hy4chat.sh`.

In the client: `/reset`, `/think` / `/nothink`, `/temp X`, `/max N`,
`/system TEXT`; Ctrl-C while the model answers stops generation.
The daemon (`hy4 --chat-daemon MODEL PORT`) listens on 127.0.0.1 only and
speaks a small `/v1/chat` JSON / SSE API.

## Repository layout

```
include/hy4.h        public engine API (engine/session boundary)
src/cli/             hy4.c: CLI commands (--chat-daemon, --generate, --chat,
                     --serve, parity harnesses, selftests)
src/engine/          sessions, generation, sampling, chat rendering glue
src/model/           GGUF reader, BPE tokenizer, chat template, dequant tables
src/cpu/             CPU reference forward + session (parity / debugging only)
src/cuda/            hy4_gpu.h device contract, kernels, CUDA session,
                     device dequant, phase profiler
src/stream/          weight streaming & memory: routed-expert cache, F32
                     expert window, VRAM residency, pinned weight mirror,
                     device block pool, next-layer prefetch, SSD budget
src/cache/           prefix cache, KV snapshots (in memory and on disk)
src/serve/           loopback HTTP/SSE server, daemon lifecycle, multi-seq
tools/               chat client, expert-cache simulator, down-type census,
                     GGUF/unicode generators, chat-template checker
tests/               unit tests (stream layout, env), dequant parity checkers;
                     tests/data/ holds generated fixtures (git-ignored)
bench/               decode_profile.sh, decode_ab.sh, micro-benchmarks,
                     bench/results/<date-topic>/
docs/                ARCHITECTURE, HARDWARE, PERFORMANCE, ROADMAP,
                     CACHE_PARTITION (phase-0 NO-GO analysis)
.github/workflows/   CI: `make test` (gcc, clang) + CUDA compile check
```

## Build and test

Requirements: Linux, gcc or clang, GNU make. The CUDA build needs the CUDA
toolkit (12.2 tested) and an `sm_75` GPU to run. The Python tools need
Python 3.10+ with `numpy`, `jinja2` (chat-template checker) and `gguf-py`
from Strata's vendored llama.cpp (`LLAMA_CPP_DIR`, see References).

```bash
make test       # CPU build + model-free tests; no GPU, no GGUF (this is what CI runs)
make            # CUDA build -> ./hy4      (objects in build/)
make cpu        # CPU-only smoke build -> ./hy4-cpu-smoketest
make dequant-parity                        # GPU: device vs host dequant, bit for bit

python3 tools/make_synthetic_gguf.py tests/data/synthetic-hy4.gguf
./hy4 --stream-test
./hy4 --stream-decode-parity tests/data/synthetic-hy4.gguf 1 6
./hy4 --prefill-parity tests/data/synthetic-hy4.gguf
compute-sanitizer --tool memcheck --leak-check full \
    ./hy4 --stream-decode-parity tests/data/synthetic-hy4.gguf 1 4
```

Real-weight checks (GPU must be idle):

```bash
bench/decode_profile.sh /tmp/hy4bench/profile 24          # per-token breakdown
bench/decode_ab.sh /tmp/hy4bench/ab "HY4_LAYER_PREFETCH=0" "HY4_LAYER_PREFETCH=1" 48
```

These default to the official Hy4 GGUF. To reproduce a preview-era number
from docs/PERFORMANCE.md, set `HY4_MODEL_DIR=/path/to/hy4-preview-iq2xs`
(or `HY4_MODEL=/path/to/.../Hy4-preview-IQ2_XS-00001-of-00039.gguf`).

## Runtime switches (chat daemon defaults)

| Variable | Default in `--chat-daemon` | Effect |
|---|---|---|
| `HY4_FAST` / `--fast` | 0 | relaxed-precision fast bundle: `HY4_FAST_QGEMV=1` (`Q8_1` + `sm_75` `__dp4a`), `HY4_HC_PRE_HOST_SYNC=0`, `HY4_MOE_FAST=1`, `HY4_PREFILL_PROTECT_PAGECACHE=1` |
| `HY4_HOST_EXPERT_CACHE_GIB` | 0 | optional Host RAM L2 compressed expert cache (`lfu_cyc`, 0-ULP bit-exact; e.g. `12` GiB on a 60 GiB host raises combined L1+L2 hit rate to `37.3%`, reaching `3.15 s/tok` / `2.71 s` min) |
| `HY4_EXPERT_PACK` | auto if `.hy4pack` | optional AoS packed routed-expert sidecar (`./hy4 --pack-experts MODEL MODEL.hy4pack`, 1 contiguous `preadv` per expert instead of 3 random seeks, 0-ULP bit-exact) |
| `HY4_SPEC_LOOKUP` | 0 | optional lossless Prompt Lookup speculative decoding for greedy mode (`HY4_SPEC_MIN_NGRAM=4`, `HY4_SPEC_DRAFT_K=3`; best on verbatim-copy / code-edit workloads) |
| `HY4_ROPE_NEOX` | auto | override NeoX / `IMROPE` half-split rotary pairing (auto-enabled when `hy_v4.rope.dimension_sections` is present) |
| `HY4_MODEL_DIR` / `HY4_MODEL` | `models/hy4-iq2` | GGUF directory or one explicit file (`tools/model_path.sh`) |
| `HY4_FUSED_QGEMV` | 1 | bit-exact fused quantized GEMV (`IQ2_XS`/`Q2_K`/`Q4_K`/`Q6_K`/`Q8_0`/`BF16`), retiring F32 weight expansion |
| `HY4_PINNED_WEIGHTS` | 1 | page-locked host copy of non-routed weights (`HY4_PINNED_WEIGHTS_GIB`, default 24) + `POSIX_FADV_DONTNEED` |
| `HY4_WARMUP_NONROUTED` | 1 | parallel 16-thread `pread` warmup of GPU residency + pinned host mirror at daemon startup |
| `HY4_DEVPOOL` | 1 | reuse per-layer device buffers instead of cudaMalloc/cudaFree |
| `HY4_LAYER_PREFETCH` | 1 | copy layer N+1's non-routed weights while layer N computes (decode + prefill) |
| `HY4_STREAM_RESIDENT` / `HY4_RESIDENT_GIB` | 1 / 5.0 | keep 5.0 GiB of per-layer weights (prioritising all 77 MoE routers) + 0.73 GiB raw `output.weight` in VRAM across turns |
| `HY4_EXPERT_CACHE_GIB` | 5.2 | compressed GPU routed-expert cache budget (317 slots on official Hy4-IQ2) |
| `HY4_STREAM_KEEP_SLOTS` / `HY4_EXPERT_POLICY` | 1 / `lfu_cyc` | bit-exact cross-step expert slot retention + frequency-weighted cyclic eviction |
| `HY4_ROUTER_SPECULATE` / `HY4_ROUTER_SPECULATE_TOPK` | 1 / 2 | overlap next-layer Top-2 miss `pread` with current-layer GPU compute (96% precision, 0-ULP) |
| `HY4_PREFILL_BATCH_PROJ` | 1 | batch prefill attention/HC/router/shexp projections across tokens via 0-ULP QGEMM |
| `HY4_PREFIX_CACHE_DIR` | `$HY4_CHAT_RUN_DIR` | persist prefix KV snapshots on disk across daemon restarts (`tools/hy4chat.sh`) |
| `HY4_AUTH_TOKEN` | unset | require `Authorization: Bearer <token>` on every request |
| `HY4_DUMP_LOGITS=PREFIX` | off | write every step's full logits to `PREFIX.<tag>.<step>.f32` (used by `bench/decode_ab.sh`) |
| `HY4_CHATD_PROFILE` | 0 | per-token timing + prefill/decode phase tables (with `HY4_PROFILE=1 HY4_STREAM_TIMING=1`) |
| `HY4_EXPERT_TRACE=PATH` | off | dump routed expert ids per layer for `tools/expert_cache_sim.py` |
| `HY4_CHAT_REASONING` | no_think | default reasoning mode |

Switches that had a development-stage name before the public release
(`HY4_ST24_CACHE_DIR`, `HY4_ST25_AUTH_TOKEN`, `HY4_ST40_SERVE_LOGITS`, ...)
are still accepted; the new name wins when both are set.

## References

- [antirez/ds4](https://github.com/antirez/ds4): primary architectural
  reference (engine/session boundary, `ds4_gpu.h` contract style, SSD
  expert streaming).
- [Niko1221/Strata](https://github.com/Niko1221/Strata): vendored
  llama.cpp `hy_v4` implementation used as numerical ground truth
  (set `LLAMA_CPP_DIR` to its `third_party/llama.cpp` for the Python tools).
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): Hy4 shape and mechanism
  mapping to ds4 / Strata.

## Contributing and security

See [CONTRIBUTING.md](CONTRIBUTING.md) (bit-exactness rules, how to run
the checks) and [SECURITY.md](SECURITY.md) (the HTTP server is loopback
only and not hardened for untrusted networks).

## License

hy4 is released under the [MIT License](LICENSE), Copyright (c) 2026 chengjoey.
It includes code and tables derived from llama.cpp / ggml and ds4 (both
MIT); see [LICENSE](LICENSE) for the third-party notices. Model weights are
not part of this repository and are distributed under their own license.
