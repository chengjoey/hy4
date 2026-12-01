# Agent Notes

`hy4.c` is a Hy4-specific (Tencent Hunyuan `hy_v4`) inference engine. It is
not a generic GGUF runner. The goal is a small, readable, correctness-first
C/CUDA codebase that runs on exactly one real machine first: a single
Tesla T4 (16 GB VRAM, PCIe Gen1) in a pod with a ~59.6 GiB memory cgroup
and network-backed model storage (see docs/HARDWARE.md). Do not add backends or
hardware paths this project cannot test.

## Goals

- Correctness before speed, speed before features. Every new kernel needs
  a parity check against a reference (prefer HF `transformers` logits on a
  short prompt, or Strata's vendored `hy_v4` llama.cpp implementation —
  see docs/ARCHITECTURE.md — before trusting hand-written CUDA).
- Hy4's total weight footprint (200 GB+ even at extreme quantization) is
  far larger than the 16 GB VRAM and the realistic RAM budget on this box.
  Assume from day one that **most routed experts live on disk** and must be
  streamed per-token, LRU/LFU-cached in a bounded RAM arena, and only the
  active layer's selected experts get copied into VRAM. Do not design any
  code path that assumes the full model fits in VRAM or RAM.
- Keep the CPU backend CPU-only and use it only as a reference/debug path
  for parity testing, not for real inference (770B MoE on 32 vCPUs is not
  viable).
- Reuse ds4's proven interface *shapes* (function signatures, struct
  layouts) wherever Hy4's mechanics match DeepSeek's (MLA/KV-LoRA,
  hyper-connections, DSA-style indexer three-stage score/topk/mask). Do not
  blindly copy ds4 code; Hy4's config differs numerically everywhere
  (different ranks, head dims, expert counts — see docs/ARCHITECTURE.md)
  and has three mechanisms ds4 has no code for: gated MLA, a learnable
  attention sink, and per-layer alternating full/shared DSA indexers.

## Quality Rules

- Keep the implementation small, sharp, easy to understand. New
  capability -> new function name (never add a silent flag parameter to an
  existing kernel signature). This is the single most important
  convention carried over from `ds4_gpu.h` and is what keeps a large header
  file readable over time.
- Comment important inference code where model mechanics, cache lifetime,
  memory policy, or API orchestration are not obvious from local code.
- Keep public APIs narrow. CLI/server code should not know tensor
  internals (mirrors `hy4.h`/`ds4.h`'s engine/session boundary).
- Do not introduce C++ in the core engine. CUDA kernel files may use
  `extern "C"` wrappers plus internal namespaces/templates when that
  measurably simplifies kernel code, following `ds4_qwen4_cuda.cuh`'s
  precedent — but the public contract (`hy4_gpu.h`) stays a plain C header.
- Do not add permanent semantic variants behind flags. Diagnostic switches
  are fine when they validate the one release path.

## Safety

- Never attempt to load the full Hy4 model on CPU RAM alone; the process
  has a ~59.6 GiB memory cgroup and the model is 309.6 GiB quantized. A
  naive full-load attempt gets OOM-killed.
- Do not run multiple GPU-resident test processes concurrently; there is
  exactly one T4 and 16 GB of VRAM, shared with nothing else on this box.
- Write large model artifacts only under the project's model directory
  (`HY4_MODEL_DIR`, see `.hy4env.example`). Confirm free space with
  `df -h` before any download/convert step that could consume tens of GB.
- Never commit machine-specific data (host names/IPs, SSH details, local
  absolute paths, credentials): keep them in the git-ignored `.hy4env`.

## Layout (see README.md)

Code is organised by function, never by development stage:

- `include/hy4.h`: public engine API (engine/session boundary).
- `src/cli/`: `hy4.c`, command-line entry points and parity harnesses.
- `src/engine/`: sessions, generation, sampling, chat rendering glue.
- `src/model/`: GGUF reader, tokenizer, chat template, dequant tables.
- `src/cpu/`: CPU reference forward / session (parity only).
- `src/cuda/`: device contract `hy4_gpu.h`, kernels, CUDA session, profiler.
- `src/stream/`: routed-expert streaming cache, F32 window, VRAM
  residency, pinned weight mirror, device block pool, layer prefetch.
- `src/cache/`: prefix cache and KV snapshots.
- `src/serve/`: HTTP/SSE server, daemon lifecycle, multi-sequence.
- `tools/` (chat client, simulators, generators), `tests/`, `bench/`
  (measurement scripts + `bench/results/`), `docs/`.
- `archive/` is local-only and git-ignored (raw logs, old notes).

New code goes into the matching `src/<area>/`; a new area needs its own
directory plus one entry in the Makefile's `SRC_DIRS`.

## Testing

- Model-free: `make test` (CPU build, layout/env unit tests, protocol
  selftests). CI runs this on every push.
- Synthetic: `python3 tools/make_synthetic_gguf.py tests/data/synthetic-hy4.gguf`,
  then `./hy4 --stream-test` and
  `./hy4 --stream-decode-parity tests/data/synthetic-hy4.gguf 1 6`,
  also under `compute-sanitizer --tool memcheck --leak-check full`.
- Real weights: `bench/decode_ab.sh` compares every step's full logits
  byte for byte between two configurations. Every performance change must
  keep the logits byte-identical (or state clearly why not).
- Name new switches by what they do (`HY4_<AREA>_<WHAT>`). When a switch is
  renamed, keep the old name working through `src/engine/hy4_env.h`.
