# Roadmap

Current state by function. Dated measurements live in
docs/PERFORMANCE.md and `bench/results/`.

## Done

- Model I/O: multi-shard GGUF v3 (mmap), BPE tokenizer, chat template
  (byte-identical to Jinja2 on the tested cases), host + device dequant +
  0-ULP 4-row fused quantized GEMV & 8-token batched QGEMM (`F32`, `BF16`,
  `Q8_0`, `Q2_K`, `Q4_K`, `Q6_K`, `IQ2_XS`), hardware `cvt.f32.f16` fast path,
  lazy row-wise `token_embd` dequant, automatic `hy_v4.rope.dimension_sections`
  NeoX / `IMROPE` rotary pairing detection (supporting both `Hy4-preview` and
  official `Hy4-IQ2.gguf` past long contexts).
- CPU reference forward and session (parity / debugging).
- CUDA session: per-layer VRAM window, coalesced `32x32` tiled BF16 gated MLA,
  attention sink, DSA indexers, hyper-connections, GPU MoE router,
  projection-batched layer-outer prefill with next-layer async weight prefetch.
- Relaxed-precision `--fast` (`HY4_FAST=1`) mode: `Q8_1` activation
  quantization + Turing `sm_75` hardware INT8 `__dp4a` QGEMV / QGEMM /
  multi-expert MoE kernels (`HY4_FAST_QGEMV=1`, `>0.99999` cosine similarity),
  zero-sync GPU HC gates (`HY4_HC_PRE_HOST_SYNC=0`), Core-First + Zero-I/O
  Cache-Bonus adaptive MoE routing (`HY4_MOE_FAST=1`), and prefill OS
  page-cache protection (`HY4_PREFILL_PROTECT_PAGECACHE=1`).
- Weight streaming: 317-slot (`5.2 GiB`) compressed routed-expert cache with
  elevator-sorted parallel pinned `pread` (`groups=2`), bit-exact `KEEP_SLOTS`
  + `lfu_cyc` retention, optional Host RAM L2 `lfu_cyc` expert cache
  (`HY4_HOST_EXPERT_CACHE_GIB`), optional AoS `.hy4pack` single-`preadv`
  sidecar (`--pack-experts` / `HY4_EXPERT_PACK`), Top-2 cross-layer router
  speculation (`96-98%` precision), direct multi-expert raw-slot QGEMV
  (`upl_expand = 0 ms`, `moe_expand = 0 ms`), cross-session VRAM residency
  (`5.0 GiB` layers + routers + `0.73 GiB` `output.weight`), 16-thread startup
  warmup with `POSIX_FADV_DONTNEED` cgroup page-cache reclamation, device block
  pool, next-layer prefetch.
- Speculative decoding: lossless Prompt Lookup N-gram drafter + multi-token
  batched verification + 0-ULP KV rewind (`HY4_SPEC_LOOKUP=1`, `--spec-parity`).
- Caches: prefix cache, KV snapshots (fork/restore, on-disk codec).
- Serving: loopback HTTP/SSE `/v1/chat`, chat daemon with multi-turn
  suffix prefill and stop-on-disconnect, interactive client (`tools/hy4chat.sh`).
- Measurement: per-token phase profiler, bit-exact & `--fast` A/B harnesses.

## Next

- Decode I/O bound: even with `--fast` cutting decode GPU compute to
  `~0.33-0.45 s/token` and raising the 317-slot GPU expert cache hit rate to
  `~28-36%`, cold/semi-warm routed-expert `pread` over cloud block storage
  remains ~85-90% of per-token wall time (`~3.5-4.7 s/token` steady-state).
  Candidates: local NVMe / `io_uring` direct async storage pipeline, deeper
  multi-layer router lookahead, or imatrix-aware sub-2-bit expert compression.
- Speculative / draft-assisted decoding: amortising expert `pread` across
  multiple verified tokens per layer sweep (e.g. n-gram / prompt-lookup or a
  tiny resident draft head) so each streamed expert serves `2-4` tokens via
  the existing 8-token QGEMM kernels.
- Open-source polish: architecture diagrams in the README, a GPU runner for
  synthetic-GGUF parity in CI (CI currently runs `make test` and a CUDA
  compile check without a GPU), and benchmark scripts across storage tiers.

## Out of scope for now

Other GPUs / backends, multi-GPU, true batched decode across requests,
TLS, and anything that assumes the model fits in VRAM or RAM.
