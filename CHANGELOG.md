# Changelog

## 0.1.0 - 2026-12-01

First public release.

Native C/CUDA inference engine for Tencent Hunyuan Hy4 (`hy_v4`) on a
single 16 GB Tesla T4.

- Model I/O: single-file and split GGUF v3 (mmap), BPE tokenizer, chat
  template, host and device dequantisation for F32, BF16, Q8_0, Q2_K, Q4_K,
  Q5_K (host), Q6_K and IQ2_XS.
- CUDA forward: gated MLA, attention sink, DSA indexers, hyper-connections,
  GPU MoE router, automatic NeoX / IMROPE rotary pairing, fused quantized
  GEMV / batched QGEMM, projection-batched prefill.
- Weight streaming: compressed routed-expert cache with `lfu_cyc`
  retention, parallel pinned reads, cross-layer router speculation,
  optional host-RAM L2 expert cache and `.hy4pack` sidecar, VRAM residency
  of non-routed weights, pinned host mirror, device block pool, next-layer
  prefetch.
- Decoding: greedy and sampled generation, lossless prompt-lookup
  speculative decoding, relaxed-precision `--fast` mode.
- Caches: prefix cache, KV snapshots in memory and on disk.
- Serving: loopback HTTP / SSE `/v1/chat`, long-lived chat daemon,
  interactive client (`tools/hy4chat.sh`).
- Default path keeps full logits byte-identical to the unoptimised engine;
  measurements in docs/PERFORMANCE.md and `bench/results/`.
- Runtime switches with development-stage names were renamed
  (`HY4_PREFIX_CACHE_DIR`, `HY4_AUTH_TOKEN`, `HY4_STAY_ALIVE`,
  `HY4_DUMP_LOGITS`, `HY4_SERVE_SAMPLING`, `HY4_BATCH_PREFILL`,
  `HY4_PREFIX_CACHE_MAX_ENTRIES`, `HY4_PREFIX_CACHE_CAP_GIB`, ...); the old
  `HY4_STxx_*` names are still accepted.
