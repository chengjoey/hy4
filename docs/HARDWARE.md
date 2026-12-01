# Target hardware

hy4 is developed and measured on exactly one machine. Every number in
docs/PERFORMANCE.md and `bench/results/` comes from it. It is a shared cloud
VM, so re-check the figures below before relying on them.

## GPU

- 1x **Tesla T4**, 16 GB (15,360 MiB reported, ~14,930 MiB usable with the
  engine idle), `sm_75`, driver 535, CUDA 12.2.
- **PCIe link negotiated at Gen1** (max Gen3). Check with
  `nvidia-smi -q | grep -A3 PCI`; do not assume Gen3 bandwidth.

## CPU / RAM

- Intel Xeon Platinum 8255C @ 2.50 GHz, 32 vCPU (KVM), no CPU throttling
  inside the container.
- `free -h` reports 125 GiB, but the process runs in a Kubernetes pod with a
  **~59.6 GiB memory cgroup limit** (`memory.limit_in_bytes = 64000000000`).
  Exceeding it gets the process OOM-killed by the memcg controller. Every
  host memory budget in this project (pinned mirror, page cache, host expert
  cache) is sized against the cgroup limit, not the host total.

## OS / toolchain

- RHEL-compatible Linux, kernel 5.4.
- gcc 12.3, GNU Make 4.4, Python 3.11, CUDA toolkit 12.2 (nvcc 12.2.140).

## Storage

| Volume | Kind | Random 1 MiB read | Use |
|---|---|---|---|
| local disk | ext4 virtual disk | ~309 MiB/s (`O_DIRECT` 25 MiB chunks: ~164 MiB/s) | sources, build |
| fast volume | network-backed xfs | ~1,756 MiB/s | model copy used for all measurements |

Effective expert read rates observed during decode range from ~650 MiB/s
(cold) to ~2,000 MiB/s (warm page cache), which is why storage state is
reported next to every timing in `bench/results/`.

## Measured transfer and compute rates

Host-to-device copies, 144 MiB per expert (3 x 48 MiB), measured with
`bench/hy4_h2d_bench.cu`:

| H2D path | Throughput |
|---|---|
| pageable `malloc` + synchronous `cudaMemcpy` | 3.97 GiB/s |
| `cudaMallocHost` + `cudaMemcpyAsync` | 10.85 GiB/s |

An async pinned copy fully overlaps host CPU work. Locking ~4.5 GiB of
pinned host memory is the practical ceiling under the cgroup limit when
the page cache must also hold hot experts.

Host dequantisation of one IQ2_XS `6144 x 2048` expert part (3.47 MiB on
disk, 48 MiB F32), `bench/hy4_dequant_bench.cpp`: 47.7 ms single-threaded,
4.9 ms on 16 threads (bit-exact). The current engine no longer expands
routed experts on the host: the compressed bytes are uploaded and consumed
by fused dequant-GEMV kernels on the GPU.

## Consequences for the design

- **Single GPU, single node.** No multi-GPU or tensor-parallel path.
- **The model never fits.** The official `Hy4-IQ2.gguf` is 309.6 GiB, about
  19x the VRAM and 5x the memory cgroup. Routed experts are streamed from
  storage every token; only a bounded compressed expert cache, a set of
  resident non-routed weights and the active layer live in VRAM.
- **Storage, not PCIe or GPU compute, is the bottleneck.** Decode spends
  most of each token waiting for routed-expert reads, so cache hit rate,
  read concurrency, read layout (`.hy4pack`) and page-cache behaviour are
  the levers that matter. See docs/PERFORMANCE.md.
