/* bench_h2d_disk.cu - one-off benchmark written while designing expert streaming:
 * measures (a) H2D copy bandwidth, pinned vs pageable host memory, at a
 * few chunk sizes bracketing a real Hy4 routed-expert tensor's size
 * (n_embd=6144 x n_ff_exp=2048 x 2 bytes bf16 ~= 25 MiB per gate/up/down
 * tensor - docs/ARCHITECTURE.md table 1), and (b) local disk (/data,
 * ext4 on /dev/vde per docs/HARDWARE.md) random-read throughput at the
 * same granularity, both buffered and O_DIRECT.
 *
 * This exists because AGENT.md explicitly
 * forbids reusing ds4's DGX-Spark-tuned cache/readahead defaults blindly
 * - this machine's real numbers (PCIe reported as Gen1 by nvidia-smi
 * despite Gen3 max, mechanical-ish /data at ~100MB/s per earlier dd
 * tests) must be measured directly before picking a streaming expert
 * cache budget or prefetch window size for hy4_gpu_stream_expert_*
 * (hy4_gpu.h, ported from ds4_gpu_stream_expert_table).
 *
 * Not part of the hy4 engine proper - a standalone diagnostic kept in
 * tools/, built and run once, numbers recorded in docs/HARDWARE.md. */

#include <cuda_runtime.h>
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <sys/stat.h>

static double wall_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void check(cudaError_t e, const char *what) {
    if (e != cudaSuccess) {
        fprintf(stderr, "CUDA error at %s: %s\n", what, cudaGetErrorString(e));
        exit(1);
    }
}

/* ---- H2D bandwidth, pinned vs pageable ---- */
static void bench_h2d(uint64_t bytes, int reps) {
    void *dev = NULL;
    check(cudaMalloc(&dev, bytes), "cudaMalloc");

    /* Pageable host buffer (plain malloc). */
    void *pageable = malloc(bytes);
    if (!pageable) { fprintf(stderr, "malloc failed\n"); exit(1); }
    memset(pageable, 0x5a, bytes);

    check(cudaMemcpy(dev, pageable, bytes, cudaMemcpyHostToDevice), "warmup pageable");
    check(cudaDeviceSynchronize(), "sync warmup");
    double t0 = wall_sec();
    for (int i = 0; i < reps; i++) {
        check(cudaMemcpy(dev, pageable, bytes, cudaMemcpyHostToDevice), "h2d pageable");
    }
    check(cudaDeviceSynchronize(), "sync pageable");
    double t1 = wall_sec();
    double gb = (double)bytes * reps / (1024.0 * 1024.0 * 1024.0);
    printf("  H2D pageable  %8.2f MiB chunk: %6.2f GiB/s (%d reps, %.3fs total)\n",
           (double)bytes / (1024.0 * 1024.0), gb / (t1 - t0), reps, t1 - t0);
    free(pageable);

    /* Pinned host buffer (cudaMallocHost). */
    void *pinned = NULL;
    check(cudaMallocHost(&pinned, bytes), "cudaMallocHost");
    memset(pinned, 0x5a, bytes);

    check(cudaMemcpy(dev, pinned, bytes, cudaMemcpyHostToDevice), "warmup pinned");
    check(cudaDeviceSynchronize(), "sync warmup pinned");
    t0 = wall_sec();
    for (int i = 0; i < reps; i++) {
        check(cudaMemcpy(dev, pinned, bytes, cudaMemcpyHostToDevice), "h2d pinned");
    }
    check(cudaDeviceSynchronize(), "sync pinned");
    t1 = wall_sec();
    printf("  H2D pinned    %8.2f MiB chunk: %6.2f GiB/s (%d reps, %.3fs total)\n",
           (double)bytes / (1024.0 * 1024.0), gb / (t1 - t0), reps, t1 - t0);

    /* Pinned + async on a non-default stream (what the real streaming
     * path will actually use, overlapping with compute). */
    cudaStream_t stream;
    check(cudaStreamCreate(&stream), "stream create");
    check(cudaMemcpyAsync(dev, pinned, bytes, cudaMemcpyHostToDevice, stream), "warmup async");
    check(cudaStreamSynchronize(stream), "sync warmup async");
    t0 = wall_sec();
    for (int i = 0; i < reps; i++) {
        check(cudaMemcpyAsync(dev, pinned, bytes, cudaMemcpyHostToDevice, stream), "h2d async");
    }
    check(cudaStreamSynchronize(stream), "sync async");
    t1 = wall_sec();
    printf("  H2D pinned async %5.2f MiB chunk: %6.2f GiB/s (%d reps, %.3fs total)\n",
           (double)bytes / (1024.0 * 1024.0), gb / (t1 - t0), reps, t1 - t0);

    cudaStreamDestroy(stream);
    cudaFreeHost(pinned);
    cudaFree(dev);
}

/* ---- disk random-read throughput (buffered, no O_DIRECT) ---- */
static int bench_disk_buffered(const char *path, uint64_t file_bytes, uint64_t chunk, int reps) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) { perror("open (buffered)"); return -1; }

    void *buf = malloc(chunk);
    if (!buf) { fprintf(stderr, "malloc failed\n"); close(fd); return -1; }

    srand(12345);
    /* Warm one read (page cache may or may not help - we want the
     * REALISTIC cold-ish number since an expert cache will mostly miss
     * the OS page cache at 200GB+ scale, but note both numbers). */
    uint64_t total = 0;
    double t0 = wall_sec();
    for (int i = 0; i < reps; i++) {
        uint64_t max_off = file_bytes > chunk ? file_bytes - chunk : 0;
        uint64_t off = max_off ? ((uint64_t)rand() << 20 | rand()) % max_off : 0;
        off &= ~(uint64_t)511; /* align for O_DIRECT-friendliness even though this path doesn't require it */
        ssize_t n = pread(fd, buf, chunk, (off_t)off);
        if (n < 0) { perror("pread"); free(buf); close(fd); return -1; }
        total += (uint64_t)n;
    }
    double t1 = wall_sec();
    printf("  disk buffered random-read %6.2f MiB chunk: %6.2f MiB/s (%d reps, %.3fs total, %.1f MiB read)\n",
           (double)chunk / (1024.0 * 1024.0),
           (double)total / (1024.0 * 1024.0) / (t1 - t0), reps, t1 - t0,
           (double)total / (1024.0 * 1024.0));

    free(buf);
    close(fd);
    return 0;
}

/* ---- disk random-read throughput, O_DIRECT (bypasses page cache -
 * the realistic number for a 200GB+ expert pool that never fits in the
 * 107GiB page cache this box currently has resident) ---- */
static int bench_disk_direct(const char *path, uint64_t file_bytes, uint64_t chunk, int reps) {
#ifndef O_DIRECT
    (void)path; (void)file_bytes; (void)chunk; (void)reps;
    printf("  disk O_DIRECT random-read: O_DIRECT not available on this platform, skipped\n");
    return 0;
#else
    int fd = open(path, O_RDONLY | O_DIRECT);
    if (fd < 0) {
        fprintf(stderr, "  disk O_DIRECT random-read: open failed (%s), skipping\n", strerror(errno));
        return 0;
    }

    const uint64_t align = 4096;
    void *raw = NULL;
    if (posix_memalign(&raw, align, chunk + align) != 0) {
        fprintf(stderr, "posix_memalign failed\n");
        close(fd);
        return -1;
    }

    srand(54321);
    uint64_t total = 0;
    double t0 = wall_sec();
    int done = 0;
    for (int i = 0; i < reps; i++) {
        uint64_t max_off = file_bytes > chunk ? file_bytes - chunk : 0;
        uint64_t off = max_off ? ((uint64_t)rand() << 20 | rand()) % max_off : 0;
        off &= ~(align - 1);
        ssize_t n = pread(fd, raw, chunk, (off_t)off);
        if (n < 0) {
            fprintf(stderr, "  disk O_DIRECT random-read: pread failed (%s) after %d reps, reporting partial\n",
                    strerror(errno), done);
            break;
        }
        total += (uint64_t)n;
        done++;
    }
    double t1 = wall_sec();
    if (done > 0) {
        printf("  disk O_DIRECT random-read %6.2f MiB chunk: %6.2f MiB/s (%d reps, %.3fs total, %.1f MiB read)\n",
               (double)chunk / (1024.0 * 1024.0),
               (double)total / (1024.0 * 1024.0) / (t1 - t0), done, t1 - t0,
               (double)total / (1024.0 * 1024.0));
    }

    free(raw);
    close(fd);
    return 0;
#endif
}

int main(int argc, char **argv) {
    const char *disk_test_file = argc > 1 ? argv[1] : "/tmp/bench_h2d_disk.bin";
    uint64_t disk_test_bytes = (uint64_t)4 << 30; /* 4 GiB scratch file, big enough to defeat page-cache locality */

    printf("=== H2D bandwidth (chunk sizes bracket Hy4's real per-expert tensor size,\n");
    printf("    ~25 MiB gate/up/down at bf16 - docs/ARCHITECTURE.md table 1) ===\n");
    bench_h2d(1ull << 20, 200);       /* 1 MiB */
    bench_h2d(8ull << 20, 100);       /* 8 MiB */
    bench_h2d(25ull << 20, 50);       /* ~25 MiB: one real bf16 expert gate/up/down tensor */
    bench_h2d(64ull << 20, 30);       /* 64 MiB: a few experts batched together */

    printf("\n=== Disk read throughput at %s (file must pre-exist, %.1f GiB) ===\n",
           disk_test_file, (double)disk_test_bytes / (1024.0 * 1024.0 * 1024.0));
    struct stat st;
    if (stat(disk_test_file, &st) != 0 || (uint64_t)st.st_size < disk_test_bytes) {
        fprintf(stderr, "scratch file missing or too small - create it first with:\n"
                        "  dd if=/dev/urandom of=%s bs=1M count=%llu\n",
                disk_test_file, (unsigned long long)(disk_test_bytes >> 20));
        return 1;
    }
    bench_disk_buffered(disk_test_file, disk_test_bytes, 1ull << 20, 100);
    bench_disk_buffered(disk_test_file, disk_test_bytes, 25ull << 20, 50);
    bench_disk_direct(disk_test_file, disk_test_bytes, 1ull << 20, 100);
    bench_disk_direct(disk_test_file, disk_test_bytes, 25ull << 20, 50);

    return 0;
}
