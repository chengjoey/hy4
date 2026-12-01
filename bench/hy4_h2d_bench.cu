/* bench/hy4_h2d_bench.cu - H2D bandwidth at the real per-expert shape.
 *
 * bench/bench_h2d_disk.cu already measured pinned-vs-pageable H2D at a
 * 25 MiB chunk (4.16 vs 10.82 GiB/s). This one measures the EXACT shape
 * the parallel expert loader uses for one real IQ2_XS expert:
 * three DEQUANTIZED F32 parts of 48 MiB each (gate/up/down), i.e. 144 MiB
 * per expert, issued as three separate copies. It also checks that
 * host-side CPU work really overlaps an async pinned copy on a
 * non-default stream, and that a whole T=16 pinned pool (2.25 GiB of
 * locked host memory) can be allocated inside this box's 64 GB cgroup.
 *
 * Standalone diagnostic, not part of the engine. Build on the T4:
 *   nvcc -O2 -arch=sm_75 -std=c++14 bench/hy4_h2d_bench.cu \
 *        -o /tmp/hy4_h2d_bench
 * Run: /tmp/hy4_h2d_bench [iters] [part_mib] [pool_entries]
 */

#include <cuda_runtime.h>
#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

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

static volatile double g_sink = 0.0;

/* Busy host work standing in for a worker thread's IQ2_XS dequant. */
static void cpu_burn(double seconds) {
    double t0 = wall_sec();
    double x = 0.0;
    while (wall_sec() - t0 < seconds) {
        for (int i = 0; i < 4096; i++) x += (double)i * 1e-9;
        g_sink += x;
    }
}

static uint64_t cgroup_usage_bytes(void) {
    FILE *f = fopen("/sys/fs/cgroup/memory/memory.usage_in_bytes", "r");
    if (!f) return 0;
    unsigned long long v = 0;
    if (fscanf(f, "%llu", &v) != 1) v = 0;
    fclose(f);
    return (uint64_t)v;
}

int main(int argc, char **argv) {
    int iters = argc > 1 ? atoi(argv[1]) : 12;
    uint64_t part = (uint64_t)(argc > 2 ? atoi(argv[2]) : 48) << 20;
    int pool_entries = argc > 3 ? atoi(argv[3]) : 16;
    if (iters < 1 || part == 0 || pool_entries < 0) {
        fprintf(stderr, "usage: %s [iters] [part_mib] [pool_entries]\n", argv[0]);
        return 2;
    }
    const uint64_t per_expert = 3 * part;
    printf("hy4 H2D bench: iters=%d part=%.0f MiB x3 = %.0f MiB/expert\n",
           iters, (double)part / (1024.0 * 1024.0),
           (double)per_expert / (1024.0 * 1024.0));

    void *dev[3] = {NULL, NULL, NULL};
    void *pg[3]  = {NULL, NULL, NULL};
    void *pn[3]  = {NULL, NULL, NULL};
    cudaStream_t stream = NULL;
    for (int p = 0; p < 3; p++) {
        check(cudaMalloc(&dev[p], part), "cudaMalloc");
        pg[p] = malloc(part);
        if (!pg[p]) { fprintf(stderr, "pageable malloc failed\n"); return 1; }
        memset(pg[p], 0x5a, part);
        check(cudaMallocHost(&pn[p], part), "cudaMallocHost");
        memset(pn[p], 0x5a, part);
    }
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream create");

    const double total_gib = (double)per_expert * iters / (1024.0 * 1024.0 * 1024.0);

    /* Case A: pageable host buffers, three synchronous copies. */
    check(cudaMemcpy(dev[0], pg[0], part, cudaMemcpyHostToDevice), "warmup A");
    check(cudaDeviceSynchronize(), "sync warmup A");
    double t0 = wall_sec();
    for (int i = 0; i < iters; i++)
        for (int p = 0; p < 3; p++)
            check(cudaMemcpy(dev[p], pg[p], part, cudaMemcpyHostToDevice), "A pageable sync");
    check(cudaDeviceSynchronize(), "sync A");
    double a = wall_sec() - t0;
    printf("  A pageable + sync cudaMemcpy : %6.2f GiB/s  (%7.3fs)\n", total_gib / a, a);

    /* Case B: pinned host buffers, three async copies on the
     * dedicated upload stream, one stream sync per expert. */
    for (int p = 0; p < 3; p++)
        check(cudaMemcpyAsync(dev[p], pn[p], part, cudaMemcpyHostToDevice, stream), "warmup B");
    check(cudaStreamSynchronize(stream), "sync warmup B");
    t0 = wall_sec();
    for (int i = 0; i < iters; i++) {
        for (int p = 0; p < 3; p++)
            check(cudaMemcpyAsync(dev[p], pn[p], part, cudaMemcpyHostToDevice, stream), "B pinned async");
        check(cudaStreamSynchronize(stream), "sync B");
    }
    double b = wall_sec() - t0;
    printf("  B pinned + async (per-iter sync): %6.2f GiB/s  (%7.3fs)\n", total_gib / b, b);

    /* Case C: same copies, but 50 ms of host CPU work while the DMA is
     * in flight. If the copy is truly asynchronous from the CPU, wall
     * should be ~max(copy, 0.05s), not copy + 0.05s. */
    const double burn = 0.05;
    t0 = wall_sec();
    for (int i = 0; i < iters; i++) {
        for (int p = 0; p < 3; p++)
            check(cudaMemcpyAsync(dev[p], pn[p], part, cudaMemcpyHostToDevice, stream), "C pinned async");
        cpu_burn(burn);
        check(cudaStreamSynchronize(stream), "sync C");
    }
    double c = wall_sec() - t0;
    printf("  C pinned + async + %.0fms CPU burn: %6.2f GiB/s  (%7.3fs)\n",
           burn * 1000.0, total_gib / c, c);
    printf("  overlap verdict: B=%.3fs C=%.3fs serial-expect=%.3fs\n",
           b, c, b + burn * iters);

    /* Case D: allocate a FULL T-entry pinned pool (3 buffers each) to
     * confirm the host lock-memory budget inside the 64 GB cgroup. */
    uint64_t before = cgroup_usage_bytes();
    void **pool = (void **)calloc((size_t)pool_entries * 3, sizeof(void *));
    int allocated = 0;
    double p0 = wall_sec();
    for (int i = 0; i < pool_entries * 3; i++) {
        cudaError_t e = cudaMallocHost(&pool[i], part);
        if (e != cudaSuccess) {
            printf("  D pool allocation STOPPED at %d/%d buffers: %s\n",
                   i, pool_entries * 3, cudaGetErrorString(e));
            break;
        }
        memset(pool[i], i & 0xff, 4096); /* fault in at least one page each */
        allocated++;
    }
    double p1 = wall_sec() - p0;
    uint64_t after = cgroup_usage_bytes();
    printf("  D pinned pool: %d/%d buffers x %.0f MiB = %.2f GiB locked in %.3fs; "
           "cgroup usage %.2f -> %.2f GiB (limit 59.60 GiB)\n",
           allocated, pool_entries * 3, (double)part / (1024.0 * 1024.0),
           (double)allocated * part / (1024.0 * 1024.0 * 1024.0), p1,
           (double)before / (1024.0 * 1024.0 * 1024.0),
           (double)after / (1024.0 * 1024.0 * 1024.0));
    for (int i = 0; i < allocated; i++) cudaFreeHost(pool[i]);
    free(pool);

    for (int p = 0; p < 3; p++) {
        cudaFreeHost(pn[p]);
        free(pg[p]);
        cudaFree(dev[p]);
    }
    cudaStreamDestroy(stream);
    return 0;
}
