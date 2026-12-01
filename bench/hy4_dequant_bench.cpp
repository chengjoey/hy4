/* Micro-benchmark: IQ2_XS host dequant throughput, single vs multi-thread.
 * Pure measurement tool, not part of the engine build. */
#include "hy4_dequant.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

using namespace std::chrono;

int main(int argc, char **argv) {
    const uint64_t n  = 6144ull * 2048;           /* one real expert part */
    const uint64_t nb = n / HY4_DEQUANT_QK_K;      /* number of IQ2_XS blocks */
    const size_t raw_bytes = (size_t)nb * HY4_DEQ_IQ2_XS_BLOCK_BYTES;
    int reps = argc >= 2 ? atoi(argv[2]) : 8;

    std::vector<uint8_t> raw(raw_bytes);
    for (size_t i = 0; i < raw_bytes; i++) raw[i] = (uint8_t)(i * 131u + 7u);
    std::vector<float> ref(n), out(n);

    auto t0 = steady_clock::now();
    for (int r = 0; r < reps; r++) hy4_dequant_row_iq2_xs(raw.data(), ref.data(), n);
    auto t1 = steady_clock::now();
    double base_ms = duration<double, std::milli>(t1 - t0).count() / reps;
    printf("tensor: %llu elements, %zu bytes on disk -> %.1f MiB F32\n",
           (unsigned long long)n, raw_bytes, (double)n * 4 / 1048576.0);
    printf("T= 1  %8.2f ms/part   (baseline %.1f M elem/s)\n",
           base_ms, (double)n / (base_ms * 1000.0));

    for (int T : {2, 4, 8, 16, 24}) {
        memset(out.data(), 0, n * sizeof(float));
        auto ta = steady_clock::now();
        for (int r = 0; r < reps; r++) {
            std::vector<std::thread> th;
            th.reserve(T);
            for (int k = 0; k < T; k++) {
                uint64_t b0 = nb * (uint64_t)k / T;
                uint64_t b1 = nb * (uint64_t)(k + 1) / T;
                th.emplace_back([&, b0, b1] {
                    hy4_dequant_row_iq2_xs(raw.data() + b0 * HY4_DEQ_IQ2_XS_BLOCK_BYTES,
                                           out.data() + b0 * HY4_DEQUANT_QK_K,
                                           (b1 - b0) * HY4_DEQUANT_QK_K);
                });
            }
            for (auto &x : th) x.join();
        }
        auto tb = steady_clock::now();
        double ms = duration<double, std::milli>(tb - ta).count() / reps;
        int exact = memcmp(ref.data(), out.data(), n * sizeof(float)) == 0;
        printf("T=%2d  %8.2f ms/part   speedup %5.2fx   bit-exact=%s\n",
               T, ms, base_ms / ms, exact ? "yes" : "NO");
    }
    return 0;
}
