/* tests/test_dequant.c - one-off verification harness for
 * hy4_dequant.h, NOT part of the shipped engine. Dequantizes the first
 * N elements of a named tensor from a real GGUF file and prints them as
 * plain floats, one per line, so a companion Python script (using
 * gguf-py's own independent dequantize() implementation) can diff
 * against them. This is how hy4_dequant.h's five quant-type implementations
 * were checked against ground truth before trusting them in
 * hy4_cpu_model_load.
 *
 * Usage: test_dequant FILE.gguf TENSOR_NAME N_ELEMENTS */

#include "hy4_gguf.h"
#include "hy4_dequant.h"

#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv) {
    if (argc != 4) {
        fprintf(stderr, "usage: %s FILE.gguf TENSOR_NAME N_ELEMENTS\n", argv[0]);
        return 2;
    }
    const char *path = argv[1];
    const char *tensor_name = argv[2];
    uint64_t n = (uint64_t)strtoull(argv[3], NULL, 10);

    hy4_gguf_file f;
    hy4_gguf_open(&f, path);

    const hy4_gguf_tensor *t = hy4_gguf_find_tensor(&f, tensor_name);
    if (!t) {
        fprintf(stderr, "tensor not found: %s\n", tensor_name);
        return 1;
    }
    fprintf(stderr, "tensor %s: type=%u elements=%llu bytes=%llu shard=%u\n",
            tensor_name, t->type, (unsigned long long)t->elements, (unsigned long long)t->bytes, t->shard);

    if (!hy4_dequant_supported(t->type)) {
        fprintf(stderr, "unsupported type %u\n", t->type);
        return 1;
    }
    if (n > t->elements) n = t->elements;

    /* Dequantize the WHOLE tensor only if it is small; for a huge
     * routed-expert tensor (e.g. 6144*2048*256 ~ 3.1 billion elements,
     * ~12 GiB as F32) that would OOM this tiny verification tool for
     * no reason - every super-block-quantized type here (Q2_K/Q5_K/
     * Q6_K/IQ2_XS) is block-independent, so dequantizing just the first
     * HY4_DEQUANT_QK_K-aligned-up(n) elements produces IDENTICAL
     * results to dequantizing the whole tensor and truncating,
     * confirmed by this file's own hy4_dequant_row_* loops (each
     * iteration only touches its own block's bytes). Q8_0 blocks are
     * 32 elements; the _K/IQ2 types are 256 - round up to 256 to cover
     * every case safely. */
    uint64_t dequant_n = ((n + 255) / 256) * 256;
    if (dequant_n > t->elements) dequant_n = t->elements;
    if (dequant_n < n) dequant_n = n;

    float *partial = malloc((size_t)dequant_n * sizeof(float));
    if (!partial) { fprintf(stderr, "oom\n"); return 1; }

    /* hy4_dequant_tensor's public contract dequantizes t->elements, so
     * synthesize a temporary tensor view with a truncated element count
     * for this verification tool only (NOT a general-purpose partial-
     * dequant API - hy4_cpu_model_load always wants the whole tensor). */
    hy4_gguf_tensor t_partial = *t;
    t_partial.elements = dequant_n;
    if (hy4_dequant_tensor(&f, &t_partial, partial) != 0) {
        fprintf(stderr, "dequant failed\n");
        return 1;
    }

    for (uint64_t i = 0; i < n; i++) {
        printf("%.9g\n", (double)partial[i]);
    }

    free(partial);
    hy4_gguf_close(&f);
    return 0;
}
