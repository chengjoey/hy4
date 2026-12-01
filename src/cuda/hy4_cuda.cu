/* hy4_cuda.cu - CUDA backend implementing hy4_gpu.h.
 *
 * STATUS (the initial scaffold): only the generic tensor
 * lifetime functions (alloc/free/view/read/write/copy, device init,
 * command stream begin/end) are implemented here, as a toolchain smoke
 * test for the target T4 box (docs/HARDWARE.md: CUDA 12.2, driver 535,
 * compute capability 7.5). NONE of the Hy4-specific math kernels
 * declared in hy4_gpu.h (MLA attention, gated MLA, learnable sink, DSA
 * indexer, hyper-connections, MoE router/FFN, expert streaming) are
 * implemented yet - calling any of them will link-fail until the CUDA parity harness
 * lands. Do not add a fake/no-op body for those; an unresolved symbol at
 * link time is a correct and desired failure mode for "not implemented
 * yet", matching ds4's own discipline of not shipping silently-wrong
 * kernels. */

#include "hy4_gpu.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>

struct hy4_gpu_tensor {
    void    *dev_ptr;
    uint64_t bytes;
};

static const void *g_model_map = NULL;
static uint64_t     g_model_size = 0;
static bool         g_gpu_ready = false;

#define HY4_CUDA_CHECK(call) \
    do { \
        cudaError_t _err = (call); \
        if (_err != cudaSuccess) { \
            fprintf(stderr, "hy4: CUDA error at %s:%d: %s\n", \
                    __FILE__, __LINE__, cudaGetErrorString(_err)); \
            return -1; \
        } \
    } while (0)

extern "C" int hy4_gpu_init(void) {
    int device_count = 0;
    cudaError_t err = cudaGetDeviceCount(&device_count);
    if (err != cudaSuccess || device_count < 1) {
        fprintf(stderr, "hy4: no CUDA device found (%s)\n",
                err == cudaSuccess ? "count==0" : cudaGetErrorString(err));
        return -1;
    }
    HY4_CUDA_CHECK(cudaSetDevice(0));

    cudaDeviceProp prop;
    HY4_CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    fprintf(stderr, "hy4: CUDA device 0: %s (compute %d.%d, %.1f GiB)\n",
            prop.name, prop.major, prop.minor,
            (double)prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));

    g_gpu_ready = true;
    return 0;
}

extern "C" void hy4_gpu_cleanup(void) {
    if (!g_gpu_ready) return;
    cudaDeviceSynchronize();
    g_gpu_ready = false;
}

extern "C" hy4_gpu_tensor *hy4_gpu_tensor_alloc(uint64_t bytes) {
    if (bytes == 0) return NULL;
    hy4_gpu_tensor *t = (hy4_gpu_tensor *)malloc(sizeof(hy4_gpu_tensor));
    if (!t) return NULL;
    t->dev_ptr = NULL;
    t->bytes = bytes;
    if (cudaMalloc(&t->dev_ptr, (size_t)bytes) != cudaSuccess) {
        free(t);
        return NULL;
    }
    return t;
}

extern "C" hy4_gpu_tensor *hy4_gpu_tensor_view(const hy4_gpu_tensor *base, uint64_t offset, uint64_t bytes) {
    if (!base || offset + bytes > base->bytes) return NULL;
    hy4_gpu_tensor *t = (hy4_gpu_tensor *)malloc(sizeof(hy4_gpu_tensor));
    if (!t) return NULL;
    t->dev_ptr = (char *)base->dev_ptr + offset;
    t->bytes = bytes;
    return t;
}

extern "C" void hy4_gpu_tensor_free(hy4_gpu_tensor *tensor) {
    if (!tensor) return;
    /* Views share dev_ptr with their base and must not free device memory;
     * callers are responsible for not double-freeing a view's base. This
     * mirrors ds4_gpu_tensor_free's ownership model - revisit if a tracked
     * "owns_memory" flag turns out to be needed once real kernels exist. */
    free(tensor);
}

extern "C" uint64_t hy4_gpu_tensor_bytes(const hy4_gpu_tensor *tensor) {
    return tensor ? tensor->bytes : 0;
}

extern "C" void *hy4_gpu_tensor_dev_ptr(const hy4_gpu_tensor *tensor) {
    /* Works for ANY hy4_gpu_tensor regardless of which .cu file
     * allocated it (see hy4_gpu.h's comment on this function) - this
     * struct's {dev_ptr, bytes} layout is identical in hy4_cuda_stream.cu. */
    return tensor ? tensor->dev_ptr : NULL;
}

extern "C" int hy4_gpu_tensor_write(hy4_gpu_tensor *tensor, uint64_t offset, const void *data, uint64_t bytes) {
    if (!tensor || offset + bytes > tensor->bytes) return -1;
    HY4_CUDA_CHECK(cudaMemcpy((char *)tensor->dev_ptr + offset, data, (size_t)bytes, cudaMemcpyHostToDevice));
    return 0;
}

extern "C" int hy4_gpu_tensor_read(const hy4_gpu_tensor *tensor, uint64_t offset, void *data, uint64_t bytes) {
    if (!tensor || offset + bytes > tensor->bytes) return -1;
    HY4_CUDA_CHECK(cudaMemcpy(data, (const char *)tensor->dev_ptr + offset, (size_t)bytes, cudaMemcpyDeviceToHost));
    return 0;
}

extern "C" int hy4_gpu_tensor_copy(hy4_gpu_tensor *dst, uint64_t dst_offset,
                                   const hy4_gpu_tensor *src, uint64_t src_offset,
                                   uint64_t bytes) {
    if (!dst || !src || dst_offset + bytes > dst->bytes || src_offset + bytes > src->bytes) return -1;
    HY4_CUDA_CHECK(cudaMemcpy((char *)dst->dev_ptr + dst_offset,
                              (const char *)src->dev_ptr + src_offset,
                              (size_t)bytes, cudaMemcpyDeviceToDevice));
    return 0;
}

extern "C" int hy4_gpu_begin_commands(void) {
    return g_gpu_ready ? 0 : -1;
}

extern "C" int hy4_gpu_end_commands(void) {
    return 0;
}

extern "C" int hy4_gpu_synchronize(void) {
    HY4_CUDA_CHECK(cudaDeviceSynchronize());
    return 0;
}

extern "C" int hy4_gpu_set_model_map(const void *model_map, uint64_t model_size) {
    g_model_map = model_map;
    g_model_size = model_size;
    return 0;
}

extern "C" uint64_t hy4_gpu_recommended_working_set_size(void) {
    size_t free_bytes = 0, total_bytes = 0;
    if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) return 0;
    return (uint64_t)free_bytes;
}
