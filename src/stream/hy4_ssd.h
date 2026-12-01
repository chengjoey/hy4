#ifndef HY4_SSD_H
#define HY4_SSD_H

#include <stdbool.h>
#include <stdint.h>

/* SSD/RAM routed-expert streaming budget math.
 *
 * Ported from ds4_ssd.c/.h (see docs/ARCHITECTURE.md S2 "what ds4 already
 * has"). This file is pure arithmetic: it decides how many of Hy4's 256
 * routed experts per MoE layer can be cached in a bounded RAM/VRAM
 * budget, given the measured per-expert byte size. It does not perform
 * any I/O itself - see hy4_gpu.h's hy4_gpu_stream_expert_table family for
 * the actual async load/cache machinery this budget feeds into. */

typedef struct {
    void *ptr;
    uint64_t bytes;
} hy4_ssd_memory_lock;

typedef struct {
    uint64_t model_target_bytes;
    uint64_t cache_bytes;
    uint64_t effective_cache_bytes;
    uint32_t cache_experts;
} hy4_ssd_cache_plan;

bool hy4_parse_gib_arg(const char *s, uint64_t *bytes);
bool hy4_parse_streaming_cache_experts_arg(const char *s,
                                           uint32_t   *experts,
                                           uint64_t   *bytes);

uint32_t hy4_ssd_cache_experts_for_byte_budget(uint64_t bytes,
                                               uint64_t per_expert_bytes);
bool hy4_ssd_auto_cache_plan(uint64_t             recommended_bytes,
                             uint32_t             default_percent,
                             uint64_t             model_limit_bytes,
                             uint64_t             non_routed_bytes,
                             uint64_t             per_expert_bytes,
                             uint64_t             max_model_experts,
                             hy4_ssd_cache_plan  *out);

bool hy4_ssd_memory_lock_acquire(hy4_ssd_memory_lock *lock,
                                 uint64_t             bytes);
void hy4_ssd_memory_lock_release(hy4_ssd_memory_lock *lock);

#endif
