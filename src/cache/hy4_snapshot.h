#ifndef HY4_SNAPSHOT_H
#define HY4_SNAPSHOT_H

/* INTERNAL shared header - NOT part of the public hy4.h boundary.
 *
 * struct hy4_kv_snapshot was moved here VERBATIM from hy4_engine.c:195-202
 * so the on-disk snapshot serializer can allocate and own a snapshot without
 * exposing any tensor or session internals to CLI/server code. hy4.h still
 * forward-declares ONLY the type name. This is a zero-semantic-change
 * refactor; the snapshot codec requires the KV-reuse
 * regressions the falsifiable evidence that nothing changed.
 */
#include <stdint.h>
#include "hy4.h"

struct hy4_kv_snapshot {
    uint64_t kv_bytes;
    uint64_t bytes;                 /* kv_bytes + logits */
    uint32_t pos;
    uint32_t n_logits;
    uint8_t *kv;
    float *logits;
};

/* Implemented in hy4_engine.c, where hy4_engine / hy4_cpu_model internals
 * are visible. FNV-1a 64 over stable model-identity fields; used ONLY as
 * a cross-model restore guard, never as a cryptographic check. */
uint64_t hy4_engine_snapshot_fingerprint(hy4_engine *e);

/* 0 = CPU, 1 = CUDA. Derived from the ACTUAL engine (e->use_cuda), never
 * from an env string or an argv value. */
int hy4_engine_snapshot_backend_id(hy4_engine *e);

#endif /* HY4_SNAPSHOT_H */
