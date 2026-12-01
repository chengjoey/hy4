#ifndef HY4_SNAPSHOT_CACHE_H
#define HY4_SNAPSHOT_CACHE_H

/* resident prefix-cache persistence across OS-process restarts.
 *
 * Opt-in capability, DEFAULT OFF. Pure C, NO CUDA headers, NO shell,
 * NO temp file, NO mkdir, NO request-derived path, NO network.
 *
 * An on-disk KV snapshot file CANNOT represent a prefix-cache entry: st23_encode()
 * requires n_ids > snap->pos, while the cache invariant is
 * snap->pos == len(ids). This module therefore defines its OWN
 * self-describing bundle ("HY4PCAC1") and does NOT touch the on-disk KV snapshot
 * wire format, codec or selftest.
 *
 * The ONLY file path is getenv("HY4_PREFIX_CACHE_DIR") + a FIXED basename.
 * Reads happen at --serve startup, writes at shutdown; request handling
 * performs ZERO filesystem calls. With the env unset, --serve is
 * behaviourally unchanged (I8). NO performance claim.
 */
#include <stddef.h>
#include <stdint.h>
#include "hy4.h"
#include "hy4_prefix_cache.h"

#ifdef __cplusplus
extern "C" {
#endif

#define HY4_PREFIX_CACHE_ENV_DIR  "HY4_PREFIX_CACHE_DIR"
#define HY4_PREFIX_CACHE_ENV_DIR_LEGACY "HY4_ST24_CACHE_DIR"
#define HY4_PREFIX_CACHE_BASENAME "hy4-prefix-cache.hy4pc"

/* Identity of the LIVE engine. fingerprint/backend_id MUST come from
 * hy4_engine_snapshot_fingerprint() / _backend_id(), never from argv/env. */
typedef struct {
    uint64_t fingerprint;
    uint32_t n_vocab, n_layer, ctx_size;
    int backend_id;
} hy4_sc_identity;

/* Model-free codec + corruption contract selftest. Opens NO model, writes
 * NO file, prints `=== ST24 UNIT checks=N pass=N verdict=PASS|FAIL`.
 * Returns 0 only if every check passes. */
int hy4_snapshot_cache_selftest(void);

/* Dump ALL live cache entries into <dir>/<HY4_PREFIX_CACHE_BASENAME>. `dir` MUST
 * already be a directory; it is NEVER created. Encode is a whole-buffer
 * in-memory operation FIRST, so an invalid entry rejects the whole write
 * and NO partial bundle is produced. Returns 0 on success; on failure a
 * named reason is written into `reason`. out_entries/out_bytes are always
 * set (0 on failure). */
int hy4_snapshot_cache_dump(hy4_prefix_cache *cache, const char *dir,
                            const hy4_sc_identity *id,
                            uint32_t *out_entries, uint64_t *out_bytes,
                            char *reason, size_t reason_len);

/* Read <dir>/<HY4_PREFIX_CACHE_BASENAME>, validate EVERY field, then insert each
 * entry as a NEW independently-owned snapshot via the EXISTING
 * hy4_prefix_cache_insert(). A missing file is NOT an error: it is a
 * named `open_failed` reason with restored=0 (cold start).
 * out_entries = entries declared in the bundle, out_restored = entries
 * actually inserted, out_rejected = entries refused. Returns 0 only when
 * the whole bundle validated AND out_rejected == 0. */
int hy4_snapshot_cache_restore(hy4_prefix_cache *cache, const char *dir,
                               const hy4_sc_identity *id,
                               uint32_t *out_entries,
                               uint32_t *out_restored,
                               uint32_t *out_rejected,
                               char *reason, size_t reason_len);

#ifdef __cplusplus
}
#endif

#endif /* HY4_SNAPSHOT_CACHE_H */
