#ifndef HY4_PREFIX_CACHE_H
#define HY4_PREFIX_CACHE_H

/* automatic prefix index / LCP matching / LRU eviction.
 *
 * Pure C, host-side, model-free. The cache OWNS every hy4_kv_snapshot
 * inserted into it. There is NO performance
 * claim here: this is an index with a bit-exactness contract.
 */

#include <stdint.h>
#include <stdbool.h>
#include "hy4.h"          /* hy4_kv_snapshot */

#ifdef __cplusplus
extern "C" {
#endif

typedef struct hy4_prefix_cache hy4_prefix_cache;

typedef struct {
    uint32_t entries;             /* live entries */
    uint64_t bytes;               /* sum of snapshot bytes of live entries */
    uint32_t max_entries;
    uint64_t cap_bytes;
    uint64_t hits;
    uint64_t misses;
    uint64_t inserts;
    uint64_t replaced;
    uint64_t evicted;
    uint64_t rejected;
    uint32_t peak_entries;
    uint64_t peak_bytes;
} hy4_prefix_cache_stats_t;

/* Both caps must be >= 1, otherwise creation fails (NULL). */
hy4_prefix_cache *hy4_prefix_cache_create(uint32_t max_entries,
                                          uint64_t cap_bytes);

/* Frees every owned snapshot exactly once. */
void hy4_prefix_cache_release(hy4_prefix_cache *c);

/* Register the EXACT prefix ids[0..n) that `snap` was captured at.
 * On success (0) the cache TAKES OWNERSHIP of `snap`. On any negative
 * return ownership stays with the caller and `snap` must be freed by
 * the caller. -2 = snapshot.pos != n (I1), -3 = snapshot larger than
 * cap_bytes (I2), -1/-4/-5 = bad argument / no slot / OOM. */
int  hy4_prefix_cache_insert(hy4_prefix_cache *c, const int32_t *ids,
                             int n, hy4_kv_snapshot *snap);

/* Returns the length k of the LONGEST live entry that is a COMPLETE
 * prefix of ids[0..n), or 0 on miss. *out is a BORROWED snapshot
 * (still owned by the cache). Hash equality is only a candidate
 * filter; the first k ids are always compared element-by-element
 * before a hit is reported, and snap.pos must equal k. */
int  hy4_prefix_cache_lookup(hy4_prefix_cache *c, const int32_t *ids,
                             int n, hy4_kv_snapshot **out);

/* Explicitly evict the least-recently-used entry. Returns 0 on success. */
int  hy4_prefix_cache_evict_lru(hy4_prefix_cache *c);

void hy4_prefix_cache_stats(const hy4_prefix_cache *c,
                            hy4_prefix_cache_stats_t *out);

/* ADDITIVE read-only iteration over LIVE entries, in slot order.
 * `ids` and `snap` are BORROWED and remain owned by the cache; the
 * callback MUST NOT free or retain them. Returns the number of entries
 * visited. This does NOT change ownership, LRU or caps. */
typedef void (*hy4_prefix_cache_visitor)(void *ctx, const int32_t *ids,
                                         uint32_t n,
                                         const hy4_kv_snapshot *snap);
uint32_t hy4_prefix_cache_visit(const hy4_prefix_cache *c,
                                hy4_prefix_cache_visitor fn, void *ctx);

/* Model-free index/eviction unit tests (G2/G3). Requires NO GGUF,
 * NO engine, NO CUDA. Returns 0 only if every check passes. */
int  hy4_prefix_cache_unit_selftest(void);

#ifdef __cplusplus
}
#endif

#endif /* HY4_PREFIX_CACHE_H */
