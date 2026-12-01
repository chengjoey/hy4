/* hy4_prefix_cache.c - automatic prefix index / LCP matching /
 * LRU eviction.
 *
 * Deliberately narrow:
 *  - Pure C, host RAM only. No CUDA type, no device pointer, no weight,
 *    no kernel, no dequant, no sampler, no accumulation-order change.
 *  - The only inference-adjacent calls are hy4_kv_snapshot_pos/bytes/free
 *    on OPAQUE snapshots. Snapshot bytes are never interpreted here.
 *  - A 64-bit rolling hash is ONLY a candidate filter. Exactness comes
 *    from an element-by-element id comparison before any hit is returned.
 *  - NO wall-clock / throughput / speedup measurement lives in this file.
 */

#include "hy4_prefix_cache.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define HY4_PC_BASIS 0xcbf29ce484222325ull
#define HY4_PC_PRIME 0x100000001b3ull

typedef struct {
    bool live;
    int32_t *ids;                 /* len ids, exact prefix */
    uint32_t len;
    uint64_t *phash;              /* len rolling hashes, phash[k-1] = hash(ids[0..k-1]) */
    hy4_kv_snapshot *snap;        /* OWNED by the cache */
    uint64_t use_seq;             /* LRU clock at last hit/insert */
    uint64_t seq;                 /* insertion order, deterministic tie-break */
} hy4_pc_entry;

struct hy4_prefix_cache {
    hy4_pc_entry *e;
    uint32_t cap_slots;           /* == max_entries */
    uint32_t max_entries;
    uint64_t cap_bytes;
    uint32_t entries;
    uint64_t bytes;
    uint64_t clock;
    uint64_t seq;
    uint64_t hits;
    uint64_t misses;
    uint64_t inserts;
    uint64_t replaced;
    uint64_t evicted;
    uint64_t rejected;
    uint32_t peak_entries;
    uint64_t peak_bytes;
};

/* FNV-1a-style rolling hash over the 4 little-endian bytes of one id.
 * Used ONLY to pre-filter candidates; equality is decided by memcmp. */
static uint64_t pc_hash_id(uint64_t h, int32_t id) {
    uint32_t u = (uint32_t)id;
    for (int b = 0; b < 4; b++) {
        h ^= (uint64_t)(uint8_t)(u & 0xffu);
        h *= HY4_PC_PRIME;
        u >>= 8;
    }
    return h;
}

static uint64_t *pc_prefix_hashes(const int32_t *ids, int n) {
    if (n < 1) return NULL;
    uint64_t *p = (uint64_t *)malloc((size_t)n * sizeof(*p));
    if (!p) return NULL;
    uint64_t h = HY4_PC_BASIS;
    for (int i = 0; i < n; i++) {
        h = pc_hash_id(h, ids[i]);
        p[i] = h;
    }
    return p;
}

hy4_prefix_cache *hy4_prefix_cache_create(uint32_t max_entries,
                                          uint64_t cap_bytes) {
    if (max_entries == 0 || cap_bytes == 0) return NULL;
    hy4_prefix_cache *c = (hy4_prefix_cache *)calloc(1, sizeof(*c));
    if (!c) return NULL;
    c->e = (hy4_pc_entry *)calloc((size_t)max_entries, sizeof(*c->e));
    if (!c->e) { free(c); return NULL; }
    c->cap_slots = max_entries;
    c->max_entries = max_entries;
    c->cap_bytes = cap_bytes;
    return c;
}

static void pc_clear_entry(hy4_prefix_cache *c, hy4_pc_entry *e) {
    if (!e->live) return;
    c->bytes -= hy4_kv_snapshot_bytes(e->snap);
    if (c->entries > 0) c->entries--;
    free(e->ids);
    free(e->phash);
    hy4_kv_snapshot_free(e->snap);
    memset(e, 0, sizeof(*e));
}

void hy4_prefix_cache_release(hy4_prefix_cache *c) {
    if (!c) return;
    for (uint32_t i = 0; i < c->cap_slots; i++) pc_clear_entry(c, &c->e[i]);
    free(c->e);
    free(c);
}

int hy4_prefix_cache_evict_lru(hy4_prefix_cache *c) {
    if (!c || c->entries == 0) return -1;
    hy4_pc_entry *victim = NULL;
    for (uint32_t i = 0; i < c->cap_slots; i++) {
        hy4_pc_entry *e = &c->e[i];
        if (!e->live) continue;
        if (!victim || e->use_seq < victim->use_seq ||
            (e->use_seq == victim->use_seq && e->seq < victim->seq))
            victim = e;
    }
    if (!victim) return -1;
    pc_clear_entry(c, victim);
    c->evicted++;
    return 0;
}

/* Fill one free slot and adopt `snap`. Caller has already validated I1/I2. */
static int pc_install(hy4_prefix_cache *c, hy4_pc_entry *e,
                      const int32_t *ids, uint32_t len,
                      hy4_kv_snapshot *snap) {
    int32_t *ic = (int32_t *)malloc((size_t)len * sizeof(*ic));
    uint64_t *ph = pc_prefix_hashes(ids, (int)len);
    if (!ic || !ph) { free(ic); free(ph); return -1; }
    memcpy(ic, ids, (size_t)len * sizeof(*ic));
    e->ids = ic;
    e->phash = ph;
    e->len = len;
    e->snap = snap;
    e->live = true;
    e->use_seq = ++c->clock;
    e->seq = ++c->seq;
    c->entries++;
    c->bytes += hy4_kv_snapshot_bytes(snap);
    if (c->entries > c->peak_entries) c->peak_entries = c->entries;
    if (c->bytes > c->peak_bytes) c->peak_bytes = c->bytes;
    return 0;
}

static void pc_enforce_caps(hy4_prefix_cache *c) {
    while (c->entries > c->max_entries || c->bytes > c->cap_bytes) {
        /* I2 guarantees one single entry always fits cap_bytes. */
        if (c->entries <= 1) break;
        if (hy4_prefix_cache_evict_lru(c) != 0) break;
    }
}

int hy4_prefix_cache_insert(hy4_prefix_cache *c, const int32_t *ids, int n,
                            hy4_kv_snapshot *snap) {
    if (!c || !ids || n < 1 || !snap) {
        if (c) c->rejected++;
        return -1;
    }
    uint32_t len = (uint32_t)n;
    /* I1: the snapshot MUST be captured at exactly this prefix. */
    if (hy4_kv_snapshot_pos(snap) != len) { c->rejected++; return -2; }
    /* I2: one oversized snapshot can never be admitted. */
    uint64_t b = hy4_kv_snapshot_bytes(snap);
    if (b > c->cap_bytes) { c->rejected++; return -3; }

    /* Re-inserting the same exact prefix REPLACES the old snapshot. */
    for (uint32_t i = 0; i < c->cap_slots; i++) {
        hy4_pc_entry *e = &c->e[i];
        if (!e->live || e->len != len) continue;
        if (memcmp(e->ids, ids, (size_t)len * sizeof(*ids)) != 0) continue;
        pc_clear_entry(c, e);
        if (pc_install(c, e, ids, len, snap) != 0) { c->rejected++; return -5; }
        c->replaced++;
        pc_enforce_caps(c);
        return 0;
    }

    int slot = -1;
    for (uint32_t i = 0; i < c->cap_slots; i++)
        if (!c->e[i].live) { slot = (int)i; break; }
    if (slot < 0) {
        if (hy4_prefix_cache_evict_lru(c) != 0) { c->rejected++; return -4; }
        for (uint32_t i = 0; i < c->cap_slots; i++)
            if (!c->e[i].live) { slot = (int)i; break; }
    }
    if (slot < 0) { c->rejected++; return -4; }
    if (pc_install(c, &c->e[slot], ids, len, snap) != 0) {
        c->rejected++;
        return -5;   /* ownership stays with the caller */
    }
    c->inserts++;
    pc_enforce_caps(c);
    return 0;
}

int hy4_prefix_cache_lookup(hy4_prefix_cache *c, const int32_t *ids, int n,
                            hy4_kv_snapshot **out) {
    if (out) *out = NULL;
    if (!c || !ids || n < 1) { if (c) c->misses++; return 0; }
    uint64_t *qh = pc_prefix_hashes(ids, n);
    if (!qh) { c->misses++; return 0; }

    int best = 0;
    hy4_pc_entry *best_e = NULL;
    for (uint32_t i = 0; i < c->cap_slots; i++) {
        hy4_pc_entry *e = &c->e[i];
        if (!e->live || !e->snap) continue;
        uint32_t k = e->len;
        if (k > (uint32_t)n) continue;              /* only COMPLETE prefixes */
        if (hy4_kv_snapshot_pos(e->snap) != k) continue;   /* I5 */
        if (e->phash[k - 1] != qh[k - 1]) continue;         /* candidate filter */
        /* I3: a hash collision must NEVER produce a hit. */
        if (memcmp(e->ids, ids, (size_t)k * sizeof(*ids)) != 0) continue;
        if ((int)k > best ||
            ((int)k == best && best_e && e->seq < best_e->seq)) {
            best = (int)k;
            best_e = e;
        }
    }
    free(qh);
    if (best == 0) { c->misses++; return 0; }
    c->hits++;
    best_e->use_seq = ++c->clock;
    if (out) *out = best_e->snap;
    return best;
}

void hy4_prefix_cache_stats(const hy4_prefix_cache *c,
                            hy4_prefix_cache_stats_t *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!c) return;
    out->entries = c->entries;
    out->bytes = c->bytes;
    out->max_entries = c->max_entries;
    out->cap_bytes = c->cap_bytes;
    out->hits = c->hits;
    out->misses = c->misses;
    out->inserts = c->inserts;
    out->replaced = c->replaced;
    out->evicted = c->evicted;
    out->rejected = c->rejected;
    out->peak_entries = c->peak_entries;
    out->peak_bytes = c->peak_bytes;
}

/* additive read-only visitor. Slot order is deterministic, which
 * gives I9 (byte-identical dumps for identical cache state). */
uint32_t hy4_prefix_cache_visit(const hy4_prefix_cache *c,
                                hy4_prefix_cache_visitor fn, void *ctx) {
    if (!c || !fn) return 0;
    uint32_t n = 0;
    for (uint32_t i = 0; i < c->cap_slots; i++) {
        const hy4_pc_entry *e = &c->e[i];
        if (!e->live) continue;
        fn(ctx, e->ids, e->len, e->snap);
        n++;
    }
    return n;
}

/* -------------------------------------------------------------------------
 * Model-free unit selftest (groups G2 / G3).
 * Uses hy4_kv_snapshot_stub() so NO GGUF/engine/GPU is needed.
 * ----------------------------------------------------------------------- */

static hy4_pc_entry *pc_find_exact(hy4_prefix_cache *c,
                                   const int32_t *ids, int n) {
    for (uint32_t i = 0; i < c->cap_slots; i++) {
        hy4_pc_entry *e = &c->e[i];
        if (e->live && e->len == (uint32_t)n &&
            memcmp(e->ids, ids, (size_t)n * sizeof(*ids)) == 0) return e;
    }
    return NULL;
}

int hy4_prefix_cache_unit_selftest(void) {
    int checks = 0, g2_fail = 0, g3_fail = 0;
#define CHK2(name, cond) do {                                               \
        bool _v = (cond); checks++; if (!_v) g2_fail++;                     \
        printf("=== ST19 UNIT group=G2 name=%s result=%s\n",               \
               (name), _v ? "PASS" : "FAIL");                               \
    } while (0)
#define CHK3(name, cond) do {                                               \
        bool _v = (cond); checks++; if (!_v) g3_fail++;                     \
        printf("=== ST19 UNIT group=G3 name=%s result=%s\n",               \
               (name), _v ? "PASS" : "FAIL");                               \
    } while (0)

    /* ---- G2: create, exact match, longest-prefix, collisions, I1/I2/I5 ---- */
    hy4_prefix_cache *bad1 = hy4_prefix_cache_create(0, 1000);
    hy4_prefix_cache *bad2 = hy4_prefix_cache_create(4, 0);
    CHK2("create_invalid", bad1 == NULL && bad2 == NULL);

    hy4_prefix_cache *c = hy4_prefix_cache_create(8, 100000);
    CHK2("create_ok", c != NULL);
    int32_t q0[4] = {5, 7, 9, 11};
    hy4_kv_snapshot *out = NULL;
    int k = hy4_prefix_cache_lookup(c, q0, 4, &out);
    CHK2("empty_cache_miss", k == 0 && out == NULL);

    int32_t A[4] = {5, 7, 9, 11};
    int32_t B[3] = {5, 7, 9};
    int32_t C[5] = {5, 7, 9, 11, 13};
    hy4_kv_snapshot *sa = hy4_kv_snapshot_stub(4, 1000);
    hy4_kv_snapshot *sb = hy4_kv_snapshot_stub(3, 500);
    hy4_kv_snapshot *sc = hy4_kv_snapshot_stub(5, 1500);
    int r1 = hy4_prefix_cache_insert(c, A, 4, sa);
    int r2 = hy4_prefix_cache_insert(c, B, 3, sb);
    int r3 = hy4_prefix_cache_insert(c, C, 5, sc);
    CHK2("insert_three_prefixes", r1 == 0 && r2 == 0 && r3 == 0);

    int32_t q1[6] = {5, 7, 9, 11, 13, 17};
    out = NULL; k = hy4_prefix_cache_lookup(c, q1, 6, &out);
    CHK2("lcp_longest_is_5", k == 5 && out == sc);
    out = NULL; k = hy4_prefix_cache_lookup(c, A, 4, &out);
    CHK2("lcp_query_len_4", k == 4 && out == sa);
    int32_t q2[4] = {5, 7, 9, 99};
    out = NULL; k = hy4_prefix_cache_lookup(c, q2, 4, &out);
    CHK2("lcp_falls_back_to_3", k == 3 && out == sb);
    int32_t q3[4] = {6, 7, 9, 11};
    out = NULL; k = hy4_prefix_cache_lookup(c, q3, 4, &out);
    CHK2("miss_first_id", k == 0 && out == NULL);
    out = NULL; k = hy4_prefix_cache_lookup(c, q1, 0, &out);
    CHK2("miss_empty_query", k == 0 && out == NULL);

    /* Forced hash collision: D has DIFFERENT ids but we overwrite its
     * stored prefix hash with the query's. Exact id compare must reject. */
    int32_t D[5] = {5, 7, 9, 11, 99};
    hy4_kv_snapshot *sd = hy4_kv_snapshot_stub(5, 100);
    int rd = hy4_prefix_cache_insert(c, D, 5, sd);
    CHK2("collision_entry_inserted", rd == 0);
    uint64_t *qh5 = pc_prefix_hashes(C, 5);
    hy4_pc_entry *de = pc_find_exact(c, D, 5);
    bool tampered = (qh5 && de);
    if (tampered) de->phash[4] = qh5[4];
    free(qh5);
    out = NULL; k = hy4_prefix_cache_lookup(c, C, 5, &out);
    CHK2("collision_no_false_hit", tampered && k == 5 && out == sc);

    /* A cache where the ONLY entry has a forged matching hash. */
    hy4_prefix_cache *c2 = hy4_prefix_cache_create(8, 100000);
    hy4_kv_snapshot *sd2 = hy4_kv_snapshot_stub(5, 100);
    int rd2 = hy4_prefix_cache_insert(c2, D, 5, sd2);
    uint64_t *qh5b = pc_prefix_hashes(C, 5);
    hy4_pc_entry *de2 = pc_find_exact(c2, D, 5);
    bool tampered2 = (qh5b && de2);
    if (tampered2) de2->phash[4] = qh5b[4];
    free(qh5b);
    out = NULL; k = hy4_prefix_cache_lookup(c2, C, 5, &out);
    CHK2("collision_only_entry_misses", rd2 == 0 && tampered2 &&
         k == 0 && out == NULL);
    hy4_prefix_cache_release(c2);

    /* I1: pos != len is rejected and ownership is NOT taken. */
    hy4_kv_snapshot *sp = hy4_kv_snapshot_stub(3, 100);
    int rp = hy4_prefix_cache_insert(c, A, 4, sp);
    CHK2("pos_mismatch_rejected", rp == -2);
    hy4_kv_snapshot_free(sp);

    /* I2: a snapshot larger than the whole budget is rejected. */
    hy4_prefix_cache *small = hy4_prefix_cache_create(8, 200);
    hy4_kv_snapshot *so = hy4_kv_snapshot_stub(3, 300);
    int ro = hy4_prefix_cache_insert(small, B, 3, so);
    CHK2("oversize_rejected", ro == -3);
    hy4_kv_snapshot_free(so);
    hy4_prefix_cache_release(small);

    /* I5: if a live entry's snapshot pos drifts from len, lookup skips it. */
    hy4_pc_entry *ae = pc_find_exact(c, A, 4);
    hy4_kv_snapshot *orig = ae ? ae->snap : NULL;
    hy4_kv_snapshot *wrong = hy4_kv_snapshot_stub(2, 1000);
    bool drift_ok = (ae && orig && wrong);
    if (drift_ok) ae->snap = wrong;
    out = NULL; k = hy4_prefix_cache_lookup(c, A, 4, &out);
    CHK2("pos_drift_skipped", drift_ok && k == 3 && out == sb);
    if (drift_ok) ae->snap = orig;
    hy4_kv_snapshot_free(wrong);

    /* Replace semantics: the same exact prefix adopts the NEW snapshot. */
    hy4_kv_snapshot *sa2 = hy4_kv_snapshot_stub(4, 1200);
    int rr = hy4_prefix_cache_insert(c, A, 4, sa2);
    out = NULL; k = hy4_prefix_cache_lookup(c, A, 4, &out);
    CHK2("replace_same_prefix", rr == 0 && k == 4 && out == sa2);
    hy4_prefix_cache_stats_t s0;
    hy4_prefix_cache_stats(c, &s0);
    CHK2("replace_counter", s0.replaced == 1 && s0.entries == 4);
    hy4_prefix_cache_release(c);

    /* ---- G3: LRU order, both caps, explicit eviction, counters ---- */
    hy4_prefix_cache *l = hy4_prefix_cache_create(2, 1000);
    int32_t E[2] = {5, 7};
    int32_t F[3] = {8, 8, 8};
    int32_t G[4] = {9, 9, 9, 9};
    hy4_kv_snapshot *se = hy4_kv_snapshot_stub(2, 400);
    hy4_kv_snapshot *sf = hy4_kv_snapshot_stub(3, 400);
    hy4_kv_snapshot *sg = hy4_kv_snapshot_stub(4, 300);
    CHK3("lru_initial_inserts",
         hy4_prefix_cache_insert(l, E, 2, se) == 0 &&
         hy4_prefix_cache_insert(l, F, 3, sf) == 0);
    out = NULL; k = hy4_prefix_cache_lookup(l, E, 2, &out);   /* refresh E */
    CHK3("lru_refresh_hit", k == 2 && out == se);
    CHK3("lru_third_insert", hy4_prefix_cache_insert(l, G, 4, sg) == 0);
    hy4_prefix_cache_stats_t s1;
    hy4_prefix_cache_stats(l, &s1);
    CHK3("lru_entries_cap", s1.entries == 2 && s1.evicted == 1 &&
         s1.bytes == 700 && s1.peak_entries == 2);
    out = NULL; k = hy4_prefix_cache_lookup(l, F, 3, &out);
    CHK3("lru_victim_is_F", k == 0 && out == NULL);
    out = NULL; k = hy4_prefix_cache_lookup(l, E, 2, &out);
    CHK3("lru_E_survives", k == 2 && out == se);
    out = NULL; k = hy4_prefix_cache_lookup(l, G, 4, &out);
    CHK3("lru_G_survives", k == 4 && out == sg);
    hy4_prefix_cache_release(l);

    /* byte cap: 400 + 400 > 500 forces an eviction even with 8 slots */
    hy4_prefix_cache *b = hy4_prefix_cache_create(8, 500);
    int32_t H[2] = {1, 2};
    int32_t I[2] = {3, 4};
    hy4_kv_snapshot *sh = hy4_kv_snapshot_stub(2, 400);
    hy4_kv_snapshot *si = hy4_kv_snapshot_stub(2, 400);
    CHK3("bytecap_inserts",
         hy4_prefix_cache_insert(b, H, 2, sh) == 0 &&
         hy4_prefix_cache_insert(b, I, 2, si) == 0);
    hy4_prefix_cache_stats_t s2;
    hy4_prefix_cache_stats(b, &s2);
    out = NULL; k = hy4_prefix_cache_lookup(b, H, 2, &out);
    int miss_h = k;
    out = NULL; k = hy4_prefix_cache_lookup(b, I, 2, &out);
    CHK3("bytecap_evicted_oldest", s2.entries == 1 && s2.bytes == 400 &&
         s2.evicted == 1 && miss_h == 0 && k == 2 && out == si);
    hy4_prefix_cache_release(b);

    /* explicit evict_lru + deterministic order */
    hy4_prefix_cache *x = hy4_prefix_cache_create(4, 1000);
    int32_t P[2] = {1, 1}, Q[2] = {2, 2};
    hy4_kv_snapshot *sp2 = hy4_kv_snapshot_stub(2, 100);
    hy4_kv_snapshot *sq = hy4_kv_snapshot_stub(2, 100);
    CHK3("explicit_inserts",
         hy4_prefix_cache_insert(x, P, 2, sp2) == 0 &&
         hy4_prefix_cache_insert(x, Q, 2, sq) == 0);
    int ev = hy4_prefix_cache_evict_lru(x);
    out = NULL; k = hy4_prefix_cache_lookup(x, P, 2, &out);
    int miss_p = k;
    out = NULL; k = hy4_prefix_cache_lookup(x, Q, 2, &out);
    hy4_prefix_cache_stats_t s3;
    hy4_prefix_cache_stats(x, &s3);
    CHK3("explicit_evicts_oldest", ev == 0 && miss_p == 0 && k == 2 &&
         out == sq && s3.evicted == 1 && s3.entries == 1);
    hy4_prefix_cache_release(x);

    bool ok = (g2_fail == 0 && g3_fail == 0);
    printf("=== ST19 UNIT G2=%s G3=%s checks=%d fail_g2=%d fail_g3=%d "
           "VERDICT_CODE=%s\n",
           g2_fail ? "FAIL" : "PASS", g3_fail ? "FAIL" : "PASS",
           checks, g2_fail, g3_fail, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
#undef CHK2
#undef CHK3
}
