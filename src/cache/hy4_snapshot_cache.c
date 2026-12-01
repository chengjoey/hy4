/* hy4_snapshot_cache.c - resident prefix-cache persistence.
 *
 *
 * Pure C, NO CUDA headers, NO shell, NO temp file, NO mkdir, NO mmap,
 * NO request-derived path, NO symlink following. The codec is a pure
 * in-memory encode/parse pair so EVERY corruption branch is falsifiable
 * in a model-free selftest that opens no GGUF and writes no file.
 *
 * This is a NEW bundle format ("HY4PCAC1"), NOT the on-disk KV snapshot wire format:
 * a cache entry has snap->pos == len(ids), while st23_encode() requires
 * n_ids > snap->pos. Nothing in hy4_snapshot_io.c is modified here.
 */
#include "hy4_snapshot_cache.h"
#include "hy4_snapshot.h"

#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#define SC_MAGIC            "HY4PCAC1"
#define SC_VERSION          1u
#define SC_HEADER_SIZE      96u
#define SC_MAX_ENTRIES      64u
#define SC_MAX_IDS          1024u
#define SC_MAX_ENTRY_BYTES  (64ull * 1024ull * 1024ull)
#define SC_MAX_FILE_BYTES   (256ull * 1024ull * 1024ull)
#define SC_FNV_OFF          0xcbf29ce484222325ull
#define SC_FNV_PRIME        0x100000001b3ull

/* Header offsets (all little-endian). */
#define H_MAGIC        0
#define H_VERSION      8
#define H_HEADER_SIZE  12
#define H_FLAGS        16
#define H_BACKEND      20
#define H_N_ENTRIES    24
#define H_N_VOCAB      28
#define H_N_LAYER      32
#define H_CTX          36
#define H_FINGERPRINT  40
#define H_BODY_BYTES   48
#define H_FILE_BYTES   56
#define H_BODY_CRC     64
#define H_HEADER_CRC   72
#define H_RESERVED     80
#define H_CRC_LEN      72u   /* header_crc covers header[0..72) */

typedef struct {
    uint32_t version, header_size, flags, backend_id;
    uint32_t n_entries, n_vocab, n_layer, ctx_size;
    uint64_t fingerprint, body_bytes, file_bytes;
    uint64_t body_crc, header_crc;
} sc_header;

typedef struct {
    int32_t *ids;
    uint32_t n_ids, n_logits, pos;
    uint64_t kv_bytes;
    uint8_t *kv;
    float *logits;
} sc_entry;

static void put32(uint8_t *p, uint32_t v) {
    for (int i = 0; i < 4; i++) p[i] = (uint8_t)(v >> (8 * i));
}
static void put64(uint8_t *p, uint64_t v) {
    for (int i = 0; i < 8; i++) p[i] = (uint8_t)(v >> (8 * i));
}
static uint32_t get32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static uint64_t get64(const uint8_t *p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; i++) v |= (uint64_t)p[i] << (8 * i);
    return v;
}
static uint64_t fnv_add(uint64_t h, const void *p, size_t n) {
    const uint8_t *b = (const uint8_t *)p;
    for (size_t i = 0; i < n; i++) { h ^= b[i]; h *= SC_FNV_PRIME; }
    return h;
}
static int reason(char *err, size_t errlen, const char *r) {
    if (err && errlen) snprintf(err, errlen, "%s", r);
    return -1;
}

/* Recompute both CRCs in the CORRECT order (body_crc at 64 lies INSIDE
 * header_crc's [0,72) coverage, so it must be written first). Used only
 * by the selftest to isolate semantic rejection branches. */
static void sc_rechecksum(uint8_t *b, size_t len) {
    const uint8_t *body = b + SC_HEADER_SIZE;
    uint64_t body_bytes = get64(b + H_BODY_BYTES);
    if (body_bytes > len - SC_HEADER_SIZE) body_bytes = len - SC_HEADER_SIZE;
    put64(b + H_BODY_CRC, fnv_add(SC_FNV_OFF, body, (size_t)body_bytes));
    put64(b + H_HEADER_CRC, fnv_add(SC_FNV_OFF, b, H_CRC_LEN));
}

static sc_header sc_parse_header(const uint8_t *b) {
    sc_header h;
    memset(&h, 0, sizeof(h));
    h.version      = get32(b + H_VERSION);
    h.header_size  = get32(b + H_HEADER_SIZE);
    h.flags        = get32(b + H_FLAGS);
    h.backend_id   = get32(b + H_BACKEND);
    h.n_entries    = get32(b + H_N_ENTRIES);
    h.n_vocab      = get32(b + H_N_VOCAB);
    h.n_layer      = get32(b + H_N_LAYER);
    h.ctx_size     = get32(b + H_CTX);
    h.fingerprint  = get64(b + H_FINGERPRINT);
    h.body_bytes   = get64(b + H_BODY_BYTES);
    h.file_bytes   = get64(b + H_FILE_BYTES);
    h.body_crc     = get64(b + H_BODY_CRC);
    h.header_crc   = get64(b + H_HEADER_CRC);
    return h;
}

/* Validate header-level fields. `id` may be NULL (codec-only selftest). */
static int sc_validate(const uint8_t *b, size_t len, const hy4_sc_identity *id,
                       sc_header *out_h, char *err, size_t errlen) {
    if (!b || len < SC_HEADER_SIZE)
        return reason(err, errlen, "size_mismatch");
    if (memcmp(b + H_MAGIC, SC_MAGIC, 8) != 0)
        return reason(err, errlen, "bad_magic");
    sc_header h = sc_parse_header(b);
    if (h.version != SC_VERSION) return reason(err, errlen, "bad_version");
    if (h.header_size != SC_HEADER_SIZE)
        return reason(err, errlen, "bad_header_size");
    if (h.flags != 0) return reason(err, errlen, "bad_flags");
    for (uint32_t i = 0; i < SC_HEADER_SIZE - H_RESERVED; i++)
        if (b[H_RESERVED + i] != 0) return reason(err, errlen, "bad_limits");
    if (h.header_crc != fnv_add(SC_FNV_OFF, b, H_CRC_LEN))
        return reason(err, errlen, "header_crc");
    if (h.n_entries > SC_MAX_ENTRIES) return reason(err, errlen, "entry_count");
    if (h.body_bytes > SC_MAX_FILE_BYTES - SC_HEADER_SIZE)
        return reason(err, errlen, "bad_limits");
    if (h.file_bytes != len || h.body_bytes != len - SC_HEADER_SIZE)
        return reason(err, errlen, "size_mismatch");
    if (h.n_vocab == 0 || h.n_layer == 0 || h.ctx_size == 0)
        return reason(err, errlen, "bad_limits");
    if (h.backend_id > 1) return reason(err, errlen, "bad_limits");
    const uint8_t *body = b + SC_HEADER_SIZE;
    if (h.body_crc != fnv_add(SC_FNV_OFF, body, (size_t)h.body_bytes))
        return reason(err, errlen, "payload_crc");
    if (id) {
        if (h.fingerprint != id->fingerprint || h.n_vocab != id->n_vocab ||
            h.n_layer != id->n_layer || h.ctx_size != id->ctx_size)
            return reason(err, errlen, "model_mismatch");
        if ((int)h.backend_id != id->backend_id)
            return reason(err, errlen, "backend_mismatch");
    }
    if (out_h) *out_h = h;
    return 0;
}

static void sc_entries_free(sc_entry *v, uint32_t n) {
    if (!v) return;
    for (uint32_t i = 0; i < n; i++) {
        free(v[i].ids); free(v[i].kv); free(v[i].logits);
    }
    free(v);
}

/* Decode ALL entries into independently-owned memory. Nothing is inserted
 * into any cache until the WHOLE bundle has validated. */
static int sc_decode(const uint8_t *b, size_t len, const hy4_sc_identity *id,
                     sc_entry **out_v, uint32_t *out_n,
                     char *err, size_t errlen) {
    if (out_v) *out_v = NULL;
    if (out_n) *out_n = 0;
    sc_header h;
    if (sc_validate(b, len, id, &h, err, errlen) != 0) return -1;
    sc_entry *v = h.n_entries
        ? (sc_entry *)calloc(h.n_entries, sizeof(*v)) : NULL;
    if (h.n_entries && !v) return reason(err, errlen, "oom");
    size_t off = SC_HEADER_SIZE;
    for (uint32_t e = 0; e < h.n_entries; e++) {
        if (off + 24u > len) { sc_entries_free(v, h.n_entries); return reason(err, errlen, "size_mismatch"); }
        uint32_t n_ids    = get32(b + off);
        uint32_t n_logits = get32(b + off + 4);
        uint64_t kv_bytes = get64(b + off + 8);
        uint64_t pos      = get64(b + off + 16);
        off += 24;
        if (n_ids == 0 || n_ids > SC_MAX_IDS || pos != n_ids ||
            n_logits == 0 || n_logits > h.n_vocab ||
            kv_bytes > SC_MAX_ENTRY_BYTES ||
            kv_bytes > SC_MAX_FILE_BYTES) {
            sc_entries_free(v, h.n_entries); return reason(err, errlen, "bad_limits");
        }
        uint64_t need = (uint64_t)n_ids * 4u + kv_bytes +
                        (uint64_t)n_logits * 4u;
        if (need > len - off) {
            sc_entries_free(v, h.n_entries); return reason(err, errlen, "size_mismatch");
        }
        v[e].ids = (int32_t *)malloc((size_t)n_ids * 4u);
        if (kv_bytes) v[e].kv = (uint8_t *)malloc((size_t)kv_bytes);
        v[e].logits = (float *)malloc((size_t)n_logits * 4u);
        if (!v[e].ids || (!v[e].kv && kv_bytes) || !v[e].logits) {
            sc_entries_free(v, h.n_entries); return reason(err, errlen, "oom");
        }
        memcpy(v[e].ids, b + off, (size_t)n_ids * 4u);
        for (uint32_t i = 0; i < n_ids; i++) {
            if (v[e].ids[i] < 0 || (uint32_t)v[e].ids[i] >= h.n_vocab) {
                sc_entries_free(v, h.n_entries); return reason(err, errlen, "id_range");
            }
        }
        off += (size_t)n_ids * 4u;
        if (kv_bytes) { memcpy(v[e].kv, b + off, (size_t)kv_bytes); off += (size_t)kv_bytes; }
        memcpy(v[e].logits, b + off, (size_t)n_logits * 4u);
        off += (size_t)n_logits * 4u;
        v[e].n_ids = n_ids; v[e].n_logits = n_logits;
        v[e].pos = n_ids; v[e].kv_bytes = kv_bytes;
    }
    if (off != len) {
        sc_entries_free(v, h.n_entries); return reason(err, errlen, "size_mismatch");
    }
    *out_v = v; *out_n = h.n_entries;
    return 0;
}

/* ------------------------------------------------------------ encode --- */
typedef struct {
    uint8_t *buf;
    size_t len, cap;
    uint32_t count;
    int ok;
    char why[64];
} sc_build;

static int sc_grow(sc_build *g, size_t extra) {
    if (g->len + extra > g->cap) {
        size_t nc = g->cap ? g->cap * 2 : 4096;
        while (nc < g->len + extra) nc *= 2;
        uint8_t *p = (uint8_t *)realloc(g->buf, nc);
        if (!p) return 0;
        memset(p + g->cap, 0, nc - g->cap);
        g->buf = p; g->cap = nc;
    }
    return 1;
}
static void sc_emit(sc_build *g, const void *p, size_t n) {
    if (!g->ok || !sc_grow(g, n)) { g->ok = 0; return; }
    memcpy(g->buf + g->len, p, n);
    g->len += n;
}

static void sc_visitor(void *ctx, const int32_t *ids, uint32_t n,
                       const hy4_kv_snapshot *snap) {
    sc_build *g = (sc_build *)ctx;
    if (!g->ok) return;
    if (!ids || !snap || n == 0 || n > SC_MAX_IDS || snap->pos != n ||
        snap->n_logits == 0 ||
        snap->kv_bytes > SC_MAX_ENTRY_BYTES ||
        (snap->kv_bytes && !snap->kv) || !snap->logits) {
        g->ok = 0; snprintf(g->why, sizeof(g->why), "invalid_entry"); return;
    }
    for (uint32_t i = 0; i < n; i++)
        if (ids[i] < 0) { g->ok = 0; snprintf(g->why, sizeof(g->why), "id_range"); return; }
    uint8_t rec[24];
    memset(rec, 0, sizeof(rec));
    put32(rec, n);
    put32(rec + 4, snap->n_logits);
    put64(rec + 8, snap->kv_bytes);
    put64(rec + 16, (uint64_t)n);
    uint64_t need = 24ull + (uint64_t)n * 4u + snap->kv_bytes +
                    (uint64_t)snap->n_logits * 4u;
    if (g->len + need > SC_MAX_FILE_BYTES) {
        g->ok = 0; snprintf(g->why, sizeof(g->why), "bad_limits"); return;
    }
    sc_emit(g, rec, sizeof(rec));
    sc_emit(g, ids, (size_t)n * 4u);
    if (snap->kv_bytes) sc_emit(g, snap->kv, (size_t)snap->kv_bytes);
    sc_emit(g, snap->logits, (size_t)snap->n_logits * 4u);
    if (g->ok) g->count++;
}

static int sc_encode(hy4_prefix_cache *cache, const hy4_sc_identity *id,
                     uint8_t **out_buf, size_t *out_len,
                     char *err, size_t errlen) {
    if (out_buf) *out_buf = NULL;
    if (out_len) *out_len = 0;
    if (!cache || !id || !out_buf || !out_len || id->n_vocab == 0 ||
        id->n_layer == 0 || id->ctx_size == 0 ||
        id->backend_id < 0 || id->backend_id > 1)
        return reason(err, errlen, "bad_limits");

    sc_build g;
    memset(&g, 0, sizeof(g));
    g.ok = 1;
    hy4_prefix_cache_visit(cache, sc_visitor, &g);
    if (!g.ok) { free(g.buf); return reason(err, errlen, g.why[0] ? g.why : "invalid_entry"); }
    if (g.count > SC_MAX_ENTRIES) { free(g.buf); return reason(err, errlen, "entry_count"); }

    size_t file_bytes = SC_HEADER_SIZE + g.len;
    if (file_bytes > SC_MAX_FILE_BYTES) { free(g.buf); return reason(err, errlen, "bad_limits"); }
    uint8_t *b = (uint8_t *)calloc(1, file_bytes);
    if (!b) { free(g.buf); return reason(err, errlen, "oom"); }
    if (g.len) memcpy(b + SC_HEADER_SIZE, g.buf, g.len);
    free(g.buf);

    memcpy(b + H_MAGIC, SC_MAGIC, 8);
    put32(b + H_VERSION, SC_VERSION);
    put32(b + H_HEADER_SIZE, SC_HEADER_SIZE);
    put32(b + H_FLAGS, 0);
    put32(b + H_BACKEND, (uint32_t)id->backend_id);
    put32(b + H_N_ENTRIES, g.count);
    put32(b + H_N_VOCAB, id->n_vocab);
    put32(b + H_N_LAYER, id->n_layer);
    put32(b + H_CTX, id->ctx_size);
    put64(b + H_FINGERPRINT, id->fingerprint);
    put64(b + H_BODY_BYTES, (uint64_t)g.len);
    put64(b + H_FILE_BYTES, (uint64_t)file_bytes);
    sc_rechecksum(b, file_bytes);
    *out_buf = b; *out_len = file_bytes;
    return 0;
}

/* ---------------------------------------------------------- file layer --- */
static int sc_path(const char *dir, char *out, size_t outlen,
                   char *err, size_t errlen) {
    if (!dir || !*dir || !out) return reason(err, errlen, "open_failed");
    size_t dlen = strlen(dir);
    if (dlen == 0 || dlen > 512) return reason(err, errlen, "bad_limits");
    int n = snprintf(out, outlen, "%s/%s", dir, HY4_PREFIX_CACHE_BASENAME);
    if (n < 0 || (size_t)n >= outlen) return reason(err, errlen, "bad_limits");
    struct stat st;
    if (stat(dir, &st) != 0 || !S_ISDIR(st.st_mode))
        return reason(err, errlen, "open_failed");   /* NEVER create a dir */
    return 0;
}

static int sc_write_file(const char *path, const uint8_t *buf, size_t len,
                         char *err, size_t errlen) {
    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC
#ifndef O_NOFOLLOW
                  | 0
#else
                  | O_NOFOLLOW
#endif
                  , 0644);
    if (fd < 0) return reason(err, errlen, "open_failed");
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        close(fd); return reason(err, errlen, "open_failed");
    }
    size_t off = 0;
    while (off < len) {
        ssize_t k = write(fd, buf + off, len - off);
        if (k < 0) { if (errno == EINTR) continue; close(fd); return reason(err, errlen, "write_failed"); }
        if (k == 0) { close(fd); return reason(err, errlen, "write_failed"); }
        off += (size_t)k;
    }
    if (close(fd) != 0) return reason(err, errlen, "write_failed");
    return 0;
}

static int sc_read_file(const char *path, uint8_t **out, size_t *out_len,
                        char *err, size_t errlen) {
    if (out) *out = NULL;
    if (out_len) *out_len = 0;
    int fd = open(path, O_RDONLY
#ifndef O_NOFOLLOW
                  | 0
#else
                  | O_NOFOLLOW
#endif
                  );
    if (fd < 0) return reason(err, errlen, "open_failed");
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0 ||
        (uint64_t)st.st_size > SC_MAX_FILE_BYTES ||
        (uint64_t)st.st_size < SC_HEADER_SIZE) {
        close(fd); return reason(err, errlen, "size_mismatch");
    }
    size_t len = (size_t)st.st_size;
    uint8_t *b = (uint8_t *)malloc(len);
    if (!b) { close(fd); return reason(err, errlen, "oom"); }
    size_t off = 0;
    while (off < len) {
        ssize_t k = read(fd, b + off, len - off);
        if (k < 0) { if (errno == EINTR) continue; free(b); close(fd); return reason(err, errlen, "read_failed"); }
        if (k == 0) break;
        off += (size_t)k;
    }
    close(fd);
    if (off != len) { free(b); return reason(err, errlen, "size_mismatch"); }
    *out = b; *out_len = len;
    return 0;
}

/* ------------------------------------------------------------- public --- */
int hy4_snapshot_cache_dump(hy4_prefix_cache *cache, const char *dir,
                            const hy4_sc_identity *id,
                            uint32_t *out_entries, uint64_t *out_bytes,
                            char *err, size_t errlen) {
    if (out_entries) *out_entries = 0;
    if (out_bytes) *out_bytes = 0;
    char r[128];
    uint8_t *buf = NULL; size_t len = 0;
    if (sc_encode(cache, id, &buf, &len, r, sizeof(r)) != 0)
        return reason(err, errlen, r);
    char path[640];
    if (sc_path(dir, path, sizeof(path), r, sizeof(r)) != 0) {
        free(buf); return reason(err, errlen, r);
    }
    if (sc_write_file(path, buf, len, r, sizeof(r)) != 0) {
        free(buf); return reason(err, errlen, r);
    }
    uint32_t n = get32(buf + H_N_ENTRIES);
    free(buf);
    if (out_entries) *out_entries = n;
    if (out_bytes) *out_bytes = (uint64_t)len;
    if (err && errlen) err[0] = '\0';
    return 0;
}

int hy4_snapshot_cache_restore(hy4_prefix_cache *cache, const char *dir,
                               const hy4_sc_identity *id,
                               uint32_t *out_entries,
                               uint32_t *out_restored,
                               uint32_t *out_rejected,
                               char *err, size_t errlen) {
    if (out_entries) *out_entries = 0;
    if (out_restored) *out_restored = 0;
    if (out_rejected) *out_rejected = 0;
    if (!cache || !id) return reason(err, errlen, "bad_limits");
    char r[128]; char path[640];
    if (sc_path(dir, path, sizeof(path), r, sizeof(r)) != 0)
        return reason(err, errlen, r);
    uint8_t *buf = NULL; size_t len = 0;
    if (sc_read_file(path, &buf, &len, r, sizeof(r)) != 0)
        return reason(err, errlen, r);

    sc_entry *v = NULL; uint32_t n = 0;
    if (sc_decode(buf, len, id, &v, &n, r, sizeof(r)) != 0) {
        free(buf); return reason(err, errlen, r);
    }
    uint32_t restored = 0, rejected = 0;
    char last[64]; last[0] = 0;
    for (uint32_t i = 0; i < n; i++) {
        hy4_kv_snapshot *snap = (hy4_kv_snapshot *)calloc(1, sizeof(*snap));
        if (!snap) { snprintf(last, sizeof(last), "oom"); rejected++; continue; }
        snap->kv_bytes = v[i].kv_bytes;
        snap->bytes = v[i].kv_bytes + (uint64_t)v[i].n_logits * 4u;
        snap->pos = v[i].n_ids;
        snap->n_logits = v[i].n_logits;
        snap->kv = v[i].kv;
        snap->logits = v[i].logits;
        v[i].kv = NULL; v[i].logits = NULL;   /* ownership transferred */
        if (hy4_prefix_cache_insert(cache, v[i].ids, (int)v[i].n_ids, snap) != 0) {
            hy4_kv_snapshot_free(snap);
            snprintf(last, sizeof(last), "insert_failed");
            rejected++;
        } else {
            restored++;
        }
    }
    if (out_entries) *out_entries = n;
    if (out_restored) *out_restored = restored;
    if (out_rejected) *out_rejected = rejected;
    sc_entries_free(v, n);
    free(buf);
    if (rejected) return reason(err, errlen, last[0] ? last : "insert_failed");
    return 0;
}

/* ---------------------------------------------------------- selftest --- */
static hy4_kv_snapshot *sc_fake_snap(const int32_t *ids, uint32_t n,
                                     uint32_t n_logits) {
    hy4_kv_snapshot *s = (hy4_kv_snapshot *)calloc(1, sizeof(*s));
    if (!s) return NULL;
    s->kv_bytes = 16;
    s->kv = (uint8_t *)malloc(16);
    s->logits = (float *)malloc((size_t)n_logits * 4u);
    if (!s->kv || !s->logits) { free(s->kv); free(s->logits); free(s); return NULL; }
    for (int i = 0; i < 16; i++) s->kv[i] = (uint8_t)(ids[0] + i);
    for (uint32_t i = 0; i < n_logits; i++) s->logits[i] = (float)(i) * 0.25f;
    s->pos = n;
    s->n_logits = n_logits;
    s->bytes = s->kv_bytes + (uint64_t)n_logits * 4u;
    return s;
}

int hy4_snapshot_cache_selftest(void) {
    int checks = 0, pass = 0;
#define CHK(name, cond) do { checks++; if (cond) pass++; else \
        printf("=== ST24 UNIT check=%d FAIL name=%s\n", checks, name); } while (0)

    const int32_t A[] = {1, 2, 3};
    const int32_t B[] = {1, 2, 3, 4};
    const int32_t C[] = {7, 8};
    hy4_sc_identity id;
    memset(&id, 0, sizeof(id));
    id.fingerprint = 0x123456789abcdef0ull;
    id.n_vocab = 100; id.n_layer = 4; id.ctx_size = 8192; id.backend_id = 1;

    hy4_prefix_cache *c = hy4_prefix_cache_create(8, 1ull << 24);
    CHK("create", c != NULL);
    int32_t *ia = (int32_t *)malloc(sizeof(A)); memcpy(ia, A, sizeof(A));
    int32_t *ib = (int32_t *)malloc(sizeof(B)); memcpy(ib, B, sizeof(B));
    int32_t *ic = (int32_t *)malloc(sizeof(C)); memcpy(ic, C, sizeof(C));
    hy4_kv_snapshot *sa = sc_fake_snap(A, 3, 8);
    hy4_kv_snapshot *sb = sc_fake_snap(B, 4, 8);
    hy4_kv_snapshot *sd = sc_fake_snap(C, 2, 8);
    CHK("fake_snaps", sa && sb && sd);
    int ok_ins = 0;
    if (c && sa && sb && sd) {
        if (hy4_prefix_cache_insert(c, ia, 3, sa) == 0) { sa = NULL; ok_ins++; }
        if (hy4_prefix_cache_insert(c, ib, 4, sb) == 0) { sb = NULL; ok_ins++; }
        if (hy4_prefix_cache_insert(c, ic, 2, sd) == 0) { sd = NULL; ok_ins++; }
    }
    /* insert() COPIES ids, so the caller's temporaries are always ours. */
    free(ia); free(ib); free(ic);
    CHK("insert3", ok_ins == 3);
    if (sa) hy4_kv_snapshot_free(sa);
    if (sb) hy4_kv_snapshot_free(sb);
    if (sd) hy4_kv_snapshot_free(sd);

    uint8_t *buf = NULL; size_t len = 0; char err[128];
    int enc = sc_encode(c, &id, &buf, &len, err, sizeof(err));
    CHK("encode", enc == 0 && buf && len > SC_HEADER_SIZE);
    if (enc == 0) {
        CHK("magic", memcmp(buf + H_MAGIC, SC_MAGIC, 8) == 0);
        CHK("version", get32(buf + H_VERSION) == SC_VERSION);
        CHK("header_size", get32(buf + H_HEADER_SIZE) == SC_HEADER_SIZE);
        CHK("n_entries", get32(buf + H_N_ENTRIES) == 3);
        CHK("file_bytes", get64(buf + H_FILE_BYTES) == len);
        CHK("body_bytes", get64(buf + H_BODY_BYTES) == len - SC_HEADER_SIZE);
        CHK("header_crc", get64(buf + H_HEADER_CRC) == fnv_add(SC_FNV_OFF, buf, H_CRC_LEN));
        CHK("body_crc", get64(buf + H_BODY_CRC) ==
            fnv_add(SC_FNV_OFF, buf + SC_HEADER_SIZE, len - SC_HEADER_SIZE));
        char e2[128];
        sc_entry *v = NULL; uint32_t n = 0;
        int dec = sc_decode(buf, len, &id, &v, &n, e2, sizeof(e2));
        CHK("decode", dec == 0 && v && n == 3);
        if (dec == 0) {
            CHK("entry0_ids", v[0].n_ids == 3 &&
                memcmp(v[0].ids, A, sizeof(A)) == 0);
            CHK("entry0_kv", v[0].kv_bytes == 16 && v[0].kv &&
                v[0].kv[0] == (uint8_t)(A[0]));
            CHK("entry0_logits", v[0].n_logits == 8 && v[0].logits &&
                v[0].logits[3] == 0.75f);
            CHK("entry0_pos", v[0].pos == v[0].n_ids);
            CHK("entry2_ids", v[2].n_ids == 2 &&
                memcmp(v[2].ids, C, sizeof(C)) == 0);
            /* Re-insert decoded entries into a FRESH cache. */
            hy4_prefix_cache *c2 = hy4_prefix_cache_create(8, 1ull << 24);
            int re = 0;
            if (c2) {
                for (uint32_t i = 0; i < n; i++) {
                    hy4_kv_snapshot *s =
                        (hy4_kv_snapshot *)calloc(1, sizeof(*s));
                    if (!s) break;
                    s->kv_bytes = v[i].kv_bytes;
                    s->bytes = v[i].kv_bytes + (uint64_t)v[i].n_logits * 4u;
                    s->pos = v[i].n_ids; s->n_logits = v[i].n_logits;
                    s->kv = v[i].kv; s->logits = v[i].logits;
                    v[i].kv = NULL; v[i].logits = NULL;
                    if (hy4_prefix_cache_insert(c2, v[i].ids,
                            (int)v[i].n_ids, s) == 0) re++;
                    else hy4_kv_snapshot_free(s);
                }
            }
            CHK("reinsert3", re == 3);
            hy4_kv_snapshot *hit = NULL;
            int k = c2 ? hy4_prefix_cache_lookup(c2, B, 4, &hit) : 0;
            CHK("lookup_hit", k == 4 && hit != NULL);
            if (c2) hy4_prefix_cache_release(c2);
            sc_entries_free(v, n);
        }
    }

    /* Semantic corruption branches: mutate a COPY and recompute both CRCs
     * so the named semantic reason is exercised in isolation. */
    const char *names[] = {
        "bad_magic", "bad_version", "bad_header_size", "bad_flags",
        "bad_limits", "entry_count", "model_mismatch", "backend_mismatch",
        "id_range", "bad_limits", "payload_crc", "header_crc",
        "size_mismatch", "size_mismatch",
    };
    enum { M_MAGIC, M_VERSION, M_HSIZE, M_FLAGS, M_RESERVED, M_COUNT,
           M_MODEL, M_BACKEND, M_ID, M_POS, M_PAYLOAD, M_HEADER,
           M_TRUNC, M_APPEND, M_N };
    for (int m = 0; enc == 0 && m < M_N; m++) {
        size_t clen = (m == M_TRUNC) ? len - 1 : len;
        uint8_t *cb = (uint8_t *)malloc(clen + 2);
        if (!cb) { CHK(names[m], 0); continue; }
        memset(cb, 0, clen + 2);
        memcpy(cb, buf, clen);
        switch (m) {
        case M_MAGIC:      cb[0] ^= 0x55; break;
        case M_VERSION:    put32(cb + H_VERSION, 2); break;
        case M_HSIZE:      put32(cb + H_HEADER_SIZE, 64); break;
        case M_FLAGS:      put32(cb + H_FLAGS, 9); break;
        case M_RESERVED:   cb[H_RESERVED] = 1; break;
        case M_COUNT:      put32(cb + H_N_ENTRIES, 999); break;
        case M_MODEL:      put64(cb + H_FINGERPRINT, id.fingerprint ^ 1); break;
        case M_BACKEND:    put32(cb + H_BACKEND, 0); break;
        case M_ID:         put32(cb + SC_HEADER_SIZE + 24, (uint32_t)id.n_vocab); break;
        case M_POS:        put64(cb + SC_HEADER_SIZE + 16, 99); break;
        case M_PAYLOAD:    cb[SC_HEADER_SIZE + 30] ^= 0x40; break;
        case M_HEADER:     put32(cb + H_CTX, id.ctx_size + 1); break;
        case M_APPEND:     cb[len] = 0; clen = len + 1; break;
        default: break;
        }
        if (m != M_PAYLOAD && m != M_HEADER && m != M_TRUNC && m != M_APPEND)
            sc_rechecksum(cb, clen);
        char e3[128]; sc_entry *vv = NULL; uint32_t nn = 0;
        int rc = sc_decode(cb, clen, &id, &vv, &nn, e3, sizeof(e3));
        CHK(names[m], rc != 0 && strcmp(e3, names[m]) == 0);
        sc_entries_free(vv, nn);
        free(cb);
    }
    /* A valid EMPTY bundle must decode cleanly. */
    if (enc == 0) {
        hy4_prefix_cache *empty = hy4_prefix_cache_create(8, 1ull << 24);
        uint8_t *eb = NULL; size_t elen = 0; char e4[128];
        int erc = sc_encode(empty, &id, &eb, &elen, e4, sizeof(e4));
        CHK("empty_encode", erc == 0);
        if (erc == 0) {
            char e5[128]; sc_entry *ev = NULL; uint32_t en = 0;
            int drc = sc_decode(eb, elen, &id, &ev, &en, e5, sizeof(e5));
            CHK("empty_decode", drc == 0 && en == 0);
            sc_entries_free(ev, en);
        }
        free(eb);
        hy4_prefix_cache_release(empty);
    }
    free(buf);
    hy4_prefix_cache_release(c);

    printf("=== ST24 UNIT checks=%d pass=%d verdict=%s\n",
           checks, pass, (checks == pass && checks >= 25) ? "PASS" : "FAIL");
#undef CHK
    return (checks == pass && checks >= 25) ? 0 : 1;
}
