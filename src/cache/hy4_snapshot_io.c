/* hy4_snapshot_io.c - cross-process / on-disk KV snapshot codec.
 *
 * Pure C,
 * NO CUDA headers, NO shell, NO temp file, NO mmap, NO request-derived path.
 * The wire codec is a pure in-memory encode/parse pair (C23-3), so every
 * corruption branch is falsifiable in hy4_snapshot_io_selftest() WITHOUT a
 * model, a GGUF or a file. The file layer is a thin bounded wrapper.
 *
 * Cross-backend and cross-model restores are REFUSED, not attempted (C23-1).
 * There is NO performance claim anywhere in this stage.
 */

#include "hy4_snapshot_io.h"
#include "hy4_snapshot.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#define ST23_HEADER_SIZE         128u
#define ST23_MAX_IDS             1024
#define ST23_MAX_SNAPSHOT_BYTES  (64ull * 1024ull * 1024ull)
#define ST23_VERSION             1u
#define ST23_MAGIC               "HY4SNAP1"   /* exactly 8 bytes, no NUL */

#define ST23_FNV_OFF   0xcbf29ce484222325ull
#define ST23_FNV_PRIME 0x100000001b3ull

/* -------------------------------------------------------------------------
 * Header layout (all integers little-endian). Offsets/fixed values are in
 * the original design and MUST NOT be changed in place.
 * ----------------------------------------------------------------------- */
#define H_MAGIC       0
#define H_VERSION     8
#define H_HEADER_SIZE 12
#define H_FLAGS       16
#define H_BACKEND     20
#define H_N_IDS       24
#define H_PREFIX      28
#define H_N_LOGITS    32
#define H_N_VOCAB     36
#define H_N_LAYER     40
#define H_CTX         44
#define H_KV_BYTES    48
#define H_PAYLOAD     56
#define H_FINGERPRINT 64
#define H_FILE_BYTES  72
#define H_PAYLOAD_CRC 80
#define H_HEADER_CRC  88
#define H_RESERVED    96
#define H_CRC_LEN     88   /* header_crc covers header[0..88) */

typedef struct {
    uint32_t version, header_size, flags, backend_id;
    uint32_t n_ids, prefix_len, n_logits, n_vocab, n_layer, ctx_size;
    uint64_t kv_bytes, payload_bytes, fingerprint, file_bytes;
    uint64_t payload_crc, header_crc;
} st23_header;

typedef struct {
    uint64_t fingerprint;
    uint32_t n_vocab, n_layer, ctx_size;
    int backend_id;
} st23_expect;

static void put32(uint8_t *p, uint32_t v) {
    for (int i = 0; i < 4; i++) p[i] = (uint8_t)(v >> (8 * i));
}
static void put64(uint8_t *p, uint64_t v) {
    for (int i = 0; i < 8; i++) p[i] = (uint8_t)(v >> (8 * i));
}
static uint32_t get32(const uint8_t *p) {
    uint32_t v = 0;
    for (int i = 0; i < 4; i++) v |= (uint32_t)p[i] << (8 * i);
    return v;
}
static uint64_t get64(const uint8_t *p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; i++) v |= (uint64_t)p[i] << (8 * i);
    return v;
}
static uint64_t fnv_add(uint64_t h, const void *p, size_t n) {
    const uint8_t *b = (const uint8_t *)p;
    for (size_t i = 0; i < n; i++) { h ^= b[i]; h *= ST23_FNV_PRIME; }
    return h;
}
static int reason(char *err, size_t errlen, const char *r) {
    if (err && errlen) snprintf(err, errlen, "%s", r);
    return -1;
}

/* -------------------------------------------------------------------------
 * Pure in-memory decode: ALL structural / CRC / identity checks, no malloc.
 * Returns views into `buf`; the caller owns `buf` for the views' lifetime.
 * Validation order is fixed: bad_magic ->
 * bad_version -> bad_header_size -> truncated -> size_mismatch ->
 * bad_limits (BEFORE any payload-sized allocation) -> bad_id -> header_crc
 * -> payload_crc -> model_mismatch -> backend_mismatch.
 * `ex == NULL` skips ONLY the four identity checks, never a CRC or a bound.
 * ----------------------------------------------------------------------- */
static int st23_parse(const uint8_t *buf, size_t len, const st23_expect *ex,
                      st23_header *h, const int32_t **ids_view,
                      const uint8_t **payload_view,
                      char *err, size_t errlen) {
    if (h) memset(h, 0, sizeof(*h));
    if (ids_view) *ids_view = NULL;
    if (payload_view) *payload_view = NULL;
    if (!buf || !h) return reason(err, errlen, "bad_magic");

    if (len < ST23_HEADER_SIZE) return reason(err, errlen, "truncated");
    if (memcmp(buf + H_MAGIC, ST23_MAGIC, 8) != 0)
        return reason(err, errlen, "bad_magic");

    h->version     = get32(buf + H_VERSION);
    h->header_size = get32(buf + H_HEADER_SIZE);
    h->flags       = get32(buf + H_FLAGS);
    h->backend_id  = get32(buf + H_BACKEND);
    h->n_ids       = get32(buf + H_N_IDS);
    h->prefix_len  = get32(buf + H_PREFIX);
    h->n_logits    = get32(buf + H_N_LOGITS);
    h->n_vocab     = get32(buf + H_N_VOCAB);
    h->n_layer     = get32(buf + H_N_LAYER);
    h->ctx_size    = get32(buf + H_CTX);
    h->kv_bytes    = get64(buf + H_KV_BYTES);
    h->payload_bytes = get64(buf + H_PAYLOAD);
    h->fingerprint = get64(buf + H_FINGERPRINT);
    h->file_bytes  = get64(buf + H_FILE_BYTES);
    h->payload_crc = get64(buf + H_PAYLOAD_CRC);
    h->header_crc  = get64(buf + H_HEADER_CRC);

    if (h->version != ST23_VERSION) return reason(err, errlen, "bad_version");
    if (h->header_size != ST23_HEADER_SIZE)
        return reason(err, errlen, "bad_header_size");
    if (h->file_bytes != (uint64_t)len)
        return reason(err, errlen, "size_mismatch");

    /* I7 bounds, checked BEFORE any payload-sized allocation. */
    if (h->flags != 0 || h->backend_id > 1 ||
        h->n_ids < 1 || h->n_ids > ST23_MAX_IDS ||
        h->prefix_len < 1 || h->prefix_len >= h->n_ids ||
        h->n_vocab == 0 || h->n_layer == 0 || h->ctx_size == 0 ||
        h->n_logits == 0 || h->n_logits > h->n_vocab ||
        h->kv_bytes > ST23_MAX_SNAPSHOT_BYTES)
        return reason(err, errlen, "bad_limits");
    if (h->payload_bytes != h->kv_bytes + (uint64_t)h->n_logits * 4u)
        return reason(err, errlen, "bad_limits");
    if ((uint64_t)ST23_HEADER_SIZE + (uint64_t)h->n_ids * 4u +
        h->payload_bytes != h->file_bytes)
        return reason(err, errlen, "bad_limits");
    for (uint32_t i = 0; i < 32; i++)
        if (buf[H_RESERVED + i] != 0) return reason(err, errlen, "bad_limits");

    const int32_t *ids = (const int32_t *)(const void *)(buf + ST23_HEADER_SIZE);
    const uint8_t *payload = buf + ST23_HEADER_SIZE + (size_t)h->n_ids * 4u;
    for (uint32_t i = 0; i < h->n_ids; i++)
        if (ids[i] < 0 || (uint32_t)ids[i] >= h->n_vocab)
            return reason(err, errlen, "bad_id");

    uint64_t hc = fnv_add(ST23_FNV_OFF, buf, H_CRC_LEN);
    hc = fnv_add(hc, ids, (size_t)h->n_ids * 4u);
    if (hc != h->header_crc) return reason(err, errlen, "header_crc");
    if (fnv_add(ST23_FNV_OFF, payload, (size_t)h->payload_bytes) != h->payload_crc)
        return reason(err, errlen, "payload_crc");

    if (ex) {
        if (ex->fingerprint != h->fingerprint || ex->n_vocab != h->n_vocab ||
            ex->n_layer != h->n_layer || ex->ctx_size != h->ctx_size)
            return reason(err, errlen, "model_mismatch");
        if (ex->backend_id != (int)h->backend_id)
            return reason(err, errlen, "backend_mismatch");
    }
    if (ids_view) *ids_view = ids;
    if (payload_view) *payload_view = payload;
    return 0;
}

/* Encode into a freshly allocated buffer. `ex` supplies the identity
 * fields; the structural fields come from `snap` and `ids`. */
static int st23_encode(const hy4_kv_snapshot *snap, const int32_t *ids,
                       int n_ids, const st23_expect *ex,
                       uint8_t **out_buf, size_t *out_len,
                       char *err, size_t errlen) {
    if (out_buf) *out_buf = NULL;
    if (out_len) *out_len = 0;
    if (!snap || !ids || !ex || !out_buf || !out_len || n_ids < 1 ||
        n_ids > ST23_MAX_IDS)
        return reason(err, errlen, "bad_limits");
    if (snap->pos < 1 || (uint32_t)n_ids <= snap->pos ||
        snap->n_logits == 0 || snap->n_logits > ex->n_vocab ||
        ex->n_vocab == 0 || ex->n_layer == 0 || ex->ctx_size == 0 ||
        ex->backend_id < 0 || ex->backend_id > 1 ||
        snap->kv_bytes > ST23_MAX_SNAPSHOT_BYTES ||
        (snap->kv_bytes > 0 && !snap->kv) || !snap->logits)
        return reason(err, errlen, "bad_limits");

    uint64_t payload_bytes = snap->kv_bytes + (uint64_t)snap->n_logits * 4u;
    uint64_t file_bytes = (uint64_t)ST23_HEADER_SIZE +
                          (uint64_t)n_ids * 4u + payload_bytes;
    if (file_bytes > ST23_MAX_SNAPSHOT_BYTES + ST23_HEADER_SIZE +
                     (uint64_t)ST23_MAX_IDS * 4u)
        return reason(err, errlen, "bad_limits");

    uint8_t *b = (uint8_t *)calloc(1, (size_t)file_bytes);
    if (!b) return reason(err, errlen, "oom");
    memcpy(b + H_MAGIC, ST23_MAGIC, 8);
    put32(b + H_VERSION, ST23_VERSION);
    put32(b + H_HEADER_SIZE, ST23_HEADER_SIZE);
    put32(b + H_FLAGS, 0);
    put32(b + H_BACKEND, (uint32_t)ex->backend_id);
    put32(b + H_N_IDS, (uint32_t)n_ids);
    put32(b + H_PREFIX, snap->pos);
    put32(b + H_N_LOGITS, snap->n_logits);
    put32(b + H_N_VOCAB, ex->n_vocab);
    put32(b + H_N_LAYER, ex->n_layer);
    put32(b + H_CTX, ex->ctx_size);
    put64(b + H_KV_BYTES, snap->kv_bytes);
    put64(b + H_PAYLOAD, payload_bytes);
    put64(b + H_FINGERPRINT, ex->fingerprint);
    put64(b + H_FILE_BYTES, file_bytes);

    uint8_t *ids_region = b + ST23_HEADER_SIZE;
    uint8_t *payload = ids_region + (size_t)n_ids * 4u;
    memcpy(ids_region, ids, (size_t)n_ids * 4u);
    if (snap->kv_bytes) memcpy(payload, snap->kv, (size_t)snap->kv_bytes);
    memcpy(payload + snap->kv_bytes, snap->logits,
           (size_t)snap->n_logits * 4u);

    /* payload_crc lives at offset 80, INSIDE header_crc's coverage
     * [0,88). Write it FIRST, then hash the FINAL header bytes; hashing
     * before writing it would make the two checksums disagree on every
     * single file (caught by the model-free selftest, G2). */
    put64(b + H_PAYLOAD_CRC,
          fnv_add(ST23_FNV_OFF, payload, (size_t)payload_bytes));
    uint64_t hc = fnv_add(ST23_FNV_OFF, b, H_CRC_LEN);
    hc = fnv_add(hc, ids_region, (size_t)n_ids * 4u);
    put64(b + H_HEADER_CRC, hc);

    *out_buf = b;
    *out_len = (size_t)file_bytes;
    return 0;
}

/* Decode into a NEW independently-owned snapshot + ids (never aliases the
 * file buffer or a cache-owned object). Free with hy4_kv_snapshot_free(). */
static int st23_decode(const uint8_t *buf, size_t len, const st23_expect *ex,
                       hy4_kv_snapshot **out_snap, int32_t **out_ids,
                       int *out_n_ids, st23_header *out_h,
                       char *err, size_t errlen) {
    if (out_snap) *out_snap = NULL;
    if (out_ids) *out_ids = NULL;
    if (out_n_ids) *out_n_ids = 0;
    st23_header h;
    const int32_t *ids_view = NULL;
    const uint8_t *payload = NULL;
    if (st23_parse(buf, len, ex, &h, &ids_view, &payload, err, errlen) != 0)
        return -1;
    if (!out_snap || !out_ids || !out_n_ids)
        return reason(err, errlen, "bad_limits");

    hy4_kv_snapshot *snap = (hy4_kv_snapshot *)calloc(1, sizeof(*snap));
    int32_t *ids = (int32_t *)malloc((size_t)h.n_ids * 4u);
    if (!snap || !ids) { free(snap); free(ids); return reason(err, errlen, "oom"); }
    if (h.kv_bytes > 0) {
        snap->kv = (uint8_t *)malloc((size_t)h.kv_bytes);
        if (!snap->kv) { free(snap); free(ids); return reason(err, errlen, "oom"); }
        memcpy(snap->kv, payload, (size_t)h.kv_bytes);
    }
    snap->logits = (float *)malloc((size_t)h.n_logits * 4u);
    if (!snap->logits) {
        free(snap->kv); free(snap); free(ids);
        return reason(err, errlen, "oom");
    }
    memcpy(snap->logits, payload + h.kv_bytes, (size_t)h.n_logits * 4u);
    memcpy(ids, ids_view, (size_t)h.n_ids * 4u);
    snap->kv_bytes = h.kv_bytes;
    snap->bytes = h.payload_bytes;
    snap->pos = h.prefix_len;
    snap->n_logits = h.n_logits;
    *out_snap = snap;
    *out_ids = ids;
    *out_n_ids = (int)h.n_ids;
    if (out_h) *out_h = h;
    return 0;
}

/* -------------------------------------------------------------------------
 * Bounded POSIX file wrapper. No shell, no temp file, no mmap, no mkdir.
 * ----------------------------------------------------------------------- */
static int st23_write_file(const char *path, const uint8_t *buf, size_t len,
                           char *err, size_t errlen) {
    if (!path || !buf) return reason(err, errlen, "bad_limits");
    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) return reason(err, errlen, "open_failed");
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

static int st23_read_file(const char *path, uint8_t **out, size_t *out_len,
                          char *err, size_t errlen) {
    if (out) *out = NULL;
    if (out_len) *out_len = 0;
    if (!path || !out || !out_len) return reason(err, errlen, "bad_limits");
    int fd = open(path, O_RDONLY);
    if (fd < 0) return reason(err, errlen, "open_failed");
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 0) {
        close(fd); return reason(err, errlen, "open_failed");
    }
    uint64_t sz = (uint64_t)st.st_size;
    if (sz > ST23_MAX_SNAPSHOT_BYTES + ST23_HEADER_SIZE +
              (uint64_t)ST23_MAX_IDS * 4u) {
        close(fd); return reason(err, errlen, "bad_limits");
    }
    uint8_t *b = (uint8_t *)malloc((size_t)(sz ? sz : 1));
    if (!b) { close(fd); return reason(err, errlen, "oom"); }
    size_t off = 0;
    while (off < sz) {
        ssize_t k = read(fd, b + off, (size_t)(sz - off));
        if (k < 0) { if (errno == EINTR) continue; free(b); close(fd); return reason(err, errlen, "read_failed"); }
        if (k == 0) break;
        off += (size_t)k;
    }
    close(fd);
    if (off != sz) { free(b); return reason(err, errlen, "read_failed"); }
    *out = b; *out_len = (size_t)sz;
    return 0;
}

/* -------------------------------------------------------------------------
 * Model-free contract selftest (G2). Opens NO model and writes NO file.
 * ----------------------------------------------------------------------- */
static int st23_expect_reason(const uint8_t *buf, size_t len,
                              const st23_expect *ex, const char *want) {
    st23_header h;
    const int32_t *ids = NULL;
    const uint8_t *payload = NULL;
    char err[128];
    int rc = st23_parse(buf, len, ex, &h, &ids, &payload, err, sizeof(err));
    return rc != 0 && strcmp(err, want) == 0;
}

int hy4_snapshot_io_selftest(void) {
    int checks = 0, pass = 0;
#define CHECK(cond) do { checks++; if (cond) pass++; else \
    printf("=== ST23 UNIT check=%d FAIL\n", checks); } while (0)

    uint8_t kvbuf[64];
    float lg[5];
    for (int i = 0; i < 64; i++) kvbuf[i] = (uint8_t)(i * 7 + 3);
    for (int i = 0; i < 5; i++) lg[i] = (float)(i * 0.25 - 1.0);

    hy4_kv_snapshot fake;
    memset(&fake, 0, sizeof(fake));
    fake.kv_bytes = sizeof(kvbuf);
    fake.bytes = sizeof(kvbuf) + sizeof(lg);
    fake.pos = 2;
    fake.n_logits = 5;
    fake.kv = kvbuf;
    fake.logits = lg;
    int32_t ids[3] = { 5, 7, 9 };
    st23_expect ex;
    memset(&ex, 0, sizeof(ex));
    ex.fingerprint = 0x0123456789abcdefull;
    ex.n_vocab = 100;
    ex.n_layer = 3;
    ex.ctx_size = 7;              /* n_ids + 4 */
    ex.backend_id = 0;

    uint8_t *base = NULL;
    size_t len = 0;
    char err[256];
    int rc = st23_encode(&fake, ids, 3, &ex, &base, &len, err, sizeof(err));
    CHECK(rc == 0 && base && len == 128 + 12 + 64 + 20);
    if (rc != 0) { printf("=== ST23 UNIT checks=%d pass=%d reason=%s\n", checks, pass, err); return 1; }

    /* 1: re-encoding is byte-identical (deterministic format). */
    uint8_t *again = NULL; size_t len2 = 0;
    CHECK(st23_encode(&fake, ids, 3, &ex, &again, &len2, err, sizeof(err)) == 0 &&
          len2 == len && memcmp(base, again, len) == 0);
    free(again);

    /* 2: parse returns correct header + views and no identity failure. */
    st23_header h;
    const int32_t *iv = NULL;
    const uint8_t *pv = NULL;
    CHECK(st23_parse(base, len, &ex, &h, &iv, &pv, err, sizeof(err)) == 0 &&
          h.version == ST23_VERSION && h.n_ids == 3 && h.prefix_len == 2 &&
          h.n_logits == 5 && h.n_vocab == 100 && h.kv_bytes == 64 &&
          h.payload_bytes == 84 && h.fingerprint == ex.fingerprint &&
          h.backend_id == 0 && h.ctx_size == 7 &&
          iv && iv[0] == 5 && iv[2] == 9 && pv && pv[0] == 3);

    /* 3: decode owns independent memory and preserves every byte. */
    hy4_kv_snapshot *snap = NULL;
    int32_t *dids = NULL;
    int dn = 0;
    CHECK(st23_decode(base, len, &ex, &snap, &dids, &dn, &h, err, sizeof(err)) == 0 &&
          snap && dn == 3 && dids[1] == 7 && snap->pos == 2 &&
          snap->n_logits == 5 && snap->kv_bytes == 64 &&
          memcmp(snap->kv, kvbuf, 64) == 0 &&
          memcmp(snap->logits, lg, sizeof(lg)) == 0);
    uint8_t saved = base[ST23_HEADER_SIZE + 12];
    base[ST23_HEADER_SIZE + 12] ^= 0xff;
    CHECK(snap && snap->kv && snap->kv[0] == kvbuf[0]);
    base[ST23_HEADER_SIZE + 12] = saved;

    /* Named rejection branches. Each mutates a COPY, so `base` stays valid. */
    uint8_t tmp[512];
#define MUT(fn) do { memcpy(tmp, base, len); fn; } while (0)
    MUT(tmp[0] ^= 0x80);
    CHECK(st23_expect_reason(tmp, len, &ex, "bad_magic"));
    MUT(put32(tmp + H_VERSION, 2));
    CHECK(st23_expect_reason(tmp, len, &ex, "bad_version"));
    MUT(put32(tmp + H_HEADER_SIZE, 64));
    CHECK(st23_expect_reason(tmp, len, &ex, "bad_header_size"));
    CHECK(st23_expect_reason(base, 127, &ex, "truncated"));
    CHECK(st23_expect_reason(base, 0, &ex, "truncated"));
    MUT(put64(tmp + H_FILE_BYTES, (uint64_t)len + 1));
    CHECK(st23_expect_reason(tmp, len, &ex, "size_mismatch"));
    MUT(put32(tmp + H_N_IDS, 0));
    CHECK(st23_expect_reason(tmp, len, &ex, "bad_limits"));
    MUT(put32(tmp + H_PREFIX, 3));
    CHECK(st23_expect_reason(tmp, len, &ex, "bad_limits"));
    MUT(put64(tmp + H_KV_BYTES, ST23_MAX_SNAPSHOT_BYTES + 1));
    CHECK(st23_expect_reason(tmp, len, &ex, "bad_limits"));
    MUT(put32(tmp + H_N_LOGITS, 101));
    CHECK(st23_expect_reason(tmp, len, &ex, "bad_limits"));
    MUT(tmp[H_RESERVED + 4] = 1);
    CHECK(st23_expect_reason(tmp, len, &ex, "bad_limits"));
    MUT(put64(tmp + H_PAYLOAD, 999));
    CHECK(st23_expect_reason(tmp, len, &ex, "bad_limits"));
    MUT(put32(tmp + ST23_HEADER_SIZE, 100));
    CHECK(st23_expect_reason(tmp, len, &ex, "bad_id"));
    MUT(tmp[H_HEADER_CRC] ^= 1);
    CHECK(st23_expect_reason(tmp, len, &ex, "header_crc"));
    MUT(tmp[ST23_HEADER_SIZE + 12] ^= 1);
    CHECK(st23_expect_reason(tmp, len, &ex, "payload_crc"));
    st23_expect bad_fp = ex; bad_fp.fingerprint ^= 1;
    CHECK(st23_expect_reason(base, len, &bad_fp, "model_mismatch"));
    st23_expect bad_vocab = ex; bad_vocab.n_vocab = 99;
    CHECK(st23_expect_reason(base, len, &bad_vocab, "model_mismatch"));
    st23_expect bad_be = ex; bad_be.backend_id = 1;
    CHECK(st23_expect_reason(base, len, &bad_be, "backend_mismatch"));
    /* ex == NULL skips ONLY identity checks; CRCs and bounds still apply. */
    CHECK(st23_parse(base, len, NULL, &h, &iv, &pv, err, sizeof(err)) == 0);
    memcpy(tmp, base, len); tmp[H_HEADER_CRC] ^= 1;
    CHECK(st23_expect_reason(tmp, len, NULL, "header_crc"));
#undef MUT

    free(dids);
    hy4_kv_snapshot_free(snap);
    free(base);
#undef CHECK
    printf("=== ST23 UNIT checks=%d pass=%d verdict=%s\n",
           checks, pass, (checks == pass && checks >= 20) ? "PASS" : "FAIL");
    return (checks == pass && checks >= 20) ? 0 : 1;
}

/* -------------------------------------------------------------------------
 * Driver helpers.
 * ----------------------------------------------------------------------- */
static int st23_parse_ids(const char *csv, int32_t **out) {
    if (out) *out = NULL;
    if (!csv || !*csv) return -1;
    int32_t *v = NULL;
    int n = 0, cap = 0;
    const char *p = csv;
    while (*p) {
        while (*p == ' ' || *p == '\t') p++;
        if (!*p) break;
        char *end = NULL;
        long x = strtol(p, &end, 10);
        if (end == p || x < 0 || x > INT32_MAX) { free(v); return -1; }
        if (n == cap) {
            int nc = cap ? cap * 2 : 16;
            int32_t *nv = (int32_t *)realloc(v, (size_t)nc * sizeof(int32_t));
            if (!nv) { free(v); return -1; }
            v = nv; cap = nc;
        }
        v[n++] = (int32_t)x;
        if (n > ST23_MAX_IDS) { free(v); return -1; }
        p = end;
        while (*p == ' ' || *p == '\t') p++;
        if (*p == ',') { p++; continue; }
        if (*p) { free(v); return -1; }
        break;
    }
    if (n == 0) { free(v); return -1; }
    *out = v;
    return n;
}

static st23_expect st23_expect_of(hy4_engine *e, int session_ctx) {
    st23_expect ex;
    memset(&ex, 0, sizeof(ex));
    ex.fingerprint = hy4_engine_snapshot_fingerprint(e);
    ex.n_vocab = (uint32_t)hy4_engine_vocab_size(e);
    ex.n_layer = (uint32_t)hy4_engine_layer_count(e);
    ex.ctx_size = (uint32_t)session_ctx;
    ex.backend_id = hy4_engine_snapshot_backend_id(e);
    return ex;
}

static int st23_open_engine(const char *model_path, int force_cpu,
                            hy4_engine **out) {
    hy4_engine_options opt;
    memset(&opt, 0, sizeof(opt));
    opt.model_path = model_path;
    opt.backend = force_cpu ? HY4_BACKEND_CPU : HY4_BACKEND_CUDA;
    opt.context_size = 8192;
    opt.prefill_chunk = 0;
    opt.ssd_streaming = true;
    return hy4_engine_open(out, &opt);
}

static double st23_max_abs(const float *a, const float *b, uint32_t n) {
    double mx = 0.0;
    for (uint32_t i = 0; i < n; i++) {
        double d = fabs((double)a[i] - (double)b[i]);
        if (d > mx) mx = d;
    }
    return mx;
}

static int st23_eval(hy4_session *s, int32_t tok) {
    char err[256];
    return hy4_session_eval(s, tok, err, sizeof(err));
}

/* -------------------------------------------------------------------------
 * save / load / probe drivers.
 * ----------------------------------------------------------------------- */
static int st23_do_save(const char *model_path, const char *path,
                        const char *ids_csv, int prefix, int force_cpu) {
    int32_t *ids = NULL;
    int n_ids = st23_parse_ids(ids_csv, &ids);
    if (n_ids < 2 || prefix < 1 || prefix >= n_ids) {
        printf("=== ST23 SAVE verdict=FAIL reason=bad_arguments\n");
        free(ids); return 1;
    }
    hy4_engine *e = NULL;
    if (st23_open_engine(model_path, force_cpu, &e) != 0) {
        printf("=== ST23 SAVE verdict=FAIL reason=engine_open\n");
        free(ids); return 1;
    }
    int n_vocab = hy4_engine_vocab_size(e);
    int session_ctx = n_ids + 4;
    hy4_session *s = NULL;
    int rc = 0;
    if (n_vocab <= 0 || hy4_session_create(&s, e, session_ctx) != 0) {
        rc = 1;
    } else {
        for (int i = 0; i < n_ids; i++)
            if (ids[i] >= n_vocab) { rc = 1; break; }
        if (rc == 0)
            for (int i = 0; i < prefix; i++)
                if (st23_eval(s, ids[i]) != 0) { rc = 1; break; }
    }
    if (rc) {
        printf("=== ST23 SAVE verdict=FAIL reason=prefill\n");
        if (s) hy4_session_free(s);
        hy4_engine_close(e); free(ids); return 1;
    }

    hy4_kv_snapshot *snap = NULL;
    if (hy4_session_capture_kv(s, &snap) != 0 || !snap) {
        printf("=== ST23 SAVE verdict=FAIL reason=capture\n");
        hy4_session_free(s); hy4_engine_close(e); free(ids); return 1;
    }
    st23_expect ex = st23_expect_of(e, session_ctx);
    uint8_t *buf = NULL; size_t len = 0;
    char err[256];
    if (st23_encode(snap, ids, n_ids, &ex, &buf, &len, err, sizeof(err)) != 0 ||
        st23_write_file(path, buf, len, err, sizeof(err)) != 0) {
        printf("=== ST23 SAVE verdict=FAIL reason=%s\n", err);
        free(buf); hy4_kv_snapshot_free(snap);
        hy4_session_free(s); hy4_engine_close(e); free(ids); return 1;
    }
    printf("=== ST23 SAVE verdict=PASS pos=%u kv_bytes=%llu n_logits=%u "
           "file_bytes=%llu fp=%016llx backend=%d n_ids=%d prefix=%d ctx=%d\n",
           snap->pos, (unsigned long long)snap->kv_bytes, snap->n_logits,
           (unsigned long long)len, (unsigned long long)ex.fingerprint,
           ex.backend_id, n_ids, prefix, session_ctx);
    free(buf);
    hy4_kv_snapshot_free(snap);
    hy4_session_free(s);
    hy4_engine_close(e);
    free(ids);
    return 0;
}

static int st23_do_probe(const char *path) {
    uint8_t *buf = NULL; size_t len = 0;
    char err[256];
    if (st23_read_file(path, &buf, &len, err, sizeof(err)) != 0) {
        printf("=== ST23 PROBE verdict=FAIL reason=%s\n", err);
        free(buf); return 1;
    }
    st23_header h;
    const int32_t *iv = NULL;
    const uint8_t *pv = NULL;
    if (st23_parse(buf, len, NULL, &h, &iv, &pv, err, sizeof(err)) != 0) {
        printf("=== ST23 PROBE verdict=FAIL reason=%s\n", err);
        free(buf); return 1;
    }
    printf("=== ST23 PROBE verdict=PASS version=%u backend=%u n_ids=%u "
           "prefix=%u n_logits=%u n_vocab=%u n_layer=%u ctx=%u "
           "kv_bytes=%llu payload_bytes=%llu file_bytes=%llu fp=%016llx\n",
           h.version, h.backend_id, h.n_ids, h.prefix_len, h.n_logits,
           h.n_vocab, h.n_layer, h.ctx_size,
           (unsigned long long)h.kv_bytes,
           (unsigned long long)h.payload_bytes,
           (unsigned long long)h.file_bytes,
           (unsigned long long)h.fingerprint);
    free(buf);
    return 0;
}

static int st23_do_load(const char *model_path, const char *path,
                        int force_cpu, int flags) {
    uint8_t *buf = NULL; size_t len = 0;
    char err[256];
    if (st23_read_file(path, &buf, &len, err, sizeof(err)) != 0) {
        printf("=== ST23 LOAD verdict=FAIL reason=%s\n", err);
        free(buf); return 1;
    }
    /* Header-only parse first: gives n_ids so the session ctx (and hence
     * the expect.ctx_size) is known BEFORE the engine is opened. */
    st23_header h0;
    const int32_t *iv = NULL;
    const uint8_t *pv = NULL;
    if (st23_parse(buf, len, NULL, &h0, &iv, &pv, err, sizeof(err)) != 0) {
        printf("=== ST23 LOAD verdict=FAIL reason=%s\n", err);
        free(buf); return 1;
    }
    int n_ids0 = (int)h0.n_ids;
    int session_ctx = n_ids0 + 4;

    if (flags & HY4_SNAPSHOT_IO_FRONTEND_ONLY) {
        printf("=== ST23 LOAD verdict=PASS max_abs=null baseline=FRONTEND "
               "pos=%u n_ids=%d tail=%d reason=frontend_only\n",
               h0.prefix_len, n_ids0, n_ids0 - (int)h0.prefix_len);
        free(buf); return 0;
    }

    hy4_engine *e = NULL;
    if (st23_open_engine(model_path, force_cpu, &e) != 0) {
        printf("=== ST23 LOAD verdict=FAIL reason=engine_open\n");
        free(buf); return 1;
    }
    st23_expect ex = st23_expect_of(e, session_ctx);
    hy4_kv_snapshot *snap = NULL;
    int32_t *ids = NULL;
    int n_ids = 0;
    st23_header h;
    if (st23_decode(buf, len, &ex, &snap, &ids, &n_ids, &h, err, sizeof(err)) != 0) {
        printf("=== ST23 LOAD verdict=FAIL reason=%s\n", err);
        hy4_engine_close(e); free(buf); return 1;
    }
    free(buf);
    int prefix = (int)h.prefix_len;
    int tail = n_ids - prefix;
    int n_vocab = hy4_engine_vocab_size(e);
    if (n_vocab <= 0 || (uint32_t)snap->n_logits != (uint32_t)n_vocab ||
        tail < 1) {
        printf("=== ST23 LOAD verdict=FAIL reason=bad_limits\n");
        hy4_kv_snapshot_free(snap); free(ids); hy4_engine_close(e); return 1;
    }

    hy4_session *cand = NULL;
    if (hy4_session_create(&cand, e, session_ctx) != 0) {
        printf("=== ST23 LOAD verdict=FAIL reason=session_create\n");
        hy4_kv_snapshot_free(snap); free(ids); hy4_engine_close(e); return 1;
    }
    if (hy4_session_restore_kv(cand, snap) != 0 ||
        hy4_session_pos(cand) != prefix) {
        printf("=== ST23 LOAD verdict=FAIL reason=restore\n");
        hy4_session_free(cand); hy4_kv_snapshot_free(snap); free(ids);
        hy4_engine_close(e); return 1;
    }

    uint64_t snap_bytes = snap->bytes;
    int ok = 1;
    double max_abs = 0.0;
    const char *baseline = "SKIP";

    if (flags & HY4_SNAPSHOT_IO_SKIP_BASELINE) {
        /* Registered for REAL weights ONLY. NO comparison is fabricated. */
        for (int i = prefix; i < n_ids; i++)
            if (st23_eval(cand, ids[i]) != 0) { ok = 0; break; }
    } else {
        uint64_t ref_bytes = (uint64_t)(tail + 1) * (uint64_t)n_vocab * sizeof(float);
        if (ref_bytes > ST23_MAX_SNAPSHOT_BYTES) {
            printf("=== ST23 LOAD verdict=FAIL reason=bad_limits\n");
            hy4_session_free(cand); hy4_kv_snapshot_free(snap); free(ids);
            hy4_engine_close(e); return 1;
        }
        float *ref = (float *)malloc((size_t)ref_bytes);
        float *cur = (float *)malloc((size_t)n_vocab * sizeof(float));
        hy4_session *base = NULL;
        if (!ref || !cur || hy4_session_create(&base, e, session_ctx) != 0) {
            free(ref); free(cur);
            if (base) hy4_session_free(base);
            printf("=== ST23 LOAD verdict=FAIL reason=oom\n");
            hy4_session_free(cand); hy4_kv_snapshot_free(snap); free(ids);
            hy4_engine_close(e); return 1;
        }
        baseline = "FULL";
        /* Independent no-cache baseline, built INSIDE THIS process. */
        for (int i = 0; i < n_ids && ok; i++) {
            if (st23_eval(base, ids[i]) != 0) { ok = 0; break; }
            if (hy4_session_copy_logits(base, cur, n_vocab) != n_vocab) { ok = 0; break; }
            if (i == prefix - 1)
                memcpy(ref, cur, (size_t)n_vocab * sizeof(float));
            if (i >= prefix)
                memcpy(ref + (size_t)(i - prefix + 1) * n_vocab, cur,
                       (size_t)n_vocab * sizeof(float));
        }
        if (ok) {
            /* Restored last-logits vector must equal the prefix's last one. */
            if (hy4_session_copy_logits(cand, cur, n_vocab) != n_vocab) ok = 0;
            else {
                double d = st23_max_abs(cur, ref, (uint32_t)n_vocab);
                if (d > max_abs) max_abs = d;
            }
        }
        for (int i = prefix; i < n_ids && ok; i++) {
            if (st23_eval(cand, ids[i]) != 0) { ok = 0; break; }
            if (hy4_session_copy_logits(cand, cur, n_vocab) != n_vocab) { ok = 0; break; }
            double d = st23_max_abs(cur,
                        ref + (size_t)(i - prefix + 1) * n_vocab,
                        (uint32_t)n_vocab);
            if (d > max_abs) max_abs = d;
        }
        hy4_session_free(base);
        free(ref); free(cur);
    }

    if (ok && (flags & HY4_SNAPSHOT_IO_SKIP_BASELINE)) {
        printf("=== ST23 LOAD verdict=PASS max_abs=null baseline=SKIP "
               "pos=%d n_ids=%d tail=%d snap_bytes=%llu restored_logits=SKIP\n",
               prefix, n_ids, tail, (unsigned long long)snap_bytes);
    } else if (ok && max_abs == 0.0) {
        printf("=== ST23 LOAD verdict=PASS max_abs=0.000000 baseline=%s "
               "pos=%d n_ids=%d tail=%d snap_bytes=%llu restored_logits=PASS\n",
               baseline, prefix, n_ids, tail, (unsigned long long)snap_bytes);
    } else if (ok) {
        printf("=== ST23 LOAD verdict=FAIL max_abs=%.6f baseline=%s "
               "pos=%d n_ids=%d tail=%d reason=logits_diff\n",
               max_abs, baseline, prefix, n_ids, tail);
    } else {
        printf("=== ST23 LOAD verdict=FAIL reason=decode\n");
    }
    int rc = (ok && max_abs == 0.0) ? 0 : 1;
    hy4_session_free(cand);
    hy4_kv_snapshot_free(snap);
    free(ids);
    hy4_engine_close(e);
    return rc;
}

int hy4_engine_snapshot_run(const char *op, const char *model_path,
                            const char *path, const char *ids_csv,
                            int prefix, int force_cpu, int flags) {
    if (!op) return 1;
    if (strcmp(op, "selftest") == 0) return hy4_snapshot_io_selftest();
    if (!path) { printf("=== ST23 %s verdict=FAIL reason=bad_arguments\n", op); return 1; }
    if (strcmp(op, "probe") == 0) return st23_do_probe(path);
    if (!model_path) { printf("=== ST23 %s verdict=FAIL reason=bad_arguments\n", op); return 1; }
    if (strcmp(op, "save") == 0)
        return st23_do_save(model_path, path, ids_csv, prefix, force_cpu);
    if (strcmp(op, "load") == 0)
        return st23_do_load(model_path, path, force_cpu, flags);
    printf("=== ST23 verdict=FAIL reason=unknown_op op=%s\n", op);
    return 1;
}
