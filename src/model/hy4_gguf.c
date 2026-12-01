/* hy4_gguf.c - minimal GGUF v3 reader, ported from ds4.c's loader (see
 * hy4_gguf.h's header comment for the exact source lines this follows).
 * Deliberately a thin, fail-fast parser for files this project trusts to
 * be well-formed hy_v4 GGUFs - not a hardened parser for untrusted
 * input, and not a generic multi-architecture GGUF library. */

#include "hy4_gguf.h"

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

typedef struct {
    const uint8_t *base;
    uint64_t size;
    uint64_t pos;
    char error[256];
} hy4_cursor;

typedef struct {
    const char *name;
    uint32_t block_elems;
    uint32_t block_bytes;
} hy4_gguf_type_info;

/* Block layouts match ggml's on-disk quant format numbering (ds4 copies
 * the same table verbatim to stay compatible with the GGUF ecosystem -
 * see ds4.c:2418-2449). Only entries actually reachable for a hy_v4 file
 * matter here, but the full table costs nothing to keep for forward
 * compatibility with whatever quantization a converted Hy4 GGUF uses. */
static const hy4_gguf_type_info hy4_gguf_types[] = {
    [0]  = {"f32",      1,   4},
    [1]  = {"f16",      1,   2},
    [2]  = {"q4_0",    32,  18},
    [3]  = {"q4_1",    32,  20},
    [6]  = {"q5_0",    32,  22},
    [7]  = {"q5_1",    32,  24},
    [8]  = {"q8_0",    32,  34},
    [9]  = {"q8_1",    32,  40},
    [10] = {"q2_k",   256,  84},
    [11] = {"q3_k",   256, 110},
    [12] = {"q4_k",   256, 144},
    [13] = {"q5_k",   256, 176},
    [14] = {"q6_k",   256, 210},
    [15] = {"q8_k",   256, 292},
    [16] = {"iq2_xxs",256,  66},
    [17] = {"iq2_xs", 256,  74},
    [18] = {"iq3_xxs",256,  98},
    [19] = {"iq1_s",  256, 110},
    [20] = {"iq4_nl", 256,  50},
    [21] = {"iq3_s",  256, 110},
    [22] = {"iq2_s",  256,  82},
    [23] = {"iq4_xs", 256, 136},
    [24] = {"i8",       1,   1},
    [25] = {"i16",      1,   2},
    [26] = {"i32",      1,   4},
    [27] = {"i64",      1,   8},
    [28] = {"f64",      1,   8},
    [29] = {"iq1_m",  256,  56},
    [30] = {"bf16",     1,   2},
    [39] = {"mxfp4",   32,  17},
};

static void hy4_gguf_die(const char *msg) {
    fprintf(stderr, "hy4: %s\n", msg);
    exit(1);
}

static void hy4_gguf_die_errno(const char *what, const char *path) {
    fprintf(stderr, "hy4: %s '%s': %s\n", what, path, strerror(errno));
    exit(1);
}

static bool hy4_streq(hy4_str s, const char *z) {
    size_t zl = strlen(z);
    return s.len == zl && memcmp(s.ptr, z, zl) == 0;
}

static void cursor_error(hy4_cursor *c, const char *msg) {
    if (c->error[0] == '\0') {
        snprintf(c->error, sizeof(c->error), "%s at byte %" PRIu64, msg, c->pos);
    }
}

static bool cursor_has(hy4_cursor *c, uint64_t n) {
    if (n > c->size || c->pos > c->size - n) {
        cursor_error(c, "truncated GGUF file");
        return false;
    }
    return true;
}

static bool cursor_read(hy4_cursor *c, void *dst, uint64_t n) {
    if (!cursor_has(c, n)) return false;
    memcpy(dst, c->base + c->pos, (size_t)n);
    c->pos += n;
    return true;
}

static bool cursor_skip(hy4_cursor *c, uint64_t n) {
    if (!cursor_has(c, n)) return false;
    c->pos += n;
    return true;
}

static bool cursor_u32(hy4_cursor *c, uint32_t *v) { return cursor_read(c, v, sizeof(*v)); }
static bool cursor_u64(hy4_cursor *c, uint64_t *v) { return cursor_read(c, v, sizeof(*v)); }

static bool cursor_string(hy4_cursor *c, hy4_str *s) {
    uint64_t len;
    if (!cursor_u64(c, &len)) return false;
    if (!cursor_has(c, len)) return false;
    s->ptr = (const char *)(c->base + c->pos);
    s->len = len;
    c->pos += len;
    return true;
}

static uint64_t align_up(uint64_t value, uint64_t alignment) {
    uint64_t rem = value % alignment;
    return rem == 0 ? value : value + alignment - rem;
}

static uint64_t scalar_value_size(uint32_t type) {
    switch (type) {
    case HY4_GGUF_VALUE_UINT8:
    case HY4_GGUF_VALUE_INT8:
    case HY4_GGUF_VALUE_BOOL:
        return 1;
    case HY4_GGUF_VALUE_UINT16:
    case HY4_GGUF_VALUE_INT16:
        return 2;
    case HY4_GGUF_VALUE_UINT32:
    case HY4_GGUF_VALUE_INT32:
    case HY4_GGUF_VALUE_FLOAT32:
        return 4;
    case HY4_GGUF_VALUE_UINT64:
    case HY4_GGUF_VALUE_INT64:
    case HY4_GGUF_VALUE_FLOAT64:
        return 8;
    default:
        return 0;
    }
}

static bool skip_value(hy4_cursor *c, uint32_t type, int depth) {
    if (depth > 8) {
        cursor_error(c, "metadata array nesting is too deep");
        return false;
    }

    uint64_t scalar = scalar_value_size(type);
    if (scalar != 0) return cursor_skip(c, scalar);

    if (type == HY4_GGUF_VALUE_STRING) {
        hy4_str ignored;
        return cursor_string(c, &ignored);
    }

    if (type == HY4_GGUF_VALUE_ARRAY) {
        uint32_t item_type;
        uint64_t len;
        if (!cursor_u32(c, &item_type)) return false;
        if (!cursor_u64(c, &len)) return false;

        uint64_t item_size = scalar_value_size(item_type);
        if (item_size != 0) {
            if (len > UINT64_MAX / (item_size == 0 ? 1 : item_size)) {
                cursor_error(c, "metadata array is too large");
                return false;
            }
            return cursor_skip(c, len * item_size);
        }
        for (uint64_t i = 0; i < len; i++) {
            if (!skip_value(c, item_type, depth + 1)) return false;
        }
        return true;
    }

    cursor_error(c, "unknown GGUF metadata type");
    return false;
}

static const hy4_gguf_type_info *tensor_type_info(uint32_t type) {
    uint32_t n = sizeof(hy4_gguf_types) / sizeof(hy4_gguf_types[0]);
    if (type >= n || hy4_gguf_types[type].name == NULL) return NULL;
    return &hy4_gguf_types[type];
}

static bool tensor_nbytes(uint32_t type, uint64_t elements, uint64_t *bytes) {
    const hy4_gguf_type_info *info = tensor_type_info(type);
    if (!info || info->block_elems == 0) return false;
    uint64_t blocks = (elements + info->block_elems - 1) / info->block_elems;
    if (info->block_bytes != 0 && blocks > UINT64_MAX / info->block_bytes) return false;
    *bytes = blocks * info->block_bytes;
    return true;
}

static hy4_cursor cursor_at_buf(const uint8_t *base, uint64_t size, uint64_t pos) {
    hy4_cursor c = { .base = base, .size = size, .pos = pos, .error = {0} };
    return c;
}

/* f->kv is always SHARD 0's metadata only (hy4_gguf_file's module
 * comment) - every hy4_gguf_get_* lookup implicitly reads shard 0's KV
 * array/mapping through this, which is correct since f->kv/f->map/f->size
 * are the shard-0 aliases. */
static hy4_cursor cursor_at(const hy4_gguf_file *f, uint64_t pos) {
    return cursor_at_buf(f->map, f->size, pos);
}

static const hy4_gguf_kv *find_kv(const hy4_gguf_file *f, const char *key) {
    for (uint64_t i = 0; i < f->n_kv; i++) {
        if (hy4_streq(f->kv[i].key, key)) return &f->kv[i];
    }
    return NULL;
}

bool hy4_gguf_get_string(const hy4_gguf_file *f, const char *key, hy4_str *out) {
    const hy4_gguf_kv *kv = find_kv(f, key);
    if (!kv || kv->type != HY4_GGUF_VALUE_STRING) return false;
    hy4_cursor c = cursor_at(f, kv->value_pos);
    return cursor_string(&c, out);
}

bool hy4_gguf_get_u32(const hy4_gguf_file *f, const char *key, uint32_t *out) {
    const hy4_gguf_kv *kv = find_kv(f, key);
    if (!kv || kv->type != HY4_GGUF_VALUE_UINT32) return false;
    hy4_cursor c = cursor_at(f, kv->value_pos);
    return cursor_u32(&c, out);
}

/* UINT16 getter - needed for split.no/split.count (real community
 * multi-shard GGUFs encode these as UINT16, confirmed against an actual
 * downloaded 6block/Hy4-preview-GGUF shard - not UINT32 like most of
 * this project's other integer metadata). Not part of hy4_gguf.h's
 * public API (static here) since nothing outside this file's own
 * multi-shard-open logic needs a raw u16 getter yet. */
static bool get_u16_buf(const hy4_gguf_kv *kv_arr, uint64_t n_kv, const uint8_t *base, uint64_t size,
                         const char *key, uint16_t *out) {
    for (uint64_t i = 0; i < n_kv; i++) {
        if (!hy4_streq(kv_arr[i].key, key)) continue;
        if (kv_arr[i].type != HY4_GGUF_VALUE_UINT16) return false;
        hy4_cursor c = cursor_at_buf(base, size, kv_arr[i].value_pos);
        return cursor_read(&c, out, sizeof(*out));
    }
    return false;
}

static bool get_i32_buf(const hy4_gguf_kv *kv_arr, uint64_t n_kv, const uint8_t *base, uint64_t size,
                         const char *key, int32_t *out) {
    for (uint64_t i = 0; i < n_kv; i++) {
        if (!hy4_streq(kv_arr[i].key, key)) continue;
        if (kv_arr[i].type != HY4_GGUF_VALUE_INT32) return false;
        hy4_cursor c = cursor_at_buf(base, size, kv_arr[i].value_pos);
        return cursor_read(&c, out, sizeof(*out));
    }
    return false;
}

bool hy4_gguf_get_u64(const hy4_gguf_file *f, const char *key, uint64_t *out) {
    const hy4_gguf_kv *kv = find_kv(f, key);
    if (!kv) return false;
    hy4_cursor c = cursor_at(f, kv->value_pos);
    if (kv->type == HY4_GGUF_VALUE_UINT64) return cursor_u64(&c, out);
    if (kv->type == HY4_GGUF_VALUE_UINT32) {
        uint32_t v = 0;
        if (!cursor_u32(&c, &v)) return false;
        *out = v;
        return true;
    }
    return false;
}

bool hy4_gguf_get_f32(const hy4_gguf_file *f, const char *key, float *out) {
    const hy4_gguf_kv *kv = find_kv(f, key);
    if (!kv) return false;
    hy4_cursor c = cursor_at(f, kv->value_pos);
    if (kv->type == HY4_GGUF_VALUE_FLOAT32) return cursor_read(&c, out, sizeof(*out));
    if (kv->type == HY4_GGUF_VALUE_FLOAT64) {
        double v = 0.0;
        if (!cursor_read(&c, &v, sizeof(v))) return false;
        *out = (float)v;
        return true;
    }
    return false;
}

bool hy4_gguf_get_bool(const hy4_gguf_file *f, const char *key, bool *out) {
    const hy4_gguf_kv *kv = find_kv(f, key);
    if (!kv || kv->type != HY4_GGUF_VALUE_BOOL) return false;
    hy4_cursor c = cursor_at(f, kv->value_pos);
    uint8_t v = 0;
    if (!cursor_read(&c, &v, sizeof(v))) return false;
    *out = v != 0;
    return true;
}

bool hy4_gguf_get_bool_array(const hy4_gguf_file *f, const char *key,
                             bool *out, uint32_t cap, uint32_t *n_out) {
    if (n_out) *n_out = 0;
    const hy4_gguf_kv *kv = find_kv(f, key);
    if (!kv || kv->type != HY4_GGUF_VALUE_ARRAY) return false;

    hy4_cursor c = cursor_at(f, kv->value_pos);
    uint32_t item_type = 0;
    uint64_t len = 0;
    if (!cursor_u32(&c, &item_type)) return false;
    if (!cursor_u64(&c, &len)) return false;
    if (item_type != HY4_GGUF_VALUE_BOOL) return false;

    if (n_out) *n_out = (uint32_t)(len > UINT32_MAX ? UINT32_MAX : len);
    uint64_t n = len < cap ? len : cap;
    for (uint64_t i = 0; i < n; i++) {
        uint8_t v = 0;
        if (!cursor_read(&c, &v, sizeof(v))) return false;
        out[i] = v != 0;
    }
    return true;
}

bool hy4_gguf_get_f32_array(const hy4_gguf_file *f, const char *key,
                            float *out, uint32_t cap, uint32_t *n_out) {
    if (n_out) *n_out = 0;
    const hy4_gguf_kv *kv = find_kv(f, key);
    if (!kv || kv->type != HY4_GGUF_VALUE_ARRAY) return false;

    hy4_cursor c = cursor_at(f, kv->value_pos);
    uint32_t item_type = 0;
    uint64_t len = 0;
    if (!cursor_u32(&c, &item_type)) return false;
    if (!cursor_u64(&c, &len)) return false;
    if (item_type != HY4_GGUF_VALUE_FLOAT32) return false;

    if (n_out) *n_out = (uint32_t)(len > UINT32_MAX ? UINT32_MAX : len);
    uint64_t n = len < cap ? len : cap;
    for (uint64_t i = 0; i < n; i++) {
        if (!cursor_read(&c, &out[i], sizeof(out[i]))) return false;
    }
    return true;
}

bool hy4_gguf_get_string_array(const hy4_gguf_file *f, const char *key,
                               hy4_str **out, uint32_t *n_out) {
    if (out) *out = NULL;
    if (n_out) *n_out = 0;
    const hy4_gguf_kv *kv = find_kv(f, key);
    if (!kv || kv->type != HY4_GGUF_VALUE_ARRAY) return false;

    hy4_cursor c = cursor_at(f, kv->value_pos);
    uint32_t item_type = 0;
    uint64_t len = 0;
    if (!cursor_u32(&c, &item_type) || !cursor_u64(&c, &len)) return false;
    if (item_type != HY4_GGUF_VALUE_STRING || len > UINT32_MAX) return false;

    hy4_str *arr = (hy4_str *)calloc(len ? (size_t)len : 1, sizeof(*arr));
    if (!arr) return false;
    for (uint64_t i = 0; i < len; i++) {
        if (!cursor_string(&c, &arr[i])) {
            free(arr);
            return false;
        }
    }
    *out = arr;
    if (n_out) *n_out = (uint32_t)len;
    return true;
}

bool hy4_gguf_get_i32_array(const hy4_gguf_file *f, const char *key,
                            int32_t **out, uint32_t *n_out) {
    if (out) *out = NULL;
    if (n_out) *n_out = 0;
    const hy4_gguf_kv *kv = find_kv(f, key);
    if (!kv || kv->type != HY4_GGUF_VALUE_ARRAY) return false;

    hy4_cursor c = cursor_at(f, kv->value_pos);
    uint32_t item_type = 0;
    uint64_t len = 0;
    if (!cursor_u32(&c, &item_type) || !cursor_u64(&c, &len)) return false;
    if ((item_type != HY4_GGUF_VALUE_INT32 && item_type != HY4_GGUF_VALUE_UINT32) || len > UINT32_MAX) return false;

    int32_t *arr = (int32_t *)calloc(len ? (size_t)len : 1, sizeof(*arr));
    if (!arr) return false;
    for (uint64_t i = 0; i < len; i++) {
        if (!cursor_read(&c, &arr[i], sizeof(arr[i]))) {
            free(arr);
            return false;
        }
    }
    *out = arr;
    if (n_out) *n_out = (uint32_t)len;
    return true;
}

const void *hy4_gguf_tensor_raw(const hy4_gguf_file *f, const hy4_gguf_tensor *t) {
    if (!t) return NULL;
    if (t->shard >= f->n_shards) hy4_gguf_die("internal: tensor references an out-of-range shard index");
    return (const void *)(f->shards[t->shard].map + t->abs_offset);
}

const float *hy4_gguf_tensor_f32(const hy4_gguf_file *f, const hy4_gguf_tensor *t) {
    if (!t) return NULL;
    if (t->type != HY4_TENSOR_F32) {
        hy4_gguf_die("tensor is not F32 (hy4_gguf_tensor_f32 only supports plain F32 tensors)");
    }
    return (const float *)hy4_gguf_tensor_raw(f, t);
}

const float *hy4_gguf_find_tensor_f32(const hy4_gguf_file *f, const char *name) {
    const hy4_gguf_tensor *t = hy4_gguf_find_tensor(f, name);
    if (!t) return NULL;
    return hy4_gguf_tensor_f32(f, t);
}

void hy4_gguf_tensor_file_location(const hy4_gguf_file *f, const hy4_gguf_tensor *t,
                                   int *fd_out, uint64_t *abs_offset_out) {
    if (!t || t->shard >= f->n_shards) hy4_gguf_die("internal: tensor references an out-of-range shard index");
    if (fd_out) *fd_out = f->shards[t->shard].fd;
    if (abs_offset_out) *abs_offset_out = t->abs_offset;
}

const hy4_gguf_tensor *hy4_gguf_find_tensor(const hy4_gguf_file *f, const char *name) {
    for (uint64_t i = 0; i < f->n_tensors; i++) {
        if (hy4_streq(f->tensors[i].name, name)) return &f->tensors[i];
    }
    return NULL;
}

char *hy4_gguf_tensor_name(char *buf, size_t buf_len, uint32_t bid, const char *suffix) {
    int n = snprintf(buf, buf_len, "blk.%u.%s", bid, suffix);
    if (n < 0 || (size_t)n >= buf_len) return NULL;
    return buf;
}

bool hy4_gguf_is_hy_v4(const hy4_gguf_file *f) {
    hy4_str arch = {0};
    return hy4_gguf_get_string(f, "general.architecture", &arch) && hy4_streq(arch, "hy_v4");
}

/* Reads one shard's GGUF header + KV directory into a freshly allocated
 * hy4_gguf_kv array (returned via kv_out / n_kv_out), WITHOUT touching
 * f (this is shared by shard 0's normal parse_metadata path below AND
 * by every subsidiary shard's "just read split.no/split.count enough to
 * validate and move on" path - subsidiary shards' KV arrays are
 * discarded immediately after use, not kept in f->kv, per
 * hy4_gguf_file's module comment that f->kv is shard-0-only). On
 * success leaves *c positioned right after the KV directory (ready for
 * parse_tensors_buf below); dies on any malformed input, matching this
 * whole file's fail-fast policy. Returns the shard's own alignment via
 * *alignment_out (general.alignment, defaulting to 32 if absent). */
static void parse_metadata_buf(hy4_cursor *c, hy4_gguf_kv **kv_out, uint64_t *n_kv_out, uint64_t *alignment_out) {
    uint64_t n_kv = *n_kv_out;
    if (n_kv > c->size - c->pos) hy4_gguf_die("GGUF metadata count exceeds file size");
    hy4_gguf_kv *kv = calloc((size_t)n_kv, sizeof(kv[0]));
    if (!kv) hy4_gguf_die("out of memory while allocating metadata table");

    uint64_t alignment = 32;

    for (uint64_t i = 0; i < n_kv; i++) {
        hy4_gguf_kv *entry = &kv[i];

        if (!cursor_string(c, &entry->key)) hy4_gguf_die(c->error);
        if (!cursor_u32(c, &entry->type)) hy4_gguf_die(c->error);

        entry->value_pos = c->pos;

        if (hy4_streq(entry->key, "general.alignment") && entry->type == HY4_GGUF_VALUE_UINT32) {
            hy4_cursor tmp = cursor_at_buf(c->base, c->size, entry->value_pos);
            uint32_t v;
            if (cursor_u32(&tmp, &v) && v != 0) alignment = v;
        }

        if (!skip_value(c, entry->type, 0)) hy4_gguf_die(c->error);
    }

    *kv_out = kv;
    *alignment_out = alignment;
}

/* Parses one shard's tensor directory starting at *c (already
 * positioned right after that shard's own KV directory by
 * parse_metadata_buf above), resolving each tensor's abs_offset against
 * THIS SHARD's own tensor_data_pos/alignment/size (every shard has its
 * own independently-aligned tensor-data section - confirmed against a
 * real downloaded multi-shard file, not assumed). Writes into
 * tensors_out[0..n_tensors), which the caller must have already
 * allocated with room for exactly this shard's n_tensors entries -
 * every tensor's `shard` field is set to `shard_idx` here. */
static void parse_tensors_buf(hy4_cursor *c, hy4_gguf_tensor *tensors_out, uint64_t n_tensors,
                               uint64_t alignment, uint32_t shard_idx, uint64_t shard_size,
                               uint64_t *tensor_data_pos_out, uint64_t *max_tensor_bytes_inout) {
    if (n_tensors > c->size - c->pos) hy4_gguf_die("GGUF tensor count exceeds file size");

    for (uint64_t i = 0; i < n_tensors; i++) {
        hy4_gguf_tensor *t = &tensors_out[i];
        memset(t, 0, sizeof(*t));
        t->shard = shard_idx;

        if (!cursor_string(c, &t->name)) hy4_gguf_die(c->error);
        if (!cursor_u32(c, &t->ndim)) hy4_gguf_die(c->error);
        if (t->ndim == 0 || t->ndim > HY4_MAX_DIMS) {
            hy4_gguf_die("tensor has an unsupported number of dimensions");
        }

        t->elements = 1;
        for (uint32_t d = 0; d < t->ndim; d++) {
            if (!cursor_u64(c, &t->dim[d])) hy4_gguf_die(c->error);
            if (t->dim[d] != 0 && t->elements > UINT64_MAX / t->dim[d]) {
                hy4_gguf_die("tensor element count overflow");
            }
            t->elements *= t->dim[d];
        }

        if (!cursor_u32(c, &t->type)) hy4_gguf_die(c->error);
        if (!cursor_u64(c, &t->rel_offset)) hy4_gguf_die(c->error);

        if (!tensor_nbytes(t->type, t->elements, &t->bytes)) {
            fprintf(stderr, "hy4: warning: tensor %.*s has unsupported GGUF type %u\n",
                    (int)t->name.len, t->name.ptr, t->type);
        }
    }

    uint64_t tensor_data_pos = align_up(c->pos, alignment);
    *tensor_data_pos_out = tensor_data_pos;

    for (uint64_t i = 0; i < n_tensors; i++) {
        hy4_gguf_tensor *t = &tensors_out[i];
        if (t->rel_offset > UINT64_MAX - tensor_data_pos) {
            hy4_gguf_die("tensor offset overflow");
        }
        t->abs_offset = tensor_data_pos + t->rel_offset;
        if (t->bytes != 0 && (t->abs_offset > shard_size || t->bytes > shard_size - t->abs_offset)) {
            hy4_gguf_die("tensor points outside GGUF shard file");
        }
        if (t->bytes > *max_tensor_bytes_inout) *max_tensor_bytes_inout = t->bytes;
    }
}

/* Opens and mmaps exactly one GGUF shard file (header/KV directory NOT
 * parsed beyond what's needed to find split.no/split.count/n_kv/
 * n_tensors - full KV parsing only happens for shard 0's KV array, which
 * the caller does separately; this helper's job is just "get the file
 * mapped and its header cursor positioned", shared by both the shard-0
 * open path and every subsidiary shard's open path below). Dies on any
 * I/O or malformed-header error, matching this file's fail-fast policy. */
static void open_shard_file(hy4_gguf_shard *shard, const char *path,
                            uint32_t *version_out, uint64_t *n_tensors_out, uint64_t *n_kv_out) {
    memset(shard, 0, sizeof(*shard));
    shard->fd = -1;

    int fd = open(path, O_RDONLY);
    if (fd == -1) hy4_gguf_die_errno("cannot open model shard", path);

    struct stat st;
    if (fstat(fd, &st) == -1) hy4_gguf_die_errno("cannot stat model shard", path);
    if (st.st_size < 32) hy4_gguf_die("model shard file is too small to be GGUF");

    /* Private read-only mapping: this project has no Metal no-copy-buffer
     * requirement (ds4's reason for a shared mapping in some paths), so
     * MAP_PRIVATE is the right default everywhere here (see
     * docs/HARDWARE.md - single CUDA backend only). */
    void *map = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (map == MAP_FAILED) hy4_gguf_die_errno("cannot mmap model shard", path);

    shard->fd = fd;
    shard->map = map;
    shard->size = (uint64_t)st.st_size;

    hy4_cursor c = cursor_at_buf(shard->map, shard->size, 0);
    uint32_t magic;
    if (!cursor_u32(&c, &magic)) hy4_gguf_die(c.error);
    if (magic != HY4_GGUF_MAGIC) hy4_gguf_die("model shard is not a GGUF file");
    if (!cursor_u32(&c, version_out)) hy4_gguf_die(c.error);
    if (*version_out != 3) hy4_gguf_die("only GGUF v3 is supported");
    if (!cursor_u64(&c, n_tensors_out)) hy4_gguf_die(c.error);
    if (!cursor_u64(&c, n_kv_out)) hy4_gguf_die(c.error);
}

/* Builds the N-th split filename from `first_path` (the path the caller
 * actually opened, 1-indexed split_no==1), following llama.cpp's
 * llama_split_prefix + llama_split_path convention EXACTLY -
 * "%s-%05d-of-%05d.gguf" (0-indexed split_no internally, formatted as
 * split_no+1 - see Strata third_party/llama.cpp/src/
 * llama.cpp:544-595, this project's one and only split-naming
 * authority; do not invent a different naming scheme). Returns a
 * malloc'd string the caller must free, or NULL if first_path does not
 * look like a split filename (i.e. split_count<=1 and this should never
 * have been called). */
static char *build_split_path(const char *first_path, uint32_t split_no_0based, uint32_t split_count) {
    char postfix[32];
    snprintf(postfix, sizeof(postfix), "-%05u-of-%05u.gguf", 1u, split_count);
    size_t path_len = strlen(first_path), postfix_len = strlen(postfix);
    if (path_len <= postfix_len) return NULL;
    size_t prefix_len = path_len - postfix_len;
    if (memcmp(first_path + prefix_len, postfix, postfix_len) != 0) return NULL;

    char *out = malloc(prefix_len + 32);
    if (!out) hy4_gguf_die("out of memory building split path");
    memcpy(out, first_path, prefix_len);
    snprintf(out + prefix_len, 32, "-%05u-of-%05u.gguf", split_no_0based + 1, split_count);
    return out;
}

void hy4_gguf_open(hy4_gguf_file *f, const char *path) {
    memset(f, 0, sizeof(*f));
    f->fd = -1;

    uint32_t version = 0;
    uint64_t n_tensors_shard0 = 0, n_kv_shard0 = 0;
    hy4_gguf_shard shard0;
    open_shard_file(&shard0, path, &version, &n_tensors_shard0, &n_kv_shard0);
    f->version = version;

    hy4_cursor c0 = cursor_at_buf(shard0.map, shard0.size, 24); /* magic(4)+version(4)+n_tensors(8)+n_kv(8) */
    uint64_t alignment0 = 32;
    parse_metadata_buf(&c0, &f->kv, &n_kv_shard0, &alignment0);
    f->n_kv = n_kv_shard0;
    f->alignment = alignment0;

    /* Determine split.count up front (shard 0's own KV, just parsed) -
     * everything below branches on whether this is a single-file GGUF
     * (the synthetic test file, and any future non-split real file -
     * split.count absent or <=1) or a real multi-shard model. */
    uint16_t split_no = 0, split_count = 1;
    (void)get_u16_buf(f->kv, f->n_kv, shard0.map, shard0.size, "split.no", &split_no);
    get_u16_buf(f->kv, f->n_kv, shard0.map, shard0.size, "split.count", &split_count);
    if (split_count < 1) split_count = 1;
    if (split_no != 0) {
        hy4_gguf_die("model must be opened with its FIRST split (split.no != 0 in the given file)");
    }

    f->n_shards = split_count;
    f->shards = calloc(split_count, sizeof(f->shards[0]));
    if (!f->shards) hy4_gguf_die("out of memory allocating shard table");
    f->shards[0] = shard0;

    /* Total tensor count across all shards: split.tensors.count when
     * split (confirmed INT32 on a real downloaded shard, not UINT32 -
     * see get_i32_buf's comment), else just shard 0's own n_tensors. */
    uint64_t n_tensors_total = n_tensors_shard0;
    if (split_count > 1) {
        int32_t split_tensors_count = 0;
        if (!get_i32_buf(f->kv, f->n_kv, shard0.map, shard0.size, "split.tensors.count", &split_tensors_count)
            || split_tensors_count < 0) {
            hy4_gguf_die("multi-shard GGUF missing or malformed split.tensors.count");
        }
        n_tensors_total = (uint64_t)split_tensors_count;
    }
    f->n_tensors = n_tensors_total;

    f->tensors = calloc((size_t)n_tensors_total, sizeof(f->tensors[0]));
    if (!f->tensors) hy4_gguf_die("out of memory while allocating tensor table");

    uint64_t written = 0;
    parse_tensors_buf(&c0, f->tensors, n_tensors_shard0, f->alignment, 0, shard0.size,
                      &f->shards[0].tensor_data_pos, &f->max_tensor_bytes);
    written += n_tensors_shard0;
    f->tensor_data_pos = f->shards[0].tensor_data_pos; /* shard-0 alias, per hy4_gguf_file's comment */

    for (uint32_t s = 1; s < f->n_shards; s++) {
        char *split_path = build_split_path(path, s, split_count);
        if (!split_path) hy4_gguf_die("failed to derive multi-shard GGUF split filename");

        uint32_t shard_version = 0;
        uint64_t shard_n_tensors = 0, shard_n_kv = 0;
        open_shard_file(&f->shards[s], split_path, &shard_version, &shard_n_tensors, &shard_n_kv);
        if (shard_version != f->version) hy4_gguf_die("multi-shard GGUF has mismatched version across shards");

        hy4_cursor cs = cursor_at_buf(f->shards[s].map, f->shards[s].size, 24);
        hy4_gguf_kv *shard_kv = NULL;
        uint64_t shard_alignment = 32;
        parse_metadata_buf(&cs, &shard_kv, &shard_n_kv, &shard_alignment);

        uint16_t this_split_no = 0;
        if (!get_u16_buf(shard_kv, shard_n_kv, f->shards[s].map, f->shards[s].size, "split.no", &this_split_no)) {
            hy4_gguf_die("multi-shard GGUF split file is missing split.no");
        }
        if (this_split_no != s) hy4_gguf_die("multi-shard GGUF split file has unexpected split.no");
        free(shard_kv); /* subsidiary shards' KV is not retained - see hy4_gguf_file's module comment */

        if (written + shard_n_tensors > n_tensors_total) {
            hy4_gguf_die("multi-shard GGUF tensor count exceeds split.tensors.count");
        }
        parse_tensors_buf(&cs, f->tensors + written, shard_n_tensors, shard_alignment, s, f->shards[s].size,
                          &f->shards[s].tensor_data_pos, &f->max_tensor_bytes);
        written += shard_n_tensors;

        free(split_path);
    }

    if (written != n_tensors_total) {
        hy4_gguf_die("multi-shard GGUF: tensors found across all shards does not match split.tensors.count");
    }

    /* Shard-0 aliases, per hy4_gguf_file's module comment - existing
     * single-shard call sites (hy4_gpu_set_model_fd, the synthetic test
     * path) keep reading these unchanged. */
    f->fd = f->shards[0].fd;
    f->map = f->shards[0].map;
    f->size = f->shards[0].size;
    f->file_size = f->shards[0].size;
}

void hy4_gguf_close(hy4_gguf_file *f) {
    if (!f) return;
    for (uint32_t s = 0; s < f->n_shards; s++) {
        hy4_gguf_shard *shard = &f->shards[s];
        if (shard->map && shard->size) munmap((void *)shard->map, (size_t)shard->size);
        if (shard->fd >= 0) close(shard->fd);
    }
    free(f->shards);
    free(f->kv);
    free(f->tensors);
    memset(f, 0, sizeof(*f));
    f->fd = -1;
}

static const char *tensor_type_name(uint32_t type) {
    const hy4_gguf_type_info *info = tensor_type_info(type);
    return info ? info->name : "unknown";
}

void hy4_gguf_print_summary(const hy4_gguf_file *f, FILE *fp) {
    fprintf(fp, "gguf: version=%u n_kv=%" PRIu64 " n_tensors=%" PRIu64
                " alignment=%" PRIu64 " tensor_data_pos=%" PRIu64 " n_shards=%u\n",
            f->version, f->n_kv, f->n_tensors, f->alignment, f->tensor_data_pos, f->n_shards);

    hy4_str arch = {0};
    if (hy4_gguf_get_string(f, "general.architecture", &arch)) {
        fprintf(fp, "  general.architecture = %.*s\n", (int)arch.len, arch.ptr);
    }

    fprintf(fp, "  --- metadata (%" PRIu64 " keys, shard 0 only) ---\n", f->n_kv);
    for (uint64_t i = 0; i < f->n_kv; i++) {
        const hy4_gguf_kv *kv = &f->kv[i];
        fprintf(fp, "  %.*s (type %u)\n", (int)kv->key.len, kv->key.ptr, kv->type);
    }

    fprintf(fp, "  --- tensors (%" PRIu64 ") ---\n", f->n_tensors);
    for (uint64_t i = 0; i < f->n_tensors; i++) {
        const hy4_gguf_tensor *t = &f->tensors[i];
        fprintf(fp, "  %.*s: dims=[", (int)t->name.len, t->name.ptr);
        for (uint32_t d = 0; d < t->ndim; d++) {
            fprintf(fp, "%s%" PRIu64, d ? "," : "", t->dim[d]);
        }
        fprintf(fp, "] type=%s bytes=%" PRIu64 " shard=%u offset=%" PRIu64 "\n",
                tensor_type_name(t->type), t->bytes, t->shard, t->abs_offset);
    }
}
