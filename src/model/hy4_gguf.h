#ifndef HY4_GGUF_H
#define HY4_GGUF_H

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Minimal GGUF v3 reader, ported from ds4.c's loader (see
 * antirez/ds4 ds4.c:2386-2852 - DS4_GGUF_MAGIC,
 * the GGUF_VALUE_* enum, gguf_types[] block layout table, ds4_cursor,
 * parse_metadata/parse_tensors). Same approach: mmap once, parse only
 * the header/KV directory/tensor directory, leave tensor bytes in place,
 * resolve weights by adding tensor offsets to the mapping. This is NOT a
 * generic GGUF library - it only understands what this project needs to
 * validate a `general.architecture == "hy_v4"` file against `hy4_shape`
 * and locate its tensors by the names confirmed in
 * docs/ARCHITECTURE.md §3. */

#define HY4_GGUF_MAGIC 0x46554747u /* "GGUF", little endian. */
#define HY4_MAX_DIMS 8

typedef struct {
    const char *ptr;
    uint64_t len;
} hy4_str;

typedef struct {
    hy4_str key;
    uint32_t type;      /* HY4_GGUF_VALUE_* */
    uint64_t value_pos;  /* absolute offset into the mapping where the value starts */
} hy4_gguf_kv;

typedef struct {
    hy4_str name;
    uint32_t ndim;
    uint64_t dim[HY4_MAX_DIMS];
    uint32_t type;        /* HY4_GGUF_TENSOR_* quant type */
    uint64_t rel_offset;   /* offset relative to tensor_data_pos, as stored in the file */
    uint64_t abs_offset;   /* resolved absolute offset into the OWNING SHARD's mapping (shards[shard].map),
                             * NOT a single project-wide mapping once n_shards > 1 - see hy4_gguf_file's
                             * comment on multi-shard GGUFs below. Use hy4_gguf_tensor_f32/
                             * hy4_gguf_tensor_file_offset rather than combining this with f->map
                             * directly, since that assumption silently breaks for shard > 0. */
    uint64_t elements;
    uint64_t bytes;       /* 0 if the quant type is unknown/unsupported */
    uint32_t shard;        /* index into f->shards[] - which split file this tensor's bytes live in */
} hy4_gguf_tensor;

/* One physical GGUF file backing part of a (possibly multi-shard) model.
 * Every real community Hy4 quantization ships as dozens of split files
 * (e.g. 6block/Hy4-preview-GGUF's IQ2_XS tier: 39 shards, `split.count`/
 * `split.no`/`split.tensors.count` metadata keys, `%s-%05d-of-%05d.gguf`
 * naming per llama.cpp's llama_split_path/llama_split_prefix convention -
 * see Strata third_party/llama.cpp/src/llama.cpp:544-595
 * and src/llama-model-loader.cpp:592-663 for the exact reference this is
 * ported from). Only shard 0 carries the FULL metadata KV set (general.*,
 * hy_v4.*, etc.) - every other shard's KV directory is just `split.no`/
 * `split.count`/`split.tensors.count` plus general.architecture/general.type,
 * confirmed empirically against a real downloaded shard; all
 * hy4_gguf_get_* lookups below only ever read shard 0's KV array. */
typedef struct {
    int fd;
    const uint8_t *map;
    uint64_t size;             /* mapped bytes for this one shard's file */
    uint64_t tensor_data_pos;  /* this shard's own tensor-data section start, per ITS OWN alignment/header */
} hy4_gguf_shard;

typedef struct hy4_gguf_file {
    /* Backward-compatible aliases for the single-shard (synthetic test
     * GGUF, and any future non-split real file) case - always equal to
     * shards[0]'s fields. Existing code (hy4_cpu.h's m->gguf.fd usage for
     * hy4_gpu_set_model_fd, the synthetic-GGUF test path) keeps working
     * unchanged; it only reads the WHOLE model correctly when n_shards==1,
     * since routed-expert tensors can live in any shard once split -
     * hy4_gpu_set_model_fd's single-fd pread streaming contract does NOT
     * yet handle that case (the note on this). */
    int fd;
    const uint8_t *map;
    uint64_t size;        /* mapped bytes */
    uint64_t file_size;

    uint32_t version;
    uint64_t n_kv;
    uint64_t n_tensors;    /* total tensors across ALL shards (split.tensors.count when split, else shard 0's own count) */
    uint64_t alignment;    /* shard 0's alignment; other shards may differ but are not expected to for this project */
    uint64_t tensor_data_pos; /* shard 0's own tensor_data_pos - same caveat as the fd/map aliases above */
    uint64_t max_tensor_bytes;

    hy4_gguf_kv *kv;        /* shard 0's metadata only, per this struct's module comment */
    hy4_gguf_tensor *tensors; /* flat across ALL shards; each tensor's `shard` field says which hy4_gguf_shard owns it */

    uint32_t n_shards;
    hy4_gguf_shard *shards;
} hy4_gguf_file;

enum {
    HY4_GGUF_VALUE_UINT8   = 0,
    HY4_GGUF_VALUE_INT8    = 1,
    HY4_GGUF_VALUE_UINT16  = 2,
    HY4_GGUF_VALUE_INT16   = 3,
    HY4_GGUF_VALUE_UINT32  = 4,
    HY4_GGUF_VALUE_INT32   = 5,
    HY4_GGUF_VALUE_FLOAT32 = 6,
    HY4_GGUF_VALUE_BOOL    = 7,
    HY4_GGUF_VALUE_STRING  = 8,
    HY4_GGUF_VALUE_ARRAY   = 9,
    HY4_GGUF_VALUE_UINT64  = 10,
    HY4_GGUF_VALUE_INT64   = 11,
    HY4_GGUF_VALUE_FLOAT64 = 12,
};

/* Quant type numeric values match ggml's enum (ds4 copies these too, to
 * stay compatible with the GGUF ecosystem's on-disk numbering) - only the
 * subset actually expected in a hy_v4 GGUF is named here; others parse
 * fine via gguf_types[] but have no symbolic name in this project yet. */
enum {
    HY4_TENSOR_F32    = 0,
    HY4_TENSOR_F16    = 1,
    HY4_TENSOR_Q4_0   = 2,
    HY4_TENSOR_Q8_0   = 8,
    HY4_TENSOR_Q2_K   = 10,
    HY4_TENSOR_Q4_K   = 12,
    HY4_TENSOR_Q5_K   = 13,
    HY4_TENSOR_Q6_K   = 14,
    HY4_TENSOR_Q8_K   = 15,
    HY4_TENSOR_IQ2_XXS= 16,
    HY4_TENSOR_IQ2_XS = 17,
    HY4_TENSOR_I32    = 26,
    HY4_TENSOR_BF16   = 30,
    HY4_TENSOR_MXFP4  = 39,
};

/* Opens, mmaps, and parses `path`'s GGUF header/KV directory/tensor
 * directory. Exits the process with an error message on any malformed
 * input (mirrors ds4_die()'s fail-fast policy - this is a loader for a
 * file this project trusts to be well-formed, not a hardened parser for
 * untrusted input). Does not validate architecture or any hy4_shape
 * field - call hy4_gguf_check_arch() separately after opening. */
void hy4_gguf_open(hy4_gguf_file *f, const char *path);
void hy4_gguf_close(hy4_gguf_file *f);

/* Metadata lookups. Return false (without dying) when the key is absent
 * or has the wrong type - callers decide whether a missing key is fatal
 * for their purpose. */
bool hy4_gguf_get_string(const hy4_gguf_file *f, const char *key, hy4_str *out);
bool hy4_gguf_get_u32(const hy4_gguf_file *f, const char *key, uint32_t *out);
bool hy4_gguf_get_u64(const hy4_gguf_file *f, const char *key, uint64_t *out);
bool hy4_gguf_get_f32(const hy4_gguf_file *f, const char *key, float *out);
bool hy4_gguf_get_bool(const hy4_gguf_file *f, const char *key, bool *out);

/* Array metadata lookups (GGUF_VALUE_ARRAY). Needed for indexer_types
 * (bool array, one entry per layer) and swiglu_clamp_exp (f32 array, one
 * entry per layer) - see docs/ARCHITECTURE.md §1. Returns false without
 * dying if the key is absent, has the wrong item type, or `cap` is too
 * small (n_out is still set to the real length so the caller can detect
 * truncation). */
bool hy4_gguf_get_bool_array(const hy4_gguf_file *f, const char *key,
                             bool *out, uint32_t cap, uint32_t *n_out);
bool hy4_gguf_get_f32_array(const hy4_gguf_file *f, const char *key,
                            float *out, uint32_t cap, uint32_t *n_out);

/* Whole-array getters for the tokenizer metadata (the tokenizer's
 * tokenizer.ggml.tokens / .merges / .token_type). Unlike the capped
 * getters above these allocate and return the ENTIRE array: a real Hy4
 * GGUF has 120832 token strings and 119744 merge rules, so truncating
 * to a caller-supplied cap would silently corrupt BPE encoding.
 *
 * hy4_gguf_get_string_array returns hy4_str pointers straight into the
 * shard-0 mmap (NOT NUL-terminated, NOT copied) - valid only while `f`
 * stays open. The caller owns the array itself and must free() it.
 * hy4_gguf_get_i32_array returns a malloc'd int32_t array, likewise
 * caller-owned. Both return false without dying on a missing key, a
 * wrong item type, or an allocation failure. */
bool hy4_gguf_get_string_array(const hy4_gguf_file *f, const char *key,
                               hy4_str **out, uint32_t *n_out);
bool hy4_gguf_get_i32_array(const hy4_gguf_file *f, const char *key,
                            int32_t **out, uint32_t *n_out);

/* Tensor lookup by exact GGUF name (e.g. "blk.3.attn_q_a.weight" - see
 * docs/ARCHITECTURE.md §3 for the full confirmed name list, and
 * hy4_gguf_tensor_name() below for building these strings). Returns NULL
 * if absent. */
const hy4_gguf_tensor *hy4_gguf_find_tensor(const hy4_gguf_file *f, const char *name);

/* Raw F32 data pointer for a tensor already known to be HY4_TENSOR_F32
 * (dies if the type doesn't match - callers must check, or only use this
 * on tensors they wrote/expect as plain F32, as this project's synthetic
 * test files and any imatrix/debug conversions do). Points directly into
 * the OWNING SHARD's mmap (f->shards[t->shard].map + t->abs_offset, NOT
 * f->map + t->abs_offset once n_shards > 1); valid only while the
 * hy4_gguf_file stays open. */
const float *hy4_gguf_tensor_f32(const hy4_gguf_file *f, const hy4_gguf_tensor *t);

/* Raw (non-dequantized) byte pointer for a tensor of ANY GGUF type,
 * living in its owning shard's mmap - needed by quantized-tensor dequant
 * paths (the IQ2_XS/Q6_K/Q8_0 dequant item) that
 * hy4_gguf_tensor_f32 above deliberately refuses (it only ever returns
 * F32 data, by design - see its own comment). Returns NULL for a NULL
 * tensor; does not validate t->type at all, unlike hy4_gguf_tensor_f32. */
const void *hy4_gguf_tensor_raw(const hy4_gguf_file *f, const hy4_gguf_tensor *t);

/* This tensor's real on-disk file descriptor and ABSOLUTE byte offset
 * WITHIN THAT FILE (not within some project-wide concatenation) - what
 * hy4_gpu_set_model_fd-style pread-based streaming (hy4_cuda_stream.cu)
 * needs once a tensor can live in any of several shard files, instead of
 * the single-fd assumption hy4_cpu_layer's ffn_*_exps_file_off fields
 * currently bake in (see hy4_cpu.h's comment on those fields - STILL
 * single-shard-only as of this function's introduction; a caller
 * streaming from a split GGUF must additionally track per-tensor fd via
 * this function, not just a single model-wide fd). */
void hy4_gguf_tensor_file_location(const hy4_gguf_file *f, const hy4_gguf_tensor *t,
                                   int *fd_out, uint64_t *abs_offset_out);

/* Convenience: find-then-hy4_gguf_tensor_f32 in one call. Returns NULL if
 * the tensor is absent (does not die); still dies if present but not F32. */
const float *hy4_gguf_find_tensor_f32(const hy4_gguf_file *f, const char *name);

/* Builds a "blk.{bid}.<suffix>" tensor name into `buf` (e.g. suffix
 * "attn_q_a.weight") - callers must not hand-format these strings
 * themselves, to keep the naming convention in one place. Returns buf,
 * or NULL if it didn't fit in buf_len. */
char *hy4_gguf_tensor_name(char *buf, size_t buf_len, uint32_t bid, const char *suffix);

/* True if general.architecture == "hy_v4". Does not check any other
 * field - this is the single gate before trusting the file against
 * hy4_shape at all. */
bool hy4_gguf_is_hy_v4(const hy4_gguf_file *f);

/* Debug/sanity helper: print the KV directory and tensor directory
 * (name, shape, type, resolved byte size) to `fp`. */
void hy4_gguf_print_summary(const hy4_gguf_file *f, FILE *fp);

#ifdef __cplusplus
}
#endif

#endif
