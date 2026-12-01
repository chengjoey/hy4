#ifndef HY4_EXPERT_PACK_H
#define HY4_EXPERT_PACK_H

#include <stdint.h>

/* AoS packed routed-expert sidecar format (.hy4pack).
 *
 * In a standard GGUF file, each expert's gate, up, and down tensors live in
 * three separate 3D arrays gigabytes apart, requiring 3 random pread() calls
 * per expert miss. A .hy4pack sidecar stores each (layer, expert)'s raw
 * quantized (gate, up, down) bytes contiguously on 4096-byte boundaries so
 * the streaming loader can fetch all three parts in ONE single preadv() call
 * with zero numerical change (100% 0-ULP bit-exact). */

#define HY4_PACK_MAGIC   "HY4PACK1"
#define HY4_PACK_VERSION 1u
#define HY4_PACK_ALIGN   4096ull

typedef struct {
    char     magic[8];
    uint32_t version;
    uint32_t n_layers;
    uint32_t n_experts;
    uint32_t reserved;
    uint64_t table_offset;
    uint64_t table_entries;
    uint64_t model_size;
    uint64_t pad[2];
} hy4_pack_header;

typedef struct {
    uint64_t offset;      /* 4096-aligned offset in .hy4pack; 0 = absent (dense layer) */
    uint32_t gate_bytes;
    uint32_t up_bytes;
    uint32_t down_bytes;
    uint32_t flags;
} hy4_pack_entry;

#endif /* HY4_EXPERT_PACK_H */
