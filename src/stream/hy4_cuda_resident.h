/* hy4_cuda_resident.h - cross-decode-step weight residency.
 *
 * the residency phase wired hy4_fwd_upload_tensor()'s three upload branches to this
 * registry: on the FIRST visit an admitted tensor's device buffer is
 * DETACHED from its per-layer arena and retained; every later decode step
 * reuses those read-only bytes instead of re-uploading them. With
 * HY4_STREAM_RESIDENT unset the engine is byte-for-byte the upload-measurement phase build
 * (one cached integer read + an untaken branch per tensor).
 *
 * Design: every non-routed tensor is
 * visited EXACTLY ONCE per decode step in a fixed order, so all of them
 * have identical heat and an LRU would buy nothing while re-opening the raw-loader phase's
 * shard-relative-offset cache-key failure mode. The admission set is
 * therefore STATIC: no eviction, no prefetch, stream 0 only. Identity is
 * the `hy4_gguf_tensor *` itself (stable for the model's lifetime), never
 * `abs_offset` alone.
 *
 * C-clean: `hy4.c` and `hy4_cuda_session.cu` both include this header, so
 * every declaration is extern "C" and model/tensor pointers are void*.
 */
#ifndef HY4_CUDA_RESIDENT_H
#define HY4_CUDA_RESIDENT_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* One integer read + one untaken branch when the switch is OFF. */
int  hy4_resident_enabled(void);

/* Build the static admission table from the model's OWN GGUF tensor
 * metadata (no external census JSON). `model` is a const hy4_cpu_model*.
 * Idempotent for a given model pointer. Requires
 * HY4_STREAM_LAYER_DEQUANT=1; otherwise residency is disabled with a
 * diagnostic, because the host-dequant path has a different H2D census. */
void hy4_resident_plan(const void *model);

/* Session lifetime hooks. `enter` plans once and bumps an active-session
 * count; `leave` releases device buffers only when the last session
 * closes (unless cross-session persistence is active for --chat-daemon),
 * so parity harnesses with two live sessions stay correct. */
void hy4_resident_session_enter(const void *model);
void hy4_resident_session_leave(void);

/* 1 when resident device buffers persist across short-lived per-request
 * sessions (enabled automatically when HY4_CHATD=1, or via
 * HY4_RESIDENT_PERSIST=1), 0 for one-shot CLI / parity harnesses. */
int  hy4_resident_persists(void);

/* Dedicated cross-session residency for global session weights such as
 * `output.weight` (~752 MiB raw Q8_0 on official Hy4). Kept separate from
 * per-layer `HY4_RESIDENT_GIB` so it neither steals per-layer residency
 * budget nor alters the per-layer census, while avoiding a 752 MiB upload
 * on every `/v1/chat` turn. Active only when hy4_resident_persists()==1;
 * freed by hy4_resident_release(). */
int  hy4_resident_global_lookup(const void *tensor, int want_raw, void **dev_out);
int  hy4_resident_global_admit(const void *tensor, int want_raw, void *dev,
                               uint64_t bytes);

/* Drop clean GGUF page-cache pages for `tensor` (`POSIX_FADV_DONTNEED` on
 * page-aligned interior bytes) once its bytes are permanently mirrored in
 * pinned host memory or persistent GPU residency, reclaiming ~16 GiB of
 * the 59.6 GiB pod cgroup for routed-expert page cache. */
void hy4_tensor_drop_page_cache(const void *model, const void *tensor);

/* Parallel startup warmup of non-routed weights (`HY4_WARMUP_NONROUTED=1`):
 * pre-populates GPU residency + pinned host mirror via multi-threaded
 * `pread()` and drops duplicate page-cache pages before serving Turn 1. */
void hy4_nonrouted_warmup(const void *model);

/* 1 = hit, *dev_out set to the resident device buffer. 0 = miss: the
 * caller uploads through the normal path and may then call admit().
 * `want_raw` distinguishes the RAW (device-dequant) resident form from
 * the F32 form, so a form mismatch can never return the wrong buffer. */
int  hy4_resident_lookup(const void *tensor, int want_raw, void **dev_out);

/* Cheap pre-check used before detaching a buffer from its arena: 1 only
 * when this tensor is in the static admission set AND has not been
 * retained yet. Avoids a pointless detach/re-attach round trip on the
 * ~96% of tensors outside the plan (and on non-session harnesses where
 * no plan exists at all). */
int  hy4_resident_should_keep(const void *tensor);

/* Unified VRAM guard. Call AFTER the expert-cache byte cap has been
 * configured and BEFORE the first session opens. Uses cudaMemGetInfo for
 * the device total, the measured non-routed-dequant phase peak (8563 MiB at a 4 GiB expert cap)
 * as the non-resident baseline and reserves 512 MiB of headroom; clamps
 * HY4_RESIDENT_GIB down (or disables residency entirely) when the sum
 * would exceed the device. Returns 0 = OK, 1 = residency disabled. */
int  hy4_resident_vram_guard(uint64_t expert_cache_cap_bytes);

/* TAKES OWNERSHIP of `dev`. Returns 1 on success. The caller MUST detach
 * `dev` from its hy4_fwd_arena before calling this - otherwise
 * layer_arena.free_all() would cudaFree a resident buffer (use-after-
 * free). A tensor outside the admission set, or one already admitted, is
 * refused and the caller keeps ownership. */
int  hy4_resident_admit(const void *tensor, int want_raw, void *dev,
                        uint64_t bytes);

/* Idempotent. Frees every resident device buffer. Also registered with
 * atexit() as a safety net for compute-sanitizer leak checks. */
void hy4_resident_release(void);

void hy4_resident_stats(uint64_t *hits, uint64_t *misses,
                        uint64_t *resident_bytes);

/* ---------------------------------------------------------------------
 * Pinned HOST mirror of non-routed layer weights (HY4_PINNED_WEIGHTS=1).
 *
 * Every decode step re-uploads ~15 GiB of non-routed tensors per token
 * from the GGUF mmap. That memory is pageable, so each cudaMemcpy goes
 * through the driver's bounce buffer (~2.3 GiB/s measured on the T4).
 * The mirror copies each tensor's bytes ONCE into page-locked host memory
 * (first visit) and returns that pointer from then on, so the same
 * synchronous cudaMemcpy becomes a direct DMA. The BYTES are identical
 * (plain memcpy of the same source range), so every kernel input and
 * therefore every output is bit-identical.
 *
 * hy4_pinned_mirror(key, src, bytes): `key` is the hy4_gguf_tensor*.
 * Returns the pinned copy, or `src` unchanged when the switch is off, the
 * budget (HY4_PINNED_WEIGHTS_GIB, default 24) is exhausted, or a pinned
 * allocation fails. Main thread only. Never returns NULL for non-NULL src.
 * --------------------------------------------------------------------- */
int         hy4_pinned_enabled(void);
const void *hy4_pinned_mirror(const void *key, const void *src, uint64_t bytes);
const void *hy4_pinned_mirror_tensor(const void *model, const void *tensor,
                                     const void *src, uint64_t bytes);
void        hy4_pinned_stats_print(const char *label);
void        hy4_pinned_release(void);   /* atexit; frees the whole mirror */

/* ---------------------------------------------------------------------
 * Device block cache for hy4_fwd_arena (HY4_DEVPOOL=1).
 *
 * The decode loop cudaMalloc's ~20 buffers per layer and cudaFree's them
 * after the layer; every cudaFree implicitly synchronises the whole
 * device (~3 s/token measured). With the pool, freed blocks are kept in
 * per-size free lists and handed back on the next same-size request.
 * Each block is still its OWN cudaMalloc allocation, so a block detached
 * into the residency registry can be cudaFree'd normally.
 *
 * Safety: every engine kernel and every arena cudaMemcpy/cudaMemset runs
 * on the legacy default stream 0, so a reused block's next writer is
 * stream-ordered after its previous readers. The expert upload stream
 * never touches arena memory.
 *
 * alloc: returns NULL on failure (after trimming the cache and retrying).
 * free:  returns the block to the cache, or cudaFree's it when the switch
 *        is off / the pointer was not handed out by the pool.
 * forget: the caller took ownership (arena.detach) - stop tracking it.
 * trim:  cudaFree every cached free block.
 * --------------------------------------------------------------------- */
int   hy4_devpool_enabled(void);
void *hy4_devpool_alloc(uint64_t bytes);
void  hy4_devpool_free(void *dev);
void  hy4_devpool_forget(void *dev);
void  hy4_devpool_trim(void);
void  hy4_devpool_stats_print(const char *label);

/* ---------------------------------------------------------------------
 * Next-layer async weight prefetch (HY4_LAYER_PREFETCH=1, needs pinned).
 *
 * begin(key, src, bytes): enqueue an H2D copy of `bytes` from the pinned
 * host pointer `src` into a fresh device block on a dedicated copy
 * stream. No-op (returns 0) if `key` is already in flight / ready.
 * take(key, bytes): if a prefetched block exists, make stream 0 wait for
 * its copy (cudaStreamWaitEvent, no host block) and return the block; the
 * CALLER owns it from then on (it is a devpool block: put it in an arena,
 * which hy4_devpool_free()s it). NULL => not prefetched, upload normally.
 * drop_all(): synchronise the copy stream and free unconsumed blocks.
 * The bytes copied are the same pinned bytes a synchronous upload copies,
 * so the device data is bit-identical; only WHEN the copy runs changes.
 * --------------------------------------------------------------------- */
int   hy4_prefetch_enabled(void);
void  hy4_prefetch_fence(void);   /* copy stream waits for stream 0; call before each layer's begins */
int   hy4_resident_is_resident(const void *tensor);   /* non-counting peek */
int   hy4_prefetch_begin(const void *key, const void *src, uint64_t bytes);
void *hy4_prefetch_take(const void *key, uint64_t bytes);
void  hy4_prefetch_drop_all(void);
void  hy4_prefetch_release(void);
void  hy4_prefetch_stats_print(const char *label);

/* Internal consistency checks on the plan (no CUDA allocation).
 * Returns 0 on ALL PASS, non-zero on the first failure. */
int  hy4_resident_selftest(void);

#ifdef __cplusplus
}
#endif

#endif /* HY4_CUDA_RESIDENT_H */
