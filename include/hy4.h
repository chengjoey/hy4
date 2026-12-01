#ifndef HY4_H
#define HY4_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#include "hy4_ssd.h"

/* Public engine boundary.
 *
 * Mirrors ds4.h's engine/session split (see docs/ARCHITECTURE.md for why
 * that boundary is worth copying): the CLI/server code should only ever
 * see hy4_engine (the loaded model) and hy4_session (one mutable
 * inference timeline with its own KV state). Keep this header narrow so
 * HTTP/CLI code never needs tensor internals.
 *
 * Unlike ds4.h, this project supports exactly one model family (Hy4,
 * GGUF arch hy_v4) and exactly one backend target (CUDA on a single
 * Tesla T4 - see docs/HARDWARE.md). The distributed/tensor-parallel/
 * multi-GPU/vision option surface that ds4.h carries for its four model
 * families and three backends is deliberately NOT carried over here.
 * Add it back only if the target hardware actually changes
 *. */

typedef enum {
    HY4_BACKEND_CUDA,
    HY4_BACKEND_CPU,     /* reference/debug path only - never fast enough for real use, see AGENT.md */
} hy4_backend;

typedef enum {
    HY4_LOG_DEFAULT,
    HY4_LOG_PREFILL,
    HY4_LOG_GENERATION,
    HY4_LOG_KVCACHE,
    HY4_LOG_WARNING,
    HY4_LOG_TIMING,
    HY4_LOG_OK,
    HY4_LOG_ERROR,
} hy4_log_type;

typedef struct {
    int *v;
    int len;
    int cap;
} hy4_tokens;

typedef struct {
    int id;
    float logit;
    float logprob;
} hy4_token_score;

#define HY4_DEFAULT_TEMPERATURE 1.0f
#define HY4_DEFAULT_TOP_P 1.0f
#define HY4_DEFAULT_MIN_P 0.05f

typedef struct hy4_engine hy4_engine;
typedef struct hy4_session hy4_session;

typedef void (*hy4_session_progress_fn)(void *ud, const char *event, int current, int total);
typedef bool (*hy4_session_cancel_fn)(void *ud);

#define HY4_SESSION_SYNC_INTERRUPTED 2

typedef struct {
    const char *model_path;
    hy4_backend backend;
    int n_threads;
    int context_size;
    uint32_t prefill_chunk;
    int power_percent;
    /* SSD/RAM routed-expert streaming budget (see docs/ARCHITECTURE.md
     * S2/S3, ds4_ssd.c-derived math in hy4_ssd.c). This is not an
     * optional tuning knob for Hy4 on this hardware - it is the only
     * reason the model fits at all (see docs/HARDWARE.md). */
    uint32_t ssd_streaming_cache_experts;
    uint64_t ssd_streaming_cache_bytes;
    bool ssd_streaming;
    bool ssd_streaming_cold;
    bool warm_weights;
    bool inspect_only;
} hy4_engine_options;

typedef void (*hy4_token_emit_fn)(void *ud, int token);
typedef void (*hy4_generation_done_fn)(void *ud);

typedef struct {
    uint64_t total_bytes;
    uint64_t raw_bytes;
    uint64_t compressed_bytes;
    uint64_t scratch_bytes;
} hy4_context_memory;

int hy4_engine_open(hy4_engine **out, const hy4_engine_options *opt);
void hy4_engine_close(hy4_engine *e);
void hy4_engine_summary(hy4_engine *e);
int hy4_engine_vocab_size(hy4_engine *e);
uint32_t hy4_engine_prefill_chunk(hy4_engine *e);
const char *hy4_engine_model_name(hy4_engine *e);
int hy4_engine_layer_count(hy4_engine *e);
uint64_t hy4_engine_model_bytes(hy4_engine *e);
int hy4_engine_routed_quant_bits(hy4_engine *e);
bool hy4_engine_has_output_head(hy4_engine *e);

const char *hy4_backend_name(hy4_backend backend);
hy4_context_memory hy4_context_memory_estimate(hy4_backend backend, int ctx_size);
bool hy4_log_is_tty(FILE *fp);
void hy4_log(FILE *fp, hy4_log_type type, const char *fmt, ...);

int hy4_engine_generate_argmax(hy4_engine *e, const hy4_tokens *prompt,
                               int n_predict, int ctx_size,
                               hy4_token_emit_fn emit,
                               hy4_generation_done_fn done,
                               void *emit_ud,
                               hy4_session_progress_fn progress,
                               void *progress_ud);
void hy4_engine_dump_tokens(hy4_engine *e, const hy4_tokens *tokens);

void hy4_tokens_push(hy4_tokens *tv, int token);
void hy4_tokens_free(hy4_tokens *tv);
void hy4_tokens_copy(hy4_tokens *dst, const hy4_tokens *src);

void hy4_tokenize_text(hy4_engine *e, const char *text, hy4_tokens *out);
void hy4_chat_begin(hy4_engine *e, hy4_tokens *tokens);
void hy4_chat_append_message(hy4_engine *e, hy4_tokens *tokens, const char *role, const char *content);
void hy4_chat_append_assistant_prefix(hy4_engine *e, hy4_tokens *tokens);

char *hy4_token_text(hy4_engine *e, int token, size_t *len);
int hy4_token_eos(hy4_engine *e);
bool hy4_token_is_stop(hy4_engine *e, int token);

int hy4_session_create(hy4_session **out, hy4_engine *e, int ctx_size);
void hy4_session_free(hy4_session *s);
void hy4_session_set_progress(hy4_session *s, hy4_session_progress_fn fn, void *ud);
void hy4_session_set_cancel(hy4_session *s, hy4_session_cancel_fn fn, void *ud);

int hy4_session_sync(hy4_session *s, const hy4_tokens *prompt, char *err, size_t errlen);
int hy4_session_eval(hy4_session *s, int token, char *err, size_t errlen);
int hy4_session_eval_batch(hy4_session *s, const int32_t *tokens, int n,
                           float *logits_all_out, int logits_stride,
                           char *err, size_t errlen);
void hy4_session_set_logits(hy4_session *s, const float *logits, int n_vocab);
int hy4_session_argmax(hy4_session *s);
int hy4_sample_logits(const float *logits, int n_vocab, float temperature,
                      int top_k, float top_p, float min_p, uint64_t *rng);
int hy4_session_sample(hy4_session *s, float temperature, int top_k, float top_p, float min_p, uint64_t *rng);
int hy4_session_top_logprobs(hy4_session *s, hy4_token_score *out, int k);
int hy4_session_copy_logits(hy4_session *s, float *out, int cap);
void hy4_session_rewind(hy4_session *s, int pos);
int hy4_session_pos(hy4_session *s);
int hy4_session_ctx(hy4_session *s);

/* -------------------------------------------------------------------------
 * cross-request KV reuse (OPT-IN, in-process).
 *
 * An hy4_engine now outlives any number of short-lived hy4_sessions.
 * A snapshot is a HOST-RAM byte copy of the whole mutable timeline:
 * the three positional KV/indexer caches over [0,pos) plus the last
 * logits vector. It contains no device pointer and no weights, so it is
 * backend-agnostic (same byte layout on CPU and CUDA) and can outlive
 * the session that produced it. Restoring is a byte copy + pos reset:
 * no forward, no re-dequant, no kernel, no arithmetic change.
 *
 * This is plumbing + a bit-exactness contract, NOT a performance claim.
 *
 * ----------------------------------------------------------------------- */
typedef struct hy4_kv_snapshot hy4_kv_snapshot;

int  hy4_session_capture_kv(hy4_session *s, hy4_kv_snapshot **out);
int  hy4_session_restore_kv(hy4_session *s, const hy4_kv_snapshot *snap);
void hy4_kv_snapshot_free(hy4_kv_snapshot *snap);
uint64_t hy4_kv_snapshot_bytes(const hy4_kv_snapshot *snap);
uint32_t hy4_kv_snapshot_pos(const hy4_kv_snapshot *snap);

/* Direct in-process clone at src's current position (two LIVE sessions;
 * on CUDA this duplicates the global-tensor arena, so it is a parity
 * check, NOT the recommended production path - use a host snapshot). */
int  hy4_session_fork(hy4_session **out, hy4_session *src);

/* Diagnostic-only entry point for --kv-reuse-selftest. Runs the
 * capture/restore, fork, rewind and interleaved parity
 * subtests; returns 0 only if every logits vector is bit-exact.
 * force_cpu=1 selects the CPU reference backend regardless of env.
 * flags may skip the two-live-session and replay subtests on real
 * weights (a second CUDA session duplicates the ~2.8 GiB global-tensor
 * arena, which the T4 budget cannot always absorb); the
 * G4/G5 then come from the synthetic run instead. */
#define HY4_KV_REUSE_SKIP_FORK   0x1
#define HY4_KV_REUSE_SKIP_REWIND 0x2
int  hy4_engine_kv_reuse_selftest(const char *model_path, const int32_t *ids,
                                  int n_ids, int n_prefix, int force_cpu,
                                  int flags);

/* -------------------------------------------------------------------------
 * automatic prefix index / LCP matching / LRU eviction (OPT-IN).
 *
 * A prefix cache is a host-side table that owns N hy4_kv_snapshots and
 * maps the EXACT token-id prefix they were captured at to the snapshot.
 * "Automatic" = the module builds the rolling-hash index, finds the
 * longest complete matching prefix, verifies ids element-by-element
 * (a hash collision can never cause a wrong restore), and evicts under
 * two fixed caps. No daemon, no disk, no cross-process path, no change
 * to --generate/--chat, and NO performance claim..G8 and decision table.
 * ----------------------------------------------------------------------- */

/* DIAGNOSTIC-ONLY fixture constructor for the model-free index unit
 * selftest: an empty-payload snapshot whose pos/bytes accessors return
 * the requested values. It CANNOT be restored (kv_bytes mismatch is
 * rejected by hy4_session_restore_kv). Free with hy4_kv_snapshot_free. */
hy4_kv_snapshot *hy4_kv_snapshot_stub(uint32_t pos, uint64_t bytes);

/* Pure index/eviction unit tests. Needs NO model, NO engine, NO CUDA.
 * Returns 0 only if every check passes; prints ST19 UNIT lines. */
int  hy4_prefix_cache_unit_selftest(void);

/* End-to-end multi-request parity: reference = one uninterrupted
 * session; request A misses and inserts, request B hits and restores +
 * decodes only the tail, request C (different first id) misses, and an
 * LRU eviction is forced. Every step's FULL logits must be bit-exact.
 * flags: bit0 = skip the extra divergent-tail replay on real weights. */
#define HY4_PREFIX_SELFTEST_SKIP_DIVERGENT 0x1
int  hy4_engine_prefix_cache_selftest(const char *model_path,
                                      const int32_t *ids, int n_ids,
                                      int n_prefix, int force_cpu,
                                      int flags);

/* -------------------------------------------------------------------------
 * request-level automatic prefix-cache interception (OPT-IN).
 *
 * ONE opt-in command serves MULTIPLE requests inside ONE process: a
 * `;`-separated script of `ids=...` (--generate-ids), `text=...`
 * (--generate's tokenizer) or `chat=...` (--chat's template framing).
 * For each request the driver automatically looks up the longest
 * complete prefix, restores into a NEW session on a hit and decodes ONLY
 * the tail, then captures and inserts a snapshot of the full request.
 * Every step's FULL logits are bit-compared with a no-cache baseline.
 *
 * It deliberately does NOT modify generate_cmd()/generation_loop():
 * those are one-request, one-shot processes whose cache would always be
 * empty. Cross-OS-process reuse still needs a daemon + serialization
 * and is a separate command. No performance claim.
 *.G8.
 * ----------------------------------------------------------------------- */
#define HY4_PREFIX_RUN_SKIP_EVICTION  0x1
#define HY4_PREFIX_RUN_FRONTEND_ONLY  0x2
int  hy4_engine_prefix_cache_run(const char *model_path,
                                 const char *request_script,
                                 int force_cpu, int flags);

/* -------------------------------------------------------------------------
 * autoregressive sampling INSIDE a cached request (OPT-IN).
 *
 * A FOURTH opt-in command. The request-script grammar gains an optional
 * `|gen=N` modifier (N in [0,16]): after the prompt is decoded (no-cache
 * baseline, or restore + tail-only decode), N tokens are sampled with
 * the SAME env knobs as --generate and a deterministic per-request seed;
 * N-1 of them are fed back. The resulting timeline
 * `eval_ids = prompt + gen[0..N-2]` becomes the prefix-cache key, so a
 * model-chosen continuation is itself reusable. Every FULL logits vector
 * is bit-compared with the request's OWN no-cache baseline and the
 * generated-id sequence is compared BEFORE inserting.
 *
 * NO early EOS/stop handling, NO daemon, NO disk serialization, NO change
 * to --generate/--chat/--prefix-cache-run, NO default change, NO wall-clock
 * or performance measurement..I9 / G0..G8 / decision table.
 * ----------------------------------------------------------------------- */
#define HY4_PREFIX_GEN_SKIP_EVICTION  0x1
#define HY4_PREFIX_GEN_FRONTEND_ONLY  0x2
int  hy4_engine_prefix_gen_run(const char *model_path,
                               const char *request_script,
                               int force_cpu, int flags);

/* -------------------------------------------------------------------------
 * opt-in LOOPBACK-ONLY HTTP/1.1 resident service (OPT-IN).
 *
 * An opt-in command. ONE engine is opened and kept resident while a
 * bounded number of serial HTTP requests are served; each /v1/chat request
 * reuses the exact-prefix cache and proves itself against an
 * independent no-cache baseline (FULL logits, step by step).
 *
 * The socket is ALWAYS bound to 127.0.0.1, there is NO TLS / auth / shell /
 * file write / concurrency, and the process EXITS BY ITSELF after
 * max_requests connections. This is a LOCAL DEBUG/VALIDATION service, NOT
 * a production endpoint. NO performance claim. Flags and the full protocol
 * are in hy4_serve.h.
 * ----------------------------------------------------------------------- */
int  hy4_engine_serve(const char *model_path, int port, int max_requests,
                      int force_cpu, int flags);

/* Model-free JSON/HTTP/timeline contract selftest; needs NO model/socket. */
int  hy4_serve_contract_selftest(void);

/* model-free SSE TRANSPORT contract selftest (head shape,
 * frame shape/escaping, strict `stream` boolean, terminal-frame fields).
 * Needs NO model, NO socket and NO file. The default Content-Length
 * JSON path is unchanged; streaming is opt-in via `"stream":true`. */
int  hy4_serve_stream_contract_selftest(void);

/* additions to the chat front-end: render a WHOLE message list
 * ONCE (one system block + all turns + the open assistant turn), the same
 * way --chat-prompt does. The older per-message wrappers above each render
 * a complete standalone prompt, so concatenating them repeats the system
 * block; they are kept UNCHANGED for the prefix-cache commands. Additive only. */
void hy4_chat_render_request(hy4_engine *e, const char *const *roles,
                             const char *const *contents, int n,
                             hy4_tokens *out);

/* Chat daemon: same whole-conversation render, but with an explicit
 * reasoning mode (no_think != 0 -> reasoning_effort "no_think", the
 * template then closes the think block in the generation prompt) and up
 * to 64 messages. hy4_chat_render_request() above stays byte-identical
 * (always "high", <= 32 messages). */
void hy4_chat_render_request_reasoning(hy4_engine *e, const char *const *roles,
                                       const char *const *contents, int n,
                                       int no_think, hy4_tokens *out);

/* Chat-daemon profiling: print + reset the CUDA phase profiler
 * (HY4_PROFILE=1) and the routed-expert loader counters
 * (HY4_STREAM_TIMING=1) under `label`. No-op in a CPU-only build or when
 * neither is enabled. Call between forwards. */
void hy4_engine_profile_checkpoint(const char *label);

#endif
