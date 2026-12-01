/* hy4_engine.c - the PUBLIC engine boundary.
 *
 * hy4.c's CLI commands drive the concrete session types directly and
 * load/free the model inside one request. This file implements the
 * declared API so that ONE long-lived hy4_engine can own N short-lived
 * hy4_sessions (one per request), including cross-request KV reuse.
 *
 * Deliberately narrow scope:
 *  - C only, no CUDA types leak through the public header. The CUDA
 *    half is #ifdef HY4_WITH_CUDA (the same macro the Makefile already
 *    uses for hy4.c), so `make cpu` links this module unchanged.
 *  - The four utility functions below (hy4_log*, hy4_backend_name,
 *    hy4_sample_logits) were MOVED here from hy4.c with UNCHANGED
 *    bodies, so this module has no duplicate symbols and a future
 *    server can link it without pulling in hy4.c's main().
 *  - The cross-request KV primitives are pure memory copies. No kernel,
 *    dequant, accumulation order, RoPE or sampling is touched. There is
 *    NO performance claim anywhere in this stage.
 */

#include "hy4.h"
#include "hy4_cpu.h"
#include "hy4_gguf.h"
#include "hy4_tokenizer.h"
#include "hy4_chat.h"
#include "hy4_prefix_cache.h"
#include "hy4_snapshot.h"   /* shared INTERNAL snapshot struct */
#ifdef HY4_WITH_CUDA
#include "hy4_gpu.h"
#include "hy4_cuda_session.h"
#include "hy4_cuda_resident.h"
#include "hy4_cuda_profile.h"
#endif

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include "hy4_env.h"

/* hard cap on `|gen=N` per request (fixed by design). */
#define HY4_PREFIX_GEN_MAX_GEN 16

/* =============================================================================
 * Logging / backend / sampler - moved VERBATIM from hy4.c (the initial scaffold).
 * ============================================================================= */

static const char *hy4_log_color_code(hy4_log_type type) {
    switch (type) {
    case HY4_LOG_PREFILL:    return "\x1b[36m";
    case HY4_LOG_GENERATION: return "\x1b[32m";
    case HY4_LOG_KVCACHE:    return "\x1b[90m";
    case HY4_LOG_WARNING:    return "\x1b[38;5;208m";
    case HY4_LOG_ERROR:      return "\x1b[31m";
    case HY4_LOG_OK:         return "\x1b[32m";
    case HY4_LOG_TIMING:     return "\x1b[90m";
    default:                 return "";
    }
}

bool hy4_log_is_tty(FILE *fp) {
    int fd = fileno(fp);
    return fd >= 0 && isatty(fd) != 0;
}

void hy4_log(FILE *fp, hy4_log_type type, const char *fmt, ...) {
    const bool colorize = type != HY4_LOG_DEFAULT && hy4_log_is_tty(fp);
    if (colorize) fputs(hy4_log_color_code(type), fp);
    va_list ap;
    va_start(ap, fmt);
    vfprintf(fp, fmt, ap);
    va_end(ap);
    if (colorize) fputs("\x1b[0m", fp);
}

const char *hy4_backend_name(hy4_backend backend) {
    switch (backend) {
    case HY4_BACKEND_CUDA: return "cuda";
    case HY4_BACKEND_CPU:  return "cpu";
    default:               return "unknown";
    }
}

typedef struct { int id; float logit; double prob; } hy4_cand;

static int cand_cmp(const void *pa, const void *pb) {
    const hy4_cand *a = (const hy4_cand *)pa, *b = (const hy4_cand *)pb;
    if (a->logit > b->logit) return -1;
    if (a->logit < b->logit) return 1;
    return (a->id > b->id) - (a->id < b->id);
}

/* Implements hy4.h's sampler declaration (unchanged from hy4.c). */
int hy4_sample_logits(const float *logits, int n_vocab, float temperature,
                      int top_k, float top_p, float min_p, uint64_t *rng) {
    if (!logits || n_vocab <= 0) return -1;
    int best = 0;
    for (int i = 1; i < n_vocab; i++) if (logits[i] > logits[best]) best = i;
    if (temperature <= 0.0f || top_k == 1) return best;

    hy4_cand *c = (hy4_cand *)malloc((size_t)n_vocab * sizeof(*c));
    if (!c) return best;
    for (int i = 0; i < n_vocab; i++) { c[i].id = i; c[i].logit = logits[i]; c[i].prob = 0.0; }
    qsort(c, (size_t)n_vocab, sizeof(*c), cand_cmp);

    int n = (top_k > 0 && top_k < n_vocab) ? top_k : n_vocab;
    float temp = temperature > 0.0f ? temperature : 1.0f;
    double mx = c[0].logit, sum = 0.0;
    for (int i = 0; i < n; i++) {
        c[i].prob = exp(((double)c[i].logit - mx) / (double)temp);
        sum += c[i].prob;
    }
    if (!(sum > 0.0)) { free(c); return best; }

    int keep = 0;
    for (int i = 0; i < n; i++) {
        if (min_p > 0.0f && c[i].prob < (double)min_p * c[0].prob) break;
        keep++;
    }
    if (keep == 0) keep = 1;

    double total = 0.0;
    for (int i = 0; i < keep; i++) total += c[i].prob;
    int sel = keep;
    if (top_p > 0.0f && top_p < 1.0f) {
        double accum = 0.0;
        for (int i = 0; i < keep; i++) {
            accum += c[i].prob;
            if (accum >= (double)top_p * total) { sel = i + 1; break; }
        }
    }

    uint64_t state = rng ? *rng : 0x243f6a8885a308d3ull;
    state ^= state << 13; state ^= state >> 7; state ^= state << 17;
    if (rng) *rng = state;
    double r = (double)(state >> 11) / 9007199254740992.0;
    double cum = 0.0;
    int chosen = c[sel - 1].id;
    for (int i = 0; i < sel; i++) {
        cum += c[i].prob;
        if (r * total <= cum) { chosen = c[i].id; break; }
    }
    free(c);
    return chosen;
}

/* Estimate from the Hy4-preview shape (no model handle in the declared
 * signature). Only the positional KV/indexer caches scale with ctx. */
hy4_context_memory hy4_context_memory_estimate(hy4_backend backend, int ctx_size) {
    hy4_context_memory r;
    memset(&r, 0, sizeof(r));
    (void)backend;
    if (ctx_size <= 0) return r;
    const uint64_t n_layer = 78;
    const uint64_t dim = 512 + 64 + 128; /* n_kv_lora + qk_rope_dim + indexer_head_dim */
    r.raw_bytes = n_layer * (uint64_t)ctx_size * dim * sizeof(float);
    r.scratch_bytes = (uint64_t)ctx_size * sizeof(int32_t);
    r.total_bytes = r.raw_bytes + r.scratch_bytes;
    return r;
}

/* =============================================================================
 * Engine: one loaded model + tokenizer, process-lifetime.
 * ============================================================================= */

struct hy4_engine {
    hy4_engine_options opt;
    char *model_path;
    char name[128];
    hy4_cpu_model *m;
    hy4_tokenizer *tok;
    bool tok_tried;                 /* avoid repeating the no-metadata warning */
    bool use_cuda;
    bool gpu_ready;
    struct hy4_session *sessions;   /* linked list of live sessions */
};

struct hy4_session {
    hy4_engine *e;
    struct hy4_session *next;
    int ctx_size;
    bool use_cuda;
    void *impl;                     /* hy4_cuda_session* / hy4_cpu_session* */
    float *logits;                  /* host buffer, n_vocab floats */
    uint32_t n_vocab_alloc;
    uint32_t n_logits;              /* valid entries after the last decode */
    hy4_session_progress_fn progress;
    void *progress_ud;
    hy4_session_cancel_fn cancel;
    void *cancel_ud;
};

/* struct hy4_kv_snapshot now lives VERBATIM in hy4_snapshot.h (shared with the snapshot codec,
 * C23-2). hy4.h still forward-declares only the type name, so the public
 * boundary is unchanged. No field, order or semantic changed. */

#ifdef HY4_WITH_CUDA
/* Copy of hy4.c's configure_streaming_cache (the real-weight bring-up). Kept as a
 * duplicate rather than refactoring the verified CLI path: the engine
 * must reproduce EXACTLY the same budget/guard setup before its first
 * session opens. Returns the cap so the residency guard sees the real
 * configured value, not a hard-coded constant. */
static uint64_t engine_configure_streaming(const hy4_cpu_model *m) {
    uint32_t budget = 2 * m->n_expert;
    uint64_t bytes_per_slot = 3ull * m->n_embd * m->n_ff_exp * sizeof(float);
    uint64_t vram_cap = 4ull * 1024 * 1024 * 1024;
    const char *cap_env = getenv("HY4_EXPERT_CACHE_GIB");
    if (cap_env && *cap_env) {
        double gib = atof(cap_env);
        if (gib > 0.0) vram_cap = (uint64_t)(gib * 1024.0 * 1024.0 * 1024.0);
    }
    if (bytes_per_slot > 0 && (uint64_t)budget * bytes_per_slot > vram_cap)
        budget = (uint32_t)(vram_cap / bytes_per_slot);
    uint32_t floor_budget = 2 * m->n_expert_used;
    if (budget < floor_budget) budget = floor_budget;
    hy4_gpu_set_streaming_expert_cache_budget(budget);

    const char *raw_env = getenv("HY4_STREAM_RAW_LOADER");
    if (!raw_env || !*raw_env || atoi(raw_env) != 0)
        hy4_gpu_set_streaming_expert_cache_budget_bytes(vram_cap);

    hy4_resident_vram_guard(vram_cap);
    return vram_cap;
}
#endif

static hy4_tokenizer *engine_tokenizer(hy4_engine *e) {
    if (!e || !e->m) return NULL;
    if (!e->tok && !e->tok_tried) {
        e->tok_tried = true;
        char err[256];
        e->tok = hy4_tokenizer_load(&e->m->gguf, err, sizeof(err));
        if (!e->tok)
            hy4_log(stderr, HY4_LOG_WARNING,
                    "hy4_engine: tokenizer metadata unavailable: %s\n", err);
    }
    return e->tok;
}

int hy4_engine_open(hy4_engine **out, const hy4_engine_options *opt) {
    if (out) *out = NULL;
    if (!out || !opt || !opt->model_path || !*opt->model_path) return -1;
    hy4_engine *e = (hy4_engine *)calloc(1, sizeof(*e));
    if (!e) return -1;
    e->opt = *opt;
    e->model_path = strdup(opt->model_path);
    if (!e->model_path) { free(e); return -1; }
    snprintf(e->name, sizeof(e->name), "%s", "hy4");

#ifdef HY4_WITH_CUDA
    bool want_cuda = (opt->backend == HY4_BACKEND_CUDA);
    const char *benv = getenv("HY4_BACKEND");
    if (benv && strcmp(benv, "cpu") == 0) want_cuda = false;
    e->use_cuda = want_cuda;
#else
    e->use_cuda = false;
#endif
#ifdef HY4_WITH_CUDA
    if (e->use_cuda) {
        if (hy4_gpu_init() != 0) {
            hy4_log(stderr, HY4_LOG_ERROR, "hy4_engine: CUDA device init failed\n");
            free(e->model_path); free(e); return -1;
        }
        e->gpu_ready = true;
    }
#endif

    if (hy4_cpu_model_load(&e->m, e->model_path) != 0) {
        hy4_log(stderr, HY4_LOG_ERROR, "hy4_engine: failed to load %s\n", e->model_path);
#ifdef HY4_WITH_CUDA
        if (e->gpu_ready) hy4_gpu_cleanup();
#endif
        free(e->model_path); free(e); return -1;
    }

#ifdef HY4_WITH_CUDA
    if (e->gpu_ready) {
        if (hy4_gpu_set_model_fd(e->m->gguf.fd) != 0) {
            hy4_log(stderr, HY4_LOG_ERROR, "hy4_engine: hy4_gpu_set_model_fd failed\n");
            hy4_cpu_model_free(e->m);
            hy4_gpu_cleanup();
            free(e->model_path); free(e); return -1;
        }
        (void)engine_configure_streaming(e->m);
        hy4_nonrouted_warmup(e->m);
    }
#endif

    hy4_str s;
    if (hy4_gguf_get_string(&e->m->gguf, "general.name", &s)) {
        size_t n = s.len < sizeof(e->name) - 1 ? (size_t)s.len : sizeof(e->name) - 1;
        memcpy(e->name, s.ptr, n);
        e->name[n] = '\0';
    }
    *out = e;
    return 0;
}

void hy4_engine_close(hy4_engine *e) {
    if (!e) return;
    /* Free any session the caller forgot; sessions unlink themselves. */
    while (e->sessions) hy4_session_free(e->sessions);
#ifdef HY4_WITH_CUDA
    if (e->gpu_ready) {
        hy4_prefetch_release();
        hy4_devpool_trim();
        hy4_resident_release();
        hy4_pinned_release();
        hy4_gpu_stream_expert_cache_release_resident();
        hy4_gpu_cleanup();
        e->gpu_ready = false;
    }
#endif
    hy4_tokenizer_free(e->tok);
    hy4_cpu_model_free(e->m);
    free(e->model_path);
    free(e);
}

/* read-only cross-request residency
 * introspection for the --chat-serve observation arm. This is a PURE-C
 * accessor on the PUBLIC engine boundary: hy4_serve.o is a cpu/cuda SHARED
 * object (Makefile compiles it WITHOUT -DHY4_WITH_CUDA), so it MUST NOT
 * reference any CUDA symbol directly. The accessor forwards the ALREADY
 * EXISTING read-only counters from hy4_gpu.h; it changes NO cache state,
 * NO budget, NO allocation, NO arithmetic / dequant / GEMV path and NO
 * release timing. When the CPU build (or a build without the streaming
 * cache) is used, both outputs are the -1 sentinel ("not available").
 * The switch itself is read ONCE in hy4_engine_serve(); this accessor is
 * gated by that flag and is a NO-OP for every historical CLI path. */
void hy4_engine_st65_residency_counts(int64_t *current, int64_t *configured) {
#ifdef HY4_WITH_CUDA
    if (current)    *current    = (int64_t)hy4_gpu_stream_expert_cache_current_count();
    if (configured) *configured = (int64_t)hy4_gpu_stream_expert_cache_configured_count();
#else
    if (current)    *current    = -1;
    if (configured) *configured = -1;
#endif
}

void hy4_engine_summary(hy4_engine *e) {
    if (!e || !e->m) return;
    hy4_log(stdout, HY4_LOG_DEFAULT,
            "hy4_engine: name=%s backend=%s layers=%u vocab=%u embd=%u experts=%u/%u ctx=%d\n",
            e->name, hy4_backend_name(e->use_cuda ? HY4_BACKEND_CUDA : HY4_BACKEND_CPU),
            e->m->n_layer, e->m->n_vocab, e->m->n_embd,
            e->m->n_expert_used, e->m->n_expert, e->opt.context_size);
    hy4_log(stdout, HY4_LOG_DEFAULT,
            "hy4_engine: gguf_shards=%u tensors=%llu model_bytes=%llu live_sessions=%s\n",
            e->m->gguf.n_shards, (unsigned long long)e->m->gguf.n_tensors,
            (unsigned long long)hy4_engine_model_bytes(e),
            e->sessions ? "yes" : "no");
}

int hy4_engine_vocab_size(hy4_engine *e) { return (e && e->m) ? (int)e->m->n_vocab : -1; }
uint32_t hy4_engine_prefill_chunk(hy4_engine *e) { return e ? e->opt.prefill_chunk : 0; }
const char *hy4_engine_model_name(hy4_engine *e) { return e ? e->name : NULL; }
int hy4_engine_layer_count(hy4_engine *e) { return (e && e->m) ? (int)e->m->n_layer : -1; }

uint64_t hy4_engine_model_bytes(hy4_engine *e) {
    if (!e || !e->m) return 0;
    uint64_t total = 0;
    for (uint32_t i = 0; i < e->m->gguf.n_shards; i++)
        total += e->m->gguf.shards[i].size;
    if (total == 0) total = e->m->gguf.file_size;
    return total;
}

/* Bits per routed-expert weight x 10, measured from the GGUF's own
 * tensor byte/element counts (so block overhead is included). */
int hy4_engine_routed_quant_bits(hy4_engine *e) {
    if (!e || !e->m) return -1;
    char name[128];
    for (uint32_t il = 0; il < e->m->n_layer; il++) {
        snprintf(name, sizeof(name), "blk.%u.ffn_gate_exps.weight", il);
        const hy4_gguf_tensor *t = hy4_gguf_find_tensor(&e->m->gguf, name);
        if (t && t->elements > 0 && t->bytes > 0)
            return (int)((double)t->bytes * 80.0 / (double)t->elements + 0.5);
    }
    return -1;
}

bool hy4_engine_has_output_head(hy4_engine *e) {
    return (e && e->m && (e->m->output != NULL || e->m->output_tensor != NULL));
}

/* =============================================================================
 * Token vector helpers.
 * ============================================================================= */

void hy4_tokens_push(hy4_tokens *tv, int token) {
    if (!tv) return;
    if (tv->len == tv->cap) {
        int cap = tv->cap ? tv->cap * 2 : 16;
        int *v = (int *)realloc(tv->v, (size_t)cap * sizeof(*v));
        if (!v) return;
        tv->v = v; tv->cap = cap;
    }
    tv->v[tv->len++] = token;
}

void hy4_tokens_free(hy4_tokens *tv) {
    if (!tv) return;
    free(tv->v); tv->v = NULL; tv->len = 0; tv->cap = 0;
}

void hy4_tokens_copy(hy4_tokens *dst, const hy4_tokens *src) {
    if (!dst) return;
    hy4_tokens_free(dst);
    if (!src || src->len <= 0 || !src->v) return;
    dst->v = (int *)malloc((size_t)src->len * sizeof(*dst->v));
    if (!dst->v) return;
    memcpy(dst->v, src->v, (size_t)src->len * sizeof(*dst->v));
    dst->len = src->len; dst->cap = src->len;
}

/* =============================================================================
 * Tokenizer / chat / token convenience wrappers.
 *
 * The synthetic fixture has NO tokenizer/chat metadata; every wrapper
 * here fails GRACEFULLY (leaves its output empty) in that case. The
 * authoritative rendering path remains hy4_chat_render + the CLI's
 * --chat / --chat-prompt, which are untouched by this module.
 * ============================================================================= */

static void append_encoded(hy4_engine *e, const char *text, bool add_special,
                           hy4_tokens *out) {
    if (!e || !text || !out) return;
    hy4_tokenizer *t = engine_tokenizer(e);
    if (!t) return;
    int32_t *ids = NULL;
    int n = hy4_tokenizer_encode(t, text, add_special, &ids);
    if (n <= 0 || !ids) { free(ids); return; }
    for (int i = 0; i < n; i++) hy4_tokens_push(out, ids[i]);
    free(ids);
}

void hy4_tokenize_text(hy4_engine *e, const char *text, hy4_tokens *out) {
    if (!out) return;
    hy4_tokens_free(out);
    append_encoded(e, text, true, out);
}

void hy4_chat_begin(hy4_engine *e, hy4_tokens *tokens) {
    (void)e;
    if (!tokens) return;
    hy4_tokens_free(tokens);
}

void hy4_chat_append_message(hy4_engine *e, hy4_tokens *tokens,
                             const char *role, const char *content) {
    if (!e || !tokens || !role) return;
    char err[256];
    hy4_chat_message msg;
    msg.role = role;
    msg.content = content ? content : "";
    char *prompt = hy4_chat_render(&e->m->gguf, &msg, 1,
                                   HY4_CHAT_THINK_HIGH, false, err, sizeof(err));
    if (!prompt) return;
    append_encoded(e, prompt, false, tokens);
    free(prompt);
}

void hy4_chat_append_assistant_prefix(hy4_engine *e, hy4_tokens *tokens) {
    if (!e || !tokens) return;
    char err[256];
    hy4_chat_message msg;
    msg.role = "user";
    msg.content = "";
    char *prompt = hy4_chat_render(&e->m->gguf, &msg, 1,
                                   HY4_CHAT_THINK_HIGH, true, err, sizeof(err));
    if (!prompt) return;
    append_encoded(e, prompt, false, tokens);
    free(prompt);
}

/* render the FULL message list in ONE call, exactly
 * like `--chat-prompt`'s build_chat_prompt()+tokenizer encode. The three
 * older wrappers above each render a standalone prompt, which is correct
 * for --prefix-cache-run's `chat=` framing but repeats the system block when
 * concatenated. Nothing above is changed. */
void hy4_chat_render_request(hy4_engine *e, const char *const *roles,
                             const char *const *contents, int n,
                             hy4_tokens *out) {
    if (!out) return;
    hy4_tokens_free(out);
    if (!e || !e->m || !roles || !contents || n <= 0 || n > 32) return;
    hy4_chat_message msgs[32];
    for (int i = 0; i < n; i++) {
        msgs[i].role = roles[i] ? roles[i] : "user";
        msgs[i].content = contents[i] ? contents[i] : "";
    }
    char err[256];
    char *prompt = hy4_chat_render(&e->m->gguf, msgs, (uint32_t)n,
                                   HY4_CHAT_THINK_HIGH, true,
                                   err, sizeof(err));
    if (!prompt) return;
    append_encoded(e, prompt, true, out);
    free(prompt);
}

void hy4_chat_render_request_reasoning(hy4_engine *e, const char *const *roles,
                                       const char *const *contents, int n,
                                       int no_think, hy4_tokens *out) {
    if (!out) return;
    hy4_tokens_free(out);
    if (!e || !e->m || !roles || !contents || n <= 0 || n > 64) return;
    hy4_chat_message msgs[64];
    for (int i = 0; i < n; i++) {
        msgs[i].role = roles[i] ? roles[i] : "user";
        msgs[i].content = contents[i] ? contents[i] : "";
    }
    char err[256];
    char *prompt = hy4_chat_render(&e->m->gguf, msgs, (uint32_t)n,
                                   no_think ? HY4_CHAT_THINK_OFF : HY4_CHAT_THINK_HIGH,
                                   true, err, sizeof(err));
    if (!prompt) return;
    append_encoded(e, prompt, true, out);
    free(prompt);
}

void hy4_engine_profile_checkpoint(const char *label) {
#ifdef HY4_WITH_CUDA
    hy4_profile_checkpoint(label);
    hy4_stream_timing_checkpoint(label);
    hy4_pinned_stats_print(label);
    hy4_devpool_stats_print(label);
    hy4_prefetch_stats_print(label);
#else
    (void)label;
#endif
}

char *hy4_token_text(hy4_engine *e, int token, size_t *len) {
    if (len) *len = 0;
    hy4_tokenizer *t = engine_tokenizer(e);
    if (!t) return NULL;
    char buf[256];
    size_t n = hy4_tokenizer_decode_token(t, token, buf, sizeof(buf));
    char *out = (char *)malloc(n + 1);
    if (!out) return NULL;
    memcpy(out, buf, n);
    out[n] = '\0';
    if (len) *len = n;
    return out;
}

int hy4_token_eos(hy4_engine *e) {
    hy4_tokenizer *t = engine_tokenizer(e);
    return t ? (int)hy4_tokenizer_eos(t) : -1;
}

bool hy4_token_is_stop(hy4_engine *e, int token) {
    hy4_tokenizer *t = engine_tokenizer(e);
    if (!t) return false;
    return (int32_t)token == hy4_tokenizer_eos(t) || hy4_tokenizer_is_special(t, token);
}

void hy4_engine_dump_tokens(hy4_engine *e, const hy4_tokens *tokens) {
    if (!tokens) return;
    printf("tokens (%d):", tokens->len);
    for (int i = 0; i < tokens->len; i++) {
        size_t n = 0;
        char *txt = hy4_token_text(e, tokens->v[i], &n);
        if (txt) { printf(" %d[%s]", tokens->v[i], txt); free(txt); }
        else printf(" %d", tokens->v[i]);
    }
    printf("\n");
}

/* =============================================================================
 * Session: one mutable inference timeline.
 * ============================================================================= */

static uint64_t session_kv_bytes(const hy4_session *s, uint32_t n_pos) {
    if (!s) return 0;
#ifdef HY4_WITH_CUDA
    if (s->use_cuda)
        return hy4_cuda_session_kv_bytes((const hy4_cuda_session *)s->impl, n_pos);
#endif
    return hy4_cpu_session_kv_bytes((const hy4_cpu_session *)s->impl, n_pos);
}

static uint32_t session_max_pos(const hy4_session *s) {
    if (!s) return 0;
#ifdef HY4_WITH_CUDA
    if (s->use_cuda)
        return hy4_cuda_session_max_pos((const hy4_cuda_session *)s->impl);
#endif
    return hy4_cpu_session_max_pos((const hy4_cpu_session *)s->impl);
}

int hy4_session_create(hy4_session **out, hy4_engine *e, int ctx_size) {
    if (out) *out = NULL;
    if (!out || !e || !e->m) return -1;
    int ctx = ctx_size > 0 ? ctx_size : (e->opt.context_size > 0 ? e->opt.context_size : 4096);
    if (ctx <= 0) return -1;

    hy4_session *s = (hy4_session *)calloc(1, sizeof(*s));
    if (!s) return -1;
    s->e = e;
    s->ctx_size = ctx;
    s->use_cuda = e->use_cuda;
    s->n_vocab_alloc = e->m->n_vocab;
    s->logits = (float *)calloc((size_t)s->n_vocab_alloc, sizeof(float));
    if (!s->logits) { free(s); return -1; }

#ifdef HY4_WITH_CUDA
    if (s->use_cuda)
        s->impl = hy4_cuda_session_open(e->m, (uint32_t)ctx, true);
    else
#endif
        s->impl = hy4_cpu_session_open(e->m, (uint32_t)ctx);
    if (!s->impl) { free(s->logits); free(s); return -1; }

    s->next = e->sessions;
    e->sessions = s;
    *out = s;
    return 0;
}

void hy4_session_free(hy4_session *s) {
    if (!s) return;
    hy4_engine *e = s->e;
    if (e) {
        hy4_session **pp = &e->sessions;
        while (*pp && *pp != s) pp = &(*pp)->next;
        if (*pp == s) *pp = s->next;
    }
#ifdef HY4_WITH_CUDA
    if (s->use_cuda) hy4_cuda_session_free((hy4_cuda_session *)s->impl);
    else
#endif
        hy4_cpu_session_free((hy4_cpu_session *)s->impl);
    free(s->logits);
    free(s);
}

void hy4_session_set_progress(hy4_session *s, hy4_session_progress_fn fn, void *ud) {
    if (!s) return;
    s->progress = fn; s->progress_ud = ud;
}

void hy4_session_set_cancel(hy4_session *s, hy4_session_cancel_fn fn, void *ud) {
    if (!s) return;
    s->cancel = fn; s->cancel_ud = ud;
}

static int session_decode_one(hy4_session *s, int32_t token, char *err, size_t errlen) {
    uint32_t n = 0;
    int rc;
#ifdef HY4_WITH_CUDA
    if (s->use_cuda)
        rc = hy4_cuda_session_decode((hy4_cuda_session *)s->impl, token,
                                     s->logits, s->n_vocab_alloc, &n);
    else
#endif
        rc = hy4_cpu_session_decode((hy4_cpu_session *)s->impl, token,
                                    s->logits, s->n_vocab_alloc, &n);
    if (rc != 0) {
        if (err && errlen) snprintf(err, errlen, "decode failed at token %d", token);
        s->n_logits = 0;
        return -1;
    }
    s->n_logits = n;
    return 0;
}

int hy4_session_sync(hy4_session *s, const hy4_tokens *prompt, char *err, size_t errlen) {
    if (!s || !prompt || prompt->len <= 0) {
        if (err && errlen) snprintf(err, errlen, "empty prompt");
        return -1;
    }
    if (s->cancel && s->cancel(s->cancel_ud)) return HY4_SESSION_SYNC_INTERRUPTED;
    if ((uint32_t)prompt->len > session_max_pos(s)) {
        if (err && errlen) snprintf(err, errlen, "prompt exceeds ctx (%d)", s->ctx_size);
        return -1;
    }
    int rc = 0;
#ifdef HY4_WITH_CUDA
    if (s->use_cuda) {
        int32_t *ids = (int32_t *)malloc((size_t)prompt->len * sizeof(*ids));
        if (!ids) { if (err && errlen) snprintf(err, errlen, "out of memory"); return -1; }
        for (int i = 0; i < prompt->len; i++) ids[i] = (int32_t)prompt->v[i];
        uint32_t n = 0;
        rc = hy4_cuda_session_prefill((hy4_cuda_session *)s->impl, ids,
                                      (uint32_t)prompt->len, s->logits,
                                      s->n_vocab_alloc, &n);
        free(ids);
        if (rc != 0) {
            if (err && errlen) snprintf(err, errlen, "batched prefill failed");
            s->n_logits = 0;
            return -1;
        }
        s->n_logits = n;
    } else
#endif
    {
        for (int i = 0; i < prompt->len; i++) {
            if (s->cancel && s->cancel(s->cancel_ud)) return HY4_SESSION_SYNC_INTERRUPTED;
            rc = session_decode_one(s, (int32_t)prompt->v[i], err, errlen);
            if (rc != 0) return -1;
            if (s->progress) s->progress(s->progress_ud, "prefill", i + 1, prompt->len);
        }
    }
    if (s->progress) s->progress(s->progress_ud, "prefill", prompt->len, prompt->len);
    return 0;
}

int hy4_session_eval(hy4_session *s, int token, char *err, size_t errlen) {
    if (!s) { if (err && errlen) snprintf(err, errlen, "null session"); return -1; }
    return session_decode_one(s, (int32_t)token, err, errlen);
}

int hy4_session_eval_batch(hy4_session *s, const int32_t *tokens, int n,
                           float *logits_all_out, int logits_stride,
                           char *err, size_t errlen) {
    if (!s || !tokens || !logits_all_out || n <= 0 || logits_stride <= 0) {
        if (err && errlen) snprintf(err, errlen, "invalid eval_batch args");
        return -1;
    }
    if ((uint64_t)hy4_session_pos(s) + (uint64_t)n > session_max_pos(s)) {
        if (err && errlen) snprintf(err, errlen, "batch exceeds ctx (%d)", s->ctx_size);
        return -1;
    }
#ifdef HY4_WITH_CUDA
    if (s->use_cuda) {
        uint32_t nv = 0;
        int rc = hy4_cuda_session_prefill_all((hy4_cuda_session *)s->impl, tokens, (uint32_t)n,
                                              logits_all_out, (uint32_t)logits_stride, &nv);
        if (rc != 0) {
            if (err && errlen) snprintf(err, errlen, "batched verify failed");
            s->n_logits = 0;
            return -1;
        }
        uint32_t nc = nv < s->n_vocab_alloc ? nv : s->n_vocab_alloc;
        if (nc > (uint32_t)logits_stride) nc = (uint32_t)logits_stride;
        memcpy(s->logits, logits_all_out + (size_t)(n - 1) * (size_t)logits_stride,
               (size_t)nc * sizeof(float));
        s->n_logits = nc;
        return 0;
    }
#endif
    for (int i = 0; i < n; i++) {
        if (session_decode_one(s, tokens[i], err, errlen) != 0) return -1;
        uint32_t nc = s->n_logits < (uint32_t)logits_stride ? s->n_logits : (uint32_t)logits_stride;
        memcpy(logits_all_out + (size_t)i * (size_t)logits_stride, s->logits,
               (size_t)nc * sizeof(float));
    }
    return 0;
}

void hy4_session_set_logits(hy4_session *s, const float *logits, int n_vocab) {
    if (!s || !logits || n_vocab <= 0) return;
    uint32_t nc = (uint32_t)n_vocab < s->n_vocab_alloc ? (uint32_t)n_vocab : s->n_vocab_alloc;
    memcpy(s->logits, logits, (size_t)nc * sizeof(float));
    s->n_logits = nc;
}

int hy4_session_argmax(hy4_session *s) {
    if (!s || s->n_logits == 0) return -1;
    int best = 0;
    for (uint32_t i = 1; i < s->n_logits; i++)
        if (s->logits[i] > s->logits[best]) best = (int)i;
    return best;
}

int hy4_session_sample(hy4_session *s, float temperature, int top_k,
                       float top_p, float min_p, uint64_t *rng) {
    if (!s || s->n_logits == 0) return -1;
    return hy4_sample_logits(s->logits, (int)s->n_logits, temperature,
                             top_k, top_p, min_p, rng);
}

int hy4_session_top_logprobs(hy4_session *s, hy4_token_score *out, int k) {
    if (!s || !out || k <= 0 || s->n_logits == 0) return 0;
    int n = (int)s->n_logits;
    if (k > n) k = n;
    hy4_cand *c = (hy4_cand *)malloc((size_t)n * sizeof(*c));
    if (!c) return 0;
    for (int i = 0; i < n; i++) { c[i].id = i; c[i].logit = s->logits[i]; c[i].prob = 0.0; }
    qsort(c, (size_t)n, sizeof(*c), cand_cmp);
    double mx = c[0].logit, sum = 0.0;
    for (int i = 0; i < n; i++) { c[i].prob = exp((double)c[i].logit - mx); sum += c[i].prob; }
    for (int i = 0; i < k; i++) {
        out[i].id = c[i].id;
        out[i].logit = c[i].logit;
        out[i].logprob = (float)(log(c[i].prob / sum));
    }
    free(c);
    return k;
}

int hy4_session_copy_logits(hy4_session *s, float *out, int cap) {
    if (!s || !out || cap <= 0) return 0;
    int n = (int)s->n_logits < cap ? (int)s->n_logits : cap;
    if (n > 0) memcpy(out, s->logits, (size_t)n * sizeof(float));
    return n;
}

void hy4_session_rewind(hy4_session *s, int pos) {
    if (!s || pos < 0 || (uint32_t)pos > session_max_pos(s)) return;
#ifdef HY4_WITH_CUDA
    if (s->use_cuda) hy4_cuda_session_set_pos((hy4_cuda_session *)s->impl, (uint32_t)pos);
    else
#endif
        hy4_cpu_session_set_pos((hy4_cpu_session *)s->impl, (uint32_t)pos);
    s->n_logits = 0; /* stale until the next decode */
}

int hy4_session_pos(hy4_session *s) {
    if (!s) return -1;
#ifdef HY4_WITH_CUDA
    if (s->use_cuda)
        return (int)hy4_cuda_session_pos((const hy4_cuda_session *)s->impl);
#endif
    return (int)hy4_cpu_session_pos((const hy4_cpu_session *)s->impl);
}

int hy4_session_ctx(hy4_session *s) { return s ? s->ctx_size : -1; }

/* =============================================================================
 * model-identity fingerprint + actual-backend tag.
 *
 * Declared in hy4_snapshot.h (INTERNAL), implemented here because only
 * this TU can see hy4_engine / hy4_cpu_model. It is a CROSS-MODEL RESTORE
 * GUARD, not a cryptographic hash: a different GGUF with the same KV
 * shape must not be silently restorable. The CUDA/CPU tag is derived from
 * e->use_cuda, NEVER from an env string (C23-1).
 * ============================================================================= */
static uint64_t st23_fnv_bytes(uint64_t h, const void *p, size_t n) {
    const uint8_t *b = (const uint8_t *)p;
    for (size_t i = 0; i < n; i++) { h ^= b[i]; h *= 0x100000001b3ull; }
    return h;
}
static uint64_t st23_fnv_u64(uint64_t h, uint64_t v) {
    return st23_fnv_bytes(h, &v, sizeof(v));
}

uint64_t hy4_engine_snapshot_fingerprint(hy4_engine *e) {
    uint64_t h = 0xcbf29ce484222325ull;
    if (!e || !e->m) return h;
    size_t nlen = 0;
    while (nlen < sizeof(e->name) && e->name[nlen]) nlen++;
    h = st23_fnv_bytes(h, e->name, nlen);
    const hy4_cpu_model *m = e->m;
    h = st23_fnv_u64(h, (uint64_t)m->n_layer);
    h = st23_fnv_u64(h, (uint64_t)m->n_embd);
    h = st23_fnv_u64(h, (uint64_t)m->n_vocab);
    h = st23_fnv_u64(h, (uint64_t)m->qk_rope_dim);
    h = st23_fnv_u64(h, (uint64_t)m->n_kv_lora);
    h = st23_fnv_u64(h, (uint64_t)m->indexer_head_dim);
    h = st23_fnv_u64(h, (uint64_t)hy4_engine_model_bytes(e));
    h = st23_fnv_u64(h, (uint64_t)(int64_t)hy4_engine_routed_quant_bits(e));
    h = st23_fnv_u64(h, hy4_engine_has_output_head(e) ? 1u : 0u);
    return h;
}

int hy4_engine_snapshot_backend_id(hy4_engine *e) {
    return (e && e->use_cuda) ? 1 : 0;
}

/* =============================================================================
 * HOST-RAM KV snapshot = the entire mutable timeline.
 * ============================================================================= */

int hy4_session_capture_kv(hy4_session *s, hy4_kv_snapshot **out) {
    if (out) *out = NULL;
    if (!s || !out) return -1;
    uint32_t pos = (uint32_t)hy4_session_pos(s);
    uint64_t kvb = session_kv_bytes(s, pos);
    hy4_kv_snapshot *snap = (hy4_kv_snapshot *)calloc(1, sizeof(*snap));
    if (!snap) return -1;
    snap->pos = pos;
    snap->kv_bytes = kvb;
    snap->n_logits = s->n_logits;
    if (kvb > 0) {
        snap->kv = (uint8_t *)malloc((size_t)kvb);
        if (!snap->kv) { free(snap); return -1; }
    }
    int rc;
#ifdef HY4_WITH_CUDA
    if (s->use_cuda)
        rc = hy4_cuda_session_export_kv((const hy4_cuda_session *)s->impl, pos,
                                        snap->kv, kvb, NULL);
    else
#endif
        rc = hy4_cpu_session_export_kv((const hy4_cpu_session *)s->impl, pos,
                                       snap->kv, kvb, NULL);
    if (rc != 0) { free(snap->kv); free(snap); return -1; }

    if (s->n_logits > 0) {
        snap->logits = (float *)malloc((size_t)s->n_logits * sizeof(float));
        if (!snap->logits) { free(snap->kv); free(snap); return -1; }
        memcpy(snap->logits, s->logits, (size_t)s->n_logits * sizeof(float));
    }
    snap->bytes = kvb + (uint64_t)s->n_logits * sizeof(float);
    *out = snap;
    return 0;
}

int hy4_session_restore_kv(hy4_session *s, const hy4_kv_snapshot *snap) {
    if (!s || !snap) return -1;
    if (snap->pos > (uint32_t)s->ctx_size) return -1;
    if (snap->kv_bytes != session_kv_bytes(s, snap->pos)) return -1;
    if (snap->kv_bytes > 0 && !snap->kv) return -1;
    int rc;
#ifdef HY4_WITH_CUDA
    if (s->use_cuda)
        rc = hy4_cuda_session_import_kv((hy4_cuda_session *)s->impl, snap->pos,
                                        snap->kv, snap->kv_bytes);
    else
#endif
        rc = hy4_cpu_session_import_kv((hy4_cpu_session *)s->impl, snap->pos,
                                       snap->kv, snap->kv_bytes);
    if (rc != 0) return -1;
    s->n_logits = 0;
    if (snap->n_logits > 0 && snap->logits && snap->n_logits <= s->n_vocab_alloc) {
        memcpy(s->logits, snap->logits, (size_t)snap->n_logits * sizeof(float));
        s->n_logits = snap->n_logits;
    }
    return 0;
}

void hy4_kv_snapshot_free(hy4_kv_snapshot *snap) {
    if (!snap) return;
    free(snap->kv); free(snap->logits); free(snap);
}

uint64_t hy4_kv_snapshot_bytes(const hy4_kv_snapshot *snap) {
    return snap ? snap->bytes : 0;
}

uint32_t hy4_kv_snapshot_pos(const hy4_kv_snapshot *snap) {
    return snap ? snap->pos : 0;
}

/* DIAGNOSTIC-ONLY fixture: a real snapshot object with an
 * EMPTY payload and caller-chosen pos/bytes, so the prefix-index unit
 * selftest can exercise I1/I2 without loading a model. It is never
 * restored - restore_kv() rejects it because snap->kv_bytes (0) cannot
 * equal session_kv_bytes(s, pos) for pos>0. */
hy4_kv_snapshot *hy4_kv_snapshot_stub(uint32_t pos, uint64_t bytes) {
    hy4_kv_snapshot *snap = (hy4_kv_snapshot *)calloc(1, sizeof(*snap));
    if (!snap) return NULL;
    snap->pos = pos;
    snap->bytes = bytes;
    snap->kv_bytes = 0;
    snap->n_logits = 0;
    snap->kv = NULL;
    snap->logits = NULL;
    return snap;
}

int hy4_session_fork(hy4_session **out, hy4_session *src) {
    if (out) *out = NULL;
    if (!out || !src || !src->e) return -1;
    hy4_session *dst = NULL;
    if (hy4_session_create(&dst, src->e, src->ctx_size) != 0) return -1;
    uint32_t pos = (uint32_t)hy4_session_pos(src);
    int rc;
#ifdef HY4_WITH_CUDA
    if (src->use_cuda)
        rc = hy4_cuda_session_copy_prefix((hy4_cuda_session *)dst->impl,
                                          (const hy4_cuda_session *)src->impl, pos);
    else
#endif
        rc = hy4_cpu_session_copy_prefix((hy4_cpu_session *)dst->impl,
                                         (const hy4_cpu_session *)src->impl, pos);
    if (rc != 0) { hy4_session_free(dst); return -1; }
    dst->n_logits = 0;
    if (src->n_logits > 0) {
        memcpy(dst->logits, src->logits, (size_t)src->n_logits * sizeof(float));
        dst->n_logits = src->n_logits;
    }
    *out = dst;
    return 0;
}

/* =============================================================================
 * Convenience generation (greedy) built ONLY out of the public API.
 * ============================================================================= */

int hy4_engine_generate_argmax(hy4_engine *e, const hy4_tokens *prompt,
                               int n_predict, int ctx_size,
                               hy4_token_emit_fn emit,
                               hy4_generation_done_fn done,
                               void *emit_ud,
                               hy4_session_progress_fn progress,
                               void *progress_ud) {
    if (!e || !prompt || prompt->len <= 0 || n_predict < 0) return -1;
    hy4_session *s = NULL;
    if (hy4_session_create(&s, e, ctx_size) != 0) return -1;
    hy4_session_set_progress(s, progress, progress_ud);
    char err[256];
    int rc = hy4_session_sync(s, prompt, err, sizeof(err));
    if (rc == 0) {
        for (int i = 0; i < n_predict; i++) {
            int tok = hy4_session_argmax(s);
            if (tok < 0) { rc = -1; break; }
            if (emit) emit(emit_ud, tok);
            if (hy4_token_is_stop(e, tok)) break;
            rc = hy4_session_eval(s, tok, err, sizeof(err));
            if (rc != 0) break;
        }
    }
    if (done) done(emit_ud);
    hy4_session_free(s);
    return rc;
}

/* =============================================================================
 * --kv-reuse-selftest: G2/G3/G4/G5/G6 parity subtests.
 * Pure read/copy of logits; no gate or threshold is decided here - the
 * tool script applies a fixed decision table.
 * ============================================================================= */

static double max_abs_diff(const float *a, const float *b, uint32_t n) {
    double mx = 0.0;
    for (uint32_t i = 0; i < n; i++) {
        double d = fabs((double)a[i] - (double)b[i]);
        if (d > mx) mx = d;
    }
    return mx;
}

/* Decode one token and compare its FULL logits vector to `ref`.
 * Returns the max abs difference, or -1.0 on any API failure. */
static double step_check(hy4_session *s, int32_t tok, const float *ref,
                         float *buf, uint32_t n) {
    char err[256];
    if (hy4_session_eval(s, tok, err, sizeof(err)) != 0) return -1.0;
    if ((uint32_t)hy4_session_copy_logits(s, buf, (int)n) != n) return -1.0;
    return max_abs_diff(buf, ref, n);
}

static int run_prefix(hy4_session *s, const int32_t *ids, int n_prefix,
                      char *err, size_t errlen) {
    for (int i = 0; i < n_prefix; i++)
        if (hy4_session_eval(s, ids[i], err, errlen) != 0) return -1;
    return 0;
}

int hy4_engine_kv_reuse_selftest(const char *model_path, const int32_t *ids,
                                 int n_ids, int n_prefix, int force_cpu,
                                 int flags) {
    if (!model_path || !ids || n_ids < 2 || n_prefix < 1 || n_prefix >= n_ids) {
        printf("=== ST18 VERDICT_CODE=FAIL reason=bad_arguments\n");
        return 1;
    }
    hy4_engine_options opt;
    memset(&opt, 0, sizeof(opt));
    opt.model_path = model_path;
    opt.backend = force_cpu ? HY4_BACKEND_CPU : HY4_BACKEND_CUDA;
    opt.context_size = n_ids + 4;
    opt.prefill_chunk = 0;
    opt.ssd_streaming = true;

    hy4_engine *e = NULL;
    if (hy4_engine_open(&e, &opt) != 0) {
        printf("=== ST18 VERDICT_CODE=FAIL reason=engine_open\n");
        return 1;
    }
    int n_vocab = hy4_engine_vocab_size(e);
    if (n_vocab <= 0) { hy4_engine_close(e); printf("=== ST18 VERDICT_CODE=FAIL reason=vocab\n"); return 1; }
    uint32_t N = (uint32_t)n_vocab;
    const char *backend = e->use_cuda ? "cuda" : "cpu";

    /* ---- G2: API scalar + wrapper smoke ---- */
    int g2 = 1;
    {
        hy4_tokens tv, cp; memset(&tv, 0, sizeof(tv)); memset(&cp, 0, sizeof(cp));
        hy4_tokens_push(&tv, 1); hy4_tokens_push(&tv, 2); hy4_tokens_copy(&cp, &tv);
        int scalar_ok = (hy4_engine_layer_count(e) > 0) &&
                        (hy4_engine_model_bytes(e) > 0) &&
                        (hy4_engine_has_output_head(e)) &&
                        (hy4_engine_model_name(e) != NULL) &&
                        (hy4_context_memory_estimate(opt.backend, 8).total_bytes > 0) &&
                        (cp.len == 2 && cp.v[1] == 2);
        hy4_tokens tok; memset(&tok, 0, sizeof(tok));
        hy4_tokenize_text(e, "hello", &tok);
        hy4_tokens chat; memset(&chat, 0, sizeof(chat));
        hy4_chat_begin(e, &chat);
        hy4_chat_append_message(e, &chat, "user", "hi");
        hy4_chat_append_assistant_prefix(e, &chat);
        size_t tlen = 0;
        char *txt = hy4_token_text(e, 0, &tlen);
        free(txt);
        (void)hy4_token_eos(e); (void)hy4_token_is_stop(e, 0);
        hy4_engine_summary(e);
        hy4_session *probe = NULL;
        int created = hy4_session_create(&probe, e, n_ids + 4);
        if (created == 0) hy4_session_free(probe);
        g2 = (scalar_ok && created == 0) ? 1 : 0;
        printf("=== ST18 G2 result=%s vocab=%u layers=%d model_bytes=%llu name=%s backend=%s quant_bits=%d\n",
               g2 ? "PASS" : "FAIL", N, hy4_engine_layer_count(e),
               (unsigned long long)hy4_engine_model_bytes(e),
               hy4_engine_model_name(e), backend, hy4_engine_routed_quant_bits(e));
        printf("=== ST18 G2 wrappers tokenize_len=%d chat_len=%d token_text_len=%zu\n",
               tok.len, chat.len, tlen);
        hy4_tokens_free(&tv); hy4_tokens_free(&cp);
        hy4_tokens_free(&tok); hy4_tokens_free(&chat);
    }

    /* Reference: ONE uninterrupted session, every step's full logits. */
    float **ref = (float **)calloc((size_t)n_ids, sizeof(*ref));
    float *buf = (float *)calloc((size_t)N, sizeof(float));
    if (!ref || !buf) { hy4_engine_close(e); printf("=== ST18 VERDICT_CODE=FAIL reason=oom\n"); return 1; }
    for (int i = 0; i < n_ids; i++) ref[i] = (float *)calloc((size_t)N, sizeof(float));
    hy4_session *base = NULL;
    int base_ok = (hy4_session_create(&base, e, n_ids + 4) == 0);
    if (base_ok) {
        for (int i = 0; i < n_ids; i++) {
            char err[256];
            if (hy4_session_eval(base, ids[i], err, sizeof(err)) != 0) { base_ok = 0; break; }
            hy4_session_copy_logits(base, ref[i], n_vocab);
        }
        if (hy4_session_pos(base) != n_ids) base_ok = 0;
    }
    printf("=== ST18 BASELINE result=%s steps=%d pos=%d\n",
           base_ok ? "PASS" : "FAIL", n_ids, base_ok ? hy4_session_pos(base) : -1);

    /* ---- G3: capture -> free -> NEW session -> restore -> tail ---- */
    int g3 = 0;
    double g3_mx = -1.0;
    {
        hy4_session *a = NULL, *b = NULL;
        hy4_kv_snapshot *snap = NULL;
        char err[256];
        int ok = (hy4_session_create(&a, e, n_ids + 4) == 0);
        if (ok) ok = (run_prefix(a, ids, n_prefix, err, sizeof(err)) == 0);
        if (ok) ok = (hy4_session_pos(a) == n_prefix);
        if (ok) ok = (hy4_session_capture_kv(a, &snap) == 0);
        if (ok) ok = (hy4_kv_snapshot_pos(snap) == (uint32_t)n_prefix);
        if (ok) { hy4_session_free(a); a = NULL; }
        if (ok) ok = (hy4_session_create(&b, e, n_ids + 4) == 0);
        if (ok) ok = (hy4_session_restore_kv(b, snap) == 0);
        if (ok) ok = (hy4_session_pos(b) == n_prefix);
        if (ok) {
            /* Restored logits must be the prefix's last vector. */
            if ((uint32_t)hy4_session_copy_logits(b, buf, n_vocab) != N) ok = 0;
            else g3_mx = max_abs_diff(buf, ref[n_prefix - 1], N);
            if (!(g3_mx >= 0.0 && g3_mx == 0.0)) ok = 0;
        }
        for (int i = n_prefix; ok && i < n_ids; i++) {
            double d = step_check(b, ids[i], ref[i], buf, N);
            if (d < 0.0 || d != 0.0) ok = 0;
            if (d > g3_mx) g3_mx = d;
        }
        if (ok && hy4_session_pos(b) == n_ids) g3 = 1;
        printf("=== ST18 G3 capture_restore result=%s max_abs=%.6f pos=%d snap_bytes=%llu\n",
               g3 ? "PASS" : "FAIL", g3_mx,
               b ? hy4_session_pos(b) : -1,
               (unsigned long long)hy4_kv_snapshot_bytes(snap));
        hy4_kv_snapshot_free(snap);
        if (a) hy4_session_free(a);
        if (b) hy4_session_free(b);
    }

    /* ---- G4: fork (two live sessions) + interleaved decode ---- */
    int g4 = -1; /* -1 = SKIP */
    double g4_mx = 0.0;
    if (!(flags & HY4_KV_REUSE_SKIP_FORK)) {
        g4 = 0;
        hy4_session *c = NULL, *d = NULL;
        char err[256];
        int ok = (hy4_session_create(&c, e, n_ids + 4) == 0);
        if (ok) ok = (run_prefix(c, ids, n_prefix, err, sizeof(err)) == 0);
        if (ok) ok = (hy4_session_fork(&d, c) == 0);
        if (ok) ok = (hy4_session_pos(d) == n_prefix);
        if (ok) {
            /* Source unchanged by fork. */
            hy4_session_copy_logits(c, buf, n_vocab);
            double d0 = max_abs_diff(buf, ref[n_prefix - 1], N);
            hy4_session_copy_logits(d, buf, n_vocab);
            double d1 = max_abs_diff(buf, ref[n_prefix - 1], N);
            if (d0 != 0.0 || d1 != 0.0) ok = 0;
            if (d0 > g4_mx) g4_mx = d0;
            if (d1 > g4_mx) g4_mx = d1;
        }
        for (int i = n_prefix; ok && i < n_ids; i++) {
            double dc = step_check(c, ids[i], ref[i], buf, N);
            double dd = step_check(d, ids[i], ref[i], buf, N);
            if (dc < 0.0 || dd < 0.0 || dc != 0.0 || dd != 0.0) ok = 0;
            if (dc > g4_mx) g4_mx = dc;
            if (dd > g4_mx) g4_mx = dd;
        }
        if (ok && hy4_session_pos(c) == n_ids && hy4_session_pos(d) == n_ids) g4 = 1;
        printf("=== ST18 G4 fork_interleaved result=%s max_abs=%.6f pos_c=%d pos_d=%d\n",
               g4 ? "PASS" : "FAIL", g4_mx,
               c ? hy4_session_pos(c) : -1, d ? hy4_session_pos(d) : -1);
        if (c) hy4_session_free(c);
        if (d) hy4_session_free(d);
    } else {
        printf("=== ST18 G4 fork_interleaved result=SKIP reason=real_weight_two_session_vram\n");
    }

    /* ---- G5: rewind + replay (same tail AND a different tail) ---- */
    int g5 = -1;
    double g5_mx = 0.0;
    if (!(flags & HY4_KV_REUSE_SKIP_REWIND)) {
        g5 = 0;
        int ok = 1;
        hy4_session *r = NULL, *f = NULL;
        char err[256];
        float *aref = (float *)calloc((size_t)N, sizeof(float));
        int32_t *alt = (int32_t *)calloc((size_t)n_ids, sizeof(*alt));
        if (!aref || !alt) ok = 0;
        if (ok) {
            for (int i = 0; i < n_ids; i++)
                alt[i] = (int32_t)(((int64_t)ids[i] + 1) % (int64_t)n_vocab);
            ok = (hy4_session_create(&r, e, n_ids + 4) == 0);
        }
        if (ok) {
            /* Run the whole sequence, then rewind to the prefix. */
            for (int i = 0; ok && i < n_ids; i++)
                ok = (hy4_session_eval(r, ids[i], err, sizeof(err)) == 0);
            hy4_session_rewind(r, n_prefix);
            if (hy4_session_pos(r) != n_prefix) ok = 0;
        }
        /* D1: replay the SAME tail. */
        for (int i = n_prefix; ok && i < n_ids; i++) {
            double d = step_check(r, ids[i], ref[i], buf, N);
            if (d < 0.0 || d != 0.0) ok = 0;
            if (d > g5_mx) g5_mx = d;
        }
        /* D2: rewind again, replay a DIFFERENT tail; compare to a fresh
         * session that ran prefix + that same different tail from scratch. */
        if (ok) {
            hy4_session_rewind(r, n_prefix);
            ok = (hy4_session_create(&f, e, n_ids + 4) == 0);
        }
        if (ok) ok = (run_prefix(f, ids, n_prefix, err, sizeof(err)) == 0);
        if (ok) {
            for (int i = n_prefix; ok && i < n_ids; i++) {
                if (hy4_session_eval(f, alt[i], err, sizeof(err)) != 0) { ok = 0; break; }
                hy4_session_copy_logits(f, aref, n_vocab);
                double d = step_check(r, alt[i], aref, buf, N);
                if (d < 0.0 || d != 0.0) ok = 0;
                if (d > g5_mx) g5_mx = d;
            }
        }
        if (ok && hy4_session_pos(r) == n_ids && hy4_session_pos(f) == n_ids) g5 = 1;
        printf("=== ST18 G5 rewind_replay result=%s max_abs=%.6f pos_r=%d pos_f=%d\n",
               g5 ? "PASS" : "FAIL", g5_mx,
               r ? hy4_session_pos(r) : -1, f ? hy4_session_pos(f) : -1);
        if (r) hy4_session_free(r);
        if (f) hy4_session_free(f);
        free(aref); free(alt);
    } else {
        printf("=== ST18 G5 rewind_replay result=SKIP reason=real_weight_extra_forwards\n");
    }

    int ok = base_ok && g2 && g3 && (g4 < 0 || g4 == 1) && (g5 < 0 || g5 == 1);
    printf("=== ST18 SUMMARY backend=%s n_ids=%d n_prefix=%d G2=%s G3=%s G4=%s G5=%s\n",
           backend, n_ids, n_prefix,
           g2 ? "PASS" : "FAIL", g3 ? "PASS" : "FAIL",
           g4 < 0 ? "SKIP" : (g4 ? "PASS" : "FAIL"),
           g5 < 0 ? "SKIP" : (g5 ? "PASS" : "FAIL"));
    printf("=== ST18 VERDICT_CODE=%s\n", ok ? "PASS" : "FAIL");

    if (base) hy4_session_free(base);
    for (int i = 0; i < n_ids; i++) free(ref[i]);
    free(ref); free(buf);
    hy4_engine_close(e);
    return ok ? 0 : 1;
}

/* =============================================================================
 * --prefix-cache-selftest, G4/G5 multi-request parity.
 *
 * Simulates THREE in-process requests against ONE long-lived engine:
 *   A: cache is empty -> MISS -> run ids[0..n_ids) from scratch, capture a
 *      snapshot at ids[0..n_prefix) and insert it into the index.
 *   B: lookup(ids) -> HIT k=n_prefix -> restore into a NEW session and
 *      decode ONLY the tail. Every step's full logits must be bit-exact
 *      against the uninterrupted reference (this is G5 on real weights).
 *   C: a divergent first id must MISS; replay from scratch must equal a
 *      fresh session on the same divergent ids.
 *   D: insert a second (index-only stub) entry, refresh entry A, force one
 *      LRU eviction -> the evicted prefix must MISS, A must still HIT.
 *
 * Pure read/copy of logits. No gate or threshold is decided here - the
 * tool script applies a fixed decision table.
 * NO wall-clock measurement exists in this function.
 * ============================================================================= */

int hy4_engine_prefix_cache_selftest(const char *model_path,
                                     const int32_t *ids, int n_ids,
                                     int n_prefix, int force_cpu,
                                     int flags) {
    if (!model_path || !ids || n_ids < 2 || n_prefix < 1 || n_prefix >= n_ids) {
        printf("=== ST19 E2E VERDICT_CODE=FAIL reason=bad_arguments\n");
        return 1;
    }
    hy4_engine_options opt;
    memset(&opt, 0, sizeof(opt));
    opt.model_path = model_path;
    opt.backend = force_cpu ? HY4_BACKEND_CPU : HY4_BACKEND_CUDA;
    opt.context_size = n_ids + 4;
    opt.prefill_chunk = 0;
    opt.ssd_streaming = true;

    hy4_engine *e = NULL;
    if (hy4_engine_open(&e, &opt) != 0) {
        printf("=== ST19 E2E VERDICT_CODE=FAIL reason=engine_open\n");
        return 1;
    }
    int n_vocab = hy4_engine_vocab_size(e);
    if (n_vocab <= 1) {
        hy4_engine_close(e);
        printf("=== ST19 E2E VERDICT_CODE=FAIL reason=vocab\n");
        return 1;
    }
    uint32_t N = (uint32_t)n_vocab;
    const char *backend = e->use_cuda ? "cuda" : "cpu";

    float **ref = (float **)calloc((size_t)n_ids, sizeof(*ref));
    float **aref = (float **)calloc((size_t)n_ids, sizeof(*aref));
    float *buf = (float *)calloc((size_t)N, sizeof(float));
    int32_t *alt = (int32_t *)calloc((size_t)n_ids, sizeof(*alt));
    if (!ref || !aref || !buf || !alt) {
        printf("=== ST19 E2E VERDICT_CODE=FAIL reason=oom\n");
        free(ref); free(aref); free(buf); free(alt);
        hy4_engine_close(e);
        return 1;
    }
    for (int i = 0; i < n_ids; i++) {
        ref[i] = (float *)calloc((size_t)N, sizeof(float));
        aref[i] = (float *)calloc((size_t)N, sizeof(float));
    }
    for (int i = 0; i < n_ids; i++) alt[i] = ids[i];
    alt[0] = (int32_t)(((int64_t)ids[0] + 1) % (int64_t)n_vocab);

    /* ---- Reference: ONE uninterrupted session, full logits per step ---- */
    hy4_session *base = NULL;
    int base_ok = (hy4_session_create(&base, e, n_ids + 4) == 0);
    if (base_ok) {
        for (int i = 0; i < n_ids; i++) {
            char err[256];
            if (hy4_session_eval(base, ids[i], err, sizeof(err)) != 0) { base_ok = 0; break; }
            hy4_session_copy_logits(base, ref[i], n_vocab);
        }
        if (hy4_session_pos(base) != n_ids) base_ok = 0;
    }
    printf("=== ST19 E2E REF result=%s steps=%d pos=%d backend=%s\n",
           base_ok ? "PASS" : "FAIL", n_ids,
           base ? hy4_session_pos(base) : -1, backend);

    /* 4 GiB byte cap / 2 slots: ample for a real ~0.88 MiB snapshot; the
     * LRU eviction in G4D is forced explicitly, not by a cap. */
    hy4_prefix_cache *cache = hy4_prefix_cache_create(2, 1ull << 32);
    double overall_mx = 0.0;
    hy4_kv_snapshot *entry1_snap = NULL;   /* borrowed, owned by cache */

    /* ---- G4A: request A MISS + full replay + insert prefix snapshot ---- */
    int g4a = 0;
    int k_miss = -1;
    {
        hy4_session *a = NULL;
        hy4_kv_snapshot *snap1 = NULL;
        hy4_kv_snapshot *borrowed = NULL;
        char err[256];
        int ok = (hy4_session_create(&a, e, n_ids + 4) == 0);
        if (ok) {
            k_miss = hy4_prefix_cache_lookup(cache, ids, n_ids, &borrowed);
            ok = (k_miss == 0 && borrowed == NULL);
        }
        for (int i = 0; ok && i < n_ids; i++) {
            if (hy4_session_eval(a, ids[i], err, sizeof(err)) != 0) { ok = 0; break; }
            hy4_session_copy_logits(a, buf, n_vocab);
            double d = max_abs_diff(buf, ref[i], N);
            if (d != 0.0) ok = 0;
            if (d > overall_mx) overall_mx = d;
            if (i == n_prefix - 1 &&
                hy4_session_capture_kv(a, &snap1) != 0) ok = 0;
        }
        if (ok) ok = (snap1 != NULL &&
                      hy4_kv_snapshot_pos(snap1) == (uint32_t)n_prefix);
        if (ok && base_ok) {
            entry1_snap = snap1;
            if (hy4_prefix_cache_insert(cache, ids, n_prefix, snap1) == 0)
                snap1 = NULL;                 /* ownership transferred */
            else
                ok = 0;
        }
        if (ok && hy4_session_pos(a) == n_ids) g4a = 1;
        printf("=== ST19 E2E G4A request_A_miss result=%s k=%d max_abs=%.6f "
               "snap_bytes=%llu\n",
               g4a ? "PASS" : "FAIL", k_miss, overall_mx,
               (unsigned long long)hy4_kv_snapshot_bytes(entry1_snap));
        if (snap1) hy4_kv_snapshot_free(snap1);
        if (a) hy4_session_free(a);
    }

    /* ---- G4B / G5: request B HIT -> restore into NEW session -> tail ---- */
    int g4b = 0;
    int k_hit = -1;
    double b_mx = -1.0;
    uint64_t hit_bytes = 0;
    {
        hy4_session *b = NULL;
        hy4_kv_snapshot *hit = NULL;
        int ok = (hy4_session_create(&b, e, n_ids + 4) == 0);
        if (ok) {
            k_hit = hy4_prefix_cache_lookup(cache, ids, n_ids, &hit);
            ok = (k_hit == n_prefix && hit != NULL && hit == entry1_snap);
        }
        if (ok) ok = (hy4_session_restore_kv(b, hit) == 0);
        if (ok) ok = (hy4_session_pos(b) == n_prefix);
        b_mx = 0.0;
        if (ok) {
            if ((uint32_t)hy4_session_copy_logits(b, buf, n_vocab) != N) ok = 0;
            else {
                double d = max_abs_diff(buf, ref[n_prefix - 1], N);
                if (d != 0.0) ok = 0;
                if (d > b_mx) b_mx = d;
                if (d > overall_mx) overall_mx = d;
            }
        }
        for (int i = n_prefix; ok && i < n_ids; i++) {
            double d = step_check(b, ids[i], ref[i], buf, N);
            if (d < 0.0 || d != 0.0) { ok = 0; break; }
            if (d > b_mx) b_mx = d;
            if (d > overall_mx) overall_mx = d;
        }
        if (ok && hy4_session_pos(b) == n_ids) g4b = 1;
        hit_bytes = hit ? hy4_kv_snapshot_bytes(hit) : 0;
        printf("=== ST19 E2E G4B request_B_hit result=%s k=%d max_abs=%.6f "
               "pos=%d snap_bytes=%llu\n",
               g4b ? "PASS" : "FAIL", k_hit, b_mx,
               b ? hy4_session_pos(b) : -1, (unsigned long long)hit_bytes);
        if (b) hy4_session_free(b);
    }

    /* ---- G4C: divergent first id MUST miss and replay bit-exact ---- */
    int g4c = -1;                 /* -1 = SKIP (real weights) */
    int k_alt = -1;
    if (!(flags & HY4_PREFIX_SELFTEST_SKIP_DIVERGENT)) {
        g4c = 0;
        hy4_session *f = NULL, *c = NULL;
        char err[256];
        int ok = base_ok;
        if (ok) ok = (hy4_session_create(&f, e, n_ids + 4) == 0);
        if (ok) {
            for (int i = 0; i < n_ids; i++) {
                if (hy4_session_eval(f, alt[i], err, sizeof(err)) != 0) { ok = 0; break; }
                hy4_session_copy_logits(f, aref[i], n_vocab);
            }
            if (hy4_session_pos(f) != n_ids) ok = 0;
        }
        if (f) hy4_session_free(f);
        if (ok) {
            hy4_kv_snapshot *bh = NULL;
            k_alt = hy4_prefix_cache_lookup(cache, alt, n_ids, &bh);
            ok = (k_alt == 0 && bh == NULL);
        }
        if (ok) ok = (hy4_session_create(&c, e, n_ids + 4) == 0);
        for (int i = 0; ok && i < n_ids; i++) {
            double d = step_check(c, alt[i], aref[i], buf, N);
            if (d < 0.0 || d != 0.0) { ok = 0; break; }
            if (d > overall_mx) overall_mx = d;
        }
        if (ok && hy4_session_pos(c) == n_ids) g4c = 1;
        printf("=== ST19 E2E G4C divergent_miss result=%s k=%d max_abs=%.6f\n",
               g4c ? "PASS" : "FAIL", k_alt, overall_mx);
        if (c) hy4_session_free(c);
    } else {
        printf("=== ST19 E2E G4C divergent_miss result=SKIP "
               "reason=real_weight_extra_forwards\n");
    }

    /* ---- G4D: deterministic LRU eviction, evicted prefix MUST miss ---- */
    int g4d = 0;
    {
        int ok = (cache != NULL && entry1_snap != NULL);
        /* An index-only stub entry with DIFFERENT ids. It is never restored;
         * the cache only needs pos == len and bytes <= cap_bytes. */
        hy4_kv_snapshot *stub2 = hy4_kv_snapshot_stub((uint32_t)n_prefix, 1);
        if (!stub2) ok = 0;
        int ri = -99;
        if (ok) {
            ri = hy4_prefix_cache_insert(cache, alt, n_prefix, stub2);
            if (ri == 0) stub2 = NULL;        /* ownership transferred */
            else ok = 0;
        }
        /* Refresh A AFTER inserting the stub -> stub becomes the LRU victim. */
        hy4_kv_snapshot *refreshed = NULL;
        int k_ref = ok ? hy4_prefix_cache_lookup(cache, ids, n_ids, &refreshed) : -1;
        if (ok) ok = (k_ref == n_prefix && refreshed == entry1_snap);
        int ev = ok ? hy4_prefix_cache_evict_lru(cache) : -1;
        if (ok) ok = (ev == 0);
        hy4_kv_snapshot *out_alt = NULL, *out_ids = NULL;
        int k_after_alt = ok ? hy4_prefix_cache_lookup(cache, alt, n_ids, &out_alt) : -1;
        int k_after_ids = ok ? hy4_prefix_cache_lookup(cache, ids, n_ids, &out_ids) : -1;
        hy4_prefix_cache_stats_t st;
        memset(&st, 0, sizeof(st));
        if (ok) hy4_prefix_cache_stats(cache, &st);
        if (ok) ok = (k_after_alt == 0 && out_alt == NULL &&
                      k_after_ids == n_prefix && out_ids == entry1_snap &&
                      st.evicted == 1 && st.entries == 1);
        g4d = ok ? 1 : 0;
        printf("=== ST19 E2E G4D lru_eviction result=%s insert_rc=%d "
               "k_after_alt=%d k_after_ids=%d evicted=%llu entries=%u\n",
               g4d ? "PASS" : "FAIL", ri, k_after_alt, k_after_ids,
               (unsigned long long)st.evicted, st.entries);
        if (stub2) hy4_kv_snapshot_free(stub2);
    }

    int ok = base_ok && g4a && g4b && g4d && (g4c < 0 || g4c == 1);
    printf("=== ST19 E2E SUMMARY backend=%s n_ids=%d n_prefix=%d vocab=%u "
           "G4A=%s G4B=%s G4C=%s G4D=%s "
           "G4=%s G5=%s max_abs=%.6f snap_bytes=%llu k=%d\n",
           backend, n_ids, n_prefix, N,
           g4a ? "PASS" : "FAIL", g4b ? "PASS" : "FAIL",
           g4c < 0 ? "SKIP" : (g4c ? "PASS" : "FAIL"),
           g4d ? "PASS" : "FAIL",
           ok ? "PASS" : "FAIL",
           (g4b && b_mx == 0.0) ? "PASS" : "FAIL",
           overall_mx, (unsigned long long)hit_bytes, k_hit);
    printf("=== ST19 E2E VERDICT_CODE=%s\n", ok ? "PASS" : "FAIL");

    if (base) hy4_session_free(base);
    for (int i = 0; i < n_ids; i++) { free(ref[i]); free(aref[i]); }
    free(ref); free(aref); free(buf); free(alt);
    hy4_prefix_cache_release(cache);
    hy4_engine_close(e);
    return ok ? 0 : 1;
}

/* =============================================================================
 * request-level automatic prefix-cache interception (OPT-IN).
 *
 *
 * ONE engine, ONE cache, at most ONE live session. Every request is
 * bit-compared to its OWN no-cache uninterrupted baseline. No kernel,
 * dequant, sampler or accumulation-order change; no performance claim.
 *
 * This deliberately does NOT touch generate_cmd()/generation_loop():
 * those are one-request, one-shot processes whose cache would always be
 * empty. Cross-OS-process reuse needs a daemon + serialization and is a
 * separate command.
 * ============================================================================= */

typedef struct {
    int32_t *ids;
    int      len;
    char     kind[8];        /* "ids" | "text" | "chat" */
    int      n_gen;          /* `|gen=N`; ALWAYS 0 for --prefix-cache-run */
} st20_req;

static void st20_reqs_free(st20_req *r, int n) {
    if (!r) return;
    for (int i = 0; i < n; i++) free(r[i].ids);
    free(r);
}

/* Local copy of the CLI's parse_id_list: `ids=` is exactly --generate-ids. */
static int st20_parse_ids(const char *s, int32_t **out) {
    *out = NULL;
    int cap = 16, n = 0;
    int32_t *v = (int32_t *)malloc((size_t)cap * sizeof(*v));
    if (!v) return -1;
    const char *p = s;
    while (*p) {
        while (*p == ',' || *p == ' ' || *p == '\t') p++;
        if (!*p) break;
        char *end = NULL;
        long id = strtol(p, &end, 10);
        if (end == p) break;
        if (n == cap) {
            cap *= 2;
            int32_t *nv = (int32_t *)realloc(v, (size_t)cap * sizeof(*v));
            if (!nv) { free(v); return -1; }
            v = nv;
        }
        v[n++] = (int32_t)id;
        p = end;
    }
    *out = v;
    return n;
}

/* ids= -> --generate-ids; text= -> --generate's tokenizer; chat= ->
 * --chat's template framing via the public engine wrappers. A fixture
 * with no tokenizer metadata yields 0 ids (graceful, never a crash). */
static int st20_encode(hy4_engine *e, const char *kind,
                       const char *payload, int32_t **out) {
    *out = NULL;
    if (strcmp(kind, "ids") == 0) return st20_parse_ids(payload, out);

    hy4_tokens tv;
    memset(&tv, 0, sizeof(tv));
    if (strcmp(kind, "text") == 0) {
        hy4_tokenize_text(e, payload, &tv);
    } else if (strcmp(kind, "chat") == 0) {
        hy4_chat_begin(e, &tv);
        hy4_chat_append_message(e, &tv, "user", payload);
        hy4_chat_append_assistant_prefix(e, &tv);
    } else {
        return -1;
    }
    int n = tv.len;
    if (n <= 0 || !tv.v) { hy4_tokens_free(&tv); return 0; }
    int32_t *ids = (int32_t *)malloc((size_t)n * sizeof(*ids));
    if (!ids) { hy4_tokens_free(&tv); return -1; }
    for (int i = 0; i < n; i++) ids[i] = (int32_t)tv.v[i];
    hy4_tokens_free(&tv);
    *out = ids;
    return n;
}

/* `;`-separated script. Blank separators are ignored; a `kind=` with an
 * empty payload is REJECTED. Re-parsing the same script twice is also the
 * G2 determinism check (FRONTEND_ONLY). */
/* allow_gen=0 is EXACTLY the parser (no `|` handling at all).
 * allow_gen=1 adds the optional `|gen=N` modifier for --prefix-gen-run.
 * 20's two call sites pass 0, so its observable behaviour cannot change. */
static int st20_parse_script(hy4_engine *e, const char *script,
                             st20_req **out, int allow_gen) {
    *out = NULL;
    if (!script || !*script) return -1;
    int cap = 8, n = 0;
    st20_req *r = (st20_req *)calloc((size_t)cap, sizeof(*r));
    if (!r) return -1;
    const char *p = script;
    for (;;) {
        const char *end = strchr(p, ';');
        size_t sl = end ? (size_t)(end - p) : strlen(p);
        char *seg = (char *)malloc(sl + 1);
        if (!seg) { st20_reqs_free(r, n); return -1; }
        memcpy(seg, p, sl);
        seg[sl] = '\0';
        size_t a = 0, b = sl;
        while (a < b && (seg[a] == ' ' || seg[a] == '\t' || seg[a] == '\n')) a++;
        while (b > a && (seg[b-1] == ' ' || seg[b-1] == '\t' || seg[b-1] == '\n')) b--;
        seg[b] = '\0';
        char *body = seg + a;

        if (*body != '\0') {
            int n_gen = 0;
            if (allow_gen) {
                char *bar = strchr(body, '|');
                if (bar) {
                    const char *mod = bar + 1;
                    char *endp = NULL;
                    long g = 0;
                    if (strncmp(mod, "gen=", 4) == 0)
                        g = strtol(mod + 4, &endp, 10);
                    if (endp == NULL || endp == mod + 4 || *endp != '\0' ||
                        g < 0 || g > HY4_PREFIX_GEN_MAX_GEN) {
                        free(seg); st20_reqs_free(r, n); return -1;
                    }
                    n_gen = (int)g;
                    *bar = '\0';
                }
            }
            const char *kind = "ids";
            const char *payload = body;
            if (strncmp(body, "ids=", 4) == 0)       { kind = "ids";  payload = body + 4; }
            else if (strncmp(body, "text=", 5) == 0) { kind = "text"; payload = body + 5; }
            else if (strncmp(body, "chat=", 5) == 0) { kind = "chat"; payload = body + 5; }
            if (*payload == '\0') { free(seg); st20_reqs_free(r, n); return -1; }

            if (n == cap) {
                int ncap = cap * 2;
                st20_req *nr = (st20_req *)realloc(r, (size_t)ncap * sizeof(*r));
                if (!nr) { free(seg); st20_reqs_free(r, n); return -1; }
                memset(nr + cap, 0, (size_t)(ncap - cap) * sizeof(*nr));
                r = nr; cap = ncap;
            }
            int32_t *ids = NULL;
            int len = st20_encode(e, kind, payload, &ids);
            if (len < 0) { free(seg); st20_reqs_free(r, n); return -1; }
            memset(&r[n], 0, sizeof(r[n]));
            snprintf(r[n].kind, sizeof(r[n].kind), "%s", kind);
            r[n].ids = ids;
            r[n].len = len;
            r[n].n_gen = n_gen;
            n++;
        }
        free(seg);
        if (!end) break;
        p = end + 1;
        if (*p == '\0') break;      /* trailing ';' is not an empty request */
    }
    if (n == 0) { st20_reqs_free(r, n); return -1; }
    *out = r;
    return n;
}

int hy4_engine_prefix_cache_run(const char *model_path,
                                const char *request_script,
                                int force_cpu, int flags) {
    if (!model_path || !request_script) {
        printf("=== ST20 RUN VERDICT_CODE=FAIL reason=bad_arguments\n");
        return 1;
    }
    /* opt.context_size is informational only; every session passes its own. */
    hy4_engine_options opt;
    memset(&opt, 0, sizeof(opt));
    opt.model_path = model_path;
    opt.backend = force_cpu ? HY4_BACKEND_CPU : HY4_BACKEND_CUDA;
    opt.context_size = 8192;
    opt.prefill_chunk = 0;
    opt.ssd_streaming = true;

    hy4_engine *e = NULL;
    if (hy4_engine_open(&e, &opt) != 0) {
        printf("=== ST20 RUN VERDICT_CODE=FAIL reason=engine_open\n");
        return 1;
    }
    const int n_vocab_i = hy4_engine_vocab_size(e);
    if (n_vocab_i <= 1) {
        hy4_engine_close(e);
        printf("=== ST20 RUN VERDICT_CODE=FAIL reason=vocab\n");
        return 1;
    }
    const uint32_t N = (uint32_t)n_vocab_i;
    const char *backend = e->use_cuda ? "cuda" : "cpu";

    st20_req *req = NULL;
    int nreq = st20_parse_script(e, request_script, &req, 0);
    if (nreq <= 0) {
        hy4_engine_close(e);
        printf("=== ST20 RUN VERDICT_CODE=FAIL reason=script\n");
        return 1;
    }

    /* ---- FRONTEND_ONLY (G2): encode twice, NO session, NO forward ---- */
    if (flags & HY4_PREFIX_RUN_FRONTEND_ONLY) {
        st20_req *req2 = NULL;
        int n2 = st20_parse_script(e, request_script, &req2, 0);
        int fok = (n2 == nreq);
        for (int i = 0; fok && i < nreq; i++) {
            if (strcmp(req[i].kind, req2[i].kind) != 0 ||
                req[i].len != req2[i].len ||
                (req[i].len > 0 &&
                 memcmp(req[i].ids, req2[i].ids,
                        (size_t)req[i].len * sizeof(int32_t)) != 0))
                fok = 0;
        }
        for (int i = 0; i < nreq; i++) {
            printf("=== ST20 FRONTEND REQ=%d kind=%s len=%d deterministic=%s "
                   "graceful_empty=%s result=%s\n",
                   i + 1, req[i].kind, req[i].len,
                   fok ? "PASS" : "FAIL",
                   req[i].len == 0 ? "yes" : "no",
                   fok ? "PASS" : "FAIL");
        }
        printf("=== ST20 FRONTEND SUMMARY backend=%s requests=%d vocab=%u "
               "result=%s\n", backend, nreq, N, fok ? "PASS" : "FAIL");
        printf("=== ST20 FRONTEND VERDICT_CODE=%s\n", fok ? "PASS" : "FAIL");
        st20_reqs_free(req2, n2 > 0 ? n2 : 0);
        st20_reqs_free(req, nreq);
        hy4_engine_close(e);
        return fok ? 0 : 1;
    }

    int max_len = 0;
    for (int i = 0; i < nreq; i++) {
        if (req[i].len < 1) {
            printf("=== ST20 RUN REQ=%d kind=%s result=FAIL reason=empty_ids\n",
                   i + 1, req[i].kind);
            printf("=== ST20 RUN VERDICT_CODE=FAIL reason=empty_request\n");
            st20_reqs_free(req, nreq);
            hy4_engine_close(e);
            return 1;
        }
        if (req[i].len > max_len) max_len = req[i].len;
    }
    const int ctx = max_len + 4;

    float **ref = (float **)calloc((size_t)nreq, sizeof(*ref));
    float *buf = (float *)calloc((size_t)N, sizeof(float));
    int baseline_ok = (ref != NULL && buf != NULL);
    if (baseline_ok) {
        for (int i = 0; baseline_ok && i < nreq; i++) {
            ref[i] = (float *)calloc((size_t)req[i].len * N, sizeof(float));
            if (!ref[i]) baseline_ok = 0;
        }
    }

    /* I1: no-cache baseline. ONE session per request, freed immediately,
     * so at most ONE live device session exists at any instant. */
    for (int r = 0; baseline_ok && r < nreq; r++) {
        hy4_session *s = NULL;
        if (hy4_session_create(&s, e, ctx) != 0) { baseline_ok = 0; break; }
        for (int i = 0; i < req[r].len; i++) {
            char err[256];
            if (hy4_session_eval(s, req[r].ids[i], err, sizeof(err)) != 0) {
                baseline_ok = 0; break;
            }
            if ((uint32_t)hy4_session_copy_logits(
                    s, ref[r] + (size_t)i * N, (int)N) != N) {
                baseline_ok = 0; break;
            }
        }
        if (baseline_ok && hy4_session_pos(s) != req[r].len) baseline_ok = 0;
        if (s) hy4_session_free(s);
    }
    printf("=== ST20 RUN BASELINE requests=%d result=%s\n",
           nreq, baseline_ok ? "PASS" : "FAIL");

    uint32_t max_entries = 8;
    uint64_t cap_bytes = 4ull << 30;
    const char *env;
    if ((env = hy4_getenv_compat("HY4_PREFIX_CACHE_MAX_ENTRIES", "HY4_ST20_MAX_ENTRIES")) && *env) {
        long v = strtol(env, NULL, 10);
        if (v >= 1 && v <= 1024) max_entries = (uint32_t)v;
    }
    if ((env = hy4_getenv_compat("HY4_PREFIX_CACHE_CAP_GIB", "HY4_ST20_CAP_GIB")) && *env) {
        double g = atof(env);
        if (g > 0.0 && g <= 64.0)
            cap_bytes = (uint64_t)(g * 1073741824.0);
    }
    hy4_prefix_cache *cache = hy4_prefix_cache_create(max_entries, cap_bytes);
    if (!cache) baseline_ok = 0;

    uint64_t lookups = 0;
    double overall_mx = 0.0;
    int req_ok = baseline_ok;

    /* I2..I5: automatic lookup / restore / tail-only decode / capture+insert. */
    for (int r = 0; r < nreq && req_ok; r++) {
        hy4_kv_snapshot *hit = NULL;
        int k = hy4_prefix_cache_lookup(cache, req[r].ids, req[r].len, &hit);
        lookups++;
        double mx = 0.0;
        hy4_session *s = NULL;
        int step_ok = (hy4_session_create(&s, e, ctx) == 0);

        if (step_ok && k > 0) {
            if (!hit || hy4_session_restore_kv(s, hit) != 0 ||
                hy4_session_pos(s) != k) step_ok = 0;
            if (step_ok) {
                if ((uint32_t)hy4_session_copy_logits(s, buf, (int)N) != N)
                    step_ok = 0;
                else {
                    double d = max_abs_diff(buf, ref[r] + (size_t)(k - 1) * N, N);
                    if (d > mx) mx = d;
                    if (d != 0.0) step_ok = 0;
                }
            }
        }
        for (int i = k; step_ok && i < req[r].len; i++) {
            double d = step_check(s, req[r].ids[i],
                                  ref[r] + (size_t)i * N, buf, N);
            if (d < 0.0 || d != 0.0) { step_ok = 0; break; }
            if (d > mx) mx = d;
        }
        int pos = s ? hy4_session_pos(s) : -1;
        if (step_ok && pos != req[r].len) step_ok = 0;

        uint64_t snap_bytes = 0;
        if (step_ok) {
            hy4_kv_snapshot *snap = NULL;
            if (hy4_session_capture_kv(s, &snap) != 0 || !snap) {
                step_ok = 0;
            } else {
                snap_bytes = hy4_kv_snapshot_bytes(snap);
                if (hy4_kv_snapshot_pos(snap) != (uint32_t)req[r].len)
                    step_ok = 0;
                if (step_ok) {
                    if (hy4_prefix_cache_insert(cache, req[r].ids,
                                                req[r].len, snap) == 0)
                        snap = NULL;         /* ownership transferred */
                    else step_ok = 0;
                }
                if (snap) hy4_kv_snapshot_free(snap);
            }
        }
        if (s) hy4_session_free(s);
        if (mx > overall_mx) overall_mx = mx;
        printf("=== ST20 RUN REQ=%d kind=%s len=%d k=%d max_abs=%.6f pos=%d "
               "snap_bytes=%llu result=%s\n",
               r + 1, req[r].kind, req[r].len, k, mx, pos,
               (unsigned long long)snap_bytes, step_ok ? "PASS" : "FAIL");
        if (!step_ok) req_ok = 0;
    }

    /* I7: force the LRU victim, then the evicted prefix MUST miss and
     * replay bit-exact. Registered on SYNTHETIC only (real weights skip
     * via HY4_PREFIX_RUN_SKIP_EVICTION to bound the forward count). */
    int evict_ok = 1;
    int k_after = -1;
    double ev_mx = 0.0;
    uint64_t evicted_count = 0;
    if (req_ok && !(flags & HY4_PREFIX_RUN_SKIP_EVICTION) && nreq >= 2) {
        for (int r = 1; r < nreq; r++) {
            hy4_kv_snapshot *tmp = NULL;
            (void)hy4_prefix_cache_lookup(cache, req[r].ids, req[r].len, &tmp);
            lookups++;
        }
        if (hy4_prefix_cache_evict_lru(cache) != 0) evict_ok = 0;
        if (evict_ok) {
            hy4_kv_snapshot *tmp = NULL;
            k_after = hy4_prefix_cache_lookup(cache, req[0].ids,
                                              req[0].len, &tmp);
            lookups++;
            if (k_after != 0 || tmp != NULL) evict_ok = 0;
        }
        if (evict_ok) {
            hy4_session *s = NULL;
            if (hy4_session_create(&s, e, ctx) != 0) {
                evict_ok = 0;
            } else {
                for (int i = 0; i < req[0].len; i++) {
                    double d = step_check(s, req[0].ids[i],
                                          ref[0] + (size_t)i * N, buf, N);
                    if (d < 0.0 || d != 0.0) { evict_ok = 0; break; }
                    if (d > ev_mx) ev_mx = d;
                }
                if (hy4_session_pos(s) != req[0].len) evict_ok = 0;
                hy4_session_free(s);
            }
        }
        if (ev_mx > overall_mx) overall_mx = ev_mx;
        hy4_prefix_cache_stats_t st0;
        memset(&st0, 0, sizeof(st0));
        hy4_prefix_cache_stats(cache, &st0);
        evicted_count = st0.evicted;
        printf("=== ST20 RUN EVICT victim_req=1 k_after=%d "
               "replay_max_abs=%.6f evicted=%llu result=%s\n",
               k_after, ev_mx, (unsigned long long)evicted_count,
               evict_ok ? "PASS" : "FAIL");
    } else {
        printf("=== ST20 RUN EVICT result=SKIP reason=flags_or_single_request\n");
    }

    /* I6: self-consistent cache statistics. */
    hy4_prefix_cache_stats_t st;
    memset(&st, 0, sizeof(st));
    if (cache) hy4_prefix_cache_stats(cache, &st);
    int stats_ok = (cache != NULL &&
                    st.hits + st.misses == lookups &&
                    st.entries <= st.max_entries &&
                    st.bytes <= st.cap_bytes &&
                    st.peak_entries >= st.entries &&
                    st.peak_bytes >= st.bytes &&
                    st.rejected == 0);
    printf("=== ST20 RUN STATS lookups=%llu hits=%llu misses=%llu "
           "inserts=%llu replaced=%llu evicted=%llu rejected=%llu "
           "entries=%u bytes=%llu peak_entries=%u peak_bytes=%llu "
           "consistent=%s\n",
           (unsigned long long)lookups, (unsigned long long)st.hits,
           (unsigned long long)st.misses, (unsigned long long)st.inserts,
           (unsigned long long)st.replaced, (unsigned long long)st.evicted,
           (unsigned long long)st.rejected, st.entries,
           (unsigned long long)st.bytes, st.peak_entries,
           (unsigned long long)st.peak_bytes, stats_ok ? "PASS" : "FAIL");

    int all_ok = (baseline_ok && req_ok && stats_ok && evict_ok &&
                  overall_mx == 0.0);
    printf("=== ST20 RUN SUMMARY backend=%s requests=%d vocab=%u "
           "baseline=%s requests_cached=%s evict=%s stats=%s "
           "max_abs=%.6f result=%s\n",
           backend, nreq, N,
           baseline_ok ? "PASS" : "FAIL", req_ok ? "PASS" : "FAIL",
           evict_ok ? "PASS" : "FAIL", stats_ok ? "PASS" : "FAIL",
           overall_mx, all_ok ? "PASS" : "FAIL");
    printf("=== ST20 RUN VERDICT_CODE=%s\n", all_ok ? "PASS" : "FAIL");

    if (cache) hy4_prefix_cache_release(cache);
    for (int i = 0; i < nreq && ref; i++) free(ref[i]);
    free(ref); free(buf);
    st20_reqs_free(req, nreq);
    hy4_engine_close(e);
    return all_ok ? 0 : 1;
}

/* =============================================================================
 * autoregressive sampling INSIDE a cached request (OPT-IN).
 *
 * ONE opt-in command (`--prefix-gen-run`) serves MULTIPLE requests in ONE
 * process. A request may carry `|gen=N`: after the prompt is decoded (no-cache
 * baseline, or restore + tail-only decode) N tokens are sampled
 * autoregressively and N-1 of them are fed back. The resulting timeline
 * `eval_ids = prompt + gen[0..N-2]` becomes the cache key, so a
 * model-chosen continuation is itself a reusable prefix.
 *
 * Every FULL logits vector is bit-compared against the request's OWN no-cache
 * baseline, and the generated-id sequence is compared BEFORE the snapshot is
 * inserted. NO kernel / dequant / sampler / accumulation-order change, NO
 * default change, NO wall-clock or performance measurement. See
 *
 * ============================================================================= */

static uint64_t st21_seed(int r) {
    return 0x9e3779b97f4a7c15ull ^
           ((uint64_t)(r + 1) * 0xC2B2AE3D27D4EB4Full);
}

static void st21_fmt_ids(char *buf, size_t cap, const int32_t *v, int n) {
    if (!buf || cap == 0) return;
    buf[0] = '\0';
    if (!v || n <= 0) { snprintf(buf, cap, "-"); return; }
    size_t used = 0;
    for (int i = 0; i < n; i++) {
        if (used + 24 >= cap) break;
        int k = snprintf(buf + used, cap - used, "%s%d", i ? "," : "", (int)v[i]);
        if (k < 0) break;
        used += (size_t)k;
    }
}

typedef struct {
    int32_t *eval_ids;   /* baseline: prompt + fed-back generated ids */
    int      eval_len;
    int32_t *gen_ids;    /* baseline: N generated ids */
    float   *ref;        /* baseline: eval_len * N FULL logits vectors */
} st21_req;

static void st21_reqs_free(st21_req *x, int n) {
    if (!x) return;
    for (int i = 0; i < n; i++) {
        free(x[i].eval_ids);
        free(x[i].gen_ids);
        free(x[i].ref);
    }
    free(x);
}

int hy4_engine_prefix_gen_run(const char *model_path,
                              const char *request_script,
                              int force_cpu, int flags) {
    hy4_engine *e = NULL;
    st20_req *req = NULL;
    st21_req *x = NULL;
    hy4_prefix_cache *cache = NULL;
    float *buf = NULL;
    int nreq = 0;
    int rc = 1;

    if (!model_path || !request_script) {
        printf("=== ST21 RUN VERDICT_CODE=FAIL reason=bad_arguments\n");
        return 1;
    }
    hy4_engine_options opt;
    memset(&opt, 0, sizeof(opt));
    opt.model_path = model_path;
    opt.backend = force_cpu ? HY4_BACKEND_CPU : HY4_BACKEND_CUDA;
    opt.context_size = 8192;
    opt.prefill_chunk = 0;
    opt.ssd_streaming = true;

    if (hy4_engine_open(&e, &opt) != 0) {
        printf("=== ST21 RUN VERDICT_CODE=FAIL reason=engine_open\n");
        return 1;
    }
    const int n_vocab_i = hy4_engine_vocab_size(e);
    if (n_vocab_i <= 1) {
        printf("=== ST21 RUN VERDICT_CODE=FAIL reason=vocab\n");
        goto done;
    }
    const uint32_t N = (uint32_t)n_vocab_i;
    const char *backend = e->use_cuda ? "cuda" : "cpu";

    /* I4: the SAME env knobs / semantics as generation_loop() in hy4.c. */
    float temperature = 0.0f, top_p = 1.0f, min_p = 0.0f;
    int top_k = 0;
    const char *env;
    if ((env = getenv("HY4_TEMPERATURE")) && *env) temperature = strtof(env, NULL);
    if ((env = getenv("HY4_TOP_K")) && *env) top_k = atoi(env);
    if ((env = getenv("HY4_TOP_P")) && *env) top_p = strtof(env, NULL);
    if ((env = getenv("HY4_MIN_P")) && *env) min_p = strtof(env, NULL);
    const int sampled = (temperature > 0.0f || top_k > 0 ||
                         top_p < 1.0f || min_p > 0.0f);
    const char *mode = sampled ? "SAMPLED" : "GREEDY";

    nreq = st20_parse_script(e, request_script, &req, 1);
    if (nreq <= 0) {
        printf("=== ST21 RUN VERDICT_CODE=FAIL reason=script\n");
        goto done;
    }

    /* ---- FRONTEND_ONLY (G2): parse twice, NO session, NO forward ---- */
    if (flags & HY4_PREFIX_GEN_FRONTEND_ONLY) {
        st20_req *req2 = NULL;
        int n2 = st20_parse_script(e, request_script, &req2, 1);
        int fok = (n2 == nreq);
        for (int i = 0; fok && i < nreq; i++) {
            if (strcmp(req[i].kind, req2[i].kind) != 0 ||
                req[i].len != req2[i].len ||
                req[i].n_gen != req2[i].n_gen ||
                (req[i].len > 0 &&
                 memcmp(req[i].ids, req2[i].ids,
                        (size_t)req[i].len * sizeof(int32_t)) != 0))
                fok = 0;
        }
        for (int i = 0; i < nreq; i++)
            printf("=== ST21 FRONTEND REQ=%d kind=%s len=%d n_gen=%d "
                   "deterministic=%s graceful_empty=%s result=%s\n",
                   i + 1, req[i].kind, req[i].len, req[i].n_gen,
                   fok ? "PASS" : "FAIL",
                   req[i].len == 0 ? "yes" : "no",
                   fok ? "PASS" : "FAIL");
        printf("=== ST21 FRONTEND SUMMARY backend=%s requests=%d vocab=%u "
               "mode=%s result=%s\n", backend, nreq, N, mode,
               fok ? "PASS" : "FAIL");
        printf("=== ST21 FRONTEND VERDICT_CODE=%s\n", fok ? "PASS" : "FAIL");
        st20_reqs_free(req2, n2 > 0 ? n2 : 0);
        rc = fok ? 0 : 1;
        goto done;
    }

    int max_span = 0;
    for (int i = 0; i < nreq; i++) {
        if (req[i].len < 1) {
            printf("=== ST21 RUN VERDICT_CODE=FAIL reason=empty_request\n");
            goto done;
        }
        if (req[i].n_gen < 0 || req[i].n_gen > HY4_PREFIX_GEN_MAX_GEN) {
            printf("=== ST21 RUN VERDICT_CODE=FAIL reason=bad_gen\n");
            goto done;
        }
        int span = req[i].len + req[i].n_gen;
        if (span > max_span) max_span = span;
    }
    const int ctx = max_span + 4;

    x = (st21_req *)calloc((size_t)nreq, sizeof(*x));
    buf = (float *)calloc((size_t)N, sizeof(float));
    int alloc_ok = (x != NULL && buf != NULL);
    for (int r = 0; alloc_ok && r < nreq; r++) {
        int P = req[r].len;
        int G = req[r].n_gen;
        x[r].eval_len = P + (G > 0 ? G - 1 : 0);
        x[r].eval_ids = (int32_t *)malloc((size_t)x[r].eval_len * sizeof(int32_t));
        x[r].gen_ids = (int32_t *)calloc((size_t)(G > 0 ? G : 1), sizeof(int32_t));
        x[r].ref = (float *)calloc((size_t)x[r].eval_len * N, sizeof(float));
        if (!x[r].eval_ids || !x[r].gen_ids || !x[r].ref) { alloc_ok = 0; break; }
        memcpy(x[r].eval_ids, req[r].ids, (size_t)P * sizeof(int32_t));
    }
    if (!alloc_ok) {
        printf("=== ST21 RUN VERDICT_CODE=FAIL reason=oom\n");
        goto done;
    }

    /* ---- I5: no-cache baseline. ONE live session at a time. ---- */
    int baseline_ok = 1;
    for (int r = 0; baseline_ok && r < nreq; r++) {
        int P = req[r].len, G = req[r].n_gen;
        hy4_session *s = NULL;
        if (hy4_session_create(&s, e, ctx) != 0) { baseline_ok = 0; break; }
        char err[256];
        for (int i = 0; i < P; i++) {
            if (hy4_session_eval(s, req[r].ids[i], err, sizeof(err)) != 0 ||
                (uint32_t)hy4_session_copy_logits(
                    s, x[r].ref + (size_t)i * N, (int)N) != N) {
                baseline_ok = 0; break;
            }
        }
        uint64_t rng = st21_seed(r);
        for (int j = 0; baseline_ok && j < G; j++) {
            int tok = sampled
                ? hy4_session_sample(s, temperature, top_k, top_p, min_p, &rng)
                : hy4_session_argmax(s);
            if (tok < 0) { baseline_ok = 0; break; }
            x[r].gen_ids[j] = (int32_t)tok;
            if (j + 1 < G) {
                x[r].eval_ids[P + j] = (int32_t)tok;
                if (hy4_session_eval(s, tok, err, sizeof(err)) != 0 ||
                    (uint32_t)hy4_session_copy_logits(
                        s, x[r].ref + (size_t)(P + j) * N, (int)N) != N) {
                    baseline_ok = 0; break;
                }
            }
        }
        if (baseline_ok && hy4_session_pos(s) != x[r].eval_len) baseline_ok = 0;
        char gb[512];
        st21_fmt_ids(gb, sizeof(gb), x[r].gen_ids, G);
        printf("=== ST21 BASELINE REQ=%d len=%d n_gen=%d eval_len=%d "
               "gen_ids=%s rng_final=%llu result=%s\n",
               r + 1, P, G, x[r].eval_len, gb,
               (unsigned long long)rng, baseline_ok ? "PASS" : "FAIL");
        if (s) hy4_session_free(s);
    }
    printf("=== ST21 BASELINE SUMMARY requests=%d backend=%s mode=%s result=%s\n",
           nreq, backend, mode, baseline_ok ? "PASS" : "FAIL");
    if (!baseline_ok) {
        printf("=== ST21 RUN VERDICT_CODE=FAIL reason=baseline\n");
        goto done;
    }

    uint32_t max_entries = 8;
    uint64_t cap_bytes = 4ull << 30;
    if ((env = hy4_getenv_compat("HY4_PREFIX_CACHE_MAX_ENTRIES", "HY4_ST21_MAX_ENTRIES")) && *env) {
        long v = strtol(env, NULL, 10);
        if (v >= 1 && v <= 1024) max_entries = (uint32_t)v;
    }
    if ((env = hy4_getenv_compat("HY4_PREFIX_CACHE_CAP_GIB", "HY4_ST21_CAP_GIB")) && *env) {
        double g = atof(env);
        if (g > 0.0 && g <= 64.0) cap_bytes = (uint64_t)(g * 1073741824.0);
    }
    cache = hy4_prefix_cache_create(max_entries, cap_bytes);
    if (!cache) {
        printf("=== ST21 RUN VERDICT_CODE=FAIL reason=cache_create\n");
        goto done;
    }

    uint64_t lookups = 0;
    double overall_mx = 0.0;
    int req_ok = 1, gen_match_ok = 1;

    /* ---- I2..I6: lookup / restore / tail / generate / capture+insert ---- */
    for (int r = 0; r < nreq && req_ok; r++) {
        int P = req[r].len, G = req[r].n_gen;
        hy4_kv_snapshot *hit = NULL;
        int k = hy4_prefix_cache_lookup(cache, req[r].ids, P, &hit);
        lookups++;
        double mx = 0.0;
        int step_ok = 1;
        hy4_session *s = NULL;
        if (hy4_session_create(&s, e, ctx) != 0) step_ok = 0;

        if (step_ok && k > 0) {
            if (!hit || hy4_session_restore_kv(s, hit) != 0 ||
                hy4_session_pos(s) != k) step_ok = 0;
            if (step_ok) {
                if ((uint32_t)hy4_session_copy_logits(s, buf, (int)N) != N)
                    step_ok = 0;
                else {
                    double d = max_abs_diff(buf, x[r].ref + (size_t)(k - 1) * N, N);
                    if (d > mx) mx = d;
                    if (d != 0.0) step_ok = 0;
                }
            }
        }
        for (int i = k; step_ok && i < P; i++) {
            double d = step_check(s, req[r].ids[i],
                                  x[r].ref + (size_t)i * N, buf, N);
            if (d < 0.0 || d != 0.0) { step_ok = 0; break; }
            if (d > mx) mx = d;
        }

        int32_t *gen = (int32_t *)calloc((size_t)(G > 0 ? G : 1), sizeof(int32_t));
        if (!gen) step_ok = 0;
        uint64_t rng = st21_seed(r);
        if (step_ok) {
            for (int j = 0; j < G; j++) {
                int tok = sampled
                    ? hy4_session_sample(s, temperature, top_k, top_p, min_p, &rng)
                    : hy4_session_argmax(s);
                if (tok < 0) { step_ok = 0; break; }
                gen[j] = (int32_t)tok;
                if (tok != x[r].gen_ids[j]) {
                    step_ok = 0; gen_match_ok = 0; break;
                }
                if (j + 1 < G) {
                    double d = step_check(s, tok,
                                          x[r].ref + (size_t)(P + j) * N, buf, N);
                    if (d < 0.0 || d != 0.0) { step_ok = 0; break; }
                    if (d > mx) mx = d;
                }
            }
        }
        int pos = s ? hy4_session_pos(s) : -1;
        if (step_ok && pos != x[r].eval_len) step_ok = 0;

        /* I6: key = prompt + the FED-BACK generated ids, exactly the
         * timeline that produced the snapshot. Verified against the
         * baseline eval_ids before inserting. */
        int32_t *key = (int32_t *)malloc((size_t)x[r].eval_len * sizeof(int32_t));
        if (!key) step_ok = 0;
        if (step_ok) {
            memcpy(key, req[r].ids, (size_t)P * sizeof(int32_t));
            for (int j = 0; j + 1 < G; j++) key[P + j] = gen[j];
            if (memcmp(key, x[r].eval_ids,
                       (size_t)x[r].eval_len * sizeof(int32_t)) != 0)
                step_ok = 0;
        }
        uint64_t snap_bytes = 0;
        if (step_ok) {
            hy4_kv_snapshot *snap = NULL;
            if (hy4_session_capture_kv(s, &snap) != 0 || !snap) {
                step_ok = 0;
            } else {
                snap_bytes = hy4_kv_snapshot_bytes(snap);
                if (hy4_kv_snapshot_pos(snap) != (uint32_t)x[r].eval_len)
                    step_ok = 0;
                if (step_ok) {
                    if (hy4_prefix_cache_insert(cache, key, x[r].eval_len, snap) == 0)
                        snap = NULL;          /* ownership transferred */
                    else step_ok = 0;
                }
                if (snap) hy4_kv_snapshot_free(snap);
            }
        }
        char gb[512];
        st21_fmt_ids(gb, sizeof(gb), gen, G);
        printf("=== ST21 GEN REQ=%d mode=%s seed=%llu ids=%s rng_final=%llu\n",
               r + 1, mode, (unsigned long long)st21_seed(r), gb,
               (unsigned long long)rng);
        printf("=== ST21 RUN REQ=%d kind=%s len=%d n_gen=%d k=%d eval_len=%d "
               "max_abs=%.6f pos=%d snap_bytes=%llu result=%s\n",
               r + 1, req[r].kind, P, G, k, x[r].eval_len, mx, pos,
               (unsigned long long)snap_bytes, step_ok ? "PASS" : "FAIL");
        if (mx > overall_mx) overall_mx = mx;
        if (s) hy4_session_free(s);
        free(gen); free(key);
        if (!step_ok) req_ok = 0;
    }

    /* ---- I7: automatic REUSE probe (FULL hit, NO forward) ---- */
    int reuse_ok = 0;
    const char *reuse_state = "SKIP";
    int reuse_k = -1;
    double reuse_mx = 0.0;
    if (req_ok && x[nreq - 1].eval_len > req[nreq - 1].len) {
        reuse_state = "FAIL";
        hy4_kv_snapshot *hit = NULL;
        reuse_k = hy4_prefix_cache_lookup(cache, x[nreq - 1].eval_ids,
                                          x[nreq - 1].eval_len, &hit);
        lookups++;
        if (reuse_k != x[nreq - 1].eval_len || !hit) {
            reuse_ok = 0;
        } else {
            hy4_session *s = NULL;
            if (hy4_session_create(&s, e, ctx) != 0) {
                reuse_ok = 0;
            } else {
                int ok = (hy4_session_restore_kv(s, hit) == 0 &&
                          hy4_session_pos(s) == x[nreq - 1].eval_len);
                if (ok) {
                    if ((uint32_t)hy4_session_copy_logits(s, buf, (int)N) != N) {
                        ok = 0;
                    } else {
                        reuse_mx = max_abs_diff(
                            buf, x[nreq - 1].ref +
                                 (size_t)(x[nreq - 1].eval_len - 1) * N, N);
                        if (reuse_mx != 0.0) ok = 0;
                        if (reuse_mx > overall_mx) overall_mx = reuse_mx;
                    }
                }
                hy4_session_free(s);
                reuse_ok = ok;
            }
        }
        reuse_state = reuse_ok ? "PASS" : "FAIL";
        printf("=== ST21 REUSE k=%d eval_len=%d max_abs=%.6f result=%s\n",
               reuse_k, x[nreq - 1].eval_len, reuse_mx, reuse_state);
    } else {
        printf("=== ST21 REUSE result=SKIP reason=no_fed_back_generated_token\n");
    }

    /* ---- forced LRU eviction + bit-exact replay (SYNTHETIC only) ---- */
    int evict_ok = 1;
    const char *evict_state = "SKIP";
    int k_after = -1;
    double ev_mx = 0.0;
    uint64_t evicted_count = 0;
    if (req_ok && reuse_ok && !(flags & HY4_PREFIX_GEN_SKIP_EVICTION) && nreq >= 2) {
        evict_state = "FAIL";
        for (int r = 1; r < nreq; r++) {
            hy4_kv_snapshot *tmp = NULL;
            (void)hy4_prefix_cache_lookup(cache, x[r].eval_ids,
                                          x[r].eval_len, &tmp);
            lookups++;
        }
        if (hy4_prefix_cache_evict_lru(cache) != 0) evict_ok = 0;
        if (evict_ok) {
            hy4_kv_snapshot *tmp = NULL;
            k_after = hy4_prefix_cache_lookup(cache, x[0].eval_ids,
                                              x[0].eval_len, &tmp);
            lookups++;
            if (k_after != 0 || tmp != NULL) evict_ok = 0;
        }
        if (evict_ok) {
            hy4_session *s = NULL;
            if (hy4_session_create(&s, e, ctx) != 0) {
                evict_ok = 0;
            } else {
                for (int i = 0; i < x[0].eval_len; i++) {
                    double d = step_check(s, x[0].eval_ids[i],
                                          x[0].ref + (size_t)i * N, buf, N);
                    if (d < 0.0 || d != 0.0) { evict_ok = 0; break; }
                    if (d > ev_mx) ev_mx = d;
                }
                if (hy4_session_pos(s) != x[0].eval_len) evict_ok = 0;
                hy4_session_free(s);
            }
        }
        if (ev_mx > overall_mx) overall_mx = ev_mx;
        hy4_prefix_cache_stats_t st0;
        memset(&st0, 0, sizeof(st0));
        hy4_prefix_cache_stats(cache, &st0);
        evicted_count = st0.evicted;
        evict_state = evict_ok ? "PASS" : "FAIL";
        printf("=== ST21 EVICT victim_req=1 k_after=%d replay_max_abs=%.6f "
               "evicted=%llu result=%s\n", k_after, ev_mx,
               (unsigned long long)evicted_count, evict_state);
    } else {
        printf("=== ST21 EVICT result=SKIP reason=flags_or_single_request\n");
    }

    /* ---- I6 / I9: self-consistent cache statistics ---- */
    hy4_prefix_cache_stats_t st;
    memset(&st, 0, sizeof(st));
    if (cache) hy4_prefix_cache_stats(cache, &st);
    int stats_ok = (cache != NULL && st.hits + st.misses == lookups &&
                    st.entries <= st.max_entries && st.bytes <= st.cap_bytes &&
                    st.peak_entries >= st.entries && st.peak_bytes >= st.bytes &&
                    st.rejected == 0);
    printf("=== ST21 STATS lookups=%llu hits=%llu misses=%llu inserts=%llu "
           "replaced=%llu evicted=%llu rejected=%llu entries=%u bytes=%llu "
           "peak_entries=%u peak_bytes=%llu consistent=%s\n",
           (unsigned long long)lookups, (unsigned long long)st.hits,
           (unsigned long long)st.misses, (unsigned long long)st.inserts,
           (unsigned long long)st.replaced, (unsigned long long)st.evicted,
           (unsigned long long)st.rejected, st.entries,
           (unsigned long long)st.bytes, st.peak_entries,
           (unsigned long long)st.peak_bytes, stats_ok ? "PASS" : "FAIL");

    int all_ok = (baseline_ok && req_ok && gen_match_ok && reuse_ok &&
                  evict_ok && stats_ok && overall_mx == 0.0);
    printf("=== ST21 RUN SUMMARY backend=%s requests=%d vocab=%u mode=%s "
           "baseline=%s requests_cached=%s gen_match=%s reuse=%s evict=%s "
           "stats=%s max_abs=%.6f result=%s\n",
           backend, nreq, N, mode,
           baseline_ok ? "PASS" : "FAIL", req_ok ? "PASS" : "FAIL",
           gen_match_ok ? "PASS" : "FAIL", reuse_state, evict_state,
           stats_ok ? "PASS" : "FAIL", overall_mx,
           all_ok ? "PASS" : "FAIL");
    printf("=== ST21 RUN VERDICT_CODE=%s\n", all_ok ? "PASS" : "FAIL");
    rc = all_ok ? 0 : 1;

done:
    if (cache) hy4_prefix_cache_release(cache);
    free(buf);
    st21_reqs_free(x, nreq);
    st20_reqs_free(req, nreq > 0 ? nreq : 0);
    hy4_engine_close(e);
    return rc;
}
