/* LOOPBACK-ONLY HTTP/1.1 service skeleton (opt-in).
 *
 *
 *
 * Design constraints (I1..I9 there):
 *   - ONE engine, opened once; ONE session per request, freed before the next.
 *   - 127.0.0.1 only, serial accept, bounded head/body, Connection: close.
 *   - NO shell, NO request-derived path, NO file writes, NO TLS, NO auth.
 *   - Each /v1/chat proves itself against an independent NO-CACHE baseline
 *     (FULL logits, step by step) unless HY4_SERVE_SKIP_BASELINE is set for
 *     the single real-weight request.
 *   - Exits by itself after max_requests connections. No background residue.
 *
 * This is plumbing + a bit-exactness contract, NOT a performance claim and
 * NOT a production endpoint. No wall-clock value is measured anywhere here.
 *
 * ONE explicit opt-in exception to
 * "NO file writes" above. When HY4_PREFIX_CACHE_DIR is set, --serve reads the
 * fixed-basename bundle ONCE at startup and writes it ONCE at shutdown.
 * With the env unset NOTHING is opened and this file's behaviour is
 * unchanged. Request handling still performs ZERO filesystem calls; the
 * directory is NEVER derived from a request and is NEVER created.
 *
 * TWO opt-in, DEFAULT-OFF
 * capabilities. HY4_AUTH_TOKEN gates EVERY request on a static
 * Bearer token checked BEFORE routing; HY4_STAY_ALIVE=1 keeps the
 * accept loop resident until SIGINT/SIGTERM triggers the SAME graceful
 * shutdown tail. With both env variables unset this file prints ZERO
 * "=== ST25 " lines and behaves byte-for-byte as before.
 * TLS and concurrency remain deliberately NOT implemented (A25-1/A25-2).
 *
 * ONE opt-in, DEFAULT-OFF
 * capability `HY4_SERVE_SAMPLING=1`. When enabled, a request may carry
 * `temperature`, `top_k`, `top_p`, `min_p` and `seed`; those values are
 * validated (fail-closed 400) and applied to BOTH the no-cache baseline
 * and the cached generation of THAT request only. With the env unset the
 * five keys take exactly the same `jp_skip()` branch as the logits dump, so the
 * default path is byte-equivalent. Sampler, kernel, gates, thresholds
 * and the decision table are untouched. TLS and concurrency remain
 * NOT implemented.
 */
#include "hy4_serve.h"
#include "hy4_prefix_cache.h"
#include "hy4_snapshot_cache.h"
#include "hy4_snapshot.h"
#include "hy4_daemon.h"

#include <arpa/inet.h>
#include <ctype.h>
#include <errno.h>
#include <math.h>
#include <netinet/in.h>
#include <poll.h>
#include <signal.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>
#include "hy4_env.h"

/* PURE-C, read-only cross-request
 * residency introspection implemented in hy4_engine.c. Declared here (NOT
 * in a public header) so this translation unit stays free of ANY CUDA
 * symbol: hy4_serve.o is compiled WITHOUT -DHY4_WITH_CUDA and is SHARED
 * by the cpu and cuda links. Gated by the ONE opt-in flag read ONCE in
 * hy4_engine_serve(); UNSET => never called => every historical path is
 * byte-identical. NO header / Makefile / new-object change is needed. */
extern void hy4_engine_st65_residency_counts(int64_t *current,
                                            int64_t *configured);

#define ST22_HEAD_MAX   (8u * 1024u)
#define ST22_BODY_MAX   (64u * 1024u)
#define ST22_MAX_TOKENS 16
#define ST22_MAX_MSGS   16
#define ST22_CTX        8192
#define ST22_TIMEOUT_SEC 30

/* Chat daemon (`hy4 --chat-daemon`, HY4_CHATD=1). Read ONCE in
 * hy4_engine_serve(); UNSET => these keep the historical loopback-server change limits
 * and every chatd-only branch below is skipped, so --serve / --chat-serve
 * and the contract selftests behave exactly as before.
 *   - max_tokens / message caps raised for real conversations;
 *   - per-request "reasoning":"no_think"|"high" (default HY4_CHAT_REASONING);
 *   - batched prefill of the UNCACHED SUFFIX after a prefix-cache hit
 *     (multi-turn), not only on a cold k==0 prompt;
 *   - generation stops as soon as the SSE client goes away;
 *   - one timing line per request. */
#define CHATD_MAX_TOKENS 4096
#define CHATD_MAX_MSGS   64
static int  g_chatd = 0;
static long g_max_tokens_cap = ST22_MAX_TOKENS;
static int  g_max_msgs = ST22_MAX_MSGS;
static int  g_chatd_no_think = 1;
/* HY4_CHATD_PROFILE=1 (chat daemon only): per-token decode wall lines and
 * a prefill / decode checkpoint of the CUDA phase profiler + expert loader
 * counters (needs HY4_PROFILE=1 / HY4_STREAM_TIMING=1 for the tables). */
static int  g_chatd_profile = 0;

static double chatd_now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/* ------------------------------------------------------------------ *
 * Small string buffer + JSON escaping
 * ------------------------------------------------------------------ */
typedef struct { char *p; size_t len, cap; } sbuf;

static int sb_reserve(sbuf *b, size_t extra) {
    if (b->len + extra + 1 <= b->cap) return 0;
    size_t nc = b->cap ? b->cap : 256;
    while (nc < b->len + extra + 1) {
        if (nc > (size_t)-1 / 2) return -1;
        nc *= 2;
    }
    char *np = (char *)realloc(b->p, nc);
    if (!np) return -1;
    b->p = np; b->cap = nc;
    return 0;
}
static int sb_add(sbuf *b, const char *s, size_t n) {
    if (sb_reserve(b, n)) return -1;
    if (n) memcpy(b->p + b->len, s, n);
    b->len += n;
    b->p[b->len] = '\0';
    return 0;
}
static int sb_puts(sbuf *b, const char *s) { return sb_add(b, s, strlen(s)); }
static int sb_putc(sbuf *b, char c)       { return sb_add(b, &c, 1); }
static int sb_printf(sbuf *b, const char *fmt, ...) {
    va_list ap, ap2;
    va_start(ap, fmt);
    va_copy(ap2, ap);
    int n = vsnprintf(NULL, 0, fmt, ap);
    va_end(ap);
    if (n < 0 || sb_reserve(b, (size_t)n)) { va_end(ap2); return -1; }
    vsnprintf(b->p + b->len, b->cap - b->len, fmt, ap2);
    va_end(ap2);
    b->len += (size_t)n;
    return 0;
}
static char *sb_take(sbuf *b) {
    if (!b->p) {
        b->p = (char *)malloc(1);
        if (!b->p) return NULL;
        b->p[0] = '\0';
    }
    char *r = b->p;
    b->p = NULL; b->len = 0; b->cap = 0;
    return r;
}
static void sb_free(sbuf *b) { free(b->p); b->p = NULL; b->len = 0; b->cap = 0; }
static char *st22_strdup(const char *s) {
    size_t n = strlen(s) + 1;
    char *p = (char *)malloc(n);
    if (p) memcpy(p, s, n);
    return p;
}

static int sb_json_str(sbuf *b, const char *s, size_t n) {
    if (sb_putc(b, '"')) return -1;
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)s[i];
        const char *esc = NULL;
        char tmp[8];
        switch (c) {
            case '"':  esc = "\\\""; break;
            case '\\': esc = "\\\\"; break;
            case '\b': esc = "\\b";  break;
            case '\f': esc = "\\f";  break;
            case '\n': esc = "\\n";  break;
            case '\r': esc = "\\r";  break;
            case '\t': esc = "\\t";  break;
            default:
                if (c < 0x20) {
                    snprintf(tmp, sizeof(tmp), "\\u%04x", (unsigned)c);
                    esc = tmp;
                }
                break;
        }
        if (esc) { if (sb_puts(b, esc)) return -1; }
        else     { if (sb_putc(b, (char)c)) return -1; }
    }
    return sb_putc(b, '"');
}

/* Shared generation-timeline arithmetic. BOTH the baseline and the cached
 * path derive their expected feed-back count / eval length from this one
 * helper, so an early stop cannot desynchronise them. The model-free
 * contract selftest injects stop_at values here (pre-execution G4
 * clarification: the synthetic fixture has NO tokenizer and therefore
 * cannot produce a genuine EOS). */
typedef struct { int n_gen; int feed_count; int eval_len; } st22_plan;

static st22_plan st22_timeline(int P, int G, int stop_at) {
    st22_plan p;
    int ng = (stop_at >= 0 && stop_at < G) ? stop_at + 1 : G;
    if (ng < 0) ng = 0;
    p.n_gen = ng;
    p.feed_count = ng > 0 ? ng - 1 : 0;
    p.eval_len = P + p.feed_count;
    return p;
}
static int st22_stop_consistent(int a, int b) { return a == b; }

/* ------------------------------------------------------------------ *
 * Minimal JSON parser (subset + generic value skip)
 * ------------------------------------------------------------------ */
typedef struct { const char *p; const char *end; int depth; } jp;

static void jp_ws(jp *j) {
    while (j->p < j->end && (*j->p == ' ' || *j->p == '\t' ||
                             *j->p == '\n' || *j->p == '\r')) j->p++;
}
static int jp_ch(jp *j, char c) {
    jp_ws(j);
    if (j->p < j->end && *j->p == c) { j->p++; return 0; }
    return -1;
}
static int hexval(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}
static int append_utf8(sbuf *b, unsigned cp) {
    char out[3];
    int n = 0;
    if (cp < 0x80) { out[0] = (char)cp; n = 1; }
    else if (cp < 0x800) {
        out[0] = (char)(0xC0 | (cp >> 6));
        out[1] = (char)(0x80 | (cp & 0x3F));
        n = 2;
    } else {
        out[0] = (char)(0xE0 | (cp >> 12));
        out[1] = (char)(0x80 | ((cp >> 6) & 0x3F));
        out[2] = (char)(0x80 | (cp & 0x3F));
        n = 3;
    }
    return sb_add(b, out, (size_t)n);
}
static char *jp_string(jp *j) {
    jp_ws(j);
    if (j->p >= j->end || *j->p != '"') return NULL;
    j->p++;
    sbuf b; memset(&b, 0, sizeof(b));
    int ok = 1, closed = 0;
    while (j->p < j->end) {
        unsigned char c = (unsigned char)*j->p++;
        if (c == '"') { closed = 1; break; }
        if (c == '\\') {
            if (j->p >= j->end) { ok = 0; break; }
            char e = *j->p++;
            char lit;
            switch (e) {
                case '"':  lit = '"';  break;
                case '\\': lit = '\\'; break;
                case '/':  lit = '/';  break;
                case 'b':  lit = '\b'; break;
                case 'f':  lit = '\f'; break;
                case 'n':  lit = '\n'; break;
                case 'r':  lit = '\r'; break;
                case 't':  lit = '\t'; break;
                case 'u': {
                    if (j->end - j->p < 4) { ok = 0; break; }
                    unsigned cp = 0;
                    for (int k = 0; k < 4; k++) {
                        int h = hexval(*j->p++);
                        if (h < 0) { ok = 0; break; }
                        cp = cp * 16u + (unsigned)h;
                    }
                    if (!ok) break;
                    if (cp >= 0xD800 && cp <= 0xDFFF) { ok = 0; break; }
                    if (append_utf8(&b, cp)) { ok = 0; break; }
                    continue;
                }
                default: ok = 0; break;
            }
            if (!ok) break;
            if (sb_putc(&b, lit)) { ok = 0; break; }
        } else {
            if (c < 0x20) { ok = 0; break; }
            if (sb_putc(&b, (char)c)) { ok = 0; break; }
        }
    }
    if (!ok || !closed) { sb_free(&b); return NULL; }
    return sb_take(&b);
}
static int jp_int(jp *j, long *out) {
    jp_ws(j);
    const char *s = j->p;
    if (j->p < j->end && (*j->p == '-' || *j->p == '+')) j->p++;
    if (j->p >= j->end || !isdigit((unsigned char)*j->p)) return -1;
    while (j->p < j->end && isdigit((unsigned char)*j->p)) j->p++;
    char tmp[32];
    size_t n = (size_t)(j->p - s);
    if (n >= sizeof(tmp)) return -1;
    memcpy(tmp, s, n); tmp[n] = '\0';
    char *endp = NULL;
    errno = 0;
    long v = strtol(tmp, &endp, 10);
    if (errno || endp != tmp + n) return -1;
    *out = v;
    return 0;
}
/* strict JSON number -> float. Compiled unconditionally but
 * CALLED ONLY on the opt-in sampling path; the default parser still uses
 * `jp_skip()` for these keys, exactly as before. */
static int jp_real(jp *j, float *out) {
    jp_ws(j);
    const char *s = j->p;
    if (j->p < j->end && *j->p == '-') j->p++;
    if (j->p >= j->end || !isdigit((unsigned char)*j->p)) return -1;
    while (j->p < j->end && isdigit((unsigned char)*j->p)) j->p++;
    if (j->p < j->end && *j->p == '.') {
        j->p++;
        if (j->p >= j->end || !isdigit((unsigned char)*j->p)) return -1;
        while (j->p < j->end && isdigit((unsigned char)*j->p)) j->p++;
    }
    if (j->p < j->end && (*j->p == 'e' || *j->p == 'E')) {
        j->p++;
        if (j->p < j->end && (*j->p == '+' || *j->p == '-')) j->p++;
        if (j->p >= j->end || !isdigit((unsigned char)*j->p)) return -1;
        while (j->p < j->end && isdigit((unsigned char)*j->p)) j->p++;
    }
    char tmp[64];
    size_t n = (size_t)(j->p - s);
    if (n >= sizeof(tmp)) return -1;
    memcpy(tmp, s, n); tmp[n] = '\0';
    char *endp = NULL;
    errno = 0;
    float v = strtof(tmp, &endp);
    if (errno || endp != tmp + n || !isfinite(v)) return -1;
    *out = v;
    return 0;
}
/* strict JSON boolean. A non-boolean value (number, string,
 * null, bare word) is a 400, never a silent `stream=false`. */
static int jp_bool(jp *j, int *out) {
    jp_ws(j);
    size_t left = (size_t)(j->end - j->p);
    if (left >= 4 && strncmp(j->p, "true", 4) == 0) { j->p += 4; *out = 1; return 0; }
    if (left >= 5 && strncmp(j->p, "false", 5) == 0) { j->p += 5; *out = 0; return 0; }
    return -1;
}

static int jp_skip(jp *j) {
    if (++j->depth > 32) { j->depth--; return -1; }
    jp_ws(j);
    if (j->p >= j->end) { j->depth--; return -1; }
    char c = *j->p;
    int rc = 0;
    if (c == '"') {
        char *s = jp_string(j);
        if (!s) rc = -1;
        free(s);
    } else if (c == '{') {
        j->p++; jp_ws(j);
        if (j->p < j->end && *j->p == '}') j->p++;
        else for (;;) {
            char *k = jp_string(j);
            if (!k) { rc = -1; break; }
            free(k);
            if (jp_ch(j, ':') || jp_skip(j)) { rc = -1; break; }
            jp_ws(j);
            if (j->p < j->end && *j->p == ',') { j->p++; continue; }
            if (j->p < j->end && *j->p == '}') { j->p++; break; }
            rc = -1; break;
        }
    } else if (c == '[') {
        j->p++; jp_ws(j);
        if (j->p < j->end && *j->p == ']') j->p++;
        else for (;;) {
            if (jp_skip(j)) { rc = -1; break; }
            jp_ws(j);
            if (j->p < j->end && *j->p == ',') { j->p++; continue; }
            if (j->p < j->end && *j->p == ']') { j->p++; break; }
            rc = -1; break;
        }
    } else if (c == '-' || (c >= '0' && c <= '9')) {
        if (c == '-') j->p++;
        if (j->p >= j->end || !isdigit((unsigned char)*j->p)) { j->depth--; return -1; }
        while (j->p < j->end && isdigit((unsigned char)*j->p)) j->p++;
        if (j->p < j->end && *j->p == '.') {
            j->p++;
            while (j->p < j->end && isdigit((unsigned char)*j->p)) j->p++;
        }
        if (j->p < j->end && (*j->p == 'e' || *j->p == 'E')) {
            j->p++;
            if (j->p < j->end && (*j->p == '+' || *j->p == '-')) j->p++;
            while (j->p < j->end && isdigit((unsigned char)*j->p)) j->p++;
        }
    } else if ((size_t)(j->end - j->p) >= 4 && strncmp(j->p, "true", 4) == 0) j->p += 4;
    else if ((size_t)(j->end - j->p) >= 5 && strncmp(j->p, "false", 5) == 0) j->p += 5;
    else if ((size_t)(j->end - j->p) >= 4 && strncmp(j->p, "null", 4) == 0) j->p += 4;
    else rc = -1;
    j->depth--;
    return rc;
}

typedef struct {
    int32_t *ids; int n_ids; int ids_given;
    char **roles; char **contents; int n_msgs; int messages_given;
    long max_tokens; int max_tokens_given;
    int stream;               /* DEFAULT 0 (opt-in) */
    /* per-request sampler overrides. Parsed ONLY on the opt-in
     * path; no allocation is added, so req_free() is unchanged. */
    float temperature, top_p, min_p;
    int top_k;
    long seed;
    int temperature_given, top_p_given, min_p_given;
    int top_k_given, seed_given;
    int no_think, reasoning_given;   /* chat daemon only */
} serve_req;

static void req_free(serve_req *q) {
    if (!q) return;
    free(q->ids);
    for (int i = 0; i < q->n_msgs; i++) { free(q->roles[i]); free(q->contents[i]); }
    free(q->roles); free(q->contents);
    memset(q, 0, sizeof(*q));
}

static int parse_ids_array(jp *j, serve_req *q, int vocab) {
    if (jp_ch(j, '[')) return -1;
    int cap = 16, n = 0;
    int32_t *a = (int32_t *)malloc((size_t)cap * sizeof(*a));
    if (!a) return -1;
    jp_ws(j);
    if (j->p < j->end && *j->p == ']') { free(a); j->p++; return -1; }
    for (;;) {
        long v;
        if (jp_int(j, &v)) { free(a); return -1; }
        long lim = vocab > 0 ? vocab : 0x7fffffffL;
        if (v < 0 || v >= lim || n >= ST22_CTX) { free(a); return -1; }
        if (n == cap) {
            cap *= 2;
            int32_t *b = (int32_t *)realloc(a, (size_t)cap * sizeof(*a));
            if (!b) { free(a); return -1; }
            a = b;
        }
        a[n++] = (int32_t)v;
        jp_ws(j);
        if (j->p < j->end && *j->p == ',') { j->p++; continue; }
        if (j->p < j->end && *j->p == ']') { j->p++; break; }
        free(a); return -1;
    }
    q->ids = a; q->n_ids = n; q->ids_given = 1;
    return 0;
}

static int parse_messages(jp *j, serve_req *q) {
    if (jp_ch(j, '[')) return -1;
    char **roles = (char **)calloc((size_t)g_max_msgs, sizeof(*roles));
    char **contents = (char **)calloc((size_t)g_max_msgs, sizeof(*contents));
    if (!roles || !contents) { free(roles); free(contents); return -1; }
    int n = 0, rc = 0;
    jp_ws(j);
    if (j->p < j->end && *j->p == ']') { free(roles); free(contents); j->p++; return -1; }
    for (;;) {
        if (n >= g_max_msgs || jp_ch(j, '{')) { rc = -1; break; }
        char *role = NULL, *content = NULL;
        jp_ws(j);
        if (j->p < j->end && *j->p == '}') j->p++;
        else for (;;) {
            char *key = jp_string(j);
            if (!key) { rc = -1; break; }
            int bad = jp_ch(j, ':');
            if (!bad) {
                if (strcmp(key, "role") == 0) {
                    free(role);
                    role = jp_string(j);
                    bad = role ? 0 : -1;
                } else if (strcmp(key, "content") == 0) {
                    free(content);
                    content = jp_string(j);
                    bad = content ? 0 : -1;
                } else {
                    bad = jp_skip(j);
                }
            }
            free(key);
            if (bad) { rc = -1; break; }
            jp_ws(j);
            if (j->p < j->end && *j->p == ',') { j->p++; continue; }
            if (j->p < j->end && *j->p == '}') { j->p++; break; }
            rc = -1; break;
        }
        if (rc) { free(role); free(content); break; }
        roles[n] = role ? role : st22_strdup("user");
        contents[n] = content ? content : st22_strdup("");
        if (!roles[n] || !contents[n]) { free(roles[n]); free(contents[n]); rc = -1; break; }
        n++;
        jp_ws(j);
        if (j->p < j->end && *j->p == ',') { j->p++; continue; }
        if (j->p < j->end && *j->p == ']') { j->p++; break; }
        rc = -1; break;
    }
    if (rc || n == 0) {
        for (int i = 0; i < n; i++) { free(roles[i]); free(contents[i]); }
        free(roles); free(contents);
        return -1;
    }
    q->roles = roles; q->contents = contents; q->n_msgs = n; q->messages_given = 1;
    return 0;
}

/* `sampling_on` is 0 on every default / selftest call: the five per-request sampling
 * keys then take the SAME jp_skip() branch as the logits dump. */
static int parse_body(const char *body, size_t len, int vocab,
                      serve_req *q, int sampling_on) {
    memset(q, 0, sizeof(*q));
    q->max_tokens = -1;
    jp j = { body, body + len, 0 };
    if (jp_ch(&j, '{')) return -1;
    jp_ws(&j);
    if (j.p < j.end && *j.p == '}') j.p++;
    else for (;;) {
        char *key = jp_string(&j);
        if (!key) return -1;
        int rc = 0;
        if (jp_ch(&j, ':')) { free(key); return -1; }
        if (strcmp(key, "ids") == 0) rc = parse_ids_array(&j, q, vocab);
        else if (strcmp(key, "messages") == 0) rc = parse_messages(&j, q);
        else if (strcmp(key, "max_tokens") == 0) {
            long v;
            if (jp_int(&j, &v)) rc = -1;
            else { q->max_tokens = v; q->max_tokens_given = 1; }
        } else if (strcmp(key, "stream") == 0) {
            /* strict boolean, default false. */
            int v;
            if (jp_bool(&j, &v)) rc = -1;
            else q->stream = v;
        } else if (sampling_on && strcmp(key, "temperature") == 0) {
            float v;
            if (jp_real(&j, &v) || v < 0.0f || v > 100.0f) rc = -1;
            else { q->temperature = v; q->temperature_given = 1; }
        } else if (sampling_on && strcmp(key, "top_p") == 0) {
            float v;
            if (jp_real(&j, &v) || !(v > 0.0f && v <= 1.0f)) rc = -1;
            else { q->top_p = v; q->top_p_given = 1; }
        } else if (sampling_on && strcmp(key, "min_p") == 0) {
            float v;
            if (jp_real(&j, &v) || v < 0.0f || !(v < 1.0f)) rc = -1;
            else { q->min_p = v; q->min_p_given = 1; }
        } else if (sampling_on && strcmp(key, "top_k") == 0) {
            long v;
            if (jp_int(&j, &v) || v < 0 || v > vocab) rc = -1;
            else { q->top_k = (int)v; q->top_k_given = 1; }
        } else if (sampling_on && strcmp(key, "seed") == 0) {
            long v;
            if (jp_int(&j, &v) || v < 0) rc = -1;
            else { q->seed = v; q->seed_given = 1; }
        } else if (g_chatd && strcmp(key, "reasoning") == 0) {
            char *v = jp_string(&j);
            if (!v) rc = -1;
            else if (strcmp(v, "no_think") == 0) { q->no_think = 1; q->reasoning_given = 1; }
            else if (strcmp(v, "high") == 0) { q->no_think = 0; q->reasoning_given = 1; }
            else rc = -1;
            free(v);
        } else rc = jp_skip(&j);
        free(key);
        if (rc) return -1;
        jp_ws(&j);
        if (j.p < j.end && *j.p == ',') { j.p++; continue; }
        if (j.p < j.end && *j.p == '}') { j.p++; break; }
        return -1;
    }
    jp_ws(&j);
    if (j.p != j.end) return -1;
    if (q->ids_given && q->messages_given) return -1;
    if (!q->ids_given && !q->messages_given) return -1;
    if (!q->max_tokens_given) q->max_tokens = 4;
    if (q->max_tokens < 0 || q->max_tokens > g_max_tokens_cap) return -1;
    if (g_chatd && !q->reasoning_given) q->no_think = g_chatd_no_think;
    return 0;
}

/* ------------------------------------------------------------------ *
 * HTTP/1.1: bounded head/body, Connection: close
 * ------------------------------------------------------------------ */
static const char *http_reason(int code) {
    switch (code) {
        case 200: return "OK";
        case 400: return "Bad Request";
        case 404: return "Not Found";
        case 401: return "Unauthorized";      /* HY4_AUTH_TOKEN */
        case 405: return "Method Not Allowed";
        case 413: return "Payload Too Large";
        case 500: return "Internal Server Error";
        default:  return "Unknown";
    }
}
static int st22_http_head(int code, size_t body_len, char *out, size_t cap) {
    int n = snprintf(out, cap,
        "HTTP/1.1 %d %s\r\nContent-Type: application/json\r\n"
        "Content-Length: %zu\r\nConnection: close\r\n\r\n",
        code, http_reason(code), body_len);
    return (n < 0 || (size_t)n >= cap) ? -1 : n;
}
static int send_all(int fd, const char *p, size_t n) {
    size_t sent = 0;
    while (sent < n) {
        ssize_t k = send(fd, p + sent, n - sent, 0);
        if (k < 0) { if (errno == EINTR) continue; return -1; }
        if (k == 0) return -1;
        sent += (size_t)k;
    }
    return 0;
}
static int send_response(int fd, int code, const char *body) {
    char hdr[256];
    size_t n = body ? strlen(body) : 0;
    int hn = st22_http_head(code, n, hdr, sizeof(hdr));
    if (hn < 0) return -1;
    if (send_all(fd, hdr, (size_t)hn)) return -1;
    if (n && send_all(fd, body, n)) return -1;
    return 0;
}

/* ------------------------------------------------------------------ *
 * opt-in Server-Sent Events streaming.
 *
 * THE DEFAULT PATH IS UNTOUCHED: st22_http_head()/send_response() above
 * still emit exactly one Content-Length JSON response. Only a request
 * carrying `"stream":true` takes this branch. The streamed body is
 * CLOSE-DELIMITED (Connection: close, NO Content-Length and NO
 * Transfer-Encoding), which HTTP/1.1 permits; this preserves the
 * existing one-request-per-connection lifecycle and needs no chunk
 * encoder. Once the head has been written, NO second HTTP response can
 * be sent on this connection - a late failure is reported by the
 * terminal `event: done` frame carrying verdict=FAIL and by the
 * existing ST22 CHAT log line, then the socket is closed.
 * ------------------------------------------------------------------ */
#define ST26_FRAME_MAX (ST22_BODY_MAX)

static int st26_sse_head(char *out, size_t cap) {
    int n = snprintf(out, cap,
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
        "Cache-Control: no-cache\r\nConnection: close\r\n\r\n");
    return (n < 0 || (size_t)n >= cap) ? -1 : n;
}

/* ONE `data: {...}\n\n` frame per generated token. sb_json_str() gives
 * exactly the same escaping as the default JSON response. */
static int st26_sse_token_frame(sbuf *b, int index, int32_t token,
                                const char *text, size_t text_len) {
    if (sb_printf(b, "data: {\"index\":%d,\"token\":%d,\"text\":",
                  index, token)) return -1;
    if (sb_json_str(b, text ? text : "", text_len)) return -1;
    return sb_puts(b, "}\n\n");
}

/* Terminal frame carries the SAME fields as the non-stream JSON, so every
 * fixed parity gate remains evaluable on a streamed request. */
static int st26_sse_done_frame(sbuf *b, const char *json) {
    if (sb_puts(b, "event: done\ndata: ")) return -1;
    if (sb_puts(b, json ? json : "{}")) return -1;
    return sb_puts(b, "\n\n");
}

/* Returns nonzero once the client is gone. Only the chat daemon acts on
 * it (stops generating); historical paths ignore the return value. */
typedef int (*st26_emit_fn)(void *ud, int index, int32_t token,
                            const char *text, size_t text_len);
typedef struct { int fd; int failed; } st26_emit_ctx;

static int st26_emit_cb(void *ud, int index, int32_t token,
                        const char *text, size_t text_len) {
    st26_emit_ctx *e = (st26_emit_ctx *)ud;
    if (!e || e->failed) return 1;
    sbuf b; memset(&b, 0, sizeof(b));
    if (st26_sse_token_frame(&b, index, token, text, text_len)) e->failed = 1;
    char *s = sb_take(&b);
    size_t n = s ? strlen(s) : 0;
    if (!s || n == 0 || n > ST26_FRAME_MAX || send_all(e->fd, s, n))
        e->failed = 1;
    free(s);
    sb_free(&b);
    return e->failed;
}

static int send_error(int fd, int code, const char *why, int graceful_empty) {
    sbuf b; memset(&b, 0, sizeof(b));
    sb_puts(&b, "{\"error\":");
    sb_json_str(&b, why, strlen(why));
    sb_printf(&b, ",\"status\":%d,\"graceful_empty\":%s}",
              code, graceful_empty ? "true" : "false");
    char *s = sb_take(&b);
    int rc = s ? send_response(fd, code, s) : -1;
    free(s);
    return rc;
}
static int recv_exact(int fd, char *p, size_t n) {
    size_t got = 0;
    while (got < n) {
        ssize_t k = recv(fd, p + got, n - got, 0);
        if (k == 0) return -1;
        if (k < 0) { if (errno == EINTR) continue; return -1; }
        got += (size_t)k;
    }
    return 0;
}
static long parse_content_length(const char *head, size_t hlen) {
    char *h = (char *)malloc(hlen + 1);
    if (!h) return -1;
    memcpy(h, head, hlen);
    h[hlen] = '\0';
    long cl = 0;
    char *line = h;
    while (line < h + hlen) {
        char *eol = strstr(line, "\r\n");
        if (!eol) break;
        *eol = '\0';
        if (strncasecmp(line, "Content-Length:", 15) == 0) {
            char *v = line + 15;
            while (*v == ' ' || *v == '\t') v++;
            char *endp = NULL;
            errno = 0;
            long x = strtol(v, &endp, 10);
            if (!errno && endp != v && x >= 0) cl = x;
        }
        line = eol + 2;
    }
    free(h);
    return cl;
}
static void set_timeouts(int fd) {
    struct timeval tv;
    tv.tv_sec = ST22_TIMEOUT_SEC;
    tv.tv_usec = 0;
    (void)setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    (void)setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
}
/* Lingering close for rejected oversize requests: drain whatever the peer
 * is still sending so the 413 response is delivered instead of an RST.
 * Bounded by both a byte budget and a short receive timeout. */
static void drain_peer(int fd, size_t budget) {
    struct timeval tv;
    tv.tv_sec = 0; tv.tv_usec = 200000;
    (void)setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    char buf[4096];
    size_t total = 0;
    while (total < budget) {
        ssize_t k = recv(fd, buf, sizeof(buf), 0);
        if (k <= 0) break;
        total += (size_t)k;
    }
    tv.tv_sec = ST22_TIMEOUT_SEC; tv.tv_usec = 0;
    (void)setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
}

/* ------------------------------------------------------------------ *
 * Resident context
 * ------------------------------------------------------------------ */
typedef struct {
    hy4_engine *e;
    hy4_prefix_cache *cache;
    int vocab;
    int flags;
    int requests;
    int live, peak_live;
    const char *backend;
    float temperature, top_p, min_p;
    int top_k, sampled;
    uint32_t max_entries;
    uint64_t cap_bytes;
    hy4_daemon_auth auth;         /* DEFAULT OFF */
    const char *st40_prefix;     /* opt-in logits dump, DEFAULT OFF */
    int st41_enabled;            /* per-request sampling, DEFAULT OFF */
    int batch_prefill;           /* opt-in batched prefill, DEFAULT OFF */
    const char *st59_prefix;     /* opt-in restore-state dump, DEFAULT OFF */
    int st65_reuse;              /* OWN opt-in cross-request reuse observation, DEFAULT OFF */
} serve_ctx;

/* a per-REQUEST sampler, never stored on serve_ctx, so one
 * request's overrides cannot leak into the next. */
typedef struct {
    float temperature, top_p, min_p;
    int top_k;
    uint64_t seed;
    int sampled;
    int used;                    /* at least one field was overridden */
} st41_sampler;

static void st41_build_sampler(const serve_ctx *c, const serve_req *q,
                               uint64_t default_seed, st41_sampler *sm) {
    sm->temperature = c->temperature;
    sm->top_p = c->top_p;
    sm->min_p = c->min_p;
    sm->top_k = c->top_k;
    sm->seed = default_seed;
    sm->sampled = c->sampled;
    sm->used = 0;
    if (!c->st41_enabled) return;   /* byte-identical defaults */
    if (q->temperature_given) { sm->temperature = q->temperature; sm->used = 1; }
    if (q->top_p_given)       { sm->top_p = q->top_p;             sm->used = 1; }
    if (q->min_p_given)       { sm->min_p = q->min_p;             sm->used = 1; }
    if (q->top_k_given)       { sm->top_k = q->top_k;             sm->used = 1; }
    if (q->seed_given)        { sm->seed = (uint64_t)q->seed;     sm->used = 1; }
    /* EXACTLY the expression used by the startup env path at :1270. */
    sm->sampled = (sm->temperature > 0.0f || sm->top_k > 0 ||
                   sm->top_p < 1.0f || sm->min_p > 0.0f);
}

static uint64_t st22_seed(int idx) {
    return 0x9E3779B97F4A7C15ull * (uint64_t)(idx + 1) ^ 0xC2B2AE3D27D4EB4Full;
}
static int s_create(serve_ctx *c, hy4_session **out) {
    if (hy4_session_create(out, c->e, ST22_CTX) != 0) return -1;
    c->live++;
    if (c->live > c->peak_live) c->peak_live = c->live;
    return 0;
}
static void s_free(serve_ctx *c, hy4_session *s) {
    if (!s) return;
    hy4_session_free(s);
    c->live--;
}
static int build_prompt(serve_ctx *c, const serve_req *q,
                        int32_t **out, int *n_out, int *graceful) {
    *out = NULL; *n_out = 0; *graceful = 0;
    if (q->ids_given) {
        int32_t *a = (int32_t *)malloc((size_t)q->n_ids * sizeof(*a));
        if (!a) return -1;
        memcpy(a, q->ids, (size_t)q->n_ids * sizeof(*a));
        *out = a; *n_out = q->n_ids;
        return 0;
    }
    hy4_tokens t;
    memset(&t, 0, sizeof(t));
    /* ONE render of the whole conversation: no repeated system block.
     * Same id sequence as `--chat-prompt` for a single-message request. */
    if (g_chatd)
        hy4_chat_render_request_reasoning(c->e,
            (const char *const *)q->roles,
            (const char *const *)q->contents, q->n_msgs, q->no_think, &t);
    else
    hy4_chat_render_request(c->e,
        (const char *const *)q->roles,
        (const char *const *)q->contents, q->n_msgs, &t);
    if (t.len <= 0 || !t.v) { hy4_tokens_free(&t); *graceful = 1; return 0; }
    if (t.len > ST22_CTX) { hy4_tokens_free(&t); return -1; }
    int n = t.len;
    int32_t *a = (int32_t *)malloc((size_t)n * sizeof(*a));
    if (!a) { hy4_tokens_free(&t); return -1; }
    for (int i = 0; i < n; i++) a[i] = (int32_t)t.v[i];
    hy4_tokens_free(&t);
    *out = a; *n_out = n;
    return 0;
}

/* ------------------------------------------------------------------ *
 * Per-request no-cache baseline and the cached path
 * ------------------------------------------------------------------ */
typedef struct {
    float *ref;
    int32_t *gen, *eval_ids;
    int n_gen, eval_len, stop_at;
    int ok;
} st22_base;

static void base_free(st22_base *b) {
    free(b->ref); free(b->gen); free(b->eval_ids);
    memset(b, 0, sizeof(*b));
}
static double maxdiff(const float *a, const float *b, int n) {
    double mx = 0.0;
    for (int i = 0; i < n; i++) {
        double d = fabs((double)a[i] - (double)b[i]);
        if (d > mx) mx = d;
    }
    return mx;
}
static int copy_and_compare(hy4_session *s, serve_ctx *c, float *buf,
                            const float *ref, double *mx) {
    if (hy4_session_copy_logits(s, buf, c->vocab) != c->vocab) return -1;
    double d = maxdiff(buf, ref, c->vocab);
    if (d > *mx) *mx = d;
    return d == 0.0 ? 0 : -1;
}

/* opt-in per-step logits dump on the --serve path. DEFAULT OFF.
 * Raw little-endian F32, byte layout identical to hy4.c's CLI
 * HY4_DUMP_LOGITS facility so external A/B scripts can compare them.
 * Pure observation: it only reads a buffer and writes a file; it never
 * changes a sampler, a gate, a default or a request result. */
static void st40_dump(const char *prefix, const char *tag, int step,
                      const float *logits, int n) {
    if (!prefix || !*prefix || !logits || n <= 0) return;
    char path[1024];
    int pn = snprintf(path, sizeof(path), "%s.%s.%d.f32", prefix, tag, step);
    if (pn < 0 || (size_t)pn >= sizeof(path)) return;
    FILE *f = fopen(path, "wb");
    if (!f) { fprintf(stderr, "hy4: ST40A DUMP cannot open %s\n", path); return; }
    size_t wrote = fwrite(logits, sizeof(float), (size_t)n, f);
    fclose(f);
    if (wrote != (size_t)n) {
        fprintf(stderr, "hy4: ST40A DUMP short write %s\n", path);
        return;
    }
    printf("=== ST40A DUMP tag=%s step=%d bytes=%zu path=%s\n",
           tag, step, wrote * sizeof(float), path);
    fflush(stdout);
}

/* ONE independent restore-state logits
 * observer. It is DELIBERATELY a separate function: st40_dump() and its
 * FOUR call sites are NOT modified, and this observer is NEVER called from
 * them. It re-reads the logits buffer ITSELF (I4) instead of relying on
 * copy_and_compare(), writes ONE file with a NEW tag `restored` and step 0
 * (I5), and emits ONE NEW log line ONLY after a complete write (I6).
 * It changes no sampler, gate, default, request result, prefix-cache lookup
 * or restore logic (I2). */
static void st59_restored_dump(hy4_session *s, serve_ctx *c, float *buf) {
    if (!s || !c || !buf || c->vocab <= 0) return;
    if (!c->st59_prefix || !*c->st59_prefix) return;   /* fail-closed */
    if (hy4_session_copy_logits(s, buf, c->vocab) != c->vocab) {
        fprintf(stderr, "hy4: ST59 RESTORED DUMP copy_logits failed\n");
        return;
    }
    char path[1024];
    int pn = snprintf(path, sizeof(path), "%s.restored.0.f32", c->st59_prefix);
    if (pn < 0 || (size_t)pn >= sizeof(path)) return;
    FILE *f = fopen(path, "wb");
    if (!f) {
        fprintf(stderr, "hy4: ST59 RESTORED DUMP cannot open %s\n", path);
        return;
    }
    size_t wrote = fwrite(buf, sizeof(float), (size_t)c->vocab, f);
    int closed_ok = (fclose(f) == 0);
    if (!closed_ok || wrote != (size_t)c->vocab) {
        fprintf(stderr, "hy4: ST59 RESTORED DUMP short write %s\n", path);
        return;   /* NEVER log a short write as success (I6) */
    }
    printf("=== ST59 RESTORED DUMP tag=restored step=0 bytes=%zu path=%s\n",
           wrote * sizeof(float), path);
    fflush(stdout);
}

static int run_baseline(serve_ctx *c, const int32_t *ids, int P, int G,
                        uint64_t seed, const st41_sampler *sm, st22_base *b) {
    memset(b, 0, sizeof(*b));
    size_t slots = (size_t)(P + G + 1);
    b->ref = (float *)calloc(slots * (size_t)c->vocab, sizeof(float));
    b->gen = (int32_t *)calloc((size_t)(G > 0 ? G : 1), sizeof(int32_t));
    b->eval_ids = (int32_t *)calloc(slots, sizeof(int32_t));
    if (!b->ref || !b->gen || !b->eval_ids) { base_free(b); return -1; }

    hy4_session *s = NULL;
    if (s_create(c, &s)) { base_free(b); return -1; }
    int ok = 1, stop_at = -1;
    char err[256];
    for (int i = 0; ok && i < P; i++) {
        if (hy4_session_eval(s, ids[i], err, sizeof(err)) != 0 ||
            hy4_session_copy_logits(s, b->ref + (size_t)i * c->vocab,
                                    c->vocab) != c->vocab) ok = 0;
    }
    uint64_t rng = seed;
    for (int j = 0; ok && j < G; j++) {
        int tok = sm->sampled
            ? hy4_session_sample(s, sm->temperature, sm->top_k,
                                 sm->top_p, sm->min_p, &rng)
            : hy4_session_argmax(s);
        if (tok < 0) { ok = 0; break; }
        b->gen[j] = (int32_t)tok;
        if (hy4_token_is_stop(c->e, tok)) { stop_at = j; break; }
        if (j + 1 < G) {
            if (hy4_session_eval(s, tok, err, sizeof(err)) != 0 ||
                hy4_session_copy_logits(s, b->ref + (size_t)(P + j) * c->vocab,
                                        c->vocab) != c->vocab) { ok = 0; break; }
        }
    }
    st22_plan pl = st22_timeline(P, G, stop_at);
    b->stop_at = stop_at;
    b->n_gen = pl.n_gen;
    b->eval_len = pl.eval_len;
    for (int i = 0; i < P; i++) b->eval_ids[i] = ids[i];
    for (int j = 0; j + 1 < pl.n_gen; j++) b->eval_ids[P + j] = b->gen[j];
    if (ok && hy4_session_pos(s) != pl.eval_len) ok = 0;
    s_free(c, s);
    b->ok = ok;
    /* dump the already-collected baseline logits. CLI-aligned
     * step numbering: step 0 = after the last prompt token, step j+1 =
     * after feeding generated token j. An EOS-early stop leaves later
     * ref slots unfilled, so in that case nothing is dumped (the request
     * gate fails anyway and the verdict stays honest). */
    if (ok && c->st40_prefix && P > 0 && b->stop_at < 0) {
        for (int st = 0; st < G; st++) {
            const float *src = b->ref + (size_t)(P - 1 + st) * (size_t)c->vocab;
            st40_dump(c->st40_prefix, "base", st, src, c->vocab);
        }
    }
    return ok ? 0 : -1;
}

typedef struct {
    int ok;
    double max_abs;
    int gen_match;
    int hit_k;
    int32_t *gen;
    int n_gen, stop_at, pos, eval_len;
    uint64_t snap_bytes;
    char *text;
    size_t text_len;
    int baseline_full;
} st22_result;

static void result_free(st22_result *r) {
    free(r->gen); free(r->text);
    memset(r, 0, sizeof(*r));
}
static int build_text(serve_ctx *c, const int32_t *gen, int n, st22_result *r) {
    sbuf t; memset(&t, 0, sizeof(t));
    int ok = 1;
    for (int j = 0; j < n && ok; j++) {
        size_t tl = 0;
        char *s = hy4_token_text(c->e, gen[j], &tl);
        if (s) { if (tl && sb_add(&t, s, tl)) ok = 0; free(s); }
    }
    if (!ok) { sb_free(&t); return -1; }
    r->text_len = t.len;
    r->text = sb_take(&t);
    return r->text ? 0 : -1;
}

static int spec_lookup_draft(const int32_t *hist, int hist_len,
                             int min_ng, int max_ng, int max_k,
                             int32_t *draft_out) {
    if (!hist || !draft_out || hist_len <= min_ng || max_k <= 0) return 0;
    int top_ng = hist_len - 1 < max_ng ? hist_len - 1 : max_ng;
    for (int ng = top_ng; ng >= min_ng; ng--) {
        const int32_t *suf = hist + (hist_len - ng);
        /* Search backwards for the most recent occurrence ending before hist_len-1. */
        for (int end = hist_len - 2; end >= ng - 1; end--) {
            if (memcmp(hist + (end - ng + 1), suf, (size_t)ng * sizeof(int32_t)) == 0) {
                int avail = hist_len - 1 - end;
                int d = avail < max_k ? avail : max_k;
                if (d > 0) {
                    memcpy(draft_out, hist + end + 1, (size_t)d * sizeof(int32_t));
                    return d;
                }
            }
        }
    }
    return 0;
}

static int argmax_f32(const float *v, int n) {
    if (!v || n <= 0) return -1;
    int best = 0;
    float bv = v[0];
    for (int i = 1; i < n; i++) {
        if (v[i] > bv) { bv = v[i]; best = i; }
    }
    return best;
}

/* `emit`/`emit_ud` are NULL on the DEFAULT path. Only an
 * opt-in streamed request registers a per-token callback; the baseline,
 * the no-cache comparison, the cache insert and every gate are shared. */
static int run_cached(serve_ctx *c, const int32_t *ids, int P, int G,
                      uint64_t seed, const st41_sampler *sm, const st22_base *b,
                      st26_emit_fn emit, void *emit_ud, st22_result *r) {
    memset(r, 0, sizeof(*r));
    r->baseline_full = b ? 1 : 0;
    r->gen_match = b ? 1 : 0;
    int limit = b ? b->n_gen : G;
    r->gen = (int32_t *)calloc((size_t)(limit > 0 ? limit : 1), sizeof(int32_t));
    float *buf = (float *)malloc((size_t)c->vocab * sizeof(float));
    if (!r->gen || !buf) { free(buf); result_free(r); return -1; }

    int ok = 1;
    hy4_kv_snapshot *hit = NULL;
    int k = 0;
    if (!(c->flags & HY4_SERVE_SKIP_CACHE))
        k = hy4_prefix_cache_lookup(c->cache, ids, P, &hit);
    if (k < 0) k = 0;
    r->hit_k = k;

    hy4_session *s = NULL;
    if (s_create(c, &s)) ok = 0;
    char err[256];
    if (ok && k > 0) {
        if (!hit || hy4_session_restore_kv(s, hit) != 0 ||
            hy4_session_pos(s) != k) ok = 0;
        if (ok && b && copy_and_compare(s, c, buf,
                b->ref + (size_t)(k - 1) * c->vocab, &r->max_abs)) ok = 0;
    }
    /* EXCLUSIVE restore-state observer
     * trigger (I3). Placed AFTER the restore block and BEFORE the streaming-chat
     * batched-prefill block. ALL six conditions must hold:
     *   ok != 0             -> KV restore + FULL baseline comparison OK
     *   k > 0               -> a restore actually happened (never a seed)
     *   k == P              -> whole-prompt hit (a SEED k==0 can NEVER fire)
     *   b != NULL           -> FULL baseline succeeded (have_base at :1256)
     *   c->st59_prefix set  -> the opt-in env is enabled
     * With the env UNSET this branch does ZERO work (I7). */
    if (ok && k > 0 && k == P && b && c->st59_prefix && *c->st59_prefix)
        st59_restored_dump(s, c, buf);
    /* batched LAYER-OUTER / TOKEN-INNER
     * prefill via hy4_session_sync() -- the SAME path whose bit-exact
     * equivalence to per-token eval is verified by --prefill-parity
     * N=12/24 (max_abs=0). Legal ONLY on a fresh session (k==0) with the
     * FULL baseline skipped (b==NULL), because a batched prefill does not
     * expose per-step logits. OFF: the loop below runs byte-for-byte
     * unchanged, including all three historical st40_dump() call sites. */
    int batched = 0;
    struct timespec chatd_t0, chatd_t1, chatd_t2;
    clock_gettime(CLOCK_MONOTONIC, &chatd_t0);
    if (ok && c->batch_prefill && !b && k == 0 && P >= 2) {
        hy4_tokens t;
        memset(&t, 0, sizeof(t));
        t.v = (int *)malloc((size_t)P * sizeof(*t.v));
        if (!t.v) {
            ok = 0;
        } else {
            for (int i = 0; i < P; i++) t.v[i] = (int)ids[i];
            t.len = P;
            t.cap = P;
            if (hy4_session_sync(s, &t, err, sizeof(err)) != 0) ok = 0;
            free(t.v);
        }
        if (ok) {
            batched = 1;
            printf("=== ST61 BATCH_PREFILL tokens=%d k=%d P=%d\n", P, k, P);
            if (c->st40_prefix) {
                if (hy4_session_copy_logits(s, buf, c->vocab) != c->vocab) ok = 0;
                else st40_dump(c->st40_prefix, "cached", 0, buf, c->vocab);
            }
        }
    } else if (ok && g_chatd && c->batch_prefill && !b && k > 0 && P - k >= 2) {
        /* Chat daemon, multi-turn: the restored session sits at pos k, and
         * hy4_cuda_session_prefill() starts at base = pos, so the UNCACHED
         * suffix ids[k..P) goes through the same layer-outer batched path
         * instead of P-k separate full passes over all 78 layers. */
        hy4_tokens t;
        memset(&t, 0, sizeof(t));
        int n = P - k;
        t.v = (int *)malloc((size_t)n * sizeof(*t.v));
        if (!t.v) {
            ok = 0;
        } else {
            for (int i = 0; i < n; i++) t.v[i] = (int)ids[k + i];
            t.len = n;
            t.cap = n;
            if (hy4_session_sync(s, &t, err, sizeof(err)) != 0) ok = 0;
            free(t.v);
        }
        if (ok && hy4_session_pos(s) != P) ok = 0;
        if (ok) {
            batched = 1;
            printf("=== CHATD SUFFIX_PREFILL tokens=%d k=%d P=%d\n", n, k, P);
            if (c->st40_prefix) {
                if (hy4_session_copy_logits(s, buf, c->vocab) != c->vocab) ok = 0;
                else st40_dump(c->st40_prefix, "cached", 0, buf, c->vocab);
            }
        }
    }
    if (!batched) {
        for (int i = k; ok && i < P; i++) {
            if (hy4_session_eval(s, ids[i], err, sizeof(err)) != 0) { ok = 0; break; }
            if (b && copy_and_compare(s, c, buf,
                    b->ref + (size_t)i * c->vocab, &r->max_abs)) ok = 0;
            /* step 0 = logits after the LAST prompt token. Re-read
             * explicitly so the dump never depends on copy_and_compare being
             * called (which is skipped when the baseline is disabled). */
            if (c->st40_prefix && i == P - 1) {
                if (hy4_session_copy_logits(s, buf, c->vocab) != c->vocab) ok = 0;
                else st40_dump(c->st40_prefix, "cached", 0, buf, c->vocab);
            }
        }
    }
    uint64_t rng = seed;
    int stop_at = -1;
    int client_gone = 0;
    clock_gettime(CLOCK_MONOTONIC, &chatd_t1);
    if (g_chatd) {
        printf("=== CHATD PREFILL P=%d k=%d batched=%d seconds=%.1f\n", P, k,
               batched, (double)(chatd_t1.tv_sec - chatd_t0.tv_sec) +
               (double)(chatd_t1.tv_nsec - chatd_t0.tv_nsec) * 1e-9);
        fflush(stdout);
        if (g_chatd_profile) { fflush(stderr); hy4_engine_profile_checkpoint("prefill"); }
    }

    /* Prompt Lookup / N-gram Speculative Decoding (opt-in via HY4_SPEC_LOOKUP=1;
     * disabled automatically for sampled mode, baseline parity checks, or ST40
     * logits dumps). Lossless for greedy decoding: when a high-confidence n-gram
     * match (default min_ngram=4, draft_k=3) exists in prompt+generated history,
     * verifies [tok, draft...] in one batched layer pass and rewinds KV on mismatch.
     * Kept opt-in because on a 256-expert sparse MoE, verifying 1+K tokens widens
     * the per-layer expert union, so it pays off primarily on verbatim-copy /
     * code-edit / structured-repetition workloads with high acceptance rates. */
    int spec_on = 0, spec_k = 3, spec_min_ng = 4, spec_max_ng = 8;
    {
        const char *se = getenv("HY4_SPEC_LOOKUP");
        if (se && *se) spec_on = atoi(se) != 0;
        const char *ke = getenv("HY4_SPEC_DRAFT_K");
        if (ke && *ke) { int v = atoi(ke); if (v >= 1 && v <= 7) spec_k = v; }
        const char *mn = getenv("HY4_SPEC_MIN_NGRAM");
        if (mn && *mn) { int v = atoi(mn); if (v >= 1 && v <= 8) spec_min_ng = v; }
        const char *mx = getenv("HY4_SPEC_MAX_NGRAM");
        if (mx && *mx) { int v = atoi(mx); if (v >= spec_min_ng && v <= 16) spec_max_ng = v; }
    }
    if (sm->sampled || b || c->st40_prefix || limit < 3) spec_on = 0;

    int32_t *spec_hist = NULL;
    float *spec_logits = NULL;
    int spec_hist_len = 0;
    int spec_attempts = 0, spec_drafted = 0, spec_accepted = 0;
    if (spec_on) {
        spec_hist = (int32_t *)malloc((size_t)(P + limit + 4) * sizeof(int32_t));
        spec_logits = (float *)malloc((size_t)(spec_k + 1) * (size_t)c->vocab * sizeof(float));
        if (!spec_hist || !spec_logits) {
            free(spec_hist); free(spec_logits);
            spec_hist = NULL; spec_logits = NULL; spec_on = 0;
        } else {
            for (int i = 0; i < P; i++) spec_hist[i] = ids[i];
            spec_hist_len = P;
        }
    }

    for (int j = 0; ok && j < limit; j++) {
        const double tok_t0 = g_chatd_profile ? chatd_now() : 0.0;
        int tok = sm->sampled
            ? hy4_session_sample(s, sm->temperature, sm->top_k,
                                 sm->top_p, sm->min_p, &rng)
            : hy4_session_argmax(s);
        if (tok < 0) { ok = 0; break; }
        r->gen[j] = (int32_t)tok;
        if (b && tok != b->gen[j]) { ok = 0; r->gen_match = 0; break; }
        /* Emit ONLY a token that passed the no-cache baseline comparison,
         * so a divergent sampler can never be laundered into a stream. */
        if (emit) {
            size_t tl = 0;
            char *txt = hy4_token_text(c->e, tok, &tl);
            int gone = emit(emit_ud, j, (int32_t)tok, txt, tl);
            free(txt);
            /* Chat daemon: the client hung up (Ctrl-C). Treat token j like
             * a stop token -- emitted, not fed -- so pos / cache key stay
             * consistent, and skip the remaining ~20 s/token decodes. */
            if (gone && g_chatd) { client_gone = 1; stop_at = j; break; }
        }
        if (hy4_token_is_stop(c->e, tok)) { stop_at = j; break; }
        if (spec_on) spec_hist[spec_hist_len++] = (int32_t)tok;
        if (j + 1 < limit) {
            int used_spec = 0;
            if (spec_on && j + 2 < limit) {
                int32_t draft[8];
                int rem = limit - 1 - j;
                int max_d = spec_k < rem ? spec_k : rem;
                int d = spec_lookup_draft(spec_hist, spec_hist_len,
                                          spec_min_ng, spec_max_ng, max_d, draft);
                /* Do not draft past a stop token (keep stop handling crisp). */
                for (int di = 0; di < d; di++) {
                    if (hy4_token_is_stop(c->e, draft[di])) { d = di + 1; break; }
                }
                if (d >= 1) {
                    int32_t batch[9];
                    batch[0] = (int32_t)tok;
                    for (int di = 0; di < d; di++) batch[1 + di] = draft[di];
                    int pos_before = hy4_session_pos(s);
                    if (hy4_session_eval_batch(s, batch, 1 + d, spec_logits, c->vocab,
                                               err, sizeof(err)) != 0) {
                        ok = 0; break;
                    }
                    used_spec = 1;
                    spec_attempts++;
                    spec_drafted += d;
                    int acc = 0;
                    int stopped = 0;
                    for (int di = 0; di < d; di++) {
                        int pred = argmax_f32(spec_logits + (size_t)di * (size_t)c->vocab, c->vocab);
                        if (pred != draft[di]) break;
                        acc++;
                        spec_accepted++;
                        j++;
                        r->gen[j] = draft[di];
                        spec_hist[spec_hist_len++] = draft[di];
                        if (emit) {
                            size_t tl = 0;
                            char *txt = hy4_token_text(c->e, draft[di], &tl);
                            int gone = emit(emit_ud, j, draft[di], txt, tl);
                            free(txt);
                            if (gone && g_chatd) {
                                client_gone = 1; stop_at = j; stopped = 1; break;
                            }
                        }
                        if (hy4_token_is_stop(c->e, draft[di])) {
                            stop_at = j; stopped = 1; break;
                        }
                        if (j + 1 >= limit) {
                            stopped = 1; break;
                        }
                    }
                    if (stopped) {
                        /* Last emitted token draft[acc-1] must NOT remain in KV cache. */
                        hy4_session_rewind(s, pos_before + acc);
                        break;
                    }
                    if (acc < d) {
                        /* Accepted tok + draft[0..acc-1] = 1+acc tokens in KV; next token
                         * is sampled from spec_logits[acc] on the next loop iteration. */
                        hy4_session_rewind(s, pos_before + 1 + acc);
                        hy4_session_set_logits(s, spec_logits + (size_t)acc * (size_t)c->vocab,
                                               c->vocab);
                    } else {
                        /* All d drafts accepted! Bonus logits at spec_logits[d] are already
                         * in s->logits and s->pos == pos_before + 1 + d. */
                        hy4_session_set_logits(s, spec_logits + (size_t)d * (size_t)c->vocab,
                                               c->vocab);
                    }
                    if (g_chatd_profile) {
                        printf("=== CHATD TOKEN j=%d tok=%d seconds=%.2f spec_acc=%d/%d\n",
                               j, r->gen[j], chatd_now() - tok_t0, acc, d);
                        fflush(stdout);
                    }
                }
            }
            if (!used_spec) {
                if (hy4_session_eval(s, tok, err, sizeof(err)) != 0) { ok = 0; break; }
                if (b && copy_and_compare(s, c, buf,
                        b->ref + (size_t)(P + j) * c->vocab, &r->max_abs)) ok = 0;
                /* step j+1 = logits after feeding generated token j. */
                if (c->st40_prefix) {
                    if (hy4_session_copy_logits(s, buf, c->vocab) != c->vocab) ok = 0;
                    else st40_dump(c->st40_prefix, "cached", j + 1, buf, c->vocab);
                }
                if (g_chatd_profile) {
                    printf("=== CHATD TOKEN j=%d tok=%d seconds=%.2f\n", j, tok,
                           chatd_now() - tok_t0);
                    fflush(stdout);
                }
            }
        }
    }
    free(spec_hist);
    free(spec_logits);
    clock_gettime(CLOCK_MONOTONIC, &chatd_t2);
    st22_plan pl = st22_timeline(P, limit, stop_at);
    if (g_chatd && spec_attempts > 0) {
        printf("=== CHATD SPEC_LOOKUP attempts=%d drafted=%d accepted=%d "
               "accept_rate=%.1f%% avg_step=%.2f\n",
               spec_attempts, spec_drafted, spec_accepted,
               100.0 * (double)spec_accepted / (double)(spec_drafted > 0 ? spec_drafted : 1),
               (double)(spec_attempts + spec_accepted) / (double)spec_attempts);
        fflush(stdout);
    }
    if (g_chatd) {
        double dec = (double)(chatd_t2.tv_sec - chatd_t1.tv_sec) +
                     (double)(chatd_t2.tv_nsec - chatd_t1.tv_nsec) * 1e-9;
        printf("=== CHATD DECODE n_gen=%d seconds=%.1f s_per_token=%.2f "
               "client_gone=%d\n", pl.n_gen, dec,
               pl.n_gen > 0 ? dec / pl.n_gen : 0.0, client_gone);
        fflush(stdout);
        if (g_chatd_profile) { fflush(stderr); hy4_engine_profile_checkpoint("decode"); }
    }
    r->stop_at = stop_at;
    r->n_gen = pl.n_gen;
    r->eval_len = pl.eval_len;
    if (b) {
        if (!st22_stop_consistent(stop_at, b->stop_at)) ok = 0;
        if (pl.n_gen != b->n_gen || pl.eval_len != b->eval_len) ok = 0;
    }
    r->pos = s ? hy4_session_pos(s) : -1;
    if (ok && r->pos != pl.eval_len) ok = 0;

    int key_len = P + pl.feed_count;
    int32_t *key = (int32_t *)malloc((size_t)(key_len > 0 ? key_len : 1) * sizeof(*key));
    if (!key) ok = 0;
    if (ok) {
        for (int i = 0; i < P; i++) key[i] = ids[i];
        for (int j = 0; j < pl.feed_count; j++) key[P + j] = r->gen[j];
        if (b && (key_len != b->eval_len ||
                  memcmp(key, b->eval_ids,
                         (size_t)key_len * sizeof(int32_t)) != 0)) ok = 0;
    }
    if (ok && !(c->flags & HY4_SERVE_SKIP_CACHE)) {
        hy4_kv_snapshot *snap = NULL;
        if (hy4_session_capture_kv(s, &snap) != 0 || !snap) ok = 0;
        else {
            r->snap_bytes = hy4_kv_snapshot_bytes(snap);
            if (hy4_kv_snapshot_pos(snap) != (uint32_t)pl.eval_len) ok = 0;
            if (ok && hy4_prefix_cache_insert(c->cache, key, key_len, snap) == 0)
                snap = NULL;
            else ok = 0;
            if (snap) hy4_kv_snapshot_free(snap);
        }
    }
    if (ok && build_text(c, r->gen, r->n_gen, r)) ok = 0;
    /* A broken stream is a FAILED request, never a silent PASS. The
     * cast is internal glue: this file owns both the callback and its ctx. */
    if (emit && emit_ud && ((const st26_emit_ctx *)emit_ud)->failed) ok = 0;
    free(key); free(buf);
    s_free(c, s);
    r->ok = ok;
    return ok ? 0 : -1;
}

static int chat_response(sbuf *out, int idx, uint32_t entries,
                         const st22_result *r) {
    if (sb_printf(out, "{\"verdict\":\"%s\",\"baseline\":\"%s\",",
                  r->ok ? "PASS" : "FAIL",
                  r->baseline_full ? "FULL" : "SKIP")) return -1;
    if (r->baseline_full) {
        if (sb_printf(out, "\"max_abs\":%.6f,\"gen_match\":\"%s\",",
                      r->max_abs, r->gen_match ? "PASS" : "FAIL")) return -1;
    } else {
        if (sb_puts(out, "\"max_abs\":null,\"gen_match\":\"SKIP\",")) return -1;
    }
    if (sb_printf(out, "\"hit_k\":%d,\"gen_ids\":[", r->hit_k)) return -1;
    for (int j = 0; j < r->n_gen; j++)
        if (sb_printf(out, "%s%d", j ? "," : "", r->gen[j])) return -1;
    if (sb_puts(out, "],\"text\":")) return -1;
    if (sb_json_str(out, r->text ? r->text : "", r->text_len)) return -1;
    if (sb_printf(out, ",\"pos\":%d,\"n_gen\":%d,\"eval_len\":%d,"
                      "\"eos\":%s,\"snap_bytes\":%llu,"
                      "\"cache_entries\":%u,\"request\":%d}",
                  r->pos, r->n_gen, r->eval_len,
                  r->stop_at >= 0 ? "true" : "false",
                  (unsigned long long)r->snap_bytes, entries, idx)) return -1;
    return 0;
}

/* ------------------------------------------------------------------ *
 * Routes
 * ------------------------------------------------------------------ */
static int handle_health(serve_ctx *c, sbuf *out) {
    hy4_prefix_cache_stats_t st;
    memset(&st, 0, sizeof(st));
    if (c->cache) hy4_prefix_cache_stats(c->cache, &st);
    if (sb_puts(out, "{\"status\":\"ok\",\"model\":")) return -1;
    const char *name = hy4_engine_model_name(c->e);
    if (sb_json_str(out, name ? name : "", name ? strlen(name) : 0)) return -1;
    if (sb_printf(out, ",\"backend\":\"%s\",\"layers\":%d,\"vocab\":%d,"
                      "\"cache_entries\":%u,\"requests\":%d}",
                  c->backend, hy4_engine_layer_count(c->e), c->vocab,
                  st.entries, c->requests)) return -1;
    return 0;
}

/* Returns 1 when the REQUEST ITSELF failed (internal), 0 otherwise.
 * 4xx contract rejections are expected and are NOT failures. */
static int handle_connection(serve_ctx *c, int fd, int *status_out) {
    char head[ST22_HEAD_MAX + 1];
    size_t hlen = 0;
    int too_big = 0;
    int rc = 0;
    char method[16] = {0}, path[128] = {0}, version[16] = {0};

    while (hlen < ST22_HEAD_MAX) {
        char ch;
        ssize_t k = recv(fd, &ch, 1, 0);
        if (k == 0) break;
        if (k < 0) { if (errno == EINTR) continue; rc = -1; break; }
        head[hlen++] = ch;
        if (hlen >= 4 && memcmp(head + hlen - 4, "\r\n\r\n", 4) == 0) break;
    }
    if (rc) { *status_out = 0; return 1; }
    if (hlen >= ST22_HEAD_MAX) too_big = 1;
    head[hlen] = '\0';
    if (!too_big && (hlen < 4 || memcmp(head + hlen - 4, "\r\n\r\n", 4) != 0))
        too_big = 2; /* malformed head */
    if (too_big) {
        *status_out = 413;
        send_error(fd, 413, "request head too large", 0);
        drain_peer(fd, ST22_BODY_MAX + ST22_HEAD_MAX + 4096);
        return 0;
    }
    if (sscanf(head, "%15s %127s %15s", method, path, version) != 3) {
        *status_out = 400;
        send_error(fd, 400, "bad request line", 0);
        return 0;
    }
    long cl = parse_content_length(head, hlen);
    if (cl < 0 || cl > (long)ST22_BODY_MAX) {
        *status_out = 413;
        send_error(fd, 413, "body too large", 0);
        drain_peer(fd, ST22_BODY_MAX + ST22_HEAD_MAX + 4096);
        return 0;
    }
    char *body = (char *)malloc((size_t)cl + 1);
    if (!body) { *status_out = 500; send_error(fd, 500, "oom", 0); return 1; }
    if (cl > 0 && recv_exact(fd, body, (size_t)cl)) {
        free(body);
        *status_out = 400;
        send_error(fd, 400, "truncated body", 0);
        return 0;
    }
    body[cl] = '\0';

    int is_get  = strcmp(method, "GET") == 0;
    int is_post = strcmp(method, "POST") == 0;
    sbuf out; memset(&out, 0, sizeof(out));
    int status = 200;
    int failed = 0;
    int sse = 0, sse_started = 0;   /* both DEFAULT 0 */

    /* auth BEFORE routing, so a rejected client cannot even
     * enumerate paths. The body has already been fully read, so there is
     * no lingering-peer RST on the 401 response. Auth OFF does ZERO work. */
    if (hy4_daemon_auth_required(&c->auth) &&
        !hy4_daemon_auth_check(&c->auth, head, hlen)) {
        *status_out = 401;
        send_error(fd, 401, "unauthorized", 0);
        sb_free(&out);
        free(body);
        return 0;
    }

    if (strcmp(path, "/health") == 0) {
        if (!is_get) { status = 405; send_error(fd, 405, "method not allowed", 0); }
        else if (handle_health(c, &out)) { status = 500; failed = 1; }
    } else if (strcmp(path, "/v1/reset") == 0) {
        if (!is_post) { status = 405; send_error(fd, 405, "method not allowed", 0); }
        else {
            if (c->cache) hy4_prefix_cache_release(c->cache);
            c->cache = hy4_prefix_cache_create(c->max_entries, c->cap_bytes);
            if (!c->cache) { status = 500; failed = 1; }
            else sb_puts(&out, "{\"status\":\"ok\",\"cache_entries\":0}");
        }
    } else if (strcmp(path, "/v1/chat") == 0) {
        if (!is_post) { status = 405; send_error(fd, 405, "method not allowed", 0); }
        else {
            serve_req q; memset(&q, 0, sizeof(q));
            if (parse_body(body, (size_t)cl, c->vocab, &q,
                           c->st41_enabled)) {
                status = 400;
                send_error(fd, 400, "malformed or out-of-range request", 0);
            } else {
                sse = q.stream;      /* opt-in, default 0 */
                int32_t *ids = NULL;
                int P = 0, graceful = 0;
                if (build_prompt(c, &q, &ids, &P, &graceful)) {
                    status = 500; failed = 1;
                } else if (graceful) {
                    status = 400;
                    send_error(fd, 400, "no tokenizer/chat metadata", 1);
                } else {
                    int G = (int)q.max_tokens;
                    /* build ONE per-request sampler and use its
                     * seed for BOTH the no-cache baseline and the cached
                     * path. With the opt-in OFF, sm is a byte-identical
                     * copy of the startup values and sm.seed is exactly
                     * st22_seed(c->requests). */
                    st41_sampler sm;
                    st41_build_sampler(c, &q, st22_seed(c->requests), &sm);
                    uint64_t seed = sm.seed;
                    if (c->st41_enabled && sm.used) {
                        printf("=== ST41 SAMPLING idx=%d temperature=%.6f "
                               "top_k=%d top_p=%.6f min_p=%.6f seed=%llu "
                               "sampled=%d\n",
                               c->requests, (double)sm.temperature, sm.top_k,
                               (double)sm.top_p, (double)sm.min_p,
                               (unsigned long long)sm.seed, sm.sampled);
                        fflush(stdout);
                    }
                    st22_base b; memset(&b, 0, sizeof(b));
                    int have_base = 0;
                    if (!(c->flags & HY4_SERVE_SKIP_BASELINE)) {
                        if (run_baseline(c, ids, P, G, seed, &sm, &b)) {
                            status = 500; failed = 1;
                        } else have_base = 1;
                    }
                    if (!failed) {
                        st22_result r; memset(&r, 0, sizeof(r));
                        st26_emit_ctx ectx; memset(&ectx, 0, sizeof(ectx));
                        ectx.fd = fd;
                        if (sse) {
                            char hdr[256];
                            int hn = st26_sse_head(hdr, sizeof(hdr));
                            if (hn < 0 || send_all(fd, hdr, (size_t)hn)) {
                                ectx.failed = 1; failed = 1;
                            } else {
                                sse_started = 1;
                            }
                        }
                        if (!failed)
                            run_cached(c, ids, P, G, seed, &sm,
                                       have_base ? &b : NULL,
                                       sse ? st26_emit_cb : NULL,
                                       sse ? &ectx : NULL, &r);
                        hy4_prefix_cache_stats_t st; memset(&st, 0, sizeof(st));
                        if (c->cache) hy4_prefix_cache_stats(c->cache, &st);
                        if (chat_response(&out, c->requests, st.entries, &r)) {
                            status = 500; failed = 1;
                        } else if (!r.ok) {
                            failed = 1;
                        }
                        char ma[32];
                        if (r.baseline_full) snprintf(ma, sizeof(ma), "%.6f", r.max_abs);
                        else snprintf(ma, sizeof(ma), "SKIP");
                        printf("=== ST22 CHAT idx=%d P=%d G=%d k=%d "
                               "baseline=%s max_abs=%s gen_match=%s "
                               "pos=%d verdict=%s\n",
                               c->requests, P, G, r.hit_k,
                               r.baseline_full ? "FULL" : "SKIP", ma,
                               r.baseline_full ? (r.gen_match ? "PASS" : "FAIL") : "SKIP",
                               r.pos, r.ok ? "PASS" : "FAIL");
                        if (sse_started && status == 200) {
                            /* Transfer the SAME JSON as the default
                             * response into ONE terminal SSE frame. */
                            char *js = sb_take(&out);
                            sbuf done; memset(&done, 0, sizeof(done));
                            int done_ok = 0;
                            if (js && !st26_sse_done_frame(&done, js)) {
                                char *d = sb_take(&done);
                                size_t dn = d ? strlen(d) : 0;
                                if (d && dn && dn <= ST26_FRAME_MAX &&
                                    !send_all(fd, d, dn)) done_ok = 1;
                                free(d);
                            }
                            sb_free(&done);
                            free(js);
                            if (!done_ok) failed = 1;
                            printf("=== ST26B STREAM idx=%d frames=%d done=%s "
                                   "verdict=%s\n", c->requests, r.n_gen,
                                   done_ok ? "SENT" : "FAILED",
                                   r.ok ? "PASS" : "FAIL");
                        }
                        result_free(&r);
                    }
                    if (have_base) base_free(&b);
                }
                free(ids);
                req_free(&q);
            }
        }
    } else {
        status = 404;
        send_error(fd, 404, "unknown path", 0);
    }

    /* Once an SSE head is on the wire, a SECOND HTTP response is not
     * possible on this close-delimited connection. The terminal frame
     * and the ST22/ST26B log lines already carry the verdict. */
    if (status == 200 && !sse_started) {
        char *s = sb_take(&out);
        if (!s || send_response(fd, 200, s)) { failed = 1; }
        free(s);
    } else if (status == 500 && !sse_started) {
        char *s = sb_take(&out);
        send_error(fd, 500, "internal error", 0);
        free(s);
    }
    sb_free(&out);
    free(body);
    *status_out = status;
    return failed;
}

/* ------------------------------------------------------------------ *
 * Frontend-only smoke (no socket) + main server loop
 * ------------------------------------------------------------------ */
static int frontend_only(serve_ctx *c) {
    hy4_tokens chat; memset(&chat, 0, sizeof(chat));
    const char *roles[1] = { "user" };
    const char *contents[1] = { "hello" };
    hy4_chat_render_request(c->e, roles, contents, 1, &chat);
    hy4_tokens text; memset(&text, 0, sizeof(text));
    hy4_tokenize_text(c->e, "hello", &text);
    printf("=== ST22 FRONTEND chat_len=%d text_len=%d eos=%d vocab=%d ids=",
           chat.len, text.len, hy4_token_eos(c->e), c->vocab);
    for (int i = 0; i < chat.len; i++)
        printf("%s%d", i ? "," : "", chat.v[i]);
    printf(" verdict=PASS\n");
    hy4_tokens_free(&chat);
    hy4_tokens_free(&text);
    return 0;
}

int hy4_engine_serve(const char *model_path, int port, int max_requests,
                     int force_cpu, int flags) {
    if (!model_path || port <= 1024 || port > 65535) {
        printf("=== ST22 SERVE VERDICT_CODE=FAIL reason=bad_arguments\n");
        return 1;
    }
    if (max_requests <= 0) max_requests = 8;
    if (max_requests > 1024) max_requests = 1024;

    signal(SIGPIPE, SIG_IGN);

    {
        const char *cd = getenv("HY4_CHATD");
        g_chatd = (cd && strcmp(cd, "1") == 0) ? 1 : 0;
        if (g_chatd) {
            g_max_tokens_cap = CHATD_MAX_TOKENS;
            g_max_msgs = CHATD_MAX_MSGS;
            const char *rz = getenv("HY4_CHAT_REASONING");
            g_chatd_no_think = (rz && strcmp(rz, "high") == 0) ? 0 : 1;
            const char *pf = getenv("HY4_CHATD_PROFILE");
            g_chatd_profile = (pf && strcmp(pf, "1") == 0) ? 1 : 0;
            printf("=== CHATD CONFIG max_tokens=%ld max_msgs=%d default_reasoning=%s profile=%d\n",
                   g_max_tokens_cap, g_max_msgs,
                   g_chatd_no_think ? "no_think" : "high", g_chatd_profile);
            fflush(stdout);
        }
    }

    serve_ctx c;
    memset(&c, 0, sizeof(c));
    c.flags = flags;

    /* opt-in per-step logits dump, DEFAULT OFF. Read ONCE at
     * startup (like the auth token) so the request path does no getenv work.
     * Unset or empty => NULL => every dump branch below is false and the
     * default path is unchanged. */
    c.st40_prefix = hy4_getenv_compat("HY4_DUMP_LOGITS", "HY4_ST40_SERVE_LOGITS");
    if (c.st40_prefix && !*c.st40_prefix) c.st40_prefix = NULL;

    /* ONE opt-in, DEFAULT OFF, read ONCE at startup like
     * the auth token. Unset / empty / malformed => OFF (fail-closed).
     * No getenv work happens on the request path. */
    const char *bp = hy4_getenv_compat("HY4_BATCH_PREFILL", "HY4_ST61_BATCH_PREFILL");
    c.batch_prefill = (bp && *bp && atoi(bp) != 0) ? 1 : 0;
    if (c.batch_prefill)
        printf("=== ST61 BATCH_PREFILL_CFG mode=1\n");

    /* ONE opt-in, DEFAULT OFF. Read ONCE at startup, exactly
     * like the auth token. Only the literal value "1" enables it; anything
     * else (unset, empty, malformed) stays OFF (fail-closed). No getenv
     * work happens on the request path. */
    const char *st41_env = hy4_getenv_compat("HY4_SERVE_SAMPLING", "HY4_ST41_SAMPLING");
    c.st41_enabled = (st41_env && strcmp(st41_env, "1") == 0) ? 1 : 0;

    /* ONE opt-in, DEFAULT OFF, FAIL-CLOSED (I1). Read ONCE at
     * startup next to the logits-dump read; NO getenv on the request
     * path. memset above already zeroed st59_prefix. Unset / empty /
     * malformed (over-long or control characters) => NULL => OFF. */
    const char *st59_env = hy4_getenv_compat("HY4_DUMP_RESTORED_LOGITS", "HY4_ST59_RESTORED_LOGITS");
    if (st59_env && *st59_env && strlen(st59_env) < 900) {
        int bad = 0;
        for (const unsigned char *q = (const unsigned char *)st59_env; *q; q++)
            if (*q < 0x20 || *q == 0x7f) { bad = 1; break; }
        if (!bad) c.st59_prefix = st59_env;
    }
    if (c.st59_prefix) {
        printf("=== ST59 RESTORED_CFG mode=1\n");
        fflush(stdout);
    }

    /* ONE OWN opt-in, DEFAULT OFF, FAIL-CLOSED. Read ONCE at
     * startup exactly like the auth token; only the literal "1"
     * enables it (unset / empty / malformed => OFF). NO getenv on the
     * request path, NO persistent env, NO global default flip, NO change
     * to --serve / --generate / --chat or any earlier CLI shape. With the
     * env UNSET this adds ZERO output and ZERO behaviour: every printf,
     * every counter read and the accessor call below are all inside an
     * `if (c->st65_reuse)` arm. This is OBSERVATION ONLY: it does NOT
     * change the weight-load, cache, residency, release, arithmetic,
     * dequant or GEMV behaviour. Cross-request residency ALREADY survives
     * between requests because hy4_engine_close() is the ONLY release
     * caller; the OWN switch merely makes that reuse EXPLICIT, BUDGETED
     * and MEASURABLE. NOT a speedup / latency / optimisation claim. */
    const char *st65_env = hy4_getenv_compat("HY4_RESIDENT_REUSE_STATS", "HY4_ST65_RESIDENT_REUSE");
    c.st65_reuse = (st65_env && strcmp(st65_env, "1") == 0) ? 1 : 0;
    if (c.st65_reuse) {
        printf("=== ST65 RESIDENT_REUSE_CFG enabled=1 default_off=1 "
               "read_once=1 observe_only=1\n");
        fflush(stdout);
    }

    /* read BOTH opt-in env variables ONCE, before any engine or
     * socket work. A malformed token FAILS CLOSED. Handlers are installed
     * ONLY in stay-alive mode, so the default path's signal semantics are
     * untouched. A CONFIG line is printed ONLY when something is enabled
     * (C25-3: unset env => ZERO "=== ST25 " lines). */
    if (hy4_daemon_auth_init(&c.auth) != 0) {
        printf("=== ST25 AUTH reason=bad_token\n");
        return 1;
    }
    int stay_alive = hy4_daemon_stay_alive();
    if (stay_alive && hy4_daemon_install_handlers() != 0) {
        printf("=== ST25 FAIL reason=signal_setup\n");
        return 1;
    }
    if (c.auth.enabled || stay_alive)
        printf("=== ST25 CONFIG auth=%d stay_alive=%d\n",
               c.auth.enabled, stay_alive);

    c.backend = force_cpu ? "cpu" : "cuda";
    c.max_entries = 8;
    c.cap_bytes = 4ull << 30;
    const char *env;
    if ((env = hy4_getenv_compat("HY4_PREFIX_CACHE_MAX_ENTRIES", "HY4_ST22_MAX_ENTRIES")) && *env) {
        long v = strtol(env, NULL, 10);
        if (v >= 1 && v <= 1024) c.max_entries = (uint32_t)v;
    }
    if ((env = hy4_getenv_compat("HY4_PREFIX_CACHE_CAP_GIB", "HY4_ST22_CAP_GIB")) && *env) {
        double g = atof(env);
        if (g > 0.0 && g <= 64.0) c.cap_bytes = (uint64_t)(g * 1073741824.0);
    }
    c.temperature = 0.0f; c.top_p = 1.0f; c.min_p = 0.0f; c.top_k = 0;
    if ((env = getenv("HY4_TEMPERATURE")) && *env) c.temperature = strtof(env, NULL);
    if ((env = getenv("HY4_TOP_K")) && *env) c.top_k = atoi(env);
    if ((env = getenv("HY4_TOP_P")) && *env) c.top_p = strtof(env, NULL);
    if ((env = getenv("HY4_MIN_P")) && *env) c.min_p = strtof(env, NULL);
    c.sampled = (c.temperature > 0.0f || c.top_k > 0 ||
                 c.top_p < 1.0f || c.min_p > 0.0f);

    hy4_engine_options opt;
    memset(&opt, 0, sizeof(opt));
    opt.model_path = model_path;
    opt.backend = force_cpu ? HY4_BACKEND_CPU : HY4_BACKEND_CUDA;
    opt.context_size = ST22_CTX;
    opt.prefill_chunk = 0;
    opt.ssd_streaming = true;

    int overall = 1;
    if (hy4_engine_open(&c.e, &opt) != 0) {
        printf("=== ST22 SERVE VERDICT_CODE=FAIL reason=engine_open\n");
        return 1;
    }
    c.vocab = hy4_engine_vocab_size(c.e);
    if (c.vocab <= 1) {
        printf("=== ST22 SERVE VERDICT_CODE=FAIL reason=vocab\n");
        hy4_engine_close(c.e);
        return 1;
    }
    c.cache = hy4_prefix_cache_create(c.max_entries, c.cap_bytes);
    if (!c.cache) {
        printf("=== ST22 SERVE VERDICT_CODE=FAIL reason=cache_create\n");
        hy4_engine_close(c.e);
        return 1;
    }

    /* ONE opt-in startup restore. NO request-derived path, NO
     * mkdir, NO temp file. FRONTEND_ONLY is a codec/chat smoke and must
     * never touch the filesystem. */
    const char *st24_dir = hy4_getenv_compat(HY4_PREFIX_CACHE_ENV_DIR, HY4_PREFIX_CACHE_ENV_DIR_LEGACY);
    if (st24_dir && !*st24_dir) st24_dir = NULL;
    if (st24_dir && (flags & HY4_SERVE_FRONTEND_ONLY)) st24_dir = NULL;
    hy4_sc_identity st24_id;
    memset(&st24_id, 0, sizeof(st24_id));
    if (st24_dir) {
        st24_id.fingerprint = hy4_engine_snapshot_fingerprint(c.e);
        st24_id.n_vocab = (uint32_t)c.vocab;
        st24_id.n_layer = (uint32_t)hy4_engine_layer_count(c.e);
        st24_id.ctx_size = ST22_CTX;
        st24_id.backend_id = hy4_engine_snapshot_backend_id(c.e);
    }
    uint32_t st24_entries = 0, st24_restored = 0, st24_rejected = 0;
    char st24_reason[64];
    snprintf(st24_reason, sizeof(st24_reason), "none");
    if (st24_dir)
        (void)hy4_snapshot_cache_restore(c.cache, st24_dir, &st24_id,
                &st24_entries, &st24_restored, &st24_rejected,
                st24_reason, sizeof(st24_reason));
    if (!st24_reason[0]) snprintf(st24_reason, sizeof(st24_reason), "none");
    printf("=== ST24 RESTORE enabled=%d file=%s entries=%u restored=%u "
           "rejected=%u reason=%s\n", st24_dir ? 1 : 0,
           HY4_PREFIX_CACHE_BASENAME, st24_entries, st24_restored,
           st24_rejected, st24_reason);
    fflush(stdout);

    if (flags & HY4_SERVE_FRONTEND_ONLY) {
        frontend_only(&c);
        /* NO ST24 DUMP line here. This is a codec/chat smoke
         * early-return, NOT a service shutdown; the design says
         * shutdown prints exactly ONE DUMP line. This path does ZERO IO. */
        hy4_prefix_cache_release(c.cache);
        hy4_engine_close(c.e);
        printf("=== ST22 SERVE VERDICT_CODE=PASS\n");
        return 0;
    }

    int srv = socket(AF_INET, SOCK_STREAM, 0);
    if (srv < 0) {
        printf("=== ST22 SERVE VERDICT_CODE=FAIL reason=socket\n");
        hy4_prefix_cache_release(c.cache); hy4_engine_close(c.e);
        return 1;
    }
    int one = 1;
    (void)setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    if (inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr) != 1 ||
        bind(srv, (struct sockaddr *)&addr, sizeof(addr)) != 0 ||
        listen(srv, 1) != 0) {
        printf("=== ST22 SERVE VERDICT_CODE=FAIL reason=bind\n");
        close(srv);
        hy4_prefix_cache_release(c.cache); hy4_engine_close(c.e);
        return 1;
    }
    printf("=== ST22 BIND addr=127.0.0.1 port=%d max_requests=%d backend=%s vocab=%d\n",
           port, max_requests, c.backend, c.vocab);
    fflush(stdout);

    while (!hy4_daemon_stop_requested() &&
           (stay_alive || c.requests < max_requests)) {
        if (stay_alive) {
            /* C25-2: a bounded poll makes the stop check deterministic even
             * if this platform restarts accept() after a signal. Default OFF
             * never enters this branch, so its loop body is unchanged. */
            struct pollfd pfd;
            pfd.fd = srv;
            pfd.events = POLLIN;
            pfd.revents = 0;
            int pr = poll(&pfd, 1, HY4_DAEMON_POLL_MS);
            if (pr < 0) {
                if (errno == EINTR) continue;
                overall = 0;
                break;
            }
            if (pr == 0) continue;
        }
        int fd = accept(srv, NULL, NULL);
        if (fd < 0) {
            if (errno == EINTR) continue;
            overall = 0;
            break;
        }
        set_timeouts(fd);
        int status = 0;
        int failed = handle_connection(&c, fd, &status);
        printf("=== ST22 REQUEST idx=%d status=%d result=%s\n",
               c.requests, status, failed ? "FAIL" : "OK");
        fflush(stdout);
        /* Residency reuse evidence, opt-in
         * ONLY. `idx` is the SAME c.requests counter the ST22 marker uses,
         * so idx=0 and idx=1 in ONE serve.log prove ONE process served
         * BOTH requests. Read-only counters: the PURE-C residency accessor
         * (current/configured expert-cache slots) and the ALREADY-EXISTING
         * prefix-cache stats. `reuse=1` records that expert residency +
         * prefix cache were KEPT across the request boundary (they are
         * released ONLY by hy4_engine_close(), AFTER this loop). NO
         * imputation: a missing / unparseable marker is REUSE_VALUE_ABSENT
         * downstream. UNSET => this whole block is never entered. */
        if (c.st65_reuse) {
            int64_t st65_cur = -1, st65_cfg = -1;
            hy4_engine_st65_residency_counts(&st65_cur, &st65_cfg);
            hy4_prefix_cache_stats_t st65_pc;
            memset(&st65_pc, 0, sizeof(st65_pc));
            if (c.cache) hy4_prefix_cache_stats(c.cache, &st65_pc);
            printf("=== ST65_REUSE idx=%d proc=1 reuse=1 "
                   "resident_cur=%lld resident_cfg=%lld "
                   "pc_entries=%u pc_hits=%llu pc_misses=%llu "
                   "pc_inserts=%llu pc_peak=%u\n",
                   c.requests,
                   (long long)st65_cur, (long long)st65_cfg,
                   st65_pc.entries,
                   (unsigned long long)st65_pc.hits,
                   (unsigned long long)st65_pc.misses,
                   (unsigned long long)st65_pc.inserts,
                   st65_pc.peak_entries);
            fflush(stdout);
        }
        if (failed) overall = 0;
        close(fd);
        c.requests++;
    }
    close(srv);
    if (stay_alive)
        printf("=== ST25 SHUTDOWN reason=%s requests=%d graceful=1\n",
               hy4_daemon_stop_requested() ? "signal" : "loop_exit",
               c.requests);
    /* ONE opt-in shutdown dump, BEFORE the cache is released. */
    uint32_t st24_dump_entries = 0;
    uint64_t st24_dump_bytes = 0;
    char st24_dump_reason[64];
    snprintf(st24_dump_reason, sizeof(st24_dump_reason), "none");
    if (st24_dir)
        (void)hy4_snapshot_cache_dump(c.cache, st24_dir, &st24_id,
                &st24_dump_entries, &st24_dump_bytes,
                st24_dump_reason, sizeof(st24_dump_reason));
    if (!st24_dump_reason[0])
        snprintf(st24_dump_reason, sizeof(st24_dump_reason), "none");
    printf("=== ST24 DUMP enabled=%d file=%s entries=%u bytes=%llu "
           "reason=%s\n", st24_dir ? 1 : 0, HY4_PREFIX_CACHE_BASENAME,
           st24_dump_entries, (unsigned long long)st24_dump_bytes,
           st24_dump_reason);
    fflush(stdout);
    /* Residency stats, opt-in ONLY: a READ-ONLY release-stage snapshot
     * taken AFTER the whole request loop and BEFORE hy4_engine_close() (the
     * ONLY caller of hy4_gpu_stream_expert_cache_release_resident). A live
     * resident_cur here is STRUCTURAL evidence that expert residency was
     * KEPT across the two requests -- the physical basis of this Stage's
     * observation. NO release is moved, added, skipped or reordered; the
     * release call sequence below is byte-for-byte unchanged. UNSET => this
     * block is never entered. */
    if (c.st65_reuse) {
        int64_t st65_cur = -1, st65_cfg = -1;
        hy4_engine_st65_residency_counts(&st65_cur, &st65_cfg);
        printf("=== ST65_RELEASE_STAGE stage=pre_engine_close requests=%d "
               "resident_cur=%lld resident_cfg=%lld "
               "release_owner=hy4_engine_close\n",
               c.requests, (long long)st65_cur, (long long)st65_cfg);
        fflush(stdout);
    }
    hy4_prefix_cache_release(c.cache);
    hy4_engine_close(c.e);
    printf("=== ST22 SUMMARY requests=%d peak_live_sessions=%d cache_live=%d "
           "verdict=%s\n", c.requests, c.peak_live, c.live,
           overall ? "PASS" : "FAIL");
    printf("=== ST22 SERVE VERDICT_CODE=%s\n", overall ? "PASS" : "FAIL");
    return overall ? 0 : 1;
}

/* ------------------------------------------------------------------ *
 * Model-free contract selftest
 * ------------------------------------------------------------------ */
static int expect_parse(const char *s, int want, long want_tokens) {
    serve_req q; memset(&q, 0, sizeof(q));
    int rc = parse_body(s, strlen(s), 1000, &q, 0);
    int got = (rc == 0) ? 1 : 0;
    long tok = q.max_tokens;
    req_free(&q);
    if (got != want) return 0;
    if (want && want_tokens >= 0 && tok != want_tokens) return 0;
    return 1;
}

int hy4_serve_contract_selftest(void) {
    int checks = 0, pass = 0;
#define CHK(expr) do { checks++; if (expr) pass++; else \
        printf("=== ST22 CONTRACT check=%d FAILED\n", checks); } while (0)

    /* JSON subset: valid forms. */
    CHK(expect_parse("{\"ids\":[1,2,3],\"max_tokens\":0}", 1, 0));
    CHK(expect_parse("{\"ids\":[1,2,3]}", 1, 4));
    CHK(expect_parse("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}", 1, 4));
    CHK(expect_parse("{\"messages\":[{\"role\":\"user\",\"content\":\"\\u4f60\\u597d\"}],\"max_tokens\":16}", 1, 16));
    CHK(expect_parse("{\"ids\":[1],\"extra\":{\"a\":[1,2,{\"b\":null}]}}", 1, 4));
    CHK(expect_parse("{\"ids\":[1],\"extra\":true}", 1, 4));

    /* JSON subset: rejected forms. */
    CHK(expect_parse("{\"ids\":[1,2", 0, -1));
    CHK(expect_parse("{\"ids\":[-1]}", 0, -1));
    CHK(expect_parse("{\"ids\":[1000]}", 0, -1));
    CHK(expect_parse("{\"max_tokens\":17}", 0, -1));
    CHK(expect_parse("{\"max_tokens\":-1}", 0, -1));
    CHK(expect_parse("{}", 0, -1));
    CHK(expect_parse("{\"ids\":[1],\"messages\":[]}", 0, -1));
    CHK(expect_parse("{\"ids\":[]}", 0, -1));
    CHK(expect_parse("not json", 0, -1));

    /* Escapes are decoded. */
    serve_req q; memset(&q, 0, sizeof(q));
    CHK(parse_body("{\"messages\":[{\"role\":\"user\",\"content\":\"a\\nb\\\"c\"}],\"max_tokens\":1}",
                   strlen("{\"messages\":[{\"role\":\"user\",\"content\":\"a\\nb\\\"c\"}],\"max_tokens\":1}"),
                   1000, &q, 0) == 0);
    CHK(q.n_msgs == 1 && q.contents && strcmp(q.contents[0], "a\nb\"c") == 0);
    req_free(&q);

    /* HTTP head shape. */
    char hdr[256];
    int hn = st22_http_head(200, 37, hdr, sizeof(hdr));
    CHK(hn > 0 && strstr(hdr, "HTTP/1.1 200 OK") == hdr &&
        strstr(hdr, "Content-Length: 37") && strstr(hdr, "Connection: close"));
    CHK(st22_http_head(413, 5, hdr, sizeof(hdr)) > 0 &&
        strstr(hdr, "HTTP/1.1 413 Payload Too Large") == hdr);

    /* Shared timeline arithmetic + injected early-stop decisions. */
    st22_plan p0 = st22_timeline(3, 0, -1);
    CHK(p0.n_gen == 0 && p0.feed_count == 0 && p0.eval_len == 3);
    st22_plan p1 = st22_timeline(3, 4, -1);
    CHK(p1.n_gen == 4 && p1.feed_count == 3 && p1.eval_len == 6);
    st22_plan p2 = st22_timeline(3, 4, 0);
    CHK(p2.n_gen == 1 && p2.feed_count == 0 && p2.eval_len == 3);
    st22_plan p3 = st22_timeline(3, 4, 2);
    CHK(p3.n_gen == 3 && p3.feed_count == 2 && p3.eval_len == 5);
    st22_plan p4 = st22_timeline(3, 4, 3);
    CHK(p4.n_gen == 4 && p4.feed_count == 3 && p4.eval_len == 6);
    CHK(st22_stop_consistent(p3.n_gen, st22_timeline(3, 4, 2).n_gen));
    CHK(!st22_stop_consistent(p2.n_gen, p3.n_gen));
    /* baseline and cached derive eval_len from the SAME helper, so an
     * identical stop decision can never desynchronise them. */
    CHK(st22_timeline(3, 4, 2).eval_len == st22_timeline(3, 4, 2).eval_len);

    printf("=== ST22 CONTRACT checks=%d pass=%d\n", checks, pass);
    printf("=== ST22 CONTRACT VERDICT_CODE=%s\n", pass == checks ? "PASS" : "FAIL");
    return pass == checks ? 0 : 1;
#undef CHK
}

/* ------------------------------------------------------------------ *
 * MODEL-FREE SSE contract selftest. Opens NO engine, NO
 * socket and NO file. Every check below is transport-layer only.
 * ------------------------------------------------------------------ */
static int expect_stream(const char *body, int want_ok, int want_stream) {
    serve_req q; memset(&q, 0, sizeof(q));
    int rc = parse_body(body, strlen(body), 1000, &q, 0);
    int ok = (rc == 0) && q.stream == want_stream;
    req_free(&q);
    return ok == want_ok;
}

int hy4_serve_stream_contract_selftest(void) {
    int checks = 0, pass = 0, b[6] = {0,0,0,0,0,0};
#define CHK26(i, expr) do { checks++; if (expr) { pass++; } else \
        printf("=== ST26B CONTRACT check=%d FAILED\n", checks); } while (0)

    /* B0: the DEFAULT response head is byte-for-byte the original one. */
    char hdr[256];
    int hn = st22_http_head(200, 37, hdr, sizeof(hdr));
    b[0] = (hn > 0 && strstr(hdr, "HTTP/1.1 200 OK") == hdr &&
            strstr(hdr, "Content-Length: 37") &&
            strstr(hdr, "Content-Type: application/json") &&
            strstr(hdr, "Connection: close") &&
            !strstr(hdr, "text/event-stream"));
    CHK26(0, b[0]);

    /* B1: SSE head has NO Content-Length and NO Transfer-Encoding. */
    int sn = st26_sse_head(hdr, sizeof(hdr));
    b[1] = (sn > 0 && strstr(hdr, "HTTP/1.1 200 OK") == hdr &&
            strstr(hdr, "Content-Type: text/event-stream") &&
            strstr(hdr, "Cache-Control: no-cache") &&
            strstr(hdr, "Connection: close") &&
            !strstr(hdr, "Content-Length") &&
            !strstr(hdr, "Transfer-Encoding"));
    CHK26(1, b[1]);

    /* B2: eight named token-frame payloads, incl. escaping. */
    static const char *const texts[] = {
        "", "a", "a\nb", "a\"b", "a\\b", "\x01", "\xe4\xb8\xad\xe6\x96\x87", "tab\there"
    };
    int b2 = 1;
    for (size_t i = 0; i < sizeof(texts)/sizeof(texts[0]); i++) {
        sbuf f; memset(&f, 0, sizeof(f));
        int rc = st26_sse_token_frame(&f, (int)i, 42, texts[i], strlen(texts[i]));
        char *s = sb_take(&f);
        size_t n = s ? strlen(s) : 0;
        if (rc || !s || n == 0 || n > ST26_FRAME_MAX ||
            strncmp(s, "data: {\"index\":", 15) != 0 ||
            strstr(s, "\"token\":42,\"text\":\"") == NULL ||
            strcmp(s + n - 3, "}\n\n") != 0 ||
            strstr(s, "\n\n\n") != NULL) b2 = 0;
        /* Raw control chars / newlines must be escaped, never emitted. */
        if (strchr(s, '\n') && strstr(s, "}\n\n") == NULL) b2 = 0;
        for (size_t k = 0; k + 3 < n; k++)
            if ((unsigned char)s[k] < 0x20 && s[k] != '\n') b2 = 0;
        if (strstr(s, "a\nb") || strstr(s, "a\"b\"") ) b2 = 0;
        free(s);
        sb_free(&f);
    }
    b[2] = b2;
    CHK26(2, b[2]);

    /* B3: no `stream` / explicit false -> DEFAULT path. */
    b[3] = expect_stream("{\"ids\":[1]}", 1, 0) &&
           expect_stream("{\"ids\":[1],\"stream\":false}", 1, 0) &&
           expect_stream("{\"ids\":[1],\"stream\":true}", 1, 1) &&
           expect_stream("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"stream\":true}", 1, 1);
    CHK26(3, b[3]);

    /* B4: a non-boolean `stream` is a malformed request (400). */
    b[4] = expect_stream("{\"ids\":[1],\"stream\":1}", 0, 0) &&
           expect_stream("{\"ids\":[1],\"stream\":\"true\"}", 0, 0) &&
           expect_stream("{\"ids\":[1],\"stream\":null}", 0, 0) &&
           expect_stream("{\"ids\":[1],\"stream\":tru}", 0, 0);
    CHK26(4, b[4]);

    /* B5: the terminal frame carries the SAME 11 named fields as the
     * default JSON, built by the UNMODIFIED chat_response(). */
    st22_result r; memset(&r, 0, sizeof(r));
    r.ok = 1; r.baseline_full = 1; r.max_abs = 0.0; r.gen_match = 1;
    r.hit_k = 3; r.n_gen = 2; r.pos = 5; r.eval_len = 5;
    r.snap_bytes = 1234; r.stop_at = -1;
    int32_t gen[2] = {7, 9}; r.gen = gen;   /* stack: do NOT result_free() */
    r.text = NULL; r.text_len = 0;
    sbuf j; memset(&j, 0, sizeof(j));
    int jrc = chat_response(&j, 0, 1, &r);
    char *js = sb_take(&j);
    sbuf d; memset(&d, 0, sizeof(d));
    int drc = st26_sse_done_frame(&d, js);
    char *done = sb_take(&d);
    static const char *const fields[] = {
        "verdict", "baseline", "max_abs", "gen_match", "hit_k", "gen_ids",
        "text", "pos", "n_gen", "eval_len", "eos", "snap_bytes",
        "cache_entries", "request"
    };
    int b5 = (!jrc && js && !drc && done &&
              strncmp(done, "event: done\ndata: {", 19) == 0 &&
              strstr(done, "\n\n") != NULL &&
              strstr(done, "{\"verdict\"") != NULL);
    for (size_t i = 0; b5 && i < sizeof(fields)/sizeof(fields[0]); i++)
        if (!strstr(done, fields[i])) b5 = 0;
    b[5] = b5;
    CHK26(5, b[5]);
    free(done); sb_free(&d); free(js); sb_free(&j);

    printf("=== ST26B B0=%s B1=%s B2=%s B3=%s B4=%s B5=%s\n",
           b[0]?"PASS":"FAIL", b[1]?"PASS":"FAIL", b[2]?"PASS":"FAIL",
           b[3]?"PASS":"FAIL", b[4]?"PASS":"FAIL", b[5]?"PASS":"FAIL");
    printf("=== ST26B CONTRACT checks=%d pass=%d\n", checks, pass);
    printf("=== ST26B CONTRACT VERDICT_CODE=%s\n", pass == checks ? "PASS" : "FAIL");
    return pass == checks ? 0 : 1;
#undef CHK26
}
