/* hy4_chat.c - see hy4_chat.h for the supported-subset contract and the
 * Jinja2 cross-validation story. Nothing here guesses: an unrecognised
 * template is a hard error, never a best-effort approximation. */

#include "hy4_chat.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Special tokens. Their suffix is the template's HYTK variable:
 * ':opensource' in Hy4-preview, ':6124c78e' in the released Hy4 GGUF;
 * the vocab ids are the same (hy_start=120000 BOS, hy_middle=120001,
 * hy_end=120025 EOS, think=120029, /think=120030, reasoning_mode=120039).
 * The suffix is read from tokenizer.chat_template, never assumed. */
#define HYTK_MAX 64
#define TOK_MAX  (HYTK_MAX + 32)

typedef struct {
    char start[TOK_MAX], middle[TOK_MAX], end[TOK_MAX];
    char think_beg[TOK_MAX], think_end[TOK_MAX], reason[TOK_MAX];
} hy_tokens;

static void hy_tokens_make(hy_tokens *t, const char *hytk) {
    snprintf(t->start,     sizeof(t->start),     "<\xef\xbd\x9chy_start%s\xef\xbd\x9c>", hytk);
    snprintf(t->middle,    sizeof(t->middle),    "<\xef\xbd\x9chy_middle%s\xef\xbd\x9c>", hytk);
    snprintf(t->end,       sizeof(t->end),       "<\xef\xbd\x9chy_end%s\xef\xbd\x9c>", hytk);
    snprintf(t->think_beg, sizeof(t->think_beg), "<think%s>", hytk);
    snprintf(t->think_end, sizeof(t->think_end), "</think%s>", hytk);
    snprintf(t->reason,    sizeof(t->reason),    "<\xef\xbd\x9creasoning_mode%s\xef\xbd\x9c>", hytk);
}

/* ------------------------------------------------------------------ */
/* growable string buffer                                             */
/* ------------------------------------------------------------------ */

typedef struct { char *p; size_t len, cap; } sbuf;

static bool sb_reserve(sbuf *b, size_t extra) {
    if (b->len + extra + 1 <= b->cap) return true;
    size_t cap = b->cap ? b->cap : 512;
    while (cap < b->len + extra + 1) cap *= 2;
    char *p = (char *)realloc(b->p, cap);
    if (!p) return false;
    b->p = p; b->cap = cap;
    return true;
}

static bool sb_addn(sbuf *b, const char *s, size_t n) {
    if (!sb_reserve(b, n)) return false;
    memcpy(b->p + b->len, s, n);
    b->len += n;
    b->p[b->len] = '\0';
    return true;
}

static bool sb_add(sbuf *b, const char *s) { return sb_addn(b, s, strlen(s)); }

static void sb_fail(sbuf *b, char *err, size_t errlen, const char *msg) {
    free(b->p); b->p = NULL; b->len = b->cap = 0;
    if (err && errlen) snprintf(err, errlen, "%s", msg);
}

/* ------------------------------------------------------------------ */
/* template recognition                                               */
/* ------------------------------------------------------------------ */

/* Markers that identify the Hy4-preview Jinja2 template family. All of
 * them must be present; the exact rendered strings were cross-checked
 * against real Jinja2 by tools/verify_chat_template.py. */
static const char *const k_markers[] = {
    "<\xef\xbd\x9chy_start{}" "\xef\xbd\x9c>",  /* '<｜hy_start{}｜>' */
    "<\xef\xbd\x9chy_middle{}" "\xef\xbd\x9c>",
    "<\xef\xbd\x9chy_end{}" "\xef\xbd\x9c>",
    "reasoning_mode",
    "reasoning_effort",
    "add_generation_prompt",
    "render_content",
};

/* `{%- set HYTK = ':xxxx' %}` -> ":xxxx". Only [A-Za-z0-9_:.-] accepted. */
static bool template_hytk(const char *tpl, char *out, size_t outlen) {
    const char *p = strstr(tpl, "set HYTK = '");
    if (!p) return false;
    p += strlen("set HYTK = '");
    size_t n = 0;
    while (p[n] && p[n] != '\'') {
        char c = p[n];
        bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                  (c >= '0' && c <= '9') || c == '_' || c == ':' || c == '.' || c == '-';
        if (!ok || n + 1 >= outlen || n + 1 >= HYTK_MAX) return false;
        n++;
    }
    if (p[n] != '\'' || n == 0) return false;
    memcpy(out, p, n);
    out[n] = '\0';
    return true;
}

static bool template_check(const hy4_gguf_file *f, char *hytk, size_t hytklen,
                           char *err, size_t errlen);

bool hy4_chat_template_supported(const hy4_gguf_file *f, char *err, size_t errlen) {
    char hytk[HYTK_MAX];
    return template_check(f, hytk, sizeof(hytk), err, errlen);
}

static bool template_check(const hy4_gguf_file *f, char *hytk, size_t hytklen,
                           char *err, size_t errlen) {
    hy4_str tpl;
    if (!f || !hy4_gguf_get_string(f, "tokenizer.chat_template", &tpl) || !tpl.ptr || !tpl.len) {
        if (err && errlen) snprintf(err, errlen, "GGUF has no tokenizer.chat_template KV");
        return false;
    }
    char *s = (char *)malloc(tpl.len + 1);
    if (!s) {
        if (err && errlen) snprintf(err, errlen, "out of memory reading chat_template");
        return false;
    }
    memcpy(s, tpl.ptr, tpl.len);
    s[tpl.len] = '\0';

    bool ok = true;
    for (size_t i = 0; i < sizeof(k_markers) / sizeof(k_markers[0]); i++) {
        if (!strstr(s, k_markers[i])) { ok = false; break; }
    }
    if (ok && !template_hytk(s, hytk, hytklen)) {
        free(s);
        if (err && errlen) snprintf(err, errlen,
            "chat_template has no usable `set HYTK = '...'` special-token suffix");
        return false;
    }
    if (ok && err && errlen) {
        snprintf(err, errlen, "chat_template recognised (%llu bytes, HYTK '%s')",
                 (unsigned long long)tpl.len, hytk);
    } else if (!ok && err && errlen) {
        snprintf(err, errlen,
                 "chat_template (%llu bytes) is not the verified Hy4 template family - "
                 "refusing to approximate a Jinja2 template; re-run tools/verify_chat_template.py",
                 (unsigned long long)tpl.len);
    }
    free(s);
    return ok;
}

/* ------------------------------------------------------------------ */
/* rendering                                                          */
/* ------------------------------------------------------------------ */

static bool role_ok(const char *r) {
    return r && (strcmp(r, "system") == 0 || strcmp(r, "user") == 0 ||
                 strcmp(r, "assistant") == 0);
}

char *hy4_chat_render(const hy4_gguf_file *f,
                      const hy4_chat_message *msgs, uint32_t n_msgs,
                      hy4_chat_reasoning reasoning,
                      bool add_generation_prompt,
                      char *err, size_t errlen) {
    sbuf b = {0};
    char why[256];
    char hytk[HYTK_MAX];
    if (!template_check(f, hytk, sizeof(hytk), why, sizeof(why))) {
        if (err && errlen) snprintf(err, errlen, "%s", why);
        return NULL;
    }
    hy_tokens T;
    hy_tokens_make(&T, hytk);
    if (!msgs || n_msgs == 0) {
        if (err && errlen) snprintf(err, errlen, "no messages to render");
        return NULL;
    }
    for (uint32_t i = 0; i < n_msgs; i++) {
        if (!role_ok(msgs[i].role) || !msgs[i].content) {
            if (err && errlen) snprintf(err, errlen,
                "message %u has unsupported role/content (only system/user/assistant with string content)", i);
            return NULL;
        }
    }

    const char *effort = reasoning == HY4_CHAT_THINK_OFF ? "no_think" : "high";
    bool lead_system = strcmp(msgs[0].role, "system") == 0;

    /* The template synthesises a leading system turn when messages[0]
     * is not a system message. Its reasoning_mode marker is emitted
     * with NO separator after the (empty here) content. */
    if (!lead_system) {
        if (!sb_add(&b, T.start) || !sb_add(&b, "system") || !sb_add(&b, T.middle) ||
            !sb_add(&b, T.reason) || !sb_add(&b, "reasoning_effort:") ||
            !sb_add(&b, effort) || !sb_add(&b, T.end)) {
            sb_fail(&b, err, errlen, "out of memory rendering chat prompt"); return NULL;
        }
    }

    for (uint32_t i = 0; i < n_msgs; i++) {
        const hy4_chat_message *msg = &msgs[i];
        bool sys = strcmp(msg->role, "system") == 0;
        bool asst = strcmp(msg->role, "assistant") == 0;
        if (!sb_add(&b, T.start) || !sb_add(&b, msg->role) || !sb_add(&b, T.middle)) {
            sb_fail(&b, err, errlen, "out of memory rendering chat prompt"); return NULL;
        }
        /* History assistant turns always carry EMPTY think tags in this
         * subset (no reasoning_text, preserved_thinking=false), for both
         * high and no_think. */
        if (asst && (!sb_add(&b, T.think_beg) || !sb_add(&b, T.think_end))) {
            sb_fail(&b, err, errlen, "out of memory rendering chat prompt"); return NULL;
        }
        if (!sb_add(&b, msg->content)) {
            sb_fail(&b, err, errlen, "out of memory rendering chat prompt"); return NULL;
        }
        /* Only the LEADING system turn gets reasoning_mode (and it is
         * concatenated directly after its content, no separator). */
        if (sys && i == 0 && (!sb_add(&b, T.reason) ||
                              !sb_add(&b, "reasoning_effort:") || !sb_add(&b, effort))) {
            sb_fail(&b, err, errlen, "out of memory rendering chat prompt"); return NULL;
        }
        if (!sb_add(&b, T.end)) {
            sb_fail(&b, err, errlen, "out of memory rendering chat prompt"); return NULL;
        }
    }

    /* Open the assistant turn for the model to continue. Jinja2 skips
     * this entirely when the last message is already an assistant turn. */
    if (add_generation_prompt && strcmp(msgs[n_msgs - 1].role, "assistant") != 0) {
        if (!sb_add(&b, T.start) || !sb_add(&b, "assistant") || !sb_add(&b, T.middle) ||
            !sb_add(&b, T.think_beg) ||
            (reasoning == HY4_CHAT_THINK_OFF && !sb_add(&b, T.think_end))) {
            sb_fail(&b, err, errlen, "out of memory rendering chat prompt"); return NULL;
        }
    }
    if (!b.p) { /* cover n_msgs paths that added nothing (shouldn't happen) */
        if (!sb_add(&b, "")) { sb_fail(&b, err, errlen, "out of memory"); return NULL; }
    }
    return b.p;
}

/* ------------------------------------------------------------------ */
/* minimal JSON message-list parser                                    */
/* ------------------------------------------------------------------ */

static void json_err(char *err, size_t errlen, const char *msg, const char *at) {
    if (err && errlen) snprintf(err, errlen, "invalid messages JSON: %s near offset %ld",
                                msg, at ? (long)at : -1L);
}

static void skip_ws(const char **p) {
    while (**p == ' ' || **p == '\t' || **p == '\n' || **p == '\r') (*p)++;
}

static int hex4(const char *p, uint32_t *out) {
    uint32_t v = 0;
    for (int i = 0; i < 4; i++) {
        char c = p[i];
        v <<= 4;
        if (c >= '0' && c <= '9') v |= (uint32_t)(c - '0');
        else if (c >= 'a' && c <= 'f') v |= (uint32_t)(c - 'a' + 10);
        else if (c >= 'A' && c <= 'F') v |= (uint32_t)(c - 'A' + 10);
        else return -1;
    }
    *out = v;
    return 0;
}

static size_t utf8_put(uint32_t cp, char *o) {
    if (cp < 0x80) { o[0] = (char)cp; return 1; }
    if (cp < 0x800) { o[0] = (char)(0xC0 | (cp >> 6)); o[1] = (char)(0x80 | (cp & 0x3F)); return 2; }
    if (cp < 0x10000) {
        o[0] = (char)(0xE0 | (cp >> 12)); o[1] = (char)(0x80 | ((cp >> 6) & 0x3F));
        o[2] = (char)(0x80 | (cp & 0x3F)); return 3;
    }
    o[0] = (char)(0xF0 | (cp >> 18)); o[1] = (char)(0x80 | ((cp >> 12) & 0x3F));
    o[2] = (char)(0x80 | ((cp >> 6) & 0x3F)); o[3] = (char)(0x80 | (cp & 0x3F));
    return 4;
}

/* Parses one JSON string into a malloc'd NUL-terminated UTF-8 buffer. */
static char *parse_string(const char **p, char *err, size_t errlen) {
    const char *start = *p;
    skip_ws(p);
    if (**p != '"') { json_err(err, errlen, "expected a string", start); return NULL; }
    (*p)++;
    size_t cap = 64, len = 0;
    char *o = (char *)malloc(cap);
    if (!o) { json_err(err, errlen, "out of memory", start); return NULL; }
    while (**p && **p != '"') {
        if (len + 8 >= cap) {
            cap *= 2;
            char *n = (char *)realloc(o, cap);
            if (!n) { free(o); json_err(err, errlen, "out of memory", start); return NULL; }
            o = n;
        }
        if (**p != '\\') { o[len++] = *(*p)++; continue; }
        (*p)++;
        char e = *(*p)++;
        switch (e) {
            case '"': o[len++] = '"'; break;
            case '\\': o[len++] = '\\'; break;
            case '/': o[len++] = '/'; break;
            case 'b': o[len++] = '\b'; break;
            case 'f': o[len++] = '\f'; break;
            case 'n': o[len++] = '\n'; break;
            case 'r': o[len++] = '\r'; break;
            case 't': o[len++] = '\t'; break;
            case 'u': {
                uint32_t cp;
                if (hex4(*p, &cp) != 0) { free(o); json_err(err, errlen, "bad \\u escape", start); return NULL; }
                *p += 4;
                if (cp >= 0xD800 && cp <= 0xDBFF && (*p)[0] == '\\' && (*p)[1] == 'u') {
                    uint32_t lo;
                    if (hex4(*p + 2, &lo) == 0 && lo >= 0xDC00 && lo <= 0xDFFF) {
                        cp = 0x10000u + ((cp - 0xD800u) << 10) + (lo - 0xDC00u);
                        *p += 6;
                    }
                }
                len += utf8_put(cp, o + len);
                break;
            }
            default:
                free(o); json_err(err, errlen, "unknown escape", start); return NULL;
        }
    }
    if (**p != '"') { free(o); json_err(err, errlen, "unterminated string", start); return NULL; }
    (*p)++;
    o[len] = '\0';
    return o;
}

/* Skips one arbitrary JSON value (used for object keys we ignore). */
static bool skip_value(const char **p, int depth) {
    if (depth > 32) return false;
    skip_ws(p);
    char c = **p;
    if (c == '"') { char *s = parse_string(p, NULL, 0); if (!s) return false; free(s); return true; }
    if (c == '{' || c == '[') {
        char close = c == '{' ? '}' : ']';
        (*p)++;
        skip_ws(p);
        if (**p == close) { (*p)++; return true; }
        for (;;) {
            if (c == '{') {
                char *k = parse_string(p, NULL, 0);
                if (!k) return false;
                free(k);
                skip_ws(p);
                if (*(*p)++ != ':') return false;
            }
            if (!skip_value(p, depth + 1)) return false;
            skip_ws(p);
            if (**p == ',') { (*p)++; skip_ws(p); continue; }
            if (**p == close) { (*p)++; return true; }
            return false;
        }
    }
    if (c == '-' || (c >= '0' && c <= '9') || c == 't' || c == 'f' || c == 'n') {
        while (**p && **p != ',' && **p != '}' && **p != ']' &&
               **p != ' ' && **p != '\t' && **p != '\n' && **p != '\r') (*p)++;
        return true;
    }
    return false;
}

int hy4_chat_parse_messages_json(const char *json, hy4_chat_message **out,
                                 char *err, size_t errlen) {
    *out = NULL;
    if (!json) { json_err(err, errlen, "null input", NULL); return -1; }
    const char *p = json;
    skip_ws(&p);
    if (*p++ != '[') { json_err(err, errlen, "expected '['", json); return -1; }
    uint32_t cap = 8, n = 0;
    hy4_chat_message *v = (hy4_chat_message *)calloc(cap, sizeof(*v));
    if (!v) { json_err(err, errlen, "out of memory", json); return -1; }
    char *role = NULL, *content = NULL; /* owned until stored in v[n] */
    skip_ws(&p);
    if (*p == ']') { p++; }
    else {
        for (;;) {
            if (*p++ != '{') { json_err(err, errlen, "expected '{'", json); goto fail; }
            role = content = NULL;
            skip_ws(&p);
            if (*p == '}') { p++; }
            else {
                for (;;) {
                    char *key = parse_string(&p, err, errlen);
                    if (!key) goto fail;
                    skip_ws(&p);
                    if (*p++ != ':') { free(key); json_err(err, errlen, "expected ':'", json); goto fail; }
                    if (strcmp(key, "role") == 0 || strcmp(key, "content") == 0) {
                        char *val = parse_string(&p, err, errlen);
                        if (!val) { free(key); goto fail; }
                        if (strcmp(key, "role") == 0) { free(role); role = val; }
                        else { free(content); content = val; }
                    } else if (!skip_value(&p, 0)) {
                        free(key); json_err(err, errlen, "bad value", json); goto fail;
                    }
                    free(key);
                    skip_ws(&p);
                    if (*p == ',') { p++; skip_ws(&p); continue; }
                    if (*p == '}') { p++; break; }
                    json_err(err, errlen, "expected ',' or '}'", json); goto fail;
                }
            }
            if (!role || !content) {
                json_err(err, errlen, "message needs role and content", json); goto fail;
            }
            if (n == cap) {
                cap *= 2;
                hy4_chat_message *nv = (hy4_chat_message *)realloc(v, (size_t)cap * sizeof(*v));
                if (!nv) { json_err(err, errlen, "out of memory", json); goto fail; }
                v = nv;
                memset(v + n, 0, (size_t)(cap - n) * sizeof(*v));
            }
            v[n].role = role;
            v[n].content = content;
            role = content = NULL; /* ownership moved into v[] */
            n++;
            skip_ws(&p);
            if (*p == ',') { p++; skip_ws(&p); continue; }
            if (*p == ']') { p++; break; }
            json_err(err, errlen, "expected ',' or ']'", json); goto fail;
        }
    }
    skip_ws(&p);
    if (*p != '\0') { json_err(err, errlen, "trailing data", json); goto fail; }
    if (n == 0) { json_err(err, errlen, "empty message list", json); goto fail; }
    *out = v;
    return (int)n;

fail:
    free(role);
    free(content);
    hy4_chat_messages_free(v, n);
    return -1;
}

void hy4_chat_messages_free(hy4_chat_message *msgs, uint32_t n_msgs) {
    if (!msgs) return;
    for (uint32_t i = 0; i < n_msgs; i++) {
        free((void *)msgs[i].role);
        free((void *)msgs[i].content);
    }
    free(msgs);
}
