/* hy4_tokenizer.c - GPT-2 byte-level BPE tokenizer for Hy4 (pre=hy_v4).
 *
 * See hy4_tokenizer.h for the pipeline overview. Everything here is
 * derived from llama.cpp's llm_tokenizer_bpe / unicode_regex_split in the
 * Strata vendored fork (src/llama-vocab.cpp, src/unicode.cpp) that this
 * project already uses as its correctness reference, but implemented in
 * plain C with no C++ regex dependency:
 *
 *  - llama.cpp "collapses" every non-ASCII codepoint into one byte based
 *    on its Unicode category before running the pre-tokenizer regexes
 *    (unicode.cpp: k_ucat_cpt / k_ucat_map / text_collapsed). We do the
 *    same, using hy4_unicode_flags.h (extracted from that fork's
 *    unicode-data.cpp), and implement the three hy_v4 regexes directly
 *    as a small hand-written matcher instead of pulling in std::regex.
 *  - regex 1: \p{N}{1,3}
 *    regex 2: [一-龥぀-ゟ゠-ヿ]+          (CJK / kana, on raw codepoints)
 *    regex 3: [!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+
 *             |[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+
 *             | ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
 *    They are applied IN ORDER, each one further subdividing the pieces
 *    produced by the previous one (unicode_regex_split loops over
 *    regex_exprs, feeding bpe_offsets forward). Unmatched gaps between
 *    regex matches become pieces of their own, exactly like
 *    unicode_regex_split_stl's regex_iterator loop.
 *  - std::regex is ECMAScript leftmost-first: alternatives are tried in
 *    order and each is greedy, with backtracking only inside that one
 *    alternative. match_at() below mirrors that for these fixed patterns.
 *
 * This is deliberately a correctness-first implementation: the vocab
 * and merge tables are hash-indexed, but the BPE merge loop is a simple
 * repeated linear scan for the lowest-ranked adjacent pair (pieces are
 * short). Later work can optimize it once generation throughput matters. */

#include "hy4_tokenizer.h"
#include "hy4_unicode_flags.h"

#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---------------------------------------------------------------- helpers */

#define FAIL(...) do { if (err && errlen) snprintf(err, errlen, __VA_ARGS__); return NULL; } while (0)

static void *xmalloc(size_t n) { void *p = malloc(n ? n : 1); return p; }
static void *xcalloc(size_t n, size_t sz) { return calloc(n ? n : 1, sz ? sz : 1); }

static bool str_eq(const hy4_str *s, const char *lit) {
    size_t n = strlen(lit);
    return s->len == n && memcmp(s->ptr, lit, n) == 0;
}

static uint64_t fnv1a(const char *p, uint64_t n) {
    uint64_t h = 14695981039346656037ull;
    for (uint64_t i = 0; i < n; i++) {
        h ^= (unsigned char)p[i];
        h *= 1099511628211ull;
    }
    return h;
}

static uint32_t next_pow2(uint32_t n) {
    uint32_t p = 1;
    while (p < n && p < (1u << 30)) p <<= 1;
    return p;
}

/* UTF-8 decode one codepoint. Invalid sequences decode to U+FFFD and
 * consume one byte, matching unicode.cpp's unicode_cpts_from_utf8. */
static uint32_t utf8_next(const char *s, size_t n, size_t *used) {
    unsigned char c = (unsigned char)s[0];
    if (c < 0x80) { *used = 1; return c; }
    int need;
    uint32_t cp;
    if ((c & 0xE0) == 0xC0)      { need = 2; cp = c & 0x1Fu; }
    else if ((c & 0xF0) == 0xE0) { need = 3; cp = c & 0x0Fu; }
    else if ((c & 0xF8) == 0xF0) { need = 4; cp = c & 0x07u; }
    else                          { *used = 1; return 0xFFFDu; }
    if (n < (size_t)need) { *used = 1; return 0xFFFDu; }
    for (int i = 1; i < need; i++) {
        unsigned char d = (unsigned char)s[i];
        if ((d & 0xC0) != 0x80) { *used = 1; return 0xFFFDu; }
        cp = (cp << 6) | (d & 0x3Fu);
    }
    *used = (size_t)need;
    return cp;
}

static int utf8_put(uint32_t cp, char out[4]) {
    if (cp <= 0x7F) { out[0] = (char)cp; return 1; }
    if (cp <= 0x7FF) {
        out[0] = (char)(0xC0 | (cp >> 6)); out[1] = (char)(0x80 | (cp & 0x3F));
        return 2;
    }
    if (cp <= 0xFFFF) {
        out[0] = (char)(0xE0 | (cp >> 12));
        out[1] = (char)(0x80 | ((cp >> 6) & 0x3F));
        out[2] = (char)(0x80 | (cp & 0x3F));
        return 3;
    }
    out[0] = (char)(0xF0 | (cp >> 18));
    out[1] = (char)(0x80 | ((cp >> 12) & 0x3F));
    out[2] = (char)(0x80 | ((cp >> 6) & 0x3F));
    out[3] = (char)(0x80 | (cp & 0x3F));
    return 4;
}

/* llama.cpp's unicode_cpt_flags_from_cpt: range table + the extra
 * whitespace set that unicode_cpt_flags_array() ORs in afterwards. */
static uint16_t unicode_flags(uint32_t cpt) {
    if (cpt >= 0x110000u) return HY4_U_UNDEFINED;
    uint32_t lo = 0, hi = HY4_UNICODE_N_RANGES - 1;
    while (lo < hi) {
        uint32_t mid = lo + (hi - lo + 1) / 2;
        if (hy4_unicode_ranges[mid].start <= cpt) lo = mid;
        else hi = mid - 1;
    }
    uint16_t f = hy4_unicode_ranges[lo].flags;
    for (uint32_t i = 0; i < HY4_UNICODE_N_WHITESPACE; i++) {
        if (cpt == hy4_unicode_whitespace[i]) { f |= HY4_U_WHITESPACE; break; }
    }
    return f;
}

/* unicode.cpp's text_collapsed: ASCII stays literal, non-ASCII maps to a
 * single byte by Unicode category (0xD1..0xD5) or whitespace (0x0B). */
static uint8_t collapsed(uint32_t cpt) {
    if (cpt < 128) return (uint8_t)cpt;
    uint16_t f = unicode_flags(cpt);
    if (f & HY4_U_WHITESPACE) return 0x0B;
    switch (f & 0xFF) {  /* k_ucat_cpt looks up the WHOLE category flag */
        case HY4_U_NUMBER:      return 0xD1;
        case HY4_U_LETTER:      return 0xD2;
        case HY4_U_PUNCTUATION: return 0xD3;
        case HY4_U_ACCENT_MARK: return 0xD4;
        case HY4_U_SYMBOL:      return 0xD5;
        default:                return 0xD0;
    }
}

/* Collapsed-representation character classes. The \p{P}/\p{S} regex
 * fragments expand to these ASCII ranges plus the 0xD3/0xD5 stand-ins
 * (unicode.cpp: k_ucat_map). */
static bool is_ascii_alpha(uint8_t c) { return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z'); }
static bool is_ascii_digit(uint8_t c) { return c >= '0' && c <= '9'; }
static bool is_L(uint8_t c) { return is_ascii_alpha(c) || c == 0xD2; }
static bool is_N(uint8_t c) { return is_ascii_digit(c) || c == 0xD1; }
static bool is_M(uint8_t c) { return c == 0xD4; }

static bool is_ascii_p(uint8_t c) {
    return (c >= 0x21 && c <= 0x23) || (c >= 0x25 && c <= 0x2A) ||
           (c >= 0x2C && c <= 0x2F) || (c >= 0x3A && c <= 0x3B) ||
           (c >= 0x3F && c <= 0x40) || (c >= 0x5B && c <= 0x5D) ||
           c == 0x5F || c == 0x7B || c == 0x7D;
}
static bool is_ascii_s(uint8_t c) {
    return c == 0x24 || c == 0x2B || (c >= 0x3C && c <= 0x3E) ||
           c == 0x5E || c == 0x60 || c == 0x7C || c == 0x7E;
}
static bool is_P(uint8_t c) { return c == 0xD3 || is_ascii_p(c); }
static bool is_S(uint8_t c) { return c == 0xD5 || is_ascii_s(c); }
static bool is_ascii_ps(uint8_t c) { return is_ascii_p(c) || is_ascii_s(c); }
static bool is_ws(uint8_t c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f' || c == 0x0B;
}
static bool is_cjk(uint32_t c) {
    return (c >= 0x4E00 && c <= 0x9FFF) ||   /* 一-龥 */
           (c >= 0x3040 && c <= 0x309F) ||   /* ぀-ゟ */
           (c >= 0x30A0 && c <= 0x30FF);     /* ゠-ヿ */
}

typedef struct { uint32_t start, end; } hy4_cpt_range;
typedef struct { hy4_cpt_range *v; uint32_t n, cap; } hy4_range_vec;
typedef struct { int32_t *v; uint32_t n, cap; } hy4_idvec;
typedef struct { char *p; size_t n, cap; } hy4_bytebuf;
typedef struct { uint32_t off, len; bool live; } hy4_symbol;

static void ranges_push(hy4_range_vec *r, uint32_t s, uint32_t e) {
    if (s >= e) return;
    if (r->n == r->cap) {
        r->cap = r->cap ? r->cap * 2 : 32;
        r->v = (hy4_cpt_range *)realloc(r->v, r->cap * sizeof(*r->v));
    }
    r->v[r->n].start = s; r->v[r->n].end = e; r->n++;
}
static void ids_push(hy4_idvec *v, int32_t id) {
    if (v->n == v->cap) {
        v->cap = v->cap ? v->cap * 2 : 64;
        v->v = (int32_t *)realloc(v->v, v->cap * sizeof(*v->v));
    }
    v->v[v->n++] = id;
}
static void bytes_append(hy4_bytebuf *b, const char *p, size_t n) {
    if (b->n + n > b->cap) {
        size_t cap = b->cap ? b->cap : 64;
        while (cap < b->n + n) cap *= 2;
        b->p = (char *)realloc(b->p, cap);
        b->cap = cap;
    }
    memcpy(b->p + b->n, p, n);
    b->n += n;
}

/* ------------------------------------------------------------- structures */

struct hy4_tokenizer {
    hy4_str  *tokens;      /* borrowed pointers into the GGUF mmap */
    uint32_t  n_vocab;
    int32_t  *types;       /* may be NULL */
    hy4_str  *merges;
    uint32_t  n_merges;

    uint32_t  vocab_cap;
    int32_t  *vocab_ht;    /* id+1, 0 = empty */
    uint32_t  merge_cap;
    int32_t  *merge_ht;    /* rank+1, 0 = empty */

    int32_t   bos, eos, pad, unk;
    bool      add_bos, add_eos;

    char      byte_utf8[256][5];
    uint8_t   byte_utf8_len[256];
    int16_t   cpt_to_byte[512];   /* byte-level codepoint -> raw byte, -1 = none */

    uint32_t *special_ids;        /* sorted by token length, descending */
    uint32_t  n_special;
};

static void vocab_insert(hy4_tokenizer *t, uint32_t id) {
    uint64_t h = fnv1a(t->tokens[id].ptr, t->tokens[id].len);
    uint32_t mask = t->vocab_cap - 1, p = (uint32_t)h & mask;
    while (t->vocab_ht[p]) p = (p + 1) & mask;
    t->vocab_ht[p] = (int32_t)id + 1;
}

static int32_t vocab_find(const hy4_tokenizer *t, const char *s, size_t n) {
    uint64_t h = fnv1a(s, n);
    uint32_t mask = t->vocab_cap - 1, p = (uint32_t)h & mask;
    while (t->vocab_ht[p]) {
        int32_t id = t->vocab_ht[p] - 1;
        if (t->tokens[id].len == n && memcmp(t->tokens[id].ptr, s, n) == 0) return id;
        p = (p + 1) & mask;
    }
    return -1;
}

static uint64_t merge_hash(const char *a, size_t la, const char *b, size_t lb) {
    uint64_t h = 14695981039346656037ull;
    for (size_t i = 0; i < la; i++) { h ^= (unsigned char)a[i]; h *= 1099511628211ull; }
    h ^= ' '; h *= 1099511628211ull;
    for (size_t i = 0; i < lb; i++) { h ^= (unsigned char)b[i]; h *= 1099511628211ull; }
    return h;
}

static bool merge_equals(const hy4_str *m, const char *a, size_t la, const char *b, size_t lb) {
    return m->len == la + 1 + lb &&
           memcmp(m->ptr, a, la) == 0 && m->ptr[la] == ' ' &&
           memcmp(m->ptr + la + 1, b, lb) == 0;
}

static int32_t merge_find(const hy4_tokenizer *t, const char *a, size_t la,
                          const char *b, size_t lb) {
    uint64_t h = merge_hash(a, la, b, lb);
    uint32_t mask = t->merge_cap - 1, p = (uint32_t)h & mask;
    while (t->merge_ht[p]) {
        int32_t rank = t->merge_ht[p] - 1;
        if (merge_equals(&t->merges[rank], a, la, b, lb)) return rank;
        p = (p + 1) & mask;
    }
    return -1;
}

bool hy4_tokenizer_is_special(const hy4_tokenizer *t, int32_t id) {
    if (!t || id < 0 || (uint32_t)id >= t->n_vocab) return false;
    if (t->types) return t->types[id] != 1;  /* LLAMA_TOKEN_TYPE_NORMAL == 1 */
    const hy4_str *s = &t->tokens[id];
    return s->len >= 2 && s->ptr[0] == '<' && s->ptr[s->len - 1] == '>';
}

static const hy4_tokenizer *g_sort_t;
static int special_cmp(const void *pa, const void *pb) {
    uint32_t a = *(const uint32_t *)pa, b = *(const uint32_t *)pb;
    uint64_t la = g_sort_t->tokens[a].len, lb = g_sort_t->tokens[b].len;
    if (la != lb) return la > lb ? -1 : 1;
    return a < b ? -1 : (a > b ? 1 : 0);
}

static void build_byte_map(hy4_tokenizer *t) {
    /* GPT-2 bytes_to_unicode (encoder.json): printable ASCII ranges keep
     * their own codepoint, every other byte maps to 256+n in byte order.
     * llama.cpp: unicode_byte_to_utf8_map() / unicode_utf8_to_byte_map(). */
    bool in_bs[256] = { false };
    for (int b = 33; b <= 126; b++) in_bs[b] = true;
    for (int b = 161; b <= 172; b++) in_bs[b] = true;
    for (int b = 174; b <= 255; b++) in_bs[b] = true;
    for (int i = 0; i < 512; i++) t->cpt_to_byte[i] = -1;
    int n = 0;
    for (int b = 0; b < 256; b++) {
        uint32_t cpt = in_bs[b] ? (uint32_t)b : 256u + (uint32_t)n++;
        t->byte_utf8_len[b] = (uint8_t)utf8_put(cpt, t->byte_utf8[b]);
        t->byte_utf8[b][t->byte_utf8_len[b]] = '\0';
        if (cpt < 512) t->cpt_to_byte[cpt] = (int16_t)b;
    }
}

/* ------------------------------------------------------------------- load */

hy4_tokenizer *hy4_tokenizer_load(const hy4_gguf_file *f, char *err, size_t errlen) {
    if (err && errlen) err[0] = '\0';
    if (!f) FAIL("no GGUF file");

    hy4_str model, pre;
    if (!hy4_gguf_get_string(f, "tokenizer.ggml.model", &model))
        FAIL("GGUF has no tokenizer.ggml.model - this looks like the synthetic test GGUF; use --generate-ids instead");
    if (!str_eq(&model, "gpt2"))
        FAIL("unsupported tokenizer.ggml.model (only gpt2/byte-level BPE is implemented)");
    if (!hy4_gguf_get_string(f, "tokenizer.ggml.pre", &pre) || !str_eq(&pre, "hy_v4"))
        FAIL("unsupported tokenizer.ggml.pre (only the hy_v4 three-regex pre-tokenizer is implemented)");

    hy4_tokenizer *t = (hy4_tokenizer *)xcalloc(1, sizeof(*t));
    if (!t) FAIL("out of memory");
    t->bos = t->eos = t->pad = t->unk = -1;
    /* llama.cpp's llama_vocab::impl::add_bos defaults to false
     * (src/llama-vocab.cpp:1831) and the LLAMA_VOCAB_PRE_TYPE_HY_V4
     * regex branch does NOT set it to true. The real Hy4 GGUF also has
     * no tokenizer.ggml.add_bos_token KV. Verified empirically against
     * llama-tokenize --ids: "Hello, world!" is [12433, 11, 3048, 0]
     * with NO leading 120000. Chat prompts therefore carry their own
     * <｜hy_start:opensource｜> special token explicitly. */
    t->add_bos = false;
    t->add_eos = false;

    if (!hy4_gguf_get_string_array(f, "tokenizer.ggml.tokens", &t->tokens, &t->n_vocab) || !t->n_vocab)
        FAIL("GGUF has no tokenizer.ggml.tokens array");
    if (!hy4_gguf_get_string_array(f, "tokenizer.ggml.merges", &t->merges, &t->n_merges))
        FAIL("GGUF has no tokenizer.ggml.merges array");
    hy4_gguf_get_i32_array(f, "tokenizer.ggml.token_type", &t->types, NULL);

    uint32_t u;
    if (hy4_gguf_get_u32(f, "tokenizer.ggml.bos_token_id", &u)) t->bos = (int32_t)u;
    if (hy4_gguf_get_u32(f, "tokenizer.ggml.eos_token_id", &u)) t->eos = (int32_t)u;
    if (hy4_gguf_get_u32(f, "tokenizer.ggml.padding_token_id", &u)) t->pad = (int32_t)u;
    if (hy4_gguf_get_u32(f, "tokenizer.ggml.unknown_token_id", &u)) t->unk = (int32_t)u;
    bool b;
    if (hy4_gguf_get_bool(f, "tokenizer.ggml.add_bos_token", &b)) t->add_bos = b;
    if (hy4_gguf_get_bool(f, "tokenizer.ggml.add_eos_token", &b)) t->add_eos = b;

    /* Hash tables sized at 2x entries to keep linear probing short. */
    t->vocab_cap = next_pow2(t->n_vocab * 2 + 1);
    t->vocab_ht = (int32_t *)xcalloc(t->vocab_cap, sizeof(*t->vocab_ht));
    t->merge_cap = next_pow2(t->n_merges * 2 + 1);
    t->merge_ht = (int32_t *)xcalloc(t->merge_cap, sizeof(*t->merge_ht));
    if (!t->vocab_ht || !t->merge_ht) { hy4_tokenizer_free(t); FAIL("out of memory building hash tables"); }
    for (uint32_t i = 0; i < t->n_vocab; i++) vocab_insert(t, i);
    for (uint32_t i = 0; i < t->n_merges; i++) {
        uint64_t h = fnv1a(t->merges[i].ptr, t->merges[i].len);
        uint32_t mask = t->merge_cap - 1, p = (uint32_t)h & mask;
        while (t->merge_ht[p]) p = (p + 1) & mask;
        t->merge_ht[p] = (int32_t)i + 1;
    }

    build_byte_map(t);

    t->special_ids = (uint32_t *)xmalloc(t->n_vocab * sizeof(*t->special_ids));
    if (!t->special_ids) { hy4_tokenizer_free(t); FAIL("out of memory building special-token list"); }
    for (uint32_t i = 0; i < t->n_vocab; i++) {
        if (hy4_tokenizer_is_special(t, (int32_t)i)) t->special_ids[t->n_special++] = i;
    }
    g_sort_t = t;
    qsort(t->special_ids, t->n_special, sizeof(*t->special_ids), special_cmp);
    g_sort_t = NULL;
    return t;
}

void hy4_tokenizer_free(hy4_tokenizer *t) {
    if (!t) return;
    free(t->tokens);
    free(t->merges);
    free(t->types);
    free(t->vocab_ht);
    free(t->merge_ht);
    free(t->special_ids);
    free(t);
}

uint32_t hy4_tokenizer_n_vocab(const hy4_tokenizer *t) { return t ? t->n_vocab : 0; }
int32_t  hy4_tokenizer_bos(const hy4_tokenizer *t) { return t ? t->bos : -1; }
int32_t  hy4_tokenizer_eos(const hy4_tokenizer *t) { return t ? t->eos : -1; }

const char *hy4_tokenizer_token_text(const hy4_tokenizer *t, int32_t id) {
    static char buf[512];
    if (!t || id < 0 || (uint32_t)id >= t->n_vocab) return "<?>";
    const hy4_str *s = &t->tokens[id];
    size_t n = s->len < sizeof(buf) - 1 ? (size_t)s->len : sizeof(buf) - 1;
    memcpy(buf, s->ptr, n);
    buf[n] = '\0';
    return buf;
}

/* ------------------------------------------------------- pre-tokenization */

/* Returns the length (in codepoints) of the first regex match at `p`
 * inside [p,e), or 0 if no alternative matches. */
static uint32_t match_at(int rid, const uint8_t *C, const uint32_t *cpts,
                         uint32_t p, uint32_t e) {
    if (p >= e) return 0;

    if (rid == 0) {  /* \p{N}{1,3} */
        uint32_t k = 0;
        while (k < 3 && p + k < e && is_N(C[p + k])) k++;
        return k;
    }
    if (rid == 1) {  /* [一-龥぀-ゟ゠-ヿ]+ - matches on REAL codepoints */
        uint32_t k = 0;
        while (p + k < e && is_cjk(cpts[p + k])) k++;
        return k;
    }

    /* rid == 2: alternatives in ECMAScript leftmost-first order. */
    uint8_t c = C[p];

    /* [!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+ */
    if (is_ascii_ps(c) && p + 1 < e && is_ascii_alpha(C[p + 1])) {
        uint32_t k = 1;
        while (p + k < e && is_ascii_alpha(C[p + k])) k++;
        return k;
    }

    /* [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+ - the optional prefix is
     * greedy, so try WITH it first, then backtrack to the prefix-less
     * form (std::regex would do the same inside this one alternative). */
    {
        bool prefix_ok = !is_L(c) && !is_P(c) && !is_S(c) && c != '\r' && c != '\n';
        if (prefix_ok && p + 1 < e && (is_L(C[p + 1]) || is_M(C[p + 1]))) {
            uint32_t k = 2;
            while (p + k < e && (is_L(C[p + k]) || is_M(C[p + k]))) k++;
            return k;
        }
        if (is_L(c) || is_M(c)) {
            uint32_t k = 1;
            while (p + k < e && (is_L(C[p + k]) || is_M(C[p + k]))) k++;
            return k;
        }
    }

    /* ' ?'[\p{P}\p{S}]+[\r\n]* */
    {
        uint32_t q = p + (c == ' ' ? 1u : 0u);
        if (q < e && (is_P(C[q]) || is_S(C[q]))) {
            uint32_t k = q;
            while (k < e && (is_P(C[k]) || is_S(C[k]))) k++;
            while (k < e && (C[k] == '\r' || C[k] == '\n')) k++;
            return k - p;
        }
    }

    /* \s*[\r\n]+  /  \s+(?!\S)  /  \s+ */
    {
        uint32_t k = p, last_nl = 0;
        while (k < e && is_ws(C[k])) {
            if (C[k] == '\r' || C[k] == '\n') last_nl = k + 1;
            k++;
        }
        if (last_nl > p) return last_nl - p;          /* \s*[\r\n]+ */
        uint32_t W = k - p;
        if (W > 0) {
            if (k == e) return W;                     /* \s+ at segment end */
            if (W >= 2) return W - 1;                 /* \s+(?!\S): leave one */
            /* W == 1 followed by \S: all alternatives fail, handled below */
        }
        if (W > 0 && k < e) return W;                 /* \s+ fallback */
    }
    return 0;
}

static void apply_regex(int rid, const hy4_range_vec *src, hy4_range_vec *dst,
                        const uint8_t *C, const uint32_t *cpts) {
    dst->n = 0;
    for (uint32_t r = 0; r < src->n; r++) {
        uint32_t s = src->v[r].start, e = src->v[r].end;
        uint32_t p = s, gap = s;
        while (p < e) {
            uint32_t L = match_at(rid, C, cpts, p, e);
            if (L == 0) { p++; continue; }
            if (p > gap) ranges_push(dst, gap, p);
            ranges_push(dst, p, p + L);
            p += L;
            gap = p;
        }
        if (gap < e) ranges_push(dst, gap, e);
    }
}

/* ---------------------------------------------------------------- BPE */

static void byte_fallback(const hy4_tokenizer *t, const char *s, size_t n, hy4_idvec *out) {
    size_t p = 0;
    while (p < n) {
        size_t used;
        uint32_t cp = utf8_next(s + p, n - p, &used);
        if (cp < 512 && t->cpt_to_byte[cp] >= 0) {
            uint8_t b = (uint8_t)t->cpt_to_byte[cp];
            int32_t id = vocab_find(t, t->byte_utf8[b], t->byte_utf8_len[b]);
            if (id >= 0) ids_push(out, id);
        }
        p += used;
    }
}

static void bpe_piece(const hy4_tokenizer *t, const char *piece, size_t plen, hy4_idvec *out) {
    if (plen == 0) return;
    hy4_bytebuf word = {0};
    for (size_t i = 0; i < plen; i++) {
        uint8_t b = (unsigned char)piece[i];
        bytes_append(&word, t->byte_utf8[b], t->byte_utf8_len[b]);
    }

    hy4_symbol *sym = (hy4_symbol *)xmalloc(word.n * sizeof(*sym));
    if (!sym) { free(word.p); return; }
    uint32_t nsym = 0;
    for (size_t off = 0; off < word.n; ) {
        size_t used;
        utf8_next(word.p + off, word.n - off, &used);
        sym[nsym].off = (uint32_t)off;
        sym[nsym].len = (uint32_t)used;
        sym[nsym].live = true;
        nsym++;
        off += used;
    }

    /* Repeatedly merge the adjacent pair with the lowest merge rank.
     * Equivalent to llama.cpp's priority queue, which re-checks each
     * bigram's text before consuming it (stale entries are skipped). */
    for (;;) {
        int32_t best_rank = INT32_MAX;
        uint32_t bi = 0, bj = 0;
        bool found = false;
        int32_t prev = -1;
        for (uint32_t i = 0; i < nsym; i++) {
            if (!sym[i].live) continue;
            if (prev >= 0) {
                int32_t rank = merge_find(t, word.p + sym[prev].off, sym[prev].len,
                                          word.p + sym[i].off, sym[i].len);
                if (rank >= 0 && rank < best_rank) {
                    best_rank = rank; bi = (uint32_t)prev; bj = i; found = true;
                }
            }
            prev = (int32_t)i;
        }
        if (!found) break;
        sym[bi].len += sym[bj].len;
        sym[bj].live = false;
    }

    for (uint32_t i = 0; i < nsym; i++) {
        if (!sym[i].live) continue;
        const char *s = word.p + sym[i].off;
        size_t n = sym[i].len;
        int32_t id = vocab_find(t, s, n);
        if (id >= 0) ids_push(out, id);
        else byte_fallback(t, s, n, out);
    }
    free(sym);
    free(word.p);
}

static void encode_plain(const hy4_tokenizer *t, const char *text, size_t n, hy4_idvec *out) {
    if (n == 0) return;
    uint32_t *cpts = (uint32_t *)xmalloc((n + 1) * sizeof(*cpts));
    uint32_t *offs = (uint32_t *)xmalloc((n + 1) * sizeof(*offs));
    uint8_t *C = (uint8_t *)xmalloc(n + 1);
    if (!cpts || !offs || !C) { free(cpts); free(offs); free(C); return; }

    uint32_t nc = 0;
    size_t p = 0;
    while (p < n) {
        size_t used;
        uint32_t cp = utf8_next(text + p, n - p, &used);
        cpts[nc] = cp;
        offs[nc] = (uint32_t)p;
        C[nc] = collapsed(cp);
        nc++;
        p += used;
    }
    offs[nc] = (uint32_t)n;

    hy4_range_vec r1 = {0}, r2 = {0};
    ranges_push(&r1, 0, nc);
    apply_regex(0, &r1, &r2, C, cpts);
    apply_regex(1, &r2, &r1, C, cpts);
    apply_regex(2, &r1, &r2, C, cpts);
    for (uint32_t i = 0; i < r2.n; i++) {
        uint32_t s = r2.v[i].start, e = r2.v[i].end;
        bpe_piece(t, text + offs[s], offs[e] - offs[s], out);
    }
    free(r1.v); free(r2.v);
    free(cpts); free(offs); free(C);
}

/* --------------------------------------------------------------- encode */

int hy4_tokenizer_encode(hy4_tokenizer *t, const char *text, bool add_special, int32_t **out) {
    if (out) *out = NULL;
    if (!t || !text || !out) return -1;
    size_t n = strlen(text);
    hy4_idvec ids = {0};

    /* Mirrors llama_tokenize(..., add_special, parse_special): BOS/EOS
     * are only auto-inserted when the caller allows special tokens AND
     * the model metadata asks for them. */
    if (add_special && t->add_bos && t->bos >= 0) ids_push(&ids, t->bos);

    size_t i = 0, seg = 0;
    while (i < n) {
        bool hit = false;
        for (uint32_t k = 0; k < t->n_special; k++) {
            uint32_t id = t->special_ids[k];
            size_t len = (size_t)t->tokens[id].len;
            if (len == 0 || len > n - i) continue;
            if (memcmp(text + i, t->tokens[id].ptr, len) == 0) {
                if (i > seg) encode_plain(t, text + seg, i - seg, &ids);
                ids_push(&ids, (int32_t)id);
                i += len;
                seg = i;
                hit = true;
                break;
            }
        }
        if (!hit) i++;
    }
    if (n > seg) encode_plain(t, text + seg, n - seg, &ids);
    if (add_special && t->add_eos && t->eos >= 0) ids_push(&ids, t->eos);

    *out = ids.v;
    return (int)ids.n;
}

/* --------------------------------------------------------------- decode */

size_t hy4_tokenizer_decode_token(const hy4_tokenizer *t, int32_t id, char *buf, size_t cap) {
    if (!t || !buf || cap == 0 || id < 0 || (uint32_t)id >= t->n_vocab) return 0;
    const hy4_str *s = &t->tokens[id];
    if (hy4_tokenizer_is_special(t, id)) {
        size_t n = s->len < cap ? (size_t)s->len : cap;
        memcpy(buf, s->ptr, n);
        return n;
    }
    size_t p = 0, w = 0;
    while (p < s->len && w < cap) {
        size_t used;
        uint32_t cp = utf8_next(s->ptr + p, (size_t)s->len - p, &used);
        if (cp < 512 && t->cpt_to_byte[cp] >= 0) {
            buf[w++] = (char)(uint8_t)t->cpt_to_byte[cp];
        } else {
            size_t n = used;
            if (w + n > cap) n = cap - w;
            memcpy(buf + w, s->ptr + p, n);
            w += n;
        }
        p += used;
    }
    return w;
}
