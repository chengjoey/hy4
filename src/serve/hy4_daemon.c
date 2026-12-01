/* opt-in daemon hardening (pure C helper + model-free selftest).
 *
 *
 *
 * This file performs NO filesystem access, NO network access, NO CUDA work,
 * NO allocation of model state and NO wall-clock measurement. It only
 * parses a bounded HTTP head, compares two bounded byte strings in a
 * structurally constant-time way, and manages ONE async-signal-safe stop
 * flag. See A25-1/A25-2 for why TLS and concurrency are NOT here.
 */
#include "hy4_daemon.h"

#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include "hy4_env.h"

/* ------------------------------------------------------------------ *
 * Async-signal-safe stop flag (I7)
 * ------------------------------------------------------------------ */
static volatile sig_atomic_t g_stop = 0;

static void st25_on_stop(int sig) {
    (void)sig;
    g_stop = 1;                 /* the ONLY statement in the handler */
}

int hy4_daemon_install_handlers(void) {
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = st25_on_stop;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;             /* deliberately NO SA_RESTART (C25-2) */
    if (sigaction(SIGINT, &sa, NULL) != 0) return -1;
    if (sigaction(SIGTERM, &sa, NULL) != 0) return -1;
    return 0;
}

int hy4_daemon_stop_requested(void) { return (int)g_stop; }

int hy4_daemon_stay_alive(void) {
    const char *v = hy4_getenv_compat(HY4_DAEMON_ENV_ALIVE, HY4_DAEMON_ENV_ALIVE_LEGACY);
    return (v && strcmp(v, "1") == 0) ? 1 : 0;
}

/* ------------------------------------------------------------------ *
 * Token configuration: fail closed, never a silent downgrade (I5)
 * ------------------------------------------------------------------ */
int hy4_daemon_auth_init(hy4_daemon_auth *a) {
    if (!a) return -1;
    memset(a, 0, sizeof(*a));
    const char *v = hy4_getenv_compat(HY4_DAEMON_ENV_TOKEN, HY4_DAEMON_ENV_TOKEN_LEGACY);
    if (!v || !*v) return 0;                 /* unset / empty => OFF */
    size_t n = strlen(v);
    if (n < 1 || n > HY4_DAEMON_TOKEN_MAX) return -1;
    for (size_t i = 0; i < n; i++) {
        unsigned char ch = (unsigned char)v[i];
        if (ch < 0x21 || ch > 0x7E) return -1;   /* whitespace/control/8-bit */
    }
    memcpy(a->token, v, n);
    a->token[n] = '\0';
    a->len = n;
    a->enabled = 1;
    return 0;
}

/* ------------------------------------------------------------------ *
 * Structurally constant-time comparison (C25-4, I6)
 *
 * NO data-dependent early return: the length/overflow mismatch only
 * contributes one bit to the INITIAL accumulator, and the complete
 * HY4_DAEMON_CMP_LEN loop always runs. Over-long inputs cannot alias onto
 * a short equal pair because the overflow bit stays set.
 * ------------------------------------------------------------------ */
uint8_t hy4_st25_ct_eq(const char *a, size_t na, const char *b, size_t nb) {
    unsigned char x[HY4_DAEMON_CMP_LEN];
    unsigned char y[HY4_DAEMON_CMP_LEN];
    memset(x, 0, sizeof(x));
    memset(y, 0, sizeof(y));

    volatile unsigned acc =
        (unsigned)(na != nb || na > HY4_DAEMON_CMP_LEN ||
                   nb > HY4_DAEMON_CMP_LEN);

    size_t ca = na < HY4_DAEMON_CMP_LEN ? na : HY4_DAEMON_CMP_LEN;
    size_t cb = nb < HY4_DAEMON_CMP_LEN ? nb : HY4_DAEMON_CMP_LEN;
    if (a && ca) memcpy(x, a, ca);
    if (b && cb) memcpy(y, b, cb);

    for (size_t i = 0; i < HY4_DAEMON_CMP_LEN; i++)
        acc |= (unsigned)(x[i] ^ y[i]);
    return acc == 0 ? (uint8_t)1 : (uint8_t)0;
}

/* ------------------------------------------------------------------ *
 * Bounded HTTP-head Authorization parser (A25-4, I4)
 * ------------------------------------------------------------------ */
int hy4_daemon_auth_check(const hy4_daemon_auth *a,
                          const char *head, size_t hlen) {
    if (!hy4_daemon_auth_required(a)) return 1;   /* OFF: zero inspection */
    if (!head || hlen < 14) return 0;

    const char *p = head;
    const char *end = head + hlen;
    char cand[HY4_DAEMON_TOKEN_MAX + 1];
    size_t n = 0;
    int found = 0;

    while (p < end) {
        const char *eol = p;
        while (eol + 1 < end && !(eol[0] == '\r' && eol[1] == '\n')) eol++;
        size_t linelen = (size_t)(eol - p);

        if (linelen >= 14 &&
            strncasecmp(p, "Authorization", 13) == 0 && p[13] == ':') {
            if (found) return 0;                   /* duplicate header */
            const char *v = p + 14;
            const char *vend = p + linelen;
            while (v < vend && (*v == ' ' || *v == '\t')) v++;
            size_t vlen = (size_t)(vend - v);
            if (vlen < 8 || memcmp(v, "Bearer ", 7) != 0) return 0;

            const char *t = v + 7;
            n = vlen - 7;
            if (n < 1 || n > HY4_DAEMON_TOKEN_MAX) return 0;
            for (size_t i = 0; i < n; i++) {
                unsigned char ch = (unsigned char)t[i];
                if (ch < 0x21 || ch > 0x7E) return 0;
            }
            memcpy(cand, t, n);
            cand[n] = '\0';
            found = 1;
        }
        if (eol + 1 >= end) break;
        p = eol + 2;
    }
    if (!found) return 0;
    return hy4_st25_ct_eq(cand, n, a->token, a->len) ? 1 : 0;
}

/* ------------------------------------------------------------------ *
 * Model-free contract selftest (G0 / G2 / G3)
 * ------------------------------------------------------------------ */
#define ST25_TEST_TOKEN "s3cr3t-token"

static int g_checks = 0, g_pass = 0;
#define CHK(name, expr) do {                                              \
    int ok_ = (expr) ? 1 : 0;                                            \
    g_checks++; g_pass += ok_;                                           \
    printf("=== ST25 CHECK n=%d name=%s pass=%d\n",                     \
           g_checks, (name), ok_);                                       \
} while (0)

static int head_has(const char *head, const char *needle) {
    return strstr(head, needle) != NULL;
}

int hy4_daemon_selftest(void) {
    g_checks = 0; g_pass = 0;

    /* ---- comparison: identical / different / length / overflow ---- */
    CHK("ct_empty_equal",   hy4_st25_ct_eq("", 0, "", 0) == 1);
    CHK("ct_short_equal",   hy4_st25_ct_eq("abc", 3, "abc", 3) == 1);
    CHK("ct_prefix_equal",  hy4_st25_ct_eq("prefix-token", 12,
                                           "prefix-token", 12) == 1);
    char t128[HY4_DAEMON_TOKEN_MAX + 1];
    memset(t128, 'Z', HY4_DAEMON_TOKEN_MAX);
    t128[HY4_DAEMON_TOKEN_MAX] = '\0';
    CHK("ct_128_equal",     hy4_st25_ct_eq(t128, 128, t128, 128) == 1);
    CHK("ct_first_diff",    hy4_st25_ct_eq("abc", 3, "xbc", 3) == 0);
    CHK("ct_last_diff",     hy4_st25_ct_eq("abc", 3, "abx", 3) == 0);
    CHK("ct_length_diff",   hy4_st25_ct_eq("abc", 3, "abcd", 4) == 0);
    CHK("ct_prefix_diff",   hy4_st25_ct_eq("abc", 3, "abcdef", 6) == 0);
    CHK("ct_empty_vs_full", hy4_st25_ct_eq("", 0, "abc", 3) == 0);
    char big[HY4_DAEMON_CMP_LEN + 8];
    memset(big, 'Q', sizeof(big) - 1);
    big[sizeof(big) - 1] = '\0';
    CHK("ct_overflow",      hy4_st25_ct_eq(big, sizeof(big) - 1,
                                           big, sizeof(big) - 1) == 0);
    CHK("ct_null_a",        hy4_st25_ct_eq(NULL, 3, "abc", 3) == 0);

    /* ---- configuration: unset / empty / valid / fail-closed ---- */
    hy4_daemon_auth a;
    unsetenv(HY4_DAEMON_ENV_TOKEN);
    unsetenv(HY4_DAEMON_ENV_ALIVE);
    unsetenv(HY4_DAEMON_ENV_TOKEN_LEGACY);
    unsetenv(HY4_DAEMON_ENV_ALIVE_LEGACY);
    CHK("config_unset",   hy4_daemon_auth_init(&a) == 0 && a.enabled == 0);
    const char *off_head = "GET /health HTTP/1.1\r\n\r\n";
    CHK("auth_off_allows",
        hy4_daemon_auth_check(&a, off_head, strlen(off_head)) == 1);
    setenv(HY4_DAEMON_ENV_TOKEN, "", 1);
    CHK("config_empty",   hy4_daemon_auth_init(&a) == 0 && a.enabled == 0);
    setenv(HY4_DAEMON_ENV_TOKEN, ST25_TEST_TOKEN, 1);
    CHK("config_valid",   hy4_daemon_auth_init(&a) == 0 &&
                          a.enabled == 1 &&
                          a.len == strlen(ST25_TEST_TOKEN));
    CHK("auth_required",  hy4_daemon_auth_required(&a) == 1);

    /* ---- HTTP head parser: acceptance and EIGHT named rejections ---- */
    const char *ok_head =
        "POST /v1/chat HTTP/1.1\r\nHost: localhost\r\n"
        "Authorization: Bearer " ST25_TEST_TOKEN "\r\n"
        "Content-Length: 2\r\n\r\n";
    CHK("auth_correct",   hy4_daemon_auth_check(&a, ok_head,
                                                strlen(ok_head)) == 1);
    const char *case_head =
        "GET /health HTTP/1.1\r\naUtHoRiZaTiOn: Bearer "
        ST25_TEST_TOKEN "\r\n\r\n";
    CHK("auth_header_ci", hy4_daemon_auth_check(&a, case_head,
                                                strlen(case_head)) == 1);
    const char *extra_head =
        "GET /health HTTP/1.1\r\nHost: localhost\r\nX-Nope: 1\r\n"
        "Authorization: Bearer " ST25_TEST_TOKEN "\r\n\r\n";
    CHK("auth_extra_hdr", hy4_daemon_auth_check(&a, extra_head,
                                                strlen(extra_head)) == 1);
    const char *missing = "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n";
    CHK("auth_missing",   hy4_daemon_auth_check(&a, missing,
                                                strlen(missing)) == 0);
    const char *wrongtok =
        "POST /v1/chat HTTP/1.1\r\nAuthorization: Bearer wrong-token\r\n\r\n";
    CHK("auth_wrong_tok", hy4_daemon_auth_check(&a, wrongtok,
                                                strlen(wrongtok)) == 0);
    const char *basic =
        "POST /v1/chat HTTP/1.1\r\nAuthorization: Basic "
        ST25_TEST_TOKEN "\r\n\r\n";
    CHK("auth_wrong_scheme", hy4_daemon_auth_check(&a, basic,
                                                   strlen(basic)) == 0);
    const char *lower =
        "POST /v1/chat HTTP/1.1\r\nAuthorization: bearer "
        ST25_TEST_TOKEN "\r\n\r\n";
    CHK("auth_lower_scheme", hy4_daemon_auth_check(&a, lower,
                                                   strlen(lower)) == 0);
    const char *emptytok =
        "POST /v1/chat HTTP/1.1\r\nAuthorization: Bearer \r\n\r\n";
    CHK("auth_empty_tok", hy4_daemon_auth_check(&a, emptytok,
                                                strlen(emptytok)) == 0);
    const char *spacetok =
        "POST /v1/chat HTTP/1.1\r\nAuthorization: Bearer has space\r\n\r\n";
    CHK("auth_space_tok", hy4_daemon_auth_check(&a, spacetok,
                                                strlen(spacetok)) == 0);
    char longtok[HY4_DAEMON_TOKEN_MAX + 2];
    memset(longtok, 'A', HY4_DAEMON_TOKEN_MAX + 1);
    longtok[HY4_DAEMON_TOKEN_MAX + 1] = '\0';
    char bighead[512];
    snprintf(bighead, sizeof(bighead),
             "POST /v1/chat HTTP/1.1\r\nAuthorization: Bearer %s\r\n\r\n",
             longtok);
    CHK("auth_overlong",  hy4_daemon_auth_check(&a, bighead,
                                                strlen(bighead)) == 0);
    const char *dup_head =
        "POST /v1/chat HTTP/1.1\r\n"
        "Authorization: Bearer " ST25_TEST_TOKEN "\r\n"
        "Authorization: Bearer " ST25_TEST_TOKEN "\r\n\r\n";
    CHK("auth_duplicate", hy4_daemon_auth_check(&a, dup_head,
                                                strlen(dup_head)) == 0);
    CHK("auth_null_head", hy4_daemon_auth_check(&a, NULL, 0) == 0);
    CHK("auth_shape",     head_has(ok_head, "Authorization: Bearer ") == 1);

    /* ---- malformed configuration FAILS CLOSED ---- */
    setenv(HY4_DAEMON_ENV_TOKEN, "has space", 1);
    CHK("config_space_rejected",   hy4_daemon_auth_init(&a) == -1);
    setenv(HY4_DAEMON_ENV_TOKEN, "ab\001cd", 1);
    CHK("config_control_rejected", hy4_daemon_auth_init(&a) == -1);
    setenv(HY4_DAEMON_ENV_TOKEN, longtok, 1);
    CHK("config_overlong_rejected", hy4_daemon_auth_init(&a) == -1);
    setenv(HY4_DAEMON_ENV_TOKEN, t128, 1);
    CHK("config_128_enabled",      hy4_daemon_auth_init(&a) == 0 &&
                                   a.enabled == 1 && a.len == 128);
    unsetenv(HY4_DAEMON_ENV_TOKEN);

    /* ---- lifecycle env + async-signal-safe handler ---- */
    CHK("alive_unset",    hy4_daemon_stay_alive() == 0);
    setenv(HY4_DAEMON_ENV_ALIVE, "1", 1);
    CHK("alive_one",      hy4_daemon_stay_alive() == 1);
    setenv(HY4_DAEMON_ENV_ALIVE, "0", 1);
    CHK("alive_zero",     hy4_daemon_stay_alive() == 0);
    unsetenv(HY4_DAEMON_ENV_ALIVE);
    CHK("stop_initial",   hy4_daemon_stop_requested() == 0);
    CHK("handlers_ok",    hy4_daemon_install_handlers() == 0);
    /* A REAL signal to the REAL handler; the flag is the only side effect.
     * The selftest process exits immediately afterwards. */
    raise(SIGTERM);
    CHK("stop_after_sig", hy4_daemon_stop_requested() == 1);

    printf("=== ST25 SELFTEST checks=%d pass=%d verdict=%s\n",
           g_checks, g_pass, g_pass == g_checks ? "PASS" : "FAIL");
    return g_pass == g_checks ? 0 : 1;
}
