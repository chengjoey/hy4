#ifndef HY4_DAEMON_H
#define HY4_DAEMON_H

/* opt-in daemon hardening for the loopback --serve endpoint.
 *
 * Opt-in capability, DEFAULT OFF.
 * (Design notes: A25-1..A25-6, C25-1..C25-4,
 * I1..I9, G0..G8). Pure C, NO CUDA headers, NO external library, NO new
 * link flag, NO fork/thread, NO TLS, NO filesystem access at all.
 *
 * TWO capabilities, both read ONLY from the process environment:
 *   1. HY4_AUTH_TOKEN  - static Bearer auth, constant-time compare,
 *      checked BEFORE HTTP routing. A malformed value FAILS CLOSED.
 *   2. HY4_STAY_ALIVE=1 - resident loop + SIGINT/SIGTERM graceful
 *      shutdown (handler writes ONLY a volatile sig_atomic_t).
 *
 * TLS and concurrency are deliberately NOT implemented: A25-1 (no OpenSSL
 * headers on either build machine; zero external linkage) and A25-2 (one
 * CUDA context, one unlocked prefix-cache slot array, one seed counter).
 * This header does NOT make the endpoint production-ready.
 *
 * With both env variables unset, --serve is byte-for-byte behaviourally
 * unchanged: ZERO "=== ST25 " lines are printed (I2).
 * NO wall-clock / timing / performance measurement lives here. C25-4:
 * constant-time comparison is a STRUCTURAL property only.
 */
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define HY4_DAEMON_ENV_TOKEN  "HY4_AUTH_TOKEN"
#define HY4_DAEMON_ENV_ALIVE  "HY4_STAY_ALIVE"
/* Pre-release names, still honoured (see hy4_env.h). */
#define HY4_DAEMON_ENV_TOKEN_LEGACY  "HY4_ST25_AUTH_TOKEN"
#define HY4_DAEMON_ENV_ALIVE_LEGACY  "HY4_ST25_STAY_ALIVE"
#define HY4_DAEMON_TOKEN_MAX  128
#define HY4_DAEMON_CMP_LEN    256
#define HY4_DAEMON_POLL_MS    200

typedef struct {
    int enabled;
    size_t len;
    char token[HY4_DAEMON_TOKEN_MAX + 1];
} hy4_daemon_auth;

/* Read HY4_AUTH_TOKEN once. Returns 0 when the configuration is
 * usable (enabled=0 when unset/empty, enabled=1 for a valid token) and -1
 * for a MALFORMED value (whitespace, control byte or length > 128), which
 * the caller MUST treat as FAIL CLOSED. The token value is never printed. */
int hy4_daemon_auth_init(hy4_daemon_auth *a);

static inline int hy4_daemon_auth_required(const hy4_daemon_auth *a) {
    return (a && a->enabled) ? 1 : 0;
}

/* Parse the `Authorization: Bearer <token>` header out of a COMPLETE,
 * bounded HTTP head. Returns 1 only for a well-formed, matching token.
 * Missing / wrong scheme / wrong token / over-long / whitespace-bearing /
 * duplicate header all return 0. When auth is disabled this returns 1
 * without inspecting the head at all. */
int hy4_daemon_auth_check(const hy4_daemon_auth *a,
                          const char *head, size_t hlen);

/* Fixed-length, branch-free comparison: both inputs are copied into
 * zeroed HY4_DAEMON_CMP_LEN buffers, a length/overflow mismatch bit is
 * folded into the initial accumulator, and EVERY byte is XOR-ORed with
 * NO data-dependent early return. Returns 1 iff equal. No timing is
 * measured and no timing claim is made (C25-4). */
uint8_t hy4_st25_ct_eq(const char *a, size_t na, const char *b, size_t nb);

/* Resident lifecycle. Install handlers ONLY when stay-alive is enabled so
 * the default path's signal semantics are untouched (I2/I7). */
int hy4_daemon_stay_alive(void);
int hy4_daemon_install_handlers(void);
int hy4_daemon_stop_requested(void);

/* MODEL-FREE contract selftest. Opens NO model, NO engine, NO socket and
 * NO file. Prints `=== ST25 SELFTEST checks=N pass=N verdict=PASS|FAIL`.
 * Returns 0 only when every check passes. */
int hy4_daemon_selftest(void);

#ifdef __cplusplus
}
#endif

#endif /* HY4_DAEMON_H */
