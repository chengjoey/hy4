#ifndef HY4_SERVE_H
#define HY4_SERVE_H

/* opt-in LOOPBACK-ONLY HTTP/1.1 service skeleton.
 *
 * Pure C, host side. Depends only on hy4.h (the public engine/session
 * boundary), hy4_prefix_cache.h, libc and POSIX sockets. NO CUDA headers,
 * NO tensor internals, NO shell, NO TLS and NO concurrency.
 *
 *
 * Prefix-cache persistence adds ONE opt-in, fixed-basename file read/write at startup /
 * shutdown ONLY (HY4_PREFIX_CACHE_DIR); the REQUEST path still writes no file.
 * Daemon hardening adds TWO opt-in, DEFAULT-OFF capabilities: static Bearer auth
 * (HY4_AUTH_TOKEN) and a resident SIGINT/SIGTERM graceful lifecycle
 * (HY4_STAY_ALIVE). Neither changes the default path, and TLS /
 * concurrency remain deliberately unimplemented (A25-1 / A25-2).
 *
 * SSE streaming adds ONE opt-in, DEFAULT-OFF transport variant: a request
 * carrying `"stream":true` gets a close-delimited `text/event-stream`
 * body (one data frame per token + one terminal `event: done` frame).
 * The default Content-Length JSON path, st22_http_head() and every
 * the original contract assertions are UNCHANGED. This is a transport change
 * only: NO batched decode, NO concurrency, NO performance claim.
 */
#include "hy4.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Diagnostic flags, all OFF by default. */
#define HY4_SERVE_SKIP_CACHE     0x1
#define HY4_SERVE_FRONTEND_ONLY  0x2
#define HY4_SERVE_SKIP_BASELINE  0x4

/* Resident server. `port` must be > 1024; the socket is ALWAYS bound to
 * 127.0.0.1. Exits by itself after exactly `max_requests` connections.
 * Returns 0 only when every handled request passed its own contract. */
int hy4_engine_serve(const char *model_path, int port, int max_requests,
                     int force_cpu, int flags);

/* Model-free contract selftest: JSON subset parsing, HTTP response shape,
 * error codes and the shared generation-timeline arithmetic (including the
 * injected early-stop branch). Needs NO GGUF, NO engine, NO socket. */
int hy4_serve_contract_selftest(void);

/* model-free SSE transport contract selftest. NO model,
 * NO socket, NO file. */
int hy4_serve_stream_contract_selftest(void);

#ifdef __cplusplus
}
#endif

#endif
