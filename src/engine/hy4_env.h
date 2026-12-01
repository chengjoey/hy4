/* hy4_env.h - environment variable lookup with legacy-name fallback.
 *
 * Some runtime switches were renamed for the public release (for example
 * HY4_PREFIX_CACHE_DIR, formerly HY4_ST24_CACHE_DIR). The old names keep
 * working; when both are set, the new name wins. Header-only, host code only.
 */
#ifndef HY4_ENV_H
#define HY4_ENV_H

#include <stdlib.h>

/* getenv(name), falling back to getenv(legacy) when `name` is unset. */
static inline const char *hy4_getenv_compat(const char *name, const char *legacy) {
    const char *v = getenv(name);
    if (v) return v;
    return legacy ? getenv(legacy) : NULL;
}

/* setenv(name, value, 0) unless the caller already set `name` or `legacy`. */
static inline void hy4_setenv_default(const char *name, const char *legacy, const char *value) {
    if (getenv(name) || (legacy && getenv(legacy))) return;
    setenv(name, value, 0);
}

#endif /* HY4_ENV_H */
