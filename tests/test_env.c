/* tests/test_env.c - legacy environment variable names keep working.
 *
 *   make test
 */
#include <stdio.h>
#include <string.h>

#include "hy4_env.h"

static int g_fail = 0;

static void check(const char *name, int ok) {
    printf("%-36s %s\n", name, ok ? "PASS" : "FAIL");
    if (!ok) g_fail = 1;
}

static int eq(const char *a, const char *b) {
    return a && b && strcmp(a, b) == 0;
}

int main(void) {
    const char *N = "HY4_TEST_ENV_NEW", *L = "HY4_TEST_ENV_LEGACY";
    unsetenv(N);
    unsetenv(L);
    check("unset -> NULL", hy4_getenv_compat(N, L) == NULL);

    setenv(L, "legacy", 1);
    check("legacy only -> legacy", eq(hy4_getenv_compat(N, L), "legacy"));

    setenv(N, "new", 1);
    check("both set -> new wins", eq(hy4_getenv_compat(N, L), "new"));

    setenv(N, "", 1);
    check("new set but empty -> empty", eq(hy4_getenv_compat(N, L), ""));

    unsetenv(N);
    hy4_setenv_default(N, L, "1");
    check("default skipped when legacy set", getenv(N) == NULL);

    unsetenv(L);
    hy4_setenv_default(N, L, "1");
    check("default applied when both unset", eq(getenv(N), "1"));

    setenv(N, "0", 1);
    hy4_setenv_default(N, L, "1");
    check("default never overrides new", eq(getenv(N), "0"));

    printf("test_env: %s\n", g_fail ? "FAIL" : "ALL PASS");
    return g_fail;
}
