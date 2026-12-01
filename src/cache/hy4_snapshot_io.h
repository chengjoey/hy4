#ifndef HY4_SNAPSHOT_IO_H
#define HY4_SNAPSHOT_IO_H

/* cross-process / on-disk KV snapshot serialization (OPT-IN).
 *
 * An opt-in command. ONE switch `--snapshot-io` with four
 * operations (selftest | save | load | probe). Pure C, NO CUDA headers, NO
 * shell, NO temp file, NO request-derived path, NO network. The wire
 * codec is a pure in-memory encode/parse pair so every corruption branch
 * is falsifiable in a model-free selftest that opens no GGUF and writes
 * no file (C23-3).
 *
 * Default OFF: --generate / --chat / --prefix-cache-run / --prefix-gen-run
 * / --serve are UNCHANGED. Cross-backend and cross-model restores are
 * REFUSED, not attempted (C23-1). NO performance claim.
 *.I9, wire
 * format, G0..G8 and decision table.
 */
#include "hy4.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Registered for the REAL-WEIGHT run ONLY. When set, `load` performs a
 * validated restore + tail decode but does NOT build a no-cache baseline;
 * max_abs is then reported as `null` and NO comparison is fabricated. */
#define HY4_SNAPSHOT_IO_SKIP_BASELINE   0x1

/* Codec + file round-trip only, no engine open (local front-end smoke). */
#define HY4_SNAPSHOT_IO_FRONTEND_ONLY   0x2

/* Model-free codec contract selftest. Opens NO model and writes NO file.
 * Returns 0 only if every check passes; prints `=== ST23 UNIT` lines. */
int hy4_snapshot_io_selftest(void);

/* Driver behind `--snapshot-io OP [MODEL] [PATH] [IDS] [PREFIX] [FLAGS]`.
 * op is one of "selftest" (everything else ignored), "save", "load",
 * "probe". force_cpu mirrors the --serve HY4_BACKEND=cpu convention.
 * Returns 0 only on a PASS; every failure prints a named reason. */
int hy4_engine_snapshot_run(const char *op, const char *model_path,
                            const char *path, const char *ids_csv,
                            int prefix, int force_cpu, int flags);

#ifdef __cplusplus
}
#endif

#endif /* HY4_SNAPSHOT_IO_H */
