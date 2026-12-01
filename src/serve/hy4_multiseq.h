#ifndef HY4_MULTISEQ_H
#define HY4_MULTISEQ_H

/* N-sequence ROUND-ROBIN decode over ONE LIVE session.
 *
 * This is NOT a true batched multi-sequence decode. Each forward still
 * processes exactly ONE sequence's ONE token; sequences are interleaved
 * by restoring independent HOST-RAM KV snapshots into a single session.
 * A26-2 records why a real batched decode is an architecture-level
 * rewrite (new per-seq pos arrays, new kernels, new wire format, full
 * KV-reuse re-parity) and is deliberately NOT implemented here.
 *
 * A26-10: a pos=0 snapshot cannot be used to reset one session, because
 * both CPU and CUDA export/import reject `host == NULL` (which is what a
 * zero-byte capture produces). Therefore the N shards are primed by N
 * short-lived sessions (create -> prefill -> capture -> free), and the
 * round-robin itself uses ONE session. `peak_live_sessions == 1` holds
 * at every instant on both paths; NO engine source is changed.
 *
 * Pure C, NO CUDA headers, NO new public API, NO new wire format, NO
 * performance claim.
 */
#include "hy4.h"

#ifdef __cplusplus
extern "C" {
#endif

#define HY4_MSEQ_MAX_SEQ 8
#define HY4_MSEQ_MAX_IDS 256
#define HY4_MSEQ_MAX_GEN 16

typedef struct {
    int32_t ids[HY4_MSEQ_MAX_IDS];
    int n_ids;
    int n_gen;
} hy4_mseq_spec;

typedef struct {
    int32_t gen[HY4_MSEQ_MAX_GEN];
    int n_gen;
    int stop_at;
} hy4_mseq_out;

/* Parse "ids=A,B,C|gen=N;ids=...|gen=N;...". Returns 0 on success.
 * Model-free and bounds-checked; `cap` is the spec array capacity. */
int hy4_mseq_parse_specs(const char *text, hy4_mseq_spec *specs, int cap,
                         int *n_out);

/* Run N sequences in round-robin over ONE live session and compare every
 * generated id against a per-sequence EXCLUSIVE no-cache baseline computed
 * in the same process. Returns 0 only on a complete bit-exact match. */
int hy4_multiseq_run(hy4_engine *e, const hy4_mseq_spec *specs, int n,
                     int ctx_size, hy4_mseq_out *out,
                     int *peak_live_sessions, int *shard_count,
                     char *err, size_t errlen);

/* CLI driver: opens the engine, runs the script, prints the
 * ST26E lines, closes the engine. `force_cpu` selects the CPU reference. */
int hy4_multiseq_cli_run(const char *model_path, const char *spec_text,
                         int force_cpu);

/* Model-free scheduler / parser / bounds selftest. NO engine, NO model,
 * NO socket, NO file. */
int hy4_multiseq_selftest(void);

#ifdef __cplusplus
}
#endif

#endif /* HY4_MULTISEQ_H */
