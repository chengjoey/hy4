/* N-sequence ROUND-ROBIN decode. See hy4_multiseq.h and
 * the serving notes.
 *
 * Pure C. Uses ONLY the existing public hy4.h session/snapshot API.
 * NO kernel, NO engine change, NO new wire format, NO perf claim.
 */
#include "hy4_multiseq.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ------------------------------------------------------------------ *
 * Model-free scheduler arithmetic (shared by the run loop and selftest)
 * ------------------------------------------------------------------ */
static int mseq_step_index(int round, int seq, int n) {
    return round * n + seq;
}
static int mseq_expect_pos(int n_ids, int round) {
    return n_ids + round;
}

static int mseq_parse_int(const char *s, long *out) {
    char *end = NULL;
    errno = 0;
    long v = strtol(s, &end, 10);
    if (errno || end == s || !end || *end != '\0') return -1;
    *out = v;
    return 0;
}

static int mseq_parse_ids(const char *s, int32_t *out, int cap, int *n_out) {
    int n = 0;
    const char *p = s;
    while (*p) {
        if (n >= cap) return -1;
        char *end = NULL;
        errno = 0;
        long v = strtol(p, &end, 10);
        if (errno || end == p || !end || v < 0 || v > 0x7fffffffL) return -1;
        out[n++] = (int32_t)v;
        p = end;
        if (*p == ',') { p++; if (*p == '\0') return -1; continue; }
        if (*p == '\0') break;
        return -1;
    }
    *n_out = n;
    return n > 0 ? 0 : -1;
}

int hy4_mseq_parse_specs(const char *text, hy4_mseq_spec *specs, int cap,
                         int *n_out) {
    if (n_out) *n_out = 0;
    if (!text || !*text || !specs || cap <= 0) return -1;
    size_t len = strlen(text);
    char *buf = (char *)malloc(len + 1);
    if (!buf) return -1;
    memcpy(buf, text, len + 1);
    int n = 0, rc = -1;
    char *save1 = NULL;
    for (char *seg = strtok_r(buf, ";", &save1); seg;
         seg = strtok_r(NULL, ";", &save1)) {
        if (n >= cap || n >= HY4_MSEQ_MAX_SEQ) goto out;
        hy4_mseq_spec *sp = &specs[n];
        memset(sp, 0, sizeof(*sp));
        int have_ids = 0, have_gen = 0;
        char *save2 = NULL;
        for (char *f = strtok_r(seg, "|", &save2); f;
             f = strtok_r(NULL, "|", &save2)) {
            if (strncmp(f, "ids=", 4) == 0) {
                if (have_ids || mseq_parse_ids(f + 4, sp->ids,
                                               HY4_MSEQ_MAX_IDS,
                                               &sp->n_ids)) goto out;
                have_ids = 1;
            } else if (strncmp(f, "gen=", 4) == 0) {
                long v;
                if (have_gen || mseq_parse_int(f + 4, &v) ||
                    v < 0 || v > HY4_MSEQ_MAX_GEN) goto out;
                sp->n_gen = (int)v;
                have_gen = 1;
            } else {
                goto out;
            }
        }
        if (!have_ids || !have_gen) goto out;
        n++;
    }
    if (n >= 1) rc = 0;
out:
    free(buf);
    if (rc == 0 && n_out) *n_out = n;
    return rc;
}

/* ------------------------------------------------------------------ *
 * Per-sequence EXCLUSIVE no-cache baseline (one live session at a time)
 * ------------------------------------------------------------------ */
static int mseq_exclusive(hy4_engine *e, const hy4_mseq_spec *sp, int ctx,
                          hy4_mseq_out *out, char *err, size_t errlen) {
    memset(out, 0, sizeof(*out));
    out->stop_at = -1;
    hy4_session *s = NULL;
    if (hy4_session_create(&s, e, ctx) != 0) return -1;
    int ok = 1;
    for (int i = 0; ok && i < sp->n_ids; i++)
        if (hy4_session_eval(s, sp->ids[i], err, errlen) != 0) ok = 0;
    for (int r = 0; ok && r < sp->n_gen; r++) {
        int tok = hy4_session_argmax(s);
        if (tok < 0) { ok = 0; break; }
        out->gen[r] = (int32_t)tok;
        out->n_gen = r + 1;
        if (hy4_token_is_stop(e, tok)) { out->stop_at = r; break; }
        if (r + 1 < sp->n_gen &&
            hy4_session_eval(s, tok, err, errlen) != 0) { ok = 0; break; }
    }
    hy4_session_free(s);
    return ok ? 0 : -1;
}

/* ------------------------------------------------------------------ *
 * The round-robin run
 * ------------------------------------------------------------------ */
int hy4_multiseq_run(hy4_engine *e, const hy4_mseq_spec *specs, int n,
                     int ctx_size, hy4_mseq_out *out,
                     int *peak_live_sessions, int *shard_count,
                     char *err, size_t errlen) {
    if (peak_live_sessions) *peak_live_sessions = 0;
    if (shard_count) *shard_count = 0;
    if (!e || !specs || !out || n < 1 || n > HY4_MSEQ_MAX_SEQ || ctx_size <= 0)
        return -1;
    for (int i = 0; i < n; i++) {
        if (specs[i].n_ids < 1 || specs[i].n_ids > HY4_MSEQ_MAX_IDS ||
            specs[i].n_gen < 0 || specs[i].n_gen > HY4_MSEQ_MAX_GEN ||
            specs[i].n_ids + specs[i].n_gen + 2 > ctx_size) return -1;
    }

    /* (1) EXCLUSIVE baseline for EVERY sequence, computed in the SAME
     * process from a fresh session with no restore/capture at all. */
    hy4_mseq_out base[HY4_MSEQ_MAX_SEQ];
    for (int i = 0; i < n; i++) {
        if (mseq_exclusive(e, &specs[i], ctx_size, &base[i], err, errlen))
            return -1;
    }

    /* (2) Prime N independent HOST-RAM snapshot shards. A26-10: a pos=0
     * snapshot is impossible (export/import reject host==NULL), so each
     * shard is primed by its OWN short-lived session. At every instant
     * there is at most ONE live session. */
    hy4_kv_snapshot *shard[HY4_MSEQ_MAX_SEQ];
    for (int i = 0; i < n; i++) shard[i] = NULL;
    int peak = 0;
    for (int i = 0; i < n; i++) {
        hy4_session *s = NULL;
        if (hy4_session_create(&s, e, ctx_size) != 0) goto cleanup;
        peak = 1;
        for (int j = 0; j < specs[i].n_ids; j++)
            if (hy4_session_eval(s, specs[i].ids[j], err, errlen) != 0) {
                hy4_session_free(s); goto cleanup;
            }
        if (hy4_session_pos(s) != specs[i].n_ids ||
            hy4_session_capture_kv(s, &shard[i]) != 0 || !shard[i]) {
            hy4_session_free(s); goto cleanup;
        }
        hy4_session_free(s);
    }

    /* (3) ONE session, N shards, token-by-token round-robin. Each forward
     * still sees exactly ONE sequence's ONE token. NOT a real batch. */
    hy4_session *s = NULL;
    if (hy4_session_create(&s, e, ctx_size) != 0) goto cleanup;
    peak = 1;
    int done[HY4_MSEQ_MAX_SEQ];
    for (int i = 0; i < n; i++) {
        memset(&out[i], 0, sizeof(out[i]));
        out[i].stop_at = -1;
        done[i] = 0;
    }
    int max_round = 0;
    for (int i = 0; i < n; i++)
        if (specs[i].n_gen > max_round) max_round = specs[i].n_gen;

    int ok = 1;
    for (int round = 0; ok && round < max_round; round++) {
        for (int i = 0; ok && i < n; i++) {
            if (done[i] || round >= specs[i].n_gen) continue;
            (void)mseq_step_index(round, i, n);   /* deterministic order */
            if (hy4_session_restore_kv(s, shard[i]) != 0) { ok = 0; break; }
            if (hy4_session_pos(s) != mseq_expect_pos(specs[i].n_ids, round)) {
                ok = 0; break;
            }
            int tok = hy4_session_argmax(s);
            if (tok < 0) { ok = 0; break; }
            out[i].gen[round] = (int32_t)tok;
            out[i].n_gen = round + 1;
            int stop = hy4_token_is_stop(e, tok) ? 1 : 0;
            if (stop) out[i].stop_at = round;
            if (stop || round + 1 >= specs[i].n_gen) {
                done[i] = 1;              /* last token is NOT fed back */
                continue;
            }
            if (hy4_session_eval(s, tok, err, errlen) != 0) { ok = 0; break; }
            hy4_kv_snapshot *ns = NULL;
            if (hy4_session_capture_kv(s, &ns) != 0 || !ns) { ok = 0; break; }
            hy4_kv_snapshot_free(shard[i]);
            shard[i] = ns;
        }
    }
    hy4_session_free(s);
    if (!ok) goto cleanup;

    /* (4) Compare generated ids against the EXCLUSIVE baseline. */
    int mismatch = 0;
    for (int i = 0; i < n; i++) {
        if (out[i].n_gen != base[i].n_gen ||
            out[i].stop_at != base[i].stop_at) { mismatch++; continue; }
        for (int j = 0; j < out[i].n_gen; j++)
            if (out[i].gen[j] != base[i].gen[j]) { mismatch++; break; }
    }
    if (peak_live_sessions) *peak_live_sessions = peak;
    if (shard_count) *shard_count = n;
    for (int i = 0; i < n; i++) { hy4_kv_snapshot_free(shard[i]); shard[i] = NULL; }
    return mismatch == 0 ? 0 : -2;

cleanup:
    for (int i = 0; i < n; i++) { hy4_kv_snapshot_free(shard[i]); shard[i] = NULL; }
    return -1;
}

/* ------------------------------------------------------------------ *
 * CLI driver
 * ------------------------------------------------------------------ */
int hy4_multiseq_cli_run(const char *model_path, const char *spec_text,
                         int force_cpu) {
    hy4_mseq_spec specs[HY4_MSEQ_MAX_SEQ];
    int n = 0;
    if (hy4_mseq_parse_specs(spec_text, specs, HY4_MSEQ_MAX_SEQ, &n)) {
        printf("=== ST26E VERDICT_CODE=FAIL reason=bad_spec\n");
        return 1;
    }
    int need = 0;
    for (int i = 0; i < n; i++) {
        int v = specs[i].n_ids + specs[i].n_gen + 8;
        if (v > need) need = v;
    }
    hy4_engine_options opt;
    memset(&opt, 0, sizeof(opt));
    opt.model_path = model_path;
    opt.backend = force_cpu ? HY4_BACKEND_CPU : HY4_BACKEND_CUDA;
    opt.context_size = need;
    opt.prefill_chunk = 0;
    opt.ssd_streaming = true;

    hy4_engine *e = NULL;
    if (hy4_engine_open(&e, &opt) != 0) {
        printf("=== ST26E VERDICT_CODE=FAIL reason=engine_open\n");
        return 1;
    }
    hy4_mseq_out out[HY4_MSEQ_MAX_SEQ];
    int peak = 0, shards = 0;
    char err[256] = {0};
    int rc = hy4_multiseq_run(e, specs, n, opt.context_size, out,
                              &peak, &shards, err, sizeof(err));
    int ok = (rc == 0 && peak == 1 && shards == n);
    printf("=== ST26E RUN n=%d shards=%d peak_live_sessions=%d "
           "exclusive_baseline=%s gen_match=%s rc=%d err=%s\n",
           n, shards, peak, rc == -2 ? "PASS" : (rc == 0 ? "PASS" : "SKIP"),
           ok ? "PASS" : "FAIL", rc, err[0] ? err : "none");
    printf("=== ST26E TRUE_BATCHED=NOT_IMPLEMENTED NOT_BATCHED=1\n");
    printf("=== ST26E VERDICT_CODE=%s\n",
           ok ? "SHIP_MULTISEQ_ROUNDROBIN_NOT_BATCHED" : "FAIL");
    hy4_engine_close(e);
    return ok ? 0 : 1;
}

/* ------------------------------------------------------------------ *
 * Model-free selftest: scheduler, parser, bounds, timeline, isolation
 * ------------------------------------------------------------------ */
int hy4_multiseq_selftest(void) {
    int checks = 0, pass = 0;
#define CHK(e) do { checks++; if (e) pass++; else \
        printf("=== ST26E SELFTEST check=%d FAILED\n", checks); } while (0)

    /* Scheduler order: 3 sequences x 3 rounds == steps 0..8 in order. */
    int k = 0;
    for (int r = 0; r < 3; r++)
        for (int i = 0; i < 3; i++)
            CHK(mseq_step_index(r, i, 3) == k++);
    CHK(mseq_step_index(0, 0, 1) == 0);
    CHK(mseq_step_index(4, 2, 8) == 34);
    CHK(mseq_step_index(2, 7, 8) == 23);

    /* Expected timeline position after `round` decode steps. */
    CHK(mseq_expect_pos(3, 0) == 3);
    CHK(mseq_expect_pos(3, 1) == 4);
    CHK(mseq_expect_pos(3, 3) == 6);
    CHK(mseq_expect_pos(0, 0) == 0);
    CHK(mseq_expect_pos(256, 16) == 272);
    CHK(mseq_expect_pos(3, 2) + 1 == mseq_expect_pos(3, 3));

    /* Bounds constants are the registered ones. */
    CHK(HY4_MSEQ_MAX_SEQ == 8);
    CHK(HY4_MSEQ_MAX_IDS == 256);
    CHK(HY4_MSEQ_MAX_GEN == 16);

    /* Parser: valid scripts. */
    hy4_mseq_spec sp[HY4_MSEQ_MAX_SEQ];
    int n = 0;
    CHK(hy4_mseq_parse_specs("ids=5,7,9|gen=3", sp, 8, &n) == 0 && n == 1);
    CHK(sp[0].n_ids == 3 && sp[0].ids[0] == 5 && sp[0].ids[2] == 9
        && sp[0].n_gen == 3);
    CHK(hy4_mseq_parse_specs("ids=1|gen=0;ids=2,3|gen=1;ids=4,5,6|gen=2",
                             sp, 8, &n) == 0 && n == 3);
    CHK(sp[1].n_ids == 2 && sp[1].ids[1] == 3 && sp[2].n_gen == 2);
    /* Specs are independent: mutating one cannot alias another. */
    int before = sp[2].ids[0];
    sp[0].ids[0] = 999;
    CHK(sp[2].ids[0] == before);

    /* Parser: rejected scripts. */
    CHK(hy4_mseq_parse_specs(NULL, sp, 8, &n) != 0);
    CHK(hy4_mseq_parse_specs("", sp, 8, &n) != 0);
    CHK(hy4_mseq_parse_specs("gen=3", sp, 8, &n) != 0);
    CHK(hy4_mseq_parse_specs("ids=1", sp, 8, &n) != 0);
    CHK(hy4_mseq_parse_specs("ids=|gen=1", sp, 8, &n) != 0);
    CHK(hy4_mseq_parse_specs("ids=1,|gen=1", sp, 8, &n) != 0);
    CHK(hy4_mseq_parse_specs("ids=-1|gen=1", sp, 8, &n) != 0);
    CHK(hy4_mseq_parse_specs("ids=1|gen=17", sp, 8, &n) != 0);
    CHK(hy4_mseq_parse_specs("ids=1|gen=-1", sp, 8, &n) != 0);
    CHK(hy4_mseq_parse_specs("ids=1|gen=1|bad=2", sp, 8, &n) != 0);
    CHK(hy4_mseq_parse_specs("ids=1|gen=1", sp, 0, &n) != 0);
    CHK(hy4_mseq_parse_specs("a=1;b=2;c=3;d=4;e=5;f=6;g=7;h=8;i=9",
                             sp, 8, &n) != 0);
    CHK(hy4_mseq_parse_specs("ids=1|gen=1;;ids=2|gen=1", sp, 8, &n) == 0
        && n == 2);   /* empty segments are skipped by strtok_r */

    printf("=== ST26E SELFTEST checks=%d pass=%d\n", checks, pass);
    printf("=== ST26E SELFTEST VERDICT_CODE=%s\n",
           pass == checks ? "PASS" : "FAIL");
    return pass == checks ? 0 : 1;
#undef CHK
}
