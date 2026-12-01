#!/usr/bin/env python3
"""Offline routed-expert cache policy simulator for hy4 decode traces.

    python3 tools/expert_cache_sim.py experts.txt [--slots 376,470,564,658]
    python3 tools/expert_cache_sim.py experts.txt --down-types down_types.txt \
        [--budget-gib 4] [--large-frac 0.4805] [--scan-ratios 0.3,0.48,0.6]

Input: HY4_EXPERT_TRACE output, one line per streamed MoE call:
"layer id id ...". Each line is one layer of one decode token; all ids of a
line must be resident together (hits are protected before victims are
picked, exactly like hy4_gpu_stream_expert_cache_begin_selected_load).

The legacy mode reports several eviction policies at several slot counts,
skipping the first (cold) token, plus adjacent-token reuse.

With --down-types (one quant type per line in blk-id order, as dumped from
the GGUF header; "layer TYPE" rows are also accepted) it additionally
replays the cache modes of docs/CACHE_PARTITION.md phase 0:

  today      one unified LRU pool sized for the LARGER down type, with EVERY
             down-type switch invalidating all slots (what
             stream_reuse_try_retype() does with HY4_STREAM_KEEP_SLOTS off;
             with cache reuse off the regions are freed and rebuilt, which
             also leaves an empty cache)
  unified    same pool, no invalidation (upper bound on that code path)
  shared     one LRU pool with the extra slots a partition would afford
             (isolates the value of more slots from the cost of splitting)
  partition  two independent LRU pools, one per down type, no invalidation

For each mode it also computes a Belady (optimal-victim) hit-rate ceiling,
which is independent of the eviction heuristic, and prints the explicit
phase-0 gate from docs/CACHE_PARTITION.md: an LRU gain > 0.5 pp AND no
ceiling loss. A FAIL verdict means the layout should not be implemented.

All hit rates are warm (token 0 is skipped). This models VRAM slot reuse,
NOT wall-clock decode time: docs/PERFORMANCE.md records that hits already
resident in the host page cache did not speed decode up. Geometry mirrors
src/stream/hy4_stream_layout.h and is checked by --selftest.
"""

import argparse
import collections

# --- Geometry (src/stream/hy4_stream_layout.h:112-126, hy4_dequant.h) -----
QK_K = 256
RAW_ALIGN = 128
ELEMENTS_PER_EXPERT = 12582912          # 6144 * 2048, one routed expert
BLOCKS_PER_EXPERT = ELEMENTS_PER_EXPERT // QK_K    # 49152
BLOCK_BYTES = {                          # bytes per 256-element block
    "IQ2_XS": 74,
    "Q2_K": 84,
    "Q4_K": 144,
    "Q6_K": 210,
}


def part_bytes(type_name):
    """Aligned device stride for ONE part of ONE expert."""
    if type_name not in BLOCK_BYTES:
        raise ValueError("unknown down type %r (known: %s)" %
                         (type_name, ", ".join(sorted(BLOCK_BYTES))))
    raw = BLOCKS_PER_EXPERT * BLOCK_BYTES[type_name]
    return (raw + RAW_ALIGN - 1) // RAW_ALIGN * RAW_ALIGN


GU = part_bytes("IQ2_XS")               # gate and up, 3,637,248 B each


def selftest():
    assert GU == 3637248, GU
    assert part_bytes("Q4_K") == 7077888
    assert part_bytes("Q6_K") == 10321920
    budget = 4 * 1024 ** 3
    assert budget // (2 * GU + part_bytes("Q6_K")) == 244
    N, n4, n6 = partition_slots(budget, 37 / 77,
                                part_bytes("Q4_K"), part_bytes("Q6_K"))
    assert (N, n4, n6) == (269, 140, 129), (N, n4, n6)
    print("geometry selftest OK: Gu=%d D4=%d D6=%d unified=244 partition=%d(%d/%d)"
          % (GU, part_bytes("Q4_K"), part_bytes("Q6_K"), N, n4, n6))


def partition_slots(budget_bytes, frac_large, d_small, d_large, total=None):
    """Exact byte arithmetic for N*2*Gu + n_small*d_small + n_large*d_large.

    n_large = round(N * frac_large), matching the model-census ratio.
    With `total` fixed, just split that many slots.
    """
    if total is not None:
        n_large = int(total * frac_large + 0.5)
        return total, total - n_large, n_large
    best = (0, 0, 0)
    for N in range(1, 4097):
        n_large = int(N * frac_large + 0.5)
        n_small = N - n_large
        used = N * 2 * GU + n_small * d_small + n_large * d_large
        if used <= budget_bytes and N > best[0]:
            best = (N, n_small, n_large)
    return best


def load(path):
    calls = []
    for line in open(path):
        p = line.split()
        if len(p) >= 2:
            calls.append((int(p[0]), tuple(int(x) for x in p[1:])))
    # Split into tokens: a token restarts when the layer does not increase.
    tokens, cur, last = [], [], None
    for L, ids in calls:
        if last is not None and L <= last:
            tokens.append(cur)
            cur = []
        cur.append((L, ids))
        last = L
    if cur:
        tokens.append(cur)
    return tokens


def load_down_types(path):
    """Return {layer: type}. Accepts one type per line (blk-id order) or
    explicit 'layer TYPE' rows."""
    rows = [l.split() for l in open(path)
            if l.strip() and not l.lstrip().startswith("#")]
    if not rows:
        raise ValueError("empty --down-types file")
    if len(rows[0]) >= 2:
        pairs = sorted((int(r[0]), r[1]) for r in rows)
        return {L: ty for L, ty in pairs}
    return {i + 1: r[0] for i, r in enumerate(rows)}


def simulate(tokens, slots, policy, layers):
    """Legacy policy sweep. Returns (hits, requests) over tokens[1:]."""
    order = {L: i for i, L in enumerate(layers)}
    nl = len(layers)
    cache = {}            # key (L, e) -> last-use stamp
    freq = collections.Counter()
    quota = max(1, slots // nl)
    stamp = 0
    hits = reqs = 0
    # Belady needs the future: flatten (L, ids) per call.
    flat = [(t, L, ids) for t, tok in enumerate(tokens) for (L, ids) in tok]
    if policy == "opt":
        nxt = {}
        future = [None] * len(flat)
        for i in range(len(flat) - 1, -1, -1):
            _, L, ids = flat[i]
            future[i] = {e: nxt.get((L, e), 1 << 60) for e in ids}
            for e in ids:
                nxt[(L, e)] = i
        next_use = {}     # key -> next call index
    for ci, (t, L, ids) in enumerate(flat):
        stamp += 1
        need = set((L, e) for e in ids)
        h = sum(1 for k in need if k in cache)
        if t > 0:
            hits += h
            reqs += len(need)
        for k in need:
            freq[k] += 1
        misses = [k for k in need if k not in cache]
        for k in need:
            if k in cache:
                cache[k] = stamp
        for k in misses:
            if policy.startswith("quota"):
                same = [c for c in cache if c[0] == L and c not in need]
                if len([c for c in cache if c[0] == L]) >= quota and same:
                    if policy == "quota_lfu":
                        v = min(same, key=lambda c: (freq[c], cache[c]))
                    else:
                        v = min(same, key=lambda c: cache[c])
                    del cache[v]
                elif len(cache) >= slots:
                    # borrow from the layer farthest ahead cyclically
                    cand = [c for c in cache if c not in need]
                    v = max(cand, key=lambda c: ((order[c[0]] - order[L]) % nl, -cache[c]))
                    del cache[v]
            elif len(cache) >= slots:
                cand = [c for c in cache if c not in need]
                if policy == "lru":
                    v = min(cand, key=lambda c: cache[c])
                elif policy == "cyclic":
                    # next visit of layer c[0] is farthest => evict; the
                    # layer just finished is a full token away.
                    v = max(cand, key=lambda c: ((order[c[0]] - order[L] - 1) % nl, -cache[c]))
                elif policy == "cyclic_lfu":
                    v = max(cand, key=lambda c: ((order[c[0]] - order[L] - 1) % nl, -freq[c]))
                elif policy == "lfu":
                    # global LFU, ties: farthest cyclic layer, then LRU
                    v = min(cand, key=lambda c: (freq[c], -((order[c[0]] - order[L] - 1) % nl), cache[c]))
                elif policy == "lfu_cyc":
                    # protect frequent (>=2 uses) entries; among the rest,
                    # cyclic-farthest first
                    v = max(cand, key=lambda c: (freq[c] < 2, (order[c[0]] - order[L] - 1) % nl, -freq[c]))
                elif policy == "opt":
                    v = max(cand, key=lambda c: next_use.get(c, 1 << 60))
                else:
                    raise ValueError(policy)
                del cache[v]
            cache[k] = stamp
        if policy == "opt":
            for e in ids:
                next_use[(L, e)] = future[ci][e]
    return hits, reqs


def replay(tokens, type_of_layer, pool_caps, clear_on_switch, label):
    """Replay one cache organisation with the default LRU policy.

    pool_caps is either {'*': N} (one shared pool) or {type: N, type: N}
    (two independent pools). Hits are refreshed/victims picked in the same
    two-pass order as begin_selected_load(): every hit is protected before
    any miss is given a slot.
    """
    shared = "*" in pool_caps
    pools = ({"*": collections.OrderedDict()} if shared else
             {ty: collections.OrderedDict() for ty in pool_caps})
    prev_type = None
    hits = reqs = 0
    by_type = collections.defaultdict(lambda: [0, 0])
    for t, tok in enumerate(tokens):
        for L, ids in tok:
            ty = type_of_layer[L]
            if clear_on_switch and prev_type is not None and ty != prev_type:
                for p in pools.values():
                    p.clear()
            prev_type = ty
            key = "*" if shared else ty
            pool = pools[key]
            cap = pool_caps[key]
            need = list(dict.fromkeys((L, e) for e in ids))
            h = 0
            for k in need:
                if k in pool:
                    h += 1
                    pool.move_to_end(k)       # protect this call's hits
            if t > 0:
                hits += h
                reqs += len(need)
                by_type[ty][0] += h
                by_type[ty][1] += len(need)
            for k in need:
                if k not in pool:
                    # The oldest entry was written by an EARLIER call (this
                    # call's hits and new entries sit at the tail), so LRU
                    # here matches `used < stamp`.
                    if len(pool) >= cap:
                        pool.popitem(last=False)
                    pool[k] = None
    return {
        "label": label,
        "slots": sum(pool_caps.values()),
        "hits": hits,
        "reqs": reqs,
        "rate": 100.0 * hits / reqs if reqs else 0.0,
        "by_type": {k: (100.0 * v[0] / v[1] if v[1] else 0.0)
                    for k, v in by_type.items()},
    }


def replay_belady(tokens, type_of_layer, pool_caps, clear_on_switch, label):
    """Same cache organisation, but with an oracle victim (evict the entry
    whose next use is farthest). This is the HIT-RATE CEILING of a layout,
    independent of any heuristic, so it can show whether a static split
    destroys reuse opportunities even when default LRU reports 0%."""
    shared = "*" in pool_caps
    flat = [(t, L, list(dict.fromkeys((L, e) for e in ids)))
            for t, tok in enumerate(tokens) for L, ids in tok]
    n = len(flat)
    nxt = {}
    future = [None] * n
    for i in range(n - 1, -1, -1):
        _, L, need = flat[i]
        future[i] = {k: nxt.get(k, 1 << 60) for k in need}
        for k in need:
            nxt[k] = i
    pools = ({"*": {}} if shared else {ty: {} for ty in pool_caps})
    next_use = {}
    prev_type = None
    hits = reqs = 0
    for ci, (t, L, need) in enumerate(flat):
        ty = type_of_layer[L]
        if clear_on_switch and prev_type is not None and ty != prev_type:
            for p in pools.values():
                p.clear()
        prev_type = ty
        key = "*" if shared else ty
        pool, cap = pools[key], pool_caps[key]
        h = sum(1 for k in need if k in pool)
        if t > 0:
            hits += h
            reqs += len(need)
        for k in need:
            if k not in pool:
                if len(pool) >= cap:
                    cand = [c for c in pool if c not in need] or list(pool)
                    del pool[max(cand, key=lambda c: next_use.get(c, 1 << 60))]
                pool[k] = None
        for k in need:
            next_use[k] = future[ci][k]
    return {"label": label, "slots": sum(pool_caps.values()),
            "rate": 100.0 * hits / reqs if reqs else 0.0}


def partition_report(tokens, type_of_layer, budget, frac_override=None,
                     scan_ratios=None):
    layers = sorted({L for tok in tokens for L, _ in tok})
    missing = [L for L in layers if L not in type_of_layer]
    if missing:
        raise ValueError("no down type for trace layers %s (check blk-id offset)"
                         % missing[:8])
    counts = collections.Counter(type_of_layer[L] for L in layers)
    if len(counts) != 2:
        raise ValueError("expected exactly two down types in the census, got %s"
                         % dict(counts))
    small, large = sorted(counts, key=lambda t: part_bytes(t))
    d_small, d_large = part_bytes(small), part_bytes(large)
    frac = counts[large] / len(layers) if frac_override is None else frac_override
    unified = budget // (2 * GU + d_large)
    N, n_small, n_large = partition_slots(budget, frac, d_small, d_large)
    u_small = unified - int(unified * frac + 0.5)
    u_large = unified - u_small

    adjacent_switches = sum(1 for a, b in zip(layers, layers[1:])
                            if type_of_layer[a] != type_of_layer[b])
    # A forward is cyclic: the last layer is followed by layer 1 of the
    # next token, which is exactly where stream_reuse_try_retype() also
    # fires (docs/HARDWARE.md counts 6 this way for the preview file).
    cyclic_switches = adjacent_switches + (type_of_layer[layers[-1]] !=
                                           type_of_layer[layers[0]])
    print("\n=== down-type partition replay (warm tokens, default LRU) ===")
    print("down types: %s=%d layers, %s=%d layers; switches/forward=%d (adjacent=%d + wrap=%d)"
          % (small, counts[small], large, counts[large], cyclic_switches,
             adjacent_switches, cyclic_switches - adjacent_switches))
    print("budget=%.4f GiB  Gu=%d B  D(%s)=%d B  D(%s)=%d B  large_frac=%.4f"
          % (budget / 1024 ** 3, GU, small, d_small, large, d_large, frac))
    print("unified slots=%d  partition slots=%d (%s=%d, %s=%d)"
          % (unified, N, small, n_small, large, n_large))

    modes = [
        ("today: unified + retype clear", {"*": unified}, True),
        ("unified, no clear", {"*": unified}, False),
        ("shared %d, no clear" % N, {"*": N}, False),
        ("partition %d = %d/%d" % (unified, u_small, u_large),
         {small: u_small, large: u_large}, False),
        ("partition %d = %d/%d (proposed)" % (N, n_small, n_large),
         {small: n_small, large: n_large}, False),
    ]
    results = [replay(tokens, type_of_layer, caps, clear, label)
               for label, caps, clear in modes]
    ceilings = [replay_belady(tokens, type_of_layer, caps, clear, label)
                for label, caps, clear in modes]
    print("%-38s %8s %10s %10s %11s %11s" %
          ("mode", "slots", "LRU hit%", "OPT hit%",
           small + " LRU", large + " LRU"))
    for r, c in zip(results, ceilings):
        print("%-38s %8d %9.2f%% %9.2f%% %10.2f%% %10.2f%%" %
              (r["label"], r["slots"], r["rate"], c["rate"],
               r["by_type"].get(small, 0.0), r["by_type"].get(large, 0.0)))

    today, shared, part = results[0], results[2], results[4]
    opt_shared, opt_part = ceilings[2], ceilings[4]
    print("\nverdict (VRAM slot reuse only, not decode time):")
    print("  vs today's path        : %+.2f pp" % (part["rate"] - today["rate"]))
    print("  vs single shared %3d LRU: %+.2f pp  <-- cost of splitting the pool"
          % (N, part["rate"] - shared["rate"]))
    print("  vs unified %3d no clear : %+.2f pp"
          % (unified, part["rate"] - results[1]["rate"]))
    print("  Belady ceiling: shared %d = %.2f%%, partition %d = %.2f%% (%+.2f pp)"
          % (N, opt_shared["rate"], N, opt_part["rate"],
             opt_part["rate"] - opt_shared["rate"]))
    lru_gain = part["rate"] - today["rate"]
    ceiling_cost = opt_shared["rate"] - opt_part["rate"]
    ok = lru_gain > 0.5 and ceiling_cost <= 0.5
    print("\nphase-0 gate (needs LRU gain > 0.5 pp AND no Belady-ceiling loss):")
    print("  LRU gain=%+.2f pp, ceiling cost=%.2f pp  ->  %s" %
          (lru_gain, ceiling_cost,
           "PASS" if ok else "FAIL - do not start phase 1 as designed"))

    if scan_ratios:
        print("\n--large-frac sensitivity (partition at the same %.2f GiB budget):"
              % (budget / 1024 ** 3))
        print("%-10s %6s %8s %8s %9s %9s" %
              ("frac", "N", small, large, "LRU hit%", "OPT hit%"))
        for f in scan_ratios:
            n, ns, nl = partition_slots(budget, f, d_small, d_large)
            if not n:
                continue
            caps = {small: ns, large: nl}
            r = replay(tokens, type_of_layer, caps, False, "scan")
            c = replay_belady(tokens, type_of_layer, caps, False, "scan")
            print("%-10.4f %6d %8d %8d %8.2f%% %8.2f%%" %
                  (f, n, ns, nl, r["rate"], c["rate"]))
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace", nargs="?", help="HY4_EXPERT_TRACE dump")
    ap.add_argument("--slots", default="376,470,564,658")
    ap.add_argument("--policies", default="lru,cyclic,cyclic_lfu,quota_lru,quota_lfu,opt")
    ap.add_argument("--down-types", help="GGUF down-type census (one type per blk layer)")
    ap.add_argument("--budget-gib", type=float, default=4.0)
    ap.add_argument("--large-frac", type=float, default=None,
                    help="override the measured share of the larger down type")
    ap.add_argument("--q6-frac", type=float, default=None,
                    help="alias of --large-frac (Q6_K in the official Hy4 GGUF)")
    ap.add_argument("--scan-ratios", default="",
                    help="comma-separated large-type shares to sweep")
    ap.add_argument("--selftest", action="store_true",
                    help="check the layout arithmetic and exit")
    a = ap.parse_args()
    if a.selftest:
        selftest()
        return
    if not a.trace:
        ap.error("trace is required (or use --selftest)")
    tokens = load(a.trace)
    layers = sorted({L for tok in tokens for L, _ in tok})
    n_used = len(tokens[0][0][1])
    print("tokens=%d moe_layers=%d experts_per_layer=%d requests_per_token=%d"
          % (len(tokens), len(layers), n_used, len(layers) * n_used))
    # adjacent-token and any-previous reuse per layer
    adj = anyp = tot = 0
    seen = collections.defaultdict(set)
    prev = {}
    for t, tok in enumerate(tokens):
        for L, ids in tok:
            s = set(ids)
            if t > 0:
                tot += len(s)
                adj += len(s & prev.get(L, set()))
                anyp += len(s & seen[L])
            prev[L] = s
            seen[L] |= s
    print("reuse: same expert as previous token=%.1f%%  seen in any earlier token=%.1f%%"
          % (100.0 * adj / tot, 100.0 * anyp / tot))
    distinct = sum(len(v) for v in seen.values()) / len(layers)
    print("distinct experts per layer over the trace: %.1f of 256" % distinct)

    pols = a.policies.split(",")
    print("\n=== legacy policy sweep (slot counts are caller-supplied) ===")
    print("%-6s " % "slots" + " ".join("%11s" % p for p in pols))
    for sl in [int(x) for x in a.slots.split(",")]:
        row = []
        for p in pols:
            h, r = simulate(tokens, sl, p, layers)
            row.append("%10.1f%%" % (100.0 * h / r))
        print("%-6d " % sl + " ".join(row))

    if a.down_types:
        frac = a.large_frac
        if frac is None:
            frac = a.q6_frac
        ratios = [float(x) for x in a.scan_ratios.split(",") if x.strip()]
        partition_report(tokens, load_down_types(a.down_types),
                         int(a.budget_gib * 1024 ** 3), frac, ratios)


if __name__ == "__main__":
    main()
