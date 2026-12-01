#!/usr/bin/env python3
"""Dump every MoE layer's ffn_down_exps quant type from a GGUF header.

    python3 tools/dump_down_types.py MODEL_DIR_OR_GGUF [-o OUT]
    python3 tools/dump_down_types.py ... -o down_types.txt
    python3 tools/expert_cache_sim.py trace.txt --down-types down_types.txt

MODEL_DIR_OR_GGUF may be a single-file GGUF (the official Hy4-IQ2.gguf)
or a directory of split shards. Only headers are read - no tensor data is
touched, so this is safe to run while a daemon has the file open.

The output is one type per line in ascending blk-id order, which is the
`--down-types` input of tools/expert_cache_sim.py. A short census (type
counts and cyclic down-type switches per forward) goes to stderr so the
redirected file stays machine-readable.

Used for phase 0 of docs/CACHE_PARTITION.md: the official tencent/Hy4 GGUF
has 40 Q4_K and 37 Q6_K down layers, almost perfectly alternating.
"""

import argparse
import glob
import os
import sys
from collections import Counter

from gguf import GGUFReader


def down_types(target):
    if os.path.isdir(target):
        paths = sorted(glob.glob(os.path.join(target, "*.gguf")))
        if not paths:
            raise SystemExit("no .gguf files under %s" % target)
    elif os.path.isfile(target):
        paths = [target]
    else:
        raise SystemExit("not a file or directory: %s" % target)
    types = {}
    for path in paths:
        for t in GGUFReader(path).tensors:
            n = t.name
            if n.startswith("blk.") and n.endswith("ffn_down_exps.weight"):
                parts = n.split(".")
                try:
                    layer = int(parts[1])
                except ValueError:
                    continue
                if layer in types and types[layer] != t.tensor_type.name:
                    raise SystemExit("conflicting type for blk.%d in %s" % (layer, path))
                types[layer] = t.tensor_type.name
    layers = sorted(types)
    if not layers:
        raise SystemExit("no blk.N.ffn_down_exps.weight tensors found")
    if layers != list(range(layers[0], layers[0] + len(layers))):
        raise SystemExit("non-contiguous blk ids: %s ... %s" % (layers[:4], layers[-4:]))
    return [(L, types[L]) for L in layers]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model", help="GGUF file or directory of split shards")
    ap.add_argument("-o", "--out", help="write the type sequence here (default: stdout)")
    ap.add_argument("--with-layer", action="store_true",
                    help="output 'layer TYPE' rows instead of bare types")
    a = ap.parse_args()
    seq = down_types(a.model)
    types = [ty for _, ty in seq]
    counts = Counter(types)
    adjacent = sum(1 for x, y in zip(types, types[1:]) if x != y)
    cyclic = adjacent + (types[-1] != types[0])
    print("blk ids %d..%d (%d MoE layers); types=%s; adjacent switches=%d, "
          "cyclic switches/forward=%d" %
          (seq[0][0], seq[-1][0], len(seq), dict(counts), adjacent, cyclic),
          file=sys.stderr)
    rows = ("%d %s" % (L, ty) if a.with_layer else ty for L, ty in seq)
    if a.out:
        with open(a.out, "w") as f:
            f.write("\n".join(rows) + "\n")
        print("wrote %s" % a.out, file=sys.stderr)
    else:
        print("\n".join(rows))


if __name__ == "__main__":
    main()
