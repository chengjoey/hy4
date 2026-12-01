#!/usr/bin/env python3
"""Slice one routed expert's raw quant bytes out of a real GGUF.

MODEL_DIR holds either one single-file GGUF (the official Hy4-IQ2.gguf) or
a split set (the 39 Hy4-preview IQ2_XS shards), so a layer's gate/up/down
tensors may live in different files. gguf-py exposes tensor.data as a uint8
memmap already shaped [n_expert][rows][block_bytes_per_row]; data[expert_id]
is therefore EXACTLY the byte range that hy4_cuda_stream.cu addresses with

    gate_offset + expert_id * gate_expert_bytes

which is what makes this a valid input to the device-vs-host parity check.

Usage:
    extract_expert_bytes.py MODEL_DIR LAYER EXPERT OUT_PREFIX

Writes OUT_PREFIX.gate.raw / .up.raw / .down.raw, a .meta.json manifest
and a tab-separated summary on stdout (part, type, ggml code, elements,
bytes, path).
"""

import argparse
import glob
import json
import os
import sys

import numpy as np
from gguf import GGUFReader

# Must match hy4_gguf.h's enum (which matches ggml's on-disk numbering).
TYPE_CODE = {
    "F32": 0,
    "F16": 1,
    "Q4_0": 2,
    "Q8_0": 8,
    "Q2_K": 10,
    "Q4_K": 12,
    "Q5_K": 13,
    "Q6_K": 14,
    "Q8_K": 15,
    "IQ2_XXS": 16,
    "IQ2_XS": 17,
    "I32": 26,
    "BF16": 30,
    "MXFP4": 39,
}

PARTS = {
    "gate": "ffn_gate_exps.weight",
    "up": "ffn_up_exps.weight",
    "down": "ffn_down_exps.weight",
}


def load_index(model_dir):
    index = {}
    readers = []  # keep memmaps alive for the lifetime of this process
    paths = sorted(glob.glob(os.path.join(model_dir, "*.gguf")))
    if not paths:
        raise SystemExit("no .gguf shards found under %s" % model_dir)
    for path in paths:
        reader = GGUFReader(path)
        readers.append(reader)
        for tensor in reader.tensors:
            index[tensor.name] = (path, tensor)
    return index, readers


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model_dir")
    ap.add_argument("layer", type=int)
    ap.add_argument("expert", type=int)
    ap.add_argument("out_prefix")
    args = ap.parse_args()

    prefix_dir = os.path.dirname(args.out_prefix)
    if prefix_dir:
        os.makedirs(prefix_dir, exist_ok=True)

    index, _readers = load_index(args.model_dir)
    manifest = {"layer": args.layer, "expert": args.expert, "parts": []}

    for part, suffix in PARTS.items():
        name = "blk.%d.%s" % (args.layer, suffix)
        if name not in index:
            raise SystemExit("tensor not found in any shard: %s" % name)
        shard, tensor = index[name]
        type_name = tensor.tensor_type.name
        if type_name not in TYPE_CODE:
            raise SystemExit("unexpected quant type %s for %s" % (type_name, name))

        n_expert = int(tensor.data.shape[0])
        if not (0 <= args.expert < n_expert):
            raise SystemExit("expert %d out of range [0,%d)" % (args.expert, n_expert))
        per_expert_bytes = int(tensor.n_bytes) // n_expert
        per_expert_elems = int(tensor.n_elements) // n_expert

        blob = np.ascontiguousarray(tensor.data[args.expert]).tobytes()
        if len(blob) != per_expert_bytes:
            raise SystemExit("slice size mismatch for %s: %d != %d"
                             % (name, len(blob), per_expert_bytes))

        out_path = "%s.%s.raw" % (args.out_prefix, part)
        with open(out_path, "wb") as f:
            f.write(blob)

        entry = {
            "part": part,
            "tensor": name,
            "shard": os.path.basename(shard),
            "type_name": type_name,
            "type_code": TYPE_CODE[type_name],
            "elements": per_expert_elems,
            "bytes": len(blob),
            "path": os.path.abspath(out_path),
        }
        manifest["parts"].append(entry)
        print("%s\t%s\t%d\t%d\t%d\t%s" %
              (part, type_name, entry["type_code"], entry["elements"],
               entry["bytes"], entry["path"]))

    with open(args.out_prefix + ".meta.json", "w") as f:
        json.dump(manifest, f, indent=2)

    return 0


if __name__ == "__main__":
    sys.exit(main())
