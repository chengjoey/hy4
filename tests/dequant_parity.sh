#!/usr/bin/env bash
# Device-vs-host dequant parity on real expert bytes (run on the GPU box).
#
#   make dequant-parity && tests/dequant_parity.sh
#
# Defaults to the official single-file Hy4-IQ2.gguf in models/hy4-iq2.
# Set MODEL=<dir> (or HY4_MODEL_DIR) for another GGUF, e.g. the 39 preview
# IQ2_XS shards. The script picks two layers whose ffn_down_exps quant types
# differ (Q4_K/Q6_K on Hy4, Q2_K/IQ2_XS on preview), two experts per layer,
# so both down kernels are exercised. Override with LAYERS="1 4" and
# EXPERTS="0 42" if a particular pair is wanted.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
[ -f "$ROOT/.hy4env" ] && . "$ROOT/.hy4env"
HY4_ROOT="$ROOT"
. "$ROOT/tools/model_path.sh"
if [ -z "${MODEL:-}" ]; then
    if [ -n "${HY4_MODEL:-}" ]; then
        MODEL="$(dirname "$HY4_MODEL")"
    else
        # Resolve first so an in-progress download (*.part) is refused here
        # too, then keep the directory for extract_expert_bytes.py.
        resolved="$(hy4_model_path)" || exit 1
        MODEL="$(dirname "$resolved")"
    fi
fi
BIN=${BIN:-tests/test_cuda_dequant}
OUT=${OUT:-/tmp/hy4_dequant_parity}
mkdir -p "$OUT"
cd "$ROOT"

echo "=============== fp16 -> fp32 : all 65536 bit patterns ==============="
"$BIN" --selftest-half
echo "=============== negative-case contract ==============="
"$BIN" --negative

if [ -z "${LAYERS:-}" ]; then
    LAYERS=$(python3 - "$MODEL" <<'PY'
import glob, os, sys
from gguf import GGUFReader

d = sys.argv[1]
paths = sorted(glob.glob(os.path.join(d, "*.gguf")))
if not paths:
    raise SystemExit("no .gguf files found under %s" % d)
types = {}
for p in paths:
    for t in GGUFReader(p).tensors:
        n = t.name
        if n.startswith("blk.") and n.endswith("ffn_down_exps.weight"):
            types[int(n.split(".")[1])] = t.tensor_type.name
by_type = {}
for layer, ty in sorted(types.items()):
    by_type.setdefault(ty, []).append(layer)
if len(by_type) < 2:
    raise SystemExit("need two down quant types in %s, found %r" % (d, by_type))
print(" ".join(str(v[0]) for v in list(by_type.values())[:2]), end="")
PY
    )
fi
EXPERTS=${EXPERTS:-0 42}
echo "model=$MODEL layers=$LAYERS experts=$EXPERTS"

: > "$OUT/down_types.txt"
for L in $LAYERS; do
    for E in $EXPERTS; do
        P="$OUT/L${L}E${E}"
        echo "=============== layer $L expert $E : extract real bytes ==============="
        python3 tools/extract_expert_bytes.py "$MODEL" "$L" "$E" "$P" | tee "$P.list"

        # The point of the two-type dispatch: assert the real layout of THIS
        # model rather than hard-coding the preview's Q2_K / IQ2_XS pair.
        python3 - "$P.meta.json" "$L" "$OUT/down_types.txt" <<'PY'
import json, sys
m = json.load(open(sys.argv[1]))
L = int(sys.argv[2])
parts = m["parts"]
down = [p for p in parts if p["part"] == "down"][0]
supported = {"F32", "Q8_0", "Q2_K", "Q4_K", "Q6_K", "IQ2_XS", "BF16"}
assert down["type_name"] in supported, (L, down["type_name"])
assert all(p["part"] != "gate" or p["type_name"] == "IQ2_XS" for p in parts), \
    [(p["part"], p["type_name"]) for p in parts]
open(sys.argv[3], "a").write(down["type_name"] + "\n")
print("layout assertion: layer=%d gate=IQ2_XS down=%s OK" % (L, down["type_name"]))
PY

        python3 - "$P.meta.json" <<'PY' > "$P.cmds"
import json, sys
for p in json.load(open(sys.argv[1]))["parts"]:
    print(p["path"], p["type_code"], p["elements"])
PY
        while read -r path code elems; do
            "$BIN" "$path" "$code" "$elems"
        done < "$P.cmds"
    done
done

python3 - "$OUT/down_types.txt" <<'PY'
import sys
seen = sorted({x.strip() for x in open(sys.argv[1]) if x.strip()})
assert len(seen) >= 2, "expected two different down quant types, got %r" % seen
print("down types covered: %s OK" % ", ".join(seen))
PY

echo "=================== ALL P1 PARITY CHECKS PASS ===================="
