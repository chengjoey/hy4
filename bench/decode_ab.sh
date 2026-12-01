#!/bin/bash
# A/B two daemon configurations on real weights and check bit-exactness.
#
#   bench/decode_ab.sh OUT_DIR "ENV_A" "ENV_B" [MAX_TOKENS] [PROMPT]
#   e.g. bench/decode_ab.sh /tmp/hy4bench/pf "HY4_LAYER_PREFETCH=0" "HY4_LAYER_PREFETCH=1" 48
#
# Each arm runs the same greedy request against a fresh daemon with
# HY4_DUMP_LOGITS dumping every step's full logits vector, then the
# script compares the dumps byte for byte and prints per-arm decode speed
# (mean / median steady-state s/token) and the generated text. The GGUF is
# resolved by tools/model_path.sh (default: models/hy4-iq2/Hy4-IQ2.gguf);
# set HY4_MODEL_DIR or HY4_MODEL to reproduce a preview-era number.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${1:?OUT_DIR}"; ENV_A="${2:?ENV_A}"; ENV_B="${3:?ENV_B}"
MAXTOK="${4:-24}"
PROMPT="${5:-用三句话介绍一下长城。}"
PORT="${PORT:-18898}"
[ -f "$ROOT/.hy4env" ] && . "$ROOT/.hy4env"
HY4_ROOT="$ROOT"
. "$ROOT/tools/model_path.sh"
MODEL="$(hy4_model_path)" || exit 1

if nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q .; then
    echo "GPU busy, refusing to start"; exit 1
fi
rm -rf "$OUT"; mkdir -p "$OUT"
cd "$ROOT" || exit 1
md5sum ./hy4 > "$OUT/bin.txt"
BODY=$(python3 -c 'import json,sys; print(json.dumps({"messages":[{"role":"user","content":sys.argv[1]}],"max_tokens":int(sys.argv[2]),"stream":True}, ensure_ascii=False))' "$PROMPT" "$MAXTOK")

arm() {
    local name=$1 envs=$2 d="$OUT/$1"
    mkdir -p "$d"
    # shellcheck disable=SC2086
    env $envs HY4_DUMP_LOGITS="$d/dump" HY4_CHATD_PROFILE=1 HY4_PROFILE=1 HY4_STREAM_TIMING=1 \
        ./hy4 --chat-daemon "$MODEL" "$PORT" > "$d/serve.log" 2>&1 &
    local sp=$!
    ( while kill -0 $sp 2>/dev/null; do
        nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits >> "$d/vram.txt"; sleep 2
      done ) &
    for _ in $(seq 1 600); do grep -q "=== ST22 BIND" "$d/serve.log" && break; sleep 1; done
    curl -sN -m 7200 -H "Content-Type: application/json" -X POST --data "$BODY" \
        "http://127.0.0.1:$PORT/v1/chat" > "$d/sse.txt"
    kill -TERM $sp; wait $sp
    echo "ARM $name [$envs] SERVER_RC=$?" >> "$OUT/status.txt"
}

arm A "$ENV_A"
arm B "$ENV_B"

python3 - "$OUT" <<'PY'
import json, os, re, statistics as st, sys
out = sys.argv[1]
def dumps(d):
    return sorted((f for f in os.listdir(d) if f.endswith(".f32")),
                  key=lambda s: int(s.split(".")[2]))
fa = dumps(out + "/A")
same = sum(os.path.exists(out + "/B/" + f) and
           open(out + "/A/" + f, "rb").read() == open(out + "/B/" + f, "rb").read()
           for f in fa)
print("LOGITS steps=%d byte_identical=%d" % (len(fa), same))
for arm in ("A", "B"):
    log = open(out + "/" + arm + "/serve.log").read()
    v = [float(x) for x in re.findall(r"CHATD TOKEN j=\d+ tok=\d+ seconds=([\d.]+)", log)]
    dec = re.search(r"CHATD DECODE n_gen=(\d+) seconds=([\d.]+) s_per_token=([\d.]+)", log)
    text = "".join(json.loads(l[5:]).get("text", "")
                   for l in open(out + "/" + arm + "/sse.txt") if l.startswith("data:"))
    vram = max(int(x) for x in open(out + "/" + arm + "/vram.txt").read().split())
    print("ARM %s decode=%s s/token steady_median=%.2f steady_mean=%.2f vram_peak=%d MiB | %s"
          % (arm, dec.group(3) if dec else "?",
             st.median(v[1:]) if len(v) > 1 else float("nan"),
             st.mean(v[1:]) if len(v) > 1 else float("nan"), vram, text[:40]))
PY
