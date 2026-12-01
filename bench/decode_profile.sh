#!/bin/bash
# Per-token decode breakdown for `hy4 --chat-daemon` on real weights.
#
#   bench/decode_profile.sh [OUT_DIR] [MAX_TOKENS] [PROMPT]
#
# Starts the daemon with HY4_CHATD_PROFILE=1 HY4_PROFILE=1
# HY4_STREAM_TIMING=1, sends one greedy streaming request, stops the
# daemon, and prints the prefill/decode phase tables, the per-token wall
# times and 1 Hz GPU / CPU / IO samples. Needs the GPU to be idle.
# Env: HY4_MODEL / HY4_MODEL_DIR (see tools/model_path.sh; default is the
# official models/hy4-iq2/Hy4-IQ2.gguf), PORT (default 18897); extra HY4_*
# vars are passed through to the daemon.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${1:-/tmp/hy4bench/profile}"
MAXTOK="${2:-24}"
PROMPT="${3:-用三句话介绍一下长城。}"
PORT="${PORT:-18897}"
[ -f "$ROOT/.hy4env" ] && . "$ROOT/.hy4env"
HY4_ROOT="$ROOT"
. "$ROOT/tools/model_path.sh"
MODEL="$(hy4_model_path)" || exit 1

if nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q .; then
    echo "GPU busy, refusing to start"; exit 1
fi
mkdir -p "$OUT"; rm -f "$OUT"/*.log "$OUT"/*.txt
cd "$ROOT" || exit 1
md5sum ./hy4 > "$OUT/bin.txt"

HY4_CHATD_PROFILE=1 HY4_PROFILE=1 HY4_STREAM_TIMING=1 \
    ./hy4 --chat-daemon "$MODEL" "$PORT" > "$OUT/serve.log" 2>&1 &
SP=$!
for _ in $(seq 1 600); do grep -q "=== ST22 BIND" "$OUT/serve.log" && break; sleep 1; done

( while kill -0 $SP 2>/dev/null; do
    g=$(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits)
    c=$(awk '{print $14+$15}' /proc/$SP/stat 2>/dev/null)
    r=$(awk '/^rchar|^read_bytes/{printf "%s ", $2}' /proc/$SP/io 2>/dev/null)
    echo "$(date +%s.%N | cut -c1-14) gpu=$g cpu_ticks=$c io=$r"
    sleep 1
  done ) > "$OUT/samples.txt" &

BODY=$(python3 -c 'import json,sys; print(json.dumps({"messages":[{"role":"user","content":sys.argv[1]}],"max_tokens":int(sys.argv[2]),"stream":True}, ensure_ascii=False))' "$PROMPT" "$MAXTOK")
curl -sN -m 7200 -H "Content-Type: application/json" -X POST --data "$BODY" \
    "http://127.0.0.1:$PORT/v1/chat" > "$OUT/sse.txt"
kill -TERM $SP; wait $SP

grep -E "CHATD (PREFILL|DECODE|TOKEN)|per-forward|stream checkpoint|pinned weights \[|devpool \[|layer prefetch \[" "$OUT/serve.log"
echo "VRAM_PEAK_MIB=$(awk '{split($3,a,","); print a[1]}' "$OUT/samples.txt" | sort -n | tail -1)"
