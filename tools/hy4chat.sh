#!/bin/bash
# hy4 chat launcher.
#
#   tools/hy4chat.sh            # start the daemon if needed, then chat
#   tools/hy4chat.sh --fast     # start/chat in relaxed-precision fast mode (~2x faster)
#   tools/hy4chat.sh start      # start the daemon only (waits until ready)
#   tools/hy4chat.sh status     # is it running / ready?
#   tools/hy4chat.sh stop       # stop the daemon (frees the GPU)
#   tools/hy4chat.sh log        # follow the daemon log
#
# Env (may also be set in a git-ignored $ROOT/.hy4env, see .hy4env.example):
#   HY4_FAST          set to 1 to enable fast mode (__dp4a + GPU HC gates + adaptive MoE)
#   HY4_MODEL_DIR     directory holding the GGUF (one file or a split set)
#                     (default: $ROOT/models/hy4-iq2, the official Hy4 GGUF)
#   HY4_MODEL         model path (overrides HY4_MODEL_DIR)
#   HY4_CHAT_PORT     loopback port (18890)
#   HY4_CHAT_RUN_DIR  pid + log directory (${TMPDIR:-/tmp}/hy4chat)
# Extra args go to hy4chat.py.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
[ -f "$ROOT/.hy4env" ] && . "$ROOT/.hy4env"
HY4_ROOT="$ROOT"
. "$ROOT/tools/model_path.sh"
PORT="${HY4_CHAT_PORT:-18890}"
RUN_DIR="${HY4_CHAT_RUN_DIR:-${TMPDIR:-/tmp}/hy4chat}"
LOG="$RUN_DIR/daemon.log"
PIDF="$RUN_DIR/daemon.pid"
mkdir -p "$RUN_DIR"
export HY4_PREFIX_CACHE_DIR="${HY4_PREFIX_CACHE_DIR:-${HY4_ST24_CACHE_DIR:-$RUN_DIR}}"

FAST_ARGS=()
CLEAN_ARGS=()
for arg in "$@"; do
    if [ "$arg" = "--fast" ]; then
        export HY4_FAST=1
    else
        CLEAN_ARGS+=("$arg")
    fi
done
if [ "${HY4_FAST:-0}" = "1" ]; then
    FAST_ARGS=(--fast)
fi
set -- "${CLEAN_ARGS[@]+"${CLEAN_ARGS[@]}"}"

running() { [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; }
ready() { running && grep -q "=== ST22 BIND" "$LOG" 2>/dev/null; }

start() {
    if running; then
        ready && { echo "daemon already running (pid $(cat "$PIDF"), port $PORT)"; return 0; }
    else
        if nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -q .; then
            echo "GPU 已被其他进程占用："; nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
            return 1
        fi
        local model; model="$(hy4_model_path)" || return 1
        if [ -z "${HY4_EXPERT_PACK:-}" ] && [ -f "${model}.hy4pack" ]; then
            export HY4_EXPERT_PACK="${model}.hy4pack"
        fi
        local mode_tag=""
        [ "${HY4_FAST:-0}" = "1" ] && mode_tag=", --fast"
        echo "starting hy4 chat daemon: $model (port $PORT$mode_tag, warming non-routed weights ~50s...)"
        cd "$ROOT" || return 1
        setsid ./hy4 "${FAST_ARGS[@]+"${FAST_ARGS[@]}"}" --chat-daemon "$model" "$PORT" >"$LOG" 2>&1 </dev/null &
        echo $! >"$PIDF"
    fi
    for _ in $(seq 1 600); do
        ready && { echo "daemon ready (pid $(cat "$PIDF"))"; return 0; }
        running || { echo "daemon exited, see $LOG:"; tail -20 "$LOG"; return 1; }
        sleep 1
    done
    echo "daemon not ready after 600 s, see $LOG"; return 1
}

stop() {
    if running; then
        kill -TERM "$(cat "$PIDF")"
        for _ in $(seq 1 60); do running || break; sleep 1; done
        running && kill -KILL "$(cat "$PIDF")"
        echo "daemon stopped"
    else
        echo "daemon not running"
    fi
    rm -f "$PIDF"
}

case "${1:-chat}" in
    start) start ;;
    stop) stop ;;
    status) if ready; then echo "ready (pid $(cat "$PIDF"), port $PORT)"; elif running; then echo "starting"; else echo "stopped"; fi ;;
    log) tail -f "$LOG" ;;
    chat) shift 2>/dev/null; start && exec python3 "$ROOT/tools/hy4chat.py" --port "$PORT" --log "$LOG" "$@" ;;
    *) start && exec python3 "$ROOT/tools/hy4chat.py" --port "$PORT" --log "$LOG" "$@" ;;
esac
