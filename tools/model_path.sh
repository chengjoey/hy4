#!/bin/bash
# Shared GGUF path resolution for tools/*.sh and bench/*.sh. Source this
# file; it defines hy4_model_dir() and hy4_model_path().
#
#   HY4_MODEL       explicit GGUF file (wins over everything else)
#   HY4_MODEL_DIR   directory holding the GGUF
#   HY4_ROOT        repository root (set by the caller; defaults to the
#                   parent of this script's directory)
#
# The default is the official tencent/Hy4 release: AngelSlim/Hy4-GGUF's
# single-file Hy4-IQ2.gguf under <repo>/models/hy4-iq2. A complete split
# set (e.g. the 39 Hy4-preview IQ2_XS shards) is also accepted when all
# shards are present. Directories containing *.part files are refused so a
# daemon never starts on a copy that is still being written.

hy4_model_root() {
    if [ -n "${HY4_ROOT:-}" ]; then
        printf '%s\n' "$HY4_ROOT"
    else
        (cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
    fi
}

hy4_model_dir() {
    if [ -n "${HY4_MODEL_DIR:-}" ]; then
        printf '%s\n' "$HY4_MODEL_DIR"
    else
        printf '%s/models/hy4-iq2\n' "$(hy4_model_root)"
    fi
}

hy4_model_path() {
    if [ -n "${HY4_MODEL:-}" ]; then
        printf '%s\n' "$HY4_MODEL"
        return 0
    fi
    local d first total have n
    d="$(hy4_model_dir)"
    if ls "$d"/*.part >/dev/null 2>&1; then
        echo "error: $d has *.part files (download/copy in progress)" >&2
        return 1
    fi
    first=$(ls "$d"/*-00001-of-*.gguf 2>/dev/null | head -1)
    if [ -n "$first" ]; then
        total=$(echo "$first" | sed -E 's/.*-00001-of-0*([0-9]+)\.gguf$/\1/')
        have=$(ls "${first%-00001-of-*}"-*-of-*.gguf 2>/dev/null | wc -l | tr -d ' ')
        [ "$have" = "$total" ] || {
            echo "error: $have of $total shards in $d" >&2
            return 1
        }
        printf '%s\n' "$first"
        return 0
    fi
    n=$(ls "$d"/*.gguf 2>/dev/null | wc -l | tr -d ' ')
    [ "$n" = 1 ] || {
        echo "error: expected one .gguf (or a complete split set) in $d, found $n" >&2
        return 1
    }
    ls "$d"/*.gguf
}
