#!/bin/bash
# Download the official Hy4 GGUF (AngelSlim/Hy4-GGUF, linked from the
# tencent/Hy4 model card) with N parallel HTTP range requests.
#
#   tools/fetch_hy4_gguf.sh DEST_DIR [FILE] [JOBS]
#
# FILE defaults to Hy4-IQ2.gguf (309.6 GiB; routed gate/up in IQ2_XS, the
# rest Q4_K / Q6_K / BF16 / Q8_0). The download is resumable (1 GiB chunks,
# re-run the same command after an interruption), pinned to one repository
# revision, and verified against the file's sha256 before it is renamed
# into place. Needs: bash, curl, coreutils (truncate, dd, sha256sum).
# A single connection to Hugging Face is often ~10-15 MB/s; 8 jobs gave
# ~150 MB/s on the development machine.
set -u
DEST="${1:?usage: tools/fetch_hy4_gguf.sh DEST_DIR [FILE] [JOBS]}"
FILE="${2:-Hy4-IQ2.gguf}"
JOBS="${3:-8}"
REPO=AngelSlim/Hy4-GGUF
REV=3ab6319e385d482075b5e9eb6e4bc1c3ffede8ec

case "$FILE" in
    Hy4-IQ2.gguf)
        SIZE=332404172096
        SHA=75884fbc57be7b5cd91d2db9cf9be6cd4745676dcbe4be526a7efe611df942d3 ;;
    *)
        # Other files: take size + sha256 from the Hub API for this revision.
        meta=$(curl -sfL "https://huggingface.co/api/models/$REPO/tree/$REV" | python3 -c '
import json, sys
for e in json.load(sys.stdin):
    if e["path"] == sys.argv[1]:
        print(e["size"], (e.get("lfs") or {}).get("oid", ""))' "$FILE")
        SIZE=${meta%% *}; SHA=${meta##* }
        [ -n "$SIZE" ] && [ -n "$SHA" ] || { echo "unknown file $FILE in $REPO@$REV" >&2; exit 1; } ;;
esac

URL="https://huggingface.co/$REPO/resolve/$REV/$FILE"
F="$DEST/$FILE"; C="$DEST/.chunks-$FILE"
CH=$((1 << 30)); N=$(( (SIZE + CH - 1) / CH ))
mkdir -p "$DEST" "$C" || exit 1
[ -f "$F" ] && { echo "$F already exists"; exit 0; }
avail=$(df -B1 --output=avail "$DEST" | tail -1)
[ -f "$F.part" ] || [ "$avail" -gt $((SIZE + 2 * JOBS * CH)) ] || {
    echo "not enough space in $DEST: need $SIZE + chunk scratch, have $avail" >&2; exit 1; }
[ -f "$F.part" ] || truncate -s "$SIZE" "$F.part" || exit 1

fetch() {
    i=$1; a=$((i * CH)); b=$((a + CH - 1)); [ $b -ge $SIZE ] && b=$((SIZE - 1))
    want=$((b - a + 1))
    [ -f "$C/$i.ok" ] && return 0
    for t in 1 2 3 4 5 6; do
        if curl -sfL --connect-timeout 30 --speed-time 60 --speed-limit 100000 \
                -r $a-$b -o "$C/$i.tmp" "$URL" &&
           [ "$(stat -c %s "$C/$i.tmp")" = "$want" ] &&
           dd if="$C/$i.tmp" of="$F.part" bs=8M seek=$a oflag=seek_bytes \
              conv=notrunc status=none; then
            rm -f "$C/$i.tmp"; touch "$C/$i.ok"; return 0
        fi
        rm -f "$C/$i.tmp"; sleep $((t * 5))
    done
    echo "chunk $i failed" >&2; return 1
}
export -f fetch; export C F CH SIZE URL

echo "$REPO@${REV:0:8} $FILE: $N chunks, $JOBS jobs -> $F ($(date +%T))"
seq 0 $((N - 1)) | xargs -P "$JOBS" -I{} bash -c 'fetch {}'
ok=$(ls "$C" | grep -c '\.ok$')
echo "chunks done: $ok/$N ($(date +%T))"
[ "$ok" = "$N" ] || { echo "incomplete; re-run the same command to resume" >&2; exit 1; }
echo "verifying sha256 ..."
got=$(sha256sum "$F.part" | cut -d' ' -f1)
if [ "$got" = "$SHA" ]; then
    mv "$F.part" "$F" && rm -rf "$C" && echo "OK $F ($(date +%T))"
else
    echo "sha256 mismatch: got $got want $SHA" >&2; exit 1
fi
