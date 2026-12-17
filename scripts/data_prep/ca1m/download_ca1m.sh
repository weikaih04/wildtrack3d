#!/bin/bash
# Download the full CA-1M release (one WebDataset tar per capture; 3,117 train + 106 val, ~1.83 TB).
# Links come from the official repo (apple/ml-cubifyanything data/{train,val}.txt). Resumable: a finished
# tar gets a `.done` marker; failures are appended to <out>/fail.txt. Apple's CDN sustained ~1.4 GB/s at P=24.
# usage: bash download_ca1m.sh <out_dir> [parallel=24]
set -u
OUT=$1; P=${2:-24}
mkdir -p "$OUT/train" "$OUT/val"
for s in val train; do
  [ -f "$OUT/ca1m_$s.txt" ] || curl -sfL "https://raw.githubusercontent.com/apple/ml-cubifyanything/main/data/$s.txt" -o "$OUT/ca1m_$s.txt"
  grep -v '^\s*$' "$OUT/ca1m_$s.txt" | xargs -P "$P" -I{} sh -c 'f="$0/$(basename {})"; [ -f "$f.done" ] && exit 0;
    curl -sSfL --retry 8 --retry-delay 5 -C - -o "$f" {} && touch "$f.done" || echo "FAIL {}" >> "$1/fail.txt"' "$OUT/$s" "$OUT"
done
echo "done $(date -u)"
