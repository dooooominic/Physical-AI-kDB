#!/usr/bin/env bash
# Download each library paper at the exact arXiv version into kdb/papers/<arxiv-id>.pdf
set -euo pipefail
dir="${1:-kdb/papers}"; mkdir -p "$dir"
here="$(cd "$(dirname "$0")" && pwd)"
while read -r id ver name; do
  out="$dir/$id.pdf"
  [ -s "$out" ] && head -c4 "$out" | grep -q '%PDF' && continue
  echo "downloading $id$ver ($name)"
  curl -sSfL -A "kdb-agent/0.1" -o "$out" "https://arxiv.org/pdf/$id$ver"
  head -c4 "$out" | grep -q '%PDF' || { echo "not a PDF: $id"; rm -f "$out"; exit 1; }
  sleep 1
done < "$here/papers.txt"
