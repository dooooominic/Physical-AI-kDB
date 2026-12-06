#!/usr/bin/env bash
# Ingest the 30 library papers one at a time (LIBERO-Plus is held out for Submission 2).
# The kDB is committed after every paper; validate+ground run on the rows each ingest wrote.
cd "$(dirname "$0")/.."
grep -v '^2510.13626' scripts/papers.txt | while read -r id ver name; do
  if [ -n "$SKIP_DONE" ] && git -C kdb log --oneline | grep -q "ingest $id "; then continue; fi
  uv run kdb ingest "kdb/papers/$id.pdf" --verbose || echo "FAILED $id"
done
