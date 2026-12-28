#!/usr/bin/env bash
# Use an already authorized local archive and the pinned upstream data tools.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
mn="$PWD/external/MimicNow"
xm="$PWD/external/xmimic"
raw=$(realpath "${1:?pass raw dataset directory}")
store=$(realpath -m "${2:?pass new store path}")
py=${MPY:-$mn/.venv/bin/python}
meta="$raw/metadata/seed_metadata_v004.parquet"
index="$mn/configs/bones_seed_paper_129514_indices.txt"
.venv/bin/mplay verify
test -s "$raw/g1.tar.gz" && test -s "$meta" || { echo "Missing G1 archive or v004 metadata in $raw" >&2; exit 1; }
"$py" "$mn/tools/prepare_bones_seed.py" --data-dir "$raw" --clip-indices "$index" --output-dir "$store" --workers "${WORKERS:-8}"
"$py" "$mn/tools/prepare_curricula.py" --motion-dir "$store" --metadata "$meta" --out-dir "$store/curricula"
"$py" "$xm/tools/author_mask.py" "$meta" "$index" --verify-store "$store" > "$store/selection.json.tmp"
mv "$store/selection.json.tmp" "$store/selection.json"
"$py" tools/prepare_eval.py "$store"
.venv/bin/mplay verify --store "$store"
