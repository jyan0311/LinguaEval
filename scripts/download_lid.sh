#!/usr/bin/env bash
# Download / link the fastText FLORES LID model used by PSA Protocol A.
# The binary is ~1.1GB and is NOT vendored in git.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST_DIR="${DEST_DIR:-$ROOT/models/lid}"
DEST="$DEST_DIR/fasttext_lid176_flores.bin"
mkdir -p "$DEST_DIR"

# Prefer existing cluster copies
CANDIDATES=(
  "${LID_PATH:-}"
  "/home/jyan0311/mg61_scratch/jyan_scratch/opd2_runs/models/lid/fasttext_lid176_flores.bin"
  "/scratch/mg61/jyan_scratch/opd2_runs/models/lid/fasttext_lid176_flores.bin"
)

if [[ -f "$DEST" ]]; then
  echo "already present: $DEST"
  exit 0
fi

for c in "${CANDIDATES[@]}"; do
  [[ -n "$c" && -f "$c" ]] || continue
  ln -s "$c" "$DEST"
  echo "symlinked $DEST -> $c"
  exit 0
done

echo "No local copy found."
echo "Place fasttext_lid176_flores.bin at:"
echo "  $DEST"
echo "or set LID_PATH / LINGUAEVAL_LID_PATH."
echo "PSA/opd2 stores it under opd2_runs/models/lid/."
exit 1
