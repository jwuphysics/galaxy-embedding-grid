#!/usr/bin/env bash
# Rebuild the Euclid viewer: fetch -> layout -> bake. About 5 min on a 4-core CPU, no GPU or model weights needed.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
$PY euclid/pipeline/01_fetch.py     # ~1 GB of range reads from HuggingFace
$PY euclid/pipeline/02_layout.py    # --mae-block 9|10|11 (default 11)
$PY euclid/pipeline/03_bake.py
echo "serve with: (cd euclid/site && python3 -m http.server 8000)"
