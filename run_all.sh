#!/usr/bin/env bash
# Rebuild everything: fetch -> embed -> layout -> bake. ~15 min on a 4-core CPU.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-.venv/bin/python}
$PY pipeline/01_fetch_hsc.py --n 10000          # ~5 GB of range reads from HuggingFace
$PY pipeline/02_embed.py --bf16 --crop 64       # --crop 28 reproduces the paper's "match" framing
$PY pipeline/03_layout.py
$PY pipeline/04_bake.py
echo "serve with: (cd site && python3 -m http.server 8000)"
