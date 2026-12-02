#!/usr/bin/env bash
# Reproduce every number in the paper. CPU only, ~5 GB RAM, ~40 min total.
set -euo pipefail

cd "$(dirname "$0")"
[ -d .venv ] || { python3 -m venv .venv; . .venv/bin/activate; pip install -r requirements.txt; }
. .venv/bin/activate

[ -d models/base ] || { echo "missing models/base — see README"; exit 1; }
[ -d models/chat ] || { echo "missing models/chat — see README"; exit 1; }

export THREADS="${THREADS:-24}"

# main harness: real pair, permutations, gauge, canonicalisation
python src/exp.py --phase all --blocks 8

# hypotheses H1..H9
for p in h1 h2 h2b h3 h4 h5 h6 h7 h8 h9; do
  echo "== $p"
  python src/plan2.py --phase "$p"
done

# dose-response / permutation accuracy / fine alpha sweep
python src/plan3.py --phase all --blocks 3

# cross-architecture control (GPT-2, post-norm LayerNorm)
python src/plan4.py

# tables + figures
BASE_SF="$PWD/models/base/model.safetensors" \
CHAT_SF="$PWD/models/chat/model.safetensors" \
python analysis/report.py > tables.md
python analysis/report.py --latex
python analysis/figs.py
command -v inkscape >/dev/null && inkscape --export-type=pdf paper/figures/*.svg

echo "done. tables.md + paper/figures/"
