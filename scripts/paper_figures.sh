#!/usr/bin/env bash
# Tables and figures from results/. Requires the runs described in README.md.
#   bash scripts/paper_figures.sh            # results/FINAL/{T*.md,F*.pdf,paper/}
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY=.venvs/modeling/bin/python
PYTHONPATH=src $PY -m eval.final_report --tables "$@"
PYTHONPATH=src $PY -m eval.final_report --figures "$@"
PYTHONPATH=src $PY -m eval.final_paper
[ -d results/GNNPPO ] && CW_GNNPPO=1 PYTHONPATH=src $PY -m eval.final_paper --out results/FINAL/paper_gnn || true
