#!/usr/bin/env bash
set -euo pipefail

# Re-run the frozen 15-host RQ1 validation in a new output directory.
if [ "$#" -ne 1 ]; then
  echo "usage: bash RQ1/experiment_1_15_hosts/run.sh NEW_OUTPUT_DIRECTORY" >&2
  exit 2
fi

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$project_root"
export PYTHONPATH=".local_deps:src:${PYTHONPATH:-}"
if ! /home/noayo/miniconda3/bin/python -c 'import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)'; then
  echo "CUDA GPU is required for the paper-size World Model run; no output directory was created." >&2
  exit 1
fi
exec /home/noayo/miniconda3/bin/python -B -m RQ1.code.rq1_learning_curve \
  --output-dir "$1" \
  --training-seeds 120101 121101 122101 123101 124101 125101 126101 127101 \
  --evaluation-seed 810001 --evaluation-episodes 200 \
  --budgets 3000 4000 5000 --prefill-episodes 10 --steps 50 \
  --wm-updates-per-episode 10 --wm-actor-updates-per-episode 10 \
  --wm-model-size paper --wm-device cuda --wm-imagination-horizon 15 \
  --wm-use-swept-discovery --wm-swept-discovery-min-probability 0.5 \
  --wm-success-trajectory-updates --threshold 0.35
