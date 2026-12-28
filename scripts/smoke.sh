#!/usr/bin/env bash
# End-to-end check on one GPU (~10 min): imports, unit tests, data bootstrap for N=15,
# a 5-episode world-model run for the vector and graph arms, and a 3-episode GNN-PPO run.
#   ARMS="ez_vector ez_graph ez_text" bash scripts/smoke.sh    # text arm needs ~30 GB and Qwen2.5-3B
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
echo "== imports"
PYTHONPATH=src .venvs/modeling/bin/python -c "import entrypoints.dreamer, entrypoints.gnnppo, eval.final_paper, eval.final_report, eval.osc_report, eval.osc_figures, eval.scale_table, eval.scale_figures, eval.final_stability; print('  modeling ok')"
PYTHONPATH=src .venvs/cyberwheel/bin/python -c "import entrypoints.env_server, entrypoints.scale_meta, entrypoints.edges, entrypoints.policy_eval; print('  cyberwheel ok')"
echo "== data (N=15)"
[ -f data/phase1/edges.json ] || bash scripts/prepare_data.sh 15
echo "== tests"
PYTHONPATH=src .venvs/modeling/bin/python tests/test_actorcritic_inert.py
PYTHONPATH=src .venvs/modeling/bin/python tests/test_gnnppo_inert.py
for a in ${ARMS:-ez_vector ez_graph}; do echo "== world model: $a"; bash scripts/osc.sh smoke "$a"; done
echo "== gnn-ppo"
bash scripts/gnnppo.sh smoke 15
echo "SMOKE OK"
