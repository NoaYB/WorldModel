#!/usr/bin/env bash
# The online loop reads <data_dir>/phase1/{meta.json,arrays.npz,edges.json}: the action vocabulary,
# an empty replay pool, and the host graph. Build them from the live env for each network size.
#   bash scripts/prepare_data.sh            # N = 15 25 50 100
#   bash scripts/prepare_data.sh 15 100
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
for N in ${*:-15 25 50 100}; do
  if [ "$N" = 15 ]; then d=data; sweep=src/configs/runs/phase1.yaml; rid=p1_sd_perfect_random
  else d=data_n$N; sweep=src/configs/runs/scale.yaml; rid=sc${N}_ServerDowntime; fi
  bash scripts/wm.sh scale_meta -c base paths.data_dir="$d" --sweep "$sweep" --run-id "$rid"
done
