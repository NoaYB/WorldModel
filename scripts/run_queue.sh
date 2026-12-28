#!/usr/bin/env bash
# Run a queue file (one job per line: <need_mb> <run.name> <want_rows> <command...>), one job per
# GPU in CUDA_VISIBLE_DEVICES (default 0), round-robin. Runs that already have >= want_rows are skipped.
#   bash scripts/final.sh queue && CUDA_VISIBLE_DEVICES=0,1 bash scripts/run_queue.sh results/FINAL/queue.txt
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
q=${1:?queue file}
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then IFS=, read -r -a GPUS <<< "$CUDA_VISIBLE_DEVICES"; else GPUS=(0); fi
JOBS_PER_GPU=${JOBS_PER_GPU:-1}
slots=$(( ${#GPUS[@]} * JOBS_PER_GPU ))
n=0
while IFS= read -r line; do
  [[ -z "${line// }" || "$line" == \#* ]] && continue
  read -r _ name want cmd <<< "$line"
  have=$(cat results/"$name"/dreamer_*.json 2>/dev/null | grep -c '"iteration":' || true)
  if [ "${have:-0}" -ge "$want" ]; then echo "[$name] complete, skipping"; continue; fi
  while [ "$(jobs -rp | wc -l)" -ge "$slots" ]; do wait -n || true; done
  g="${GPUS[$(( n % ${#GPUS[@]} ))]}"; n=$((n + 1))
  echo "[$name] gpu $g"
  CUDA_VISIBLE_DEVICES="$g" bash -c "$cmd" &
done < "$q"
wait
echo "queue done: $q"
