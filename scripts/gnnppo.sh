#!/usr/bin/env bash
# GNN-PPO baseline (gp_graph): the graph arm's [N,5] observation + GAT encoder with
# standard PPO in place of the world model. Same 84-cell matrix as ez_graph
# (7 attackers x 3 seeds x N in 15/25/50/100), same run-ids, controls, seeds,
# env-step budget and crossing metric. Independent of every running job: new
# entrypoint (entrypoints.gnnppo), own queue file and own scheduler log.
#
#   bash scripts/gnnppo.sh smoke [N]      # 3 episodes at N (default 15) on one GPU; prints peak MB
#   bash scripts/gnnppo.sh queue          # writes results/GNNPPO/queue.txt (84 lines), prints it
#   bash scripts/gnnppo.sh status         # complete / running / pending per N
#
# Per-N numbers are copied from scripts/osc.sh (N=15) and scripts/scale.sh (N>15);
# GNN-PPO has no random prefill, so --iterations = prefill + iterations of that cell.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY=.venvs/modeling/bin/python
OUT=results/GNNPPO
DATA_ROOT=${CW_DATA_ROOT:-$PWD}
ATTS=(BFSServerDowntime ServerDowntime Exfiltration BFSExfiltration DFSImpact BruteForce Inactive)
SEEDS=${SEEDS:-"1 2 3"}
SIZES=${SIZES:-"15 25 50 100"}
QUEUE_FILE=${QUEUE_FILE:-$OUT/queue.txt}   # e.g. SIZES=100 QUEUE_FILE=results/GNNPPO/queue_n100.txt

declare -A ENV15=( [BFSServerDowntime]=p1_bfssd_perfect_late [Exfiltration]=p1_exfil_perfect_random
                   [ServerDowntime]=p1_sd_perfect_random [BFSExfiltration]=p1_bfsexfil_decoydet_heavy
                   [DFSImpact]=p1_dfs_perfect_random [BruteForce]=p1_brute_perfect_random
                   [Inactive]=p1_inactive_control )
declare -A CTL15=( [BFSServerDowntime]=986.7 [Exfiltration]=716.7 [ServerDowntime]=976.7
                   [BFSExfiltration]=473.3 [DFSImpact]=0.0 [BruteForce]=0.0 [Inactive]=0.0 )
declare -A EPISODES=([15]=1050 [25]=618 [50]=309 [100]=157)   # prefill + iterations of the WM cell
declare -A STEPS=([15]=50 [25]=85 [50]=170 [100]=335)
# peak gpu_mem_mb from `smoke` x ~1.5 (the update path allocates the whole rollout)
declare -A NEED=([15]=3000 [25]=4000 [50]=16000 [100]=18000)
# N=100: minibatch 335 steps x 331 nodes OOMs (>40 GB); chunk the forward to 84 steps (smoke: 14 GB)
declare -A EXTRA=([15]= [25]= [50]="ppo.micro_steps=85" [100]="ppo.micro_steps=84")

control_of () {   # $1=N $2=attacker
  if [ "$1" = 15 ]; then echo "${CTL15[$2]}"
  else awk -F'\t' -v n="$1" -v a="$2" '$1==n && $2==a {print $3}' results/SCALE/controls.tsv; fi
}
run_id_of () { if [ "$1" = 15 ]; then echo "${ENV15[$2]}"; else echo "sc$1_$2"; fi; }
sweep_of ()  { if [ "$1" = 15 ]; then echo src/configs/runs/phase1.yaml; else echo src/configs/runs/scale.yaml; fi; }
name_of ()   { if [ "$1" = 15 ]; then echo "gp_graph_$2_s$3"; else echo "gp$1_graph_$2_s$3"; fi; }
data_of ()   { if [ "$1" != 15 ]; then echo "paths.data_dir=$DATA_ROOT/data_n$1"; fi; }

cmd_of () {   # $1=N $2=attacker $3=seed $4=iterations $5=run.name [$6=extra hydra overrides]
  local N=$1 att=$2 s=$3 it=$4 name=$5 extra=${6:-}
  echo "PYTHONPATH=src $PY -m entrypoints.gnnppo -c gp_graph run.name=$name compute.seed=$s $(data_of "$N") $extra" \
       "--iterations $it --sweep $(sweep_of "$N") --run-id $(run_id_of "$N" "$att")" \
       "--control-return $(control_of "$N" "$att") --seed $((s * 100003))" \
       "> $OUT/logs/online_$name.log 2>&1"
}

rows_of () { local f; f=$(ls results/"$1"/dreamer_*.json 2>/dev/null | head -n 1); [ -n "$f" ] && grep -c '"iteration":' "$f" || echo 0; }

case "${1:-}" in
  smoke)
    N=${2:-15}; att=${3:-ServerDowntime}; name="gp_smoke_n${N}"
    rm -rf "results/$name"; mkdir -p "$OUT/logs"
    echo "smoke: N=$N $att, 3 episodes, rollout every 1 episode, cuda device ${CUDA_VISIBLE_DEVICES:-unset}"
    bash -c "$(cmd_of "$N" "$att" 1 3 "$name" "ppo.rollout_episodes=1 ppo.ckpt_every=2")" && true
    $PY - "results/$name" <<'PYEOF'
import json, sys, glob, math
f = glob.glob(sys.argv[1] + "/dreamer_*.json")[0]; d = json.load(open(f))
h = d["history"]; assert len(h) == 3, len(h)
assert all(r["prefill"] is False for r in h)
for r in h:
    for k, v in r.items():
        if isinstance(v, float): assert math.isfinite(v), (k, v)
print(f"  rows {len(h)}  env_steps {[r['env_steps'] for r in h]}  returns {[round(r['return'],1) for r in h]}")
print(f"  peak gpu_mem_mb {max(r['gpu_mem_mb'] or 0 for r in h)}  train_s {[r['train_s'] for r in h]}  collect_s {[r['collect_s'] for r in h]}")
print("  ppo logs:", {k: round(v, 4) if isinstance(v, float) else v for k, v in h[-1].items() if k.startswith("ppo_")})
print(f"  n_params {d['config']['n_params']}  n_actions {d['config']['n_actions']}  n_nodes {d['config']['n_nodes']}")
PYEOF
    ;;
  queue)
    mkdir -p "$OUT/logs"; : > "$QUEUE_FILE"
    for N in $SIZES; do
      echo "# GNN-PPO N=$N: ${EPISODES[$N]} episodes x ${STEPS[$N]} steps = $(( EPISODES[$N] * STEPS[$N] )) env steps" >> "$QUEUE_FILE"
      for att in "${ATTS[@]}"; do for s in $SEEDS; do
        name=$(name_of "$N" "$att" "$s"); ctl=$(control_of "$N" "$att")
        [ -n "$ctl" ] || { echo "no control for N=$N $att" >&2; exit 2; }
        [ -d "results/$name" ] && [ "$(rows_of "$name")" -ge "${EPISODES[$N]}" ] && continue
        echo "${NEED[$N]} $name ${EPISODES[$N]} $(cmd_of "$N" "$att" "$s" "${EPISODES[$N]}" "$name" "${EXTRA[$N]}")" >> "$QUEUE_FILE"
      done; done
    done
    echo "$(grep -vc '^#' "$QUEUE_FILE") pending cells -> $QUEUE_FILE"
    ;;
  status)
    for N in $SIZES; do
      c=0; r=0; p=0
      for att in "${ATTS[@]}"; do for s in $SEEDS; do
        name=$(name_of "$N" "$att" "$s")
        if [ "$(rows_of "$name")" -ge "${EPISODES[$N]}" ]; then c=$((c+1))
        elif pgrep -f "run.name=$name " >/dev/null 2>&1 || pgrep -f "run.name=$name$" >/dev/null 2>&1; then r=$((r+1))
        else p=$((p+1)); fi
      done; done
      echo "N=$N  complete $c  running $r  pending $p  (of $(( ${#ATTS[@]} * $(echo $SEEDS | wc -w) )))"
    done
    ;;
  *) sed -n 2,14p "$0"; exit 1 ;;
esac
