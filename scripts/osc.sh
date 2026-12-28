#!/usr/bin/env bash
# OSC -- fix the post-crossing oscillation. Each DreamerV3 mechanism is applied
# INDEPENDENTLY on top of the retnorm baseline, 3 seeds each, one cell.
#
#   bash scripts/osc.sh smoke                     # ALWAYS FIRST, ~3 min, one GPU
#   bash scripts/osc.sh repro                     # default path unchanged? ~25 min
#   bash scripts/osc.sh queue [arm] [attacker]    # print the seed sweep for run_queue.sh
#   bash scripts/osc.sh seeds [arm] [attacker]    # same sweep, plain round-robin
#   bash scripts/osc.sh report                    # per-arm mean +- sd over seeds
#   bash scripts/osc.sh figures                   # curves + rolling sd, seeds overlaid
#
# ARMS (each inherits e30n_vector and changes ONE thing; e30f is all of them):
#   e30n_vector  retnorm only                    -- THE BAR every fix must beat
#   e30w_vector  + trajectory weight cumprod(gamma*cont)
#   e30s_vector  + slowreg 1.0
#   e30c_vector  + actor/critic grad_clip 10.0    (not a stock value)
#   e30f_vector  + traj_weight + slowreg + slow_target false  (full stock recipe)
#   e30u_vector  + actor/critic lr warmup 1000   (stock)
#   e30l_vector  + cosine lr decay to 0.1x over the run
#
# BUDGET. ITERS=5000 bash scripts/osc.sh queue ...  runs 5x longer (250k env
# steps, still 12x under PPO's 3.2M) under run names suffixed `_i5000`;
# `osc.sh report --suffix _i5000` reads them.
#
# SEEDS. `compute.seed=N` seeds torch/numpy (weights, replay sampling, prefill
# actions); `--seed` seeds the ENVIRONMENT child, whose episode seed is
# base + episode index -- so consecutive bases would replay nearly the same
# attacker sequence shifted by one episode. The env base is therefore
# N * 100003, far apart per seed. Both vary together: that is what "a seed"
# means in the write-up.
#
#   results/<arm>_<attacker>_s<N>/    one run per seed (driver.py writes there)
#   results/OSC/                      logs, REPORT.md, figures
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

OUT=results/OSC; LOGS=$OUT/logs; mkdir -p "$LOGS"
SWEEP=src/configs/runs/phase1.yaml
ARMS=(e30n_vector e30w_vector e30s_vector e30c_vector e30f_vector e30u_vector e30l_vector
      e30e_vector e30g_vector e30h_vector
      ez_vector ez_graph ez_vecgraph ez_text ez_all)      # the paper arms
# Primary cell first (the default when no attacker is given); Exfiltration is
# the CONFIRM cell. All 7 attackers are addressable for the FINAL sweep; the
# maps are exp0830.sh's / retnorm.sh's. DFSImpact, BruteForce and Inactive have
# control 0.0, so no crossing is defined there -- return curves only.
COLS=(BFSServerDowntime Exfiltration ServerDowntime BFSExfiltration
      DFSImpact BruteForce Inactive)
declare -A ENV=( [BFSServerDowntime]=p1_bfssd_perfect_late
                 [Exfiltration]=p1_exfil_perfect_random
                 [ServerDowntime]=p1_sd_perfect_random
                 [BFSExfiltration]=p1_bfsexfil_decoydet_heavy
                 [DFSImpact]=p1_dfs_perfect_random
                 [BruteForce]=p1_brute_perfect_random
                 [Inactive]=p1_inactive_control )
declare -A CTL=( [BFSServerDowntime]=986.7 [Exfiltration]=716.7
                 [ServerDowntime]=976.7 [BFSExfiltration]=473.3
                 [DFSImpact]=0.0 [BruteForce]=0.0 [Inactive]=0.0 )
SEEDS=${SEEDS:-"1 2 3"}
PREFILL=50; ITERS=${ITERS:-1000}; TRAIN_RATIO=32
WANT=$((PREFILL + ITERS))
# A NON-DEFAULT BUDGET GETS ITS OWN RUN NAME. exp0830.sh let ITERS vary under a
# fixed name and two writers landed on one file; here `_i<ITERS>` is appended
# so a 5000-episode run never touches the 1000-episode one.
SUF=""; [ "$ITERS" != 1000 ] && SUF="_i${ITERS}"
NEED_MB=${NEED_MB:-6000}          # measured e30n_vector peak ~4.5 GB + headroom
NEED_MB_TEXT=${NEED_MB_TEXT:-30000}   # text/all arms carry a 3B SLM; re-measure with `final.sh smoke`
need_of () { case "$1" in *_text|*_all) echo "$NEED_MB_TEXT" ;; *) echo "$NEED_MB" ;; esac; }
# Identical to exp0830.sh / retnorm.sh, so the only differences from the
# finished e30n cells are the seed and the arm's one config key.
COMMON="--from-scratch --no-seed --prefill $PREFILL --iterations $ITERS --train-ratio $TRAIN_RATIO --sweep $SWEEP"

cell_cmd () {   # $1=arm $2=attacker $3=seed -> the full command line
  local name="$1_$2_s$3$SUF"
  echo "bash scripts/wm.sh dreamer -c $1 run.name=$name compute.seed=$3 $COMMON" \
       "--run-id ${ENV[$2]} --control-return ${CTL[$2]} --seed $(( $3 * 100003 ))" \
       "> $LOGS/online_$name.log 2>&1"
}
pick () {   # filters: an arm name and/or an attacker, any order
  rows=("${ARMS[@]}"); cols=("${COLS[0]}")
  while [ $# -gt 0 ]; do
    if [[ " ${ARMS[*]} " == *" $1 "* ]]; then rows=("$1")
    elif [ -n "${ENV[$1]:-}" ]; then cols=("$1")
    else echo "unknown filter: $1 (arms: ${ARMS[*]}; attackers: ${COLS[*]})" >&2; exit 2; fi
    shift
  done
}
PY=.venvs/modeling/bin/python

case "${1:?stage required: smoke|repro|queue|seeds|report|figures}" in

  smoke)
    # `smoke [arm]` (default e30f_vector): 2 prefill + 3 online episodes, one
    # gradient step each. Proves the config keys load, the arm's log keys
    # appear, nothing NaNs. Extra args after the arm are passed to the driver.
    arm=e30f_vector
    if [[ -n "${2:-}" && " ${ARMS[*]} " == *" $2 "* ]]; then arm=$2; set -- "$1" "${@:3}"; fi
    g="${CUDA_VISIBLE_DEVICES:-0}"; g="${g%%,*}"
    echo "== configs load"
    PYTHONPATH=src $PY - <<'PYEOF'
from config import schema
for n in ["e30r_vector", "e30n_vector", "e30w_vector", "e30s_vector", "e30c_vector", "e30f_vector",
          "e30u_vector", "e30l_vector", "e30e_vector", "e30g_vector", "e30h_vector"]:
    c = schema.load(n); a, w = c.actorcritic, c.worldmodel
    print(f"  {n:12s} return_norm={a.return_norm:15s} traj_weight={a.traj_weight!s:5s} "
          f"slowreg={a.slowreg:<4} slow_target={a.slow_target!s:5s} grad_clip={a.grad_clip:<6} "
          f"lr={a.lr_schedule}/{a.lr_warmup} reward={a.imagined_reward:7s} "
          f"events={w.recon.get('events', 0)} balance={w.reward_balance!s:5s} residual={w.reward_residual}")
PYEOF
    echo "== smoke $arm on BFSServerDowntime  gpu $g  $LOGS/smoke_$arm.log"
    CUDA_VISIBLE_DEVICES="$g" bash scripts/wm.sh dreamer -c "$arm" run.name="osc_smoke_$arm" \
      --from-scratch --no-seed --prefill 2 --iterations 3 --train-ratio 1 --eval-every 0 \
      --sweep "$SWEEP" --run-id "${ENV[BFSServerDowntime]}" \
      --control-return "${CTL[BFSServerDowntime]}" "${@:2}" > "$LOGS/smoke_$arm.log" 2>&1 \
      || { echo "SMOKE FAILED -- see $LOGS/smoke_$arm.log"; tail -n 30 "$LOGS/smoke_$arm.log"; exit 1; }
    ARM="$arm" $PY - "$(ls results/osc_smoke_$arm/dreamer_*.json | head -n 1)" <<'PYEOF'
import json, math, os, sys
d = json.load(open(sys.argv[1])); h = d["history"]
trained = [r for r in h if not r.get("prefill")]
want = ["ac_weight", "ac_cont", "ac_adv_scale", "ac_lr", "ac_return", "wm_kl", "wm_kl_raw",
        "wm_kl_below_free", "wm_post_entropy", "wm_prior_entropy"]
arm = os.environ["ARM"]
if arm in ("e30e_vector", "e30h_vector"):
    want += ["wm_events", "ac_p_touch", "ac_p_cap"]
last = trained[-1]
missing = [k for k in want if k not in last]
bad = [k for k in want if k in last and not math.isfinite(float(last[k]))]
print(f"  rows={len(h)} trained={len(trained)}")
for k in want:
    print(f"  {k:18s} {last.get(k)}")
print("  MISSING:", missing or "none", " NON-FINITE:", bad or "none")
sys.exit(1 if missing or bad else 0)
PYEOF
    ;;

  repro)
    # Re-run the DEFAULT path (e30r_vector: batch_std, every new flag off) on
    # the new code and compare against the finished e30_vector baseline. It
    # writes to its own name so nothing on disk is touched.
    g="${CUDA_VISIBLE_DEVICES:-0}"; g="${g%%,*}"
    name=e30r2_vector_BFSServerDowntime
    echo "  -> $name  gpu $g  $LOGS/online_$name.log"
    CUDA_VISIBLE_DEVICES="$g" bash scripts/wm.sh dreamer -c e30r_vector run.name="$name" \
      $COMMON --run-id "${ENV[BFSServerDowntime]}" --control-return "${CTL[BFSServerDowntime]}" \
      > "$LOGS/online_$name.log" 2>&1
    PYTHONPATH=src $PY -m eval.osc_report --repro
    ;;

  queue)
    # One line per (arm, attacker, seed) for scripts/run_queue.sh. Completed
    # runs are omitted (FORCE=1 keeps them).
    pick "${@:2}"
    for c in "${cols[@]}"; do for a in "${rows[@]}"; do for s in $SEEDS; do
      name="${a}_${c}_s${s}${SUF}"
      have=$(cat results/"$name"/dreamer_*.json 2>/dev/null | grep -c '"iteration":' || true)
      [ "${have:-0}" -ge "$WANT" ] && [ -z "${FORCE:-}" ] && continue
      echo "$(need_of "$a") $name $WANT $(cell_cmd "$a" "$c" "$s")"
    done; done; done
    ;;

  seeds)
    # The same sweep without the scheduler: one job per visible GPU, round-robin.
    pick "${@:2}"
    if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then IFS=, read -r -a GPUS <<< "$CUDA_VISIBLE_DEVICES"
    else GPUS=(0); fi
    n=0
    for c in "${cols[@]}"; do for a in "${rows[@]}"; do for s in $SEEDS; do
      name="${a}_${c}_s${s}${SUF}"
      if pgrep -f "run.name=$name( |\$)" >/dev/null 2>&1; then echo "  [$name] running elsewhere, skipping"; continue; fi
      have=$(cat results/"$name"/dreamer_*.json 2>/dev/null | grep -c '"iteration":' || true)
      if [ "${have:-0}" -ge "$WANT" ] && [ -z "${FORCE:-}" ]; then echo "  [$name] complete, skipping (FORCE=1 to re-run)"; continue; fi
      while [ "$(jobs -rp | wc -l)" -ge "${#GPUS[@]}" ]; do wait -n || true; done
      g="${GPUS[$(( n % ${#GPUS[@]} ))]}"; n=$((n + 1))
      echo "  -> $name  gpu $g"
      CUDA_VISIBLE_DEVICES="$g" bash -c "$(cell_cmd "$a" "$c" "$s")" &
    done; done; done
    wait
    echo "seeds done -> $LOGS"
    ;;

  report)  PYTHONPATH=src exec $PY -m eval.osc_report "${@:2}" ;;
  figures) PYTHONPATH=src exec $PY -m eval.osc_figures "${@:2}" ;;
  *) echo "unknown stage: $1" >&2; exit 2 ;;
esac
