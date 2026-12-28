#!/usr/bin/env bash
# EXP_0830 Step 1 -- every PPO baseline, in ONE command.
#
#   bash scripts/run_ppo.sh              # train what is missing, then score all
#   bash scripts/run_ppo.sh train        # training only
#   bash scripts/run_ppo.sh score        # scoring only (checkpoints must exist)
#   bash scripts/run_ppo.sh --force      # retrain even where checkpoints exist
#   bash scripts/run_ppo.sh --force --only dfs,bfsexfil   # just those two cells
#
# Tags: sd bfssd exfil bfsexfil dfs brute
#
# PPO is Cyberwheel's own, run in .venvs/cyberwheel. Two traps this script
# exists to make unmissable:
#
#   1. The red strategy CANNOT be set from the CLI -- `--red-agent` is silently
#      dropped for configs using the `agents:` dict. Each attacker therefore has
#      its own YAML pair, already written under cyberwheel/.../configs/.
#   2. NEVER pass --anneal-lr. The YAML value is the string `cosine_restarts`
#      and the bool CLI flag hits a dead branch (AttributeError).
#
# Scoring re-evaluates SAVED checkpoints (`--ppo-sweep`); it never retrains.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

PY=.venvs/cyberwheel/bin/python
MODELS=cyberwheel/cyberwheel/data/models
SWEEP=src/configs/runs/phase1.yaml
EPISODES=30
LOGS=results/PPO/logs
mkdir -p "$LOGS" results/base

# tag | env yaml | EXPERIMENT | phase1 run_id | output curve
#
# ServerDowntime is INCLUDED even though G5_PARITY already exists: its curve was
# scored on the phase0 `sd_perfect_random` with control 1210.0, while every
# EXP_0830 cell uses `p1_sd_perfect_random` with control 976.7. Different env,
# different control -- a ratio across them measures nothing. Re-scoring is
# checkpoint evaluation only, so it costs minutes and no retraining.
ROWS=(
  "sd|g5_parity.yaml|G5_PARITY|p1_sd_perfect_random|ppo_curve.json"
  "bfssd|g5_parity_bfssd.yaml|G5_PARITY_BFS|p1_bfssd_perfect_late|ppo_curve_bfs.json"
  "exfil|g5_parity_exfil.yaml|G5_PARITY_EXFIL|p1_exfil_perfect_random|ppo_curve_exfil.json"
  "bfsexfil|g5_parity_bfsexfil.yaml|G5_PARITY_BFSEXFIL|p1_bfsexfil_decoydet_heavy|ppo_curve_bfsexfil.json"
  "dfs|g5_parity_dfs.yaml|G5_PARITY_DFS|p1_dfs_perfect_random|ppo_curve_dfs.json"
  "brute|g5_parity_brute.yaml|G5_PARITY_BRUTE|p1_brute_perfect_random|ppo_curve_brute.json"
)

stage=all
FORCE=0
ONLY=""          # comma-separated tags; empty = every row
while [ $# -gt 0 ]; do
  case "$1" in
    --force)  FORCE=1 ;;
    --only)   ONLY="$2"; shift ;;
    train|score|all) stage="$1" ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
  shift
done

# Rerunning ONE cell is the common case: a crash in a red strategy kills a single
# column, and re-training the five that already finished costs ~40 min for
# nothing. --only filters the train and score loops. It deliberately does NOT
# filter the curve report below -- that report is the whole point of this script
# (it catches a curve scored against the wrong run_id), so it always covers all
# six rows regardless of what this invocation touched.
selected () { [ -z "$ONLY" ] && return 0; case ",$ONLY," in *,"${1%%_s[0-9]*}",*) return 0 ;; esac; return 1; }

# SEEDS="2 3": every row is expanded into seed copies. Seed 1 is the original
# unsuffixed run (G5_PARITY, results/base/ppo_curve.json, the yaml's `seed: 1`);
# seed S>1 gets <yaml>_sS.yaml (generated here from the seed-1 yaml, experiment
# <EXP>_SS, `seed: S`), results/base/<curve>_sS.json, logs *_sS.log. Existing
# checkpoints and curves are never rewritten by a seeded call.
SEEDS=${SEEDS:-}
ENVCFG=cyberwheel/cyberwheel/data/configs/environment
if [ -n "$SEEDS" ]; then
  EXP=()
  for r in "${ROWS[@]}"; do
    IFS='|' read -r t y e i o <<< "$r"
    for s in $SEEDS; do
      if [ "$s" = 1 ]; then EXP+=("$r"); continue; fi
      ys="${y%.yaml}_s${s}.yaml"
      sed -e "s/^experiment_name: .*/experiment_name: ${e}_S${s}/" \
          -e "s/^seed: .*/seed: ${s} # The seed to use for the experiment/" "$ENVCFG/$y" > "$ENVCFG/$ys"
      EXP+=("${t}_s${s}|$ys|${e}_S${s}|$i|${o%.json}_s${s}.json")
    done
  done
  ROWS=("${EXP[@]}")
fi

train_one () {   # $1=tag $2=yaml $3=EXPERIMENT
  if [ "$FORCE" = 0 ] && ls "$MODELS/$3"/blue_*.pt >/dev/null 2>&1; then
    echo "  [$1] checkpoints exist, skipping (use --force to retrain)"
    return 0
  fi
  echo "  [$1] training $3 ..."
  if ! $PY -m cyberwheel train "$2" > "$LOGS/ppo_train_$1.log" 2>&1; then
    echo "  [$1] TRAIN FAILED -- see $LOGS/ppo_train_$1.log"
    return 1
  fi
  echo "  [$1] done: $(ls "$MODELS/$3"/blue_*.pt 2>/dev/null | wc -l) checkpoints"
}

score_one () {   # $1=tag $2=EXPERIMENT $3=run_id $4=out
  echo "  [$1] scoring $2 against $3 ..."
  if ! bash scripts/wm.sh g5 -c base --ppo-sweep --ppo-exp "$2" \
       --sweep "$SWEEP" --run-id "$3" --episodes "$EPISODES" \
       --out "results/base/$4" > "$LOGS/ppo_score_$1.log" 2>&1; then
    echo "  [$1] SCORE FAILED -- see $LOGS/ppo_score_$1.log"
    return 1
  fi
  echo "  [$1] -> results/base/$4"
}

fail=0
if [ "$stage" = all ] || [ "$stage" = train ]; then
  echo "== training PPO baselines (~8 min each, CPU) =="
  for r in "${ROWS[@]}"; do
    IFS='|' read -r t y e _ _ <<< "$r"
    selected "$t" || continue
    train_one "$t" "$y" "$e" || fail=1
  done
fi

if [ "$stage" = all ] || [ "$stage" = score ]; then
  echo "== scoring checkpoints on OUR seeds and controls =="
  for r in "${ROWS[@]}"; do
    IFS='|' read -r t _ e i o <<< "$r"
    selected "$t" || continue
    score_one "$t" "$e" "$i" "$o" || fail=1
  done
fi

# VERIFY EVERY CURVE IS SCORED AGAINST THE RUN_ID ITS COLUMN USES. A curve
# measured in a different environment than the matching online cell is the
# 1210.0-vs-976.7 trap, and it is invisible unless checked.
echo
echo "== curves on disk =="
for r in "${ROWS[@]}"; do
  IFS='|' read -r t _ _ i o <<< "$r"
  if [ -f "results/base/$o" ]; then
    $PY - "results/base/$o" "$i" <<'PYEOF'
import json, sys
d = json.load(open(sys.argv[1]))
env, ctl = d.get("env"), d.get("control_return")
tag = "OK      " if env == sys.argv[2] else "MISMATCH"
name = sys.argv[1].split("/")[-1]
print(f"  {tag} {name:26s} env={env} control={ctl}")
PYEOF
  else
    echo "  MISSING  $o"
  fi
done

if [ "$fail" != 0 ]; then
  echo
  echo "one or more steps FAILED -- see $LOGS"
  exit 1
fi
echo
echo "next: bash scripts/exp0830.sh table"
