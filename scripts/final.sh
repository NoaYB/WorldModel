#!/usr/bin/env bash
# FINAL -- every headline experiment on the stabilised recipe (`ez_*`), seeded,
# through one queue.
#
#   bash scripts/final.sh smoke        # 6 short runs, measures peak VRAM per arm (GPU, ~30 min)
#   bash scripts/final.sh queue        # -> results/FINAL/queue.txt (206 jobs; completed ones omitted)
#   bash scripts/final.sh status       # complete / running / pending per block
#   bash scripts/final.sh ppo          # PPO at N=25/50/100, CPU, sequential, days (start on day 1)
#   bash scripts/final.sh report       # the 3 tables -> results/FINAL/T*.md
#   bash scripts/final.sh figures      # the 5 figures -> results/FINAL/F*.{png,pdf}
#
# Blocks (all at the exp0830 budget unless stated):
#   A  ablation, vector x BFSServerDowntime, 3 seeds: ez_vector @5,000; e30g_vector @5,000 (the @1,050 cell is in B)
#   B  modality N=15, numeric arms x 7 attackers x 3 seeds        (ez_vector ez_graph ez_vecgraph)
#   C  modality N=15, text/all x 4 scoreable attackers x 1 seed  (~69 h per cell)
#   D  scale N=25/50/100, vector+graph x 7 attackers x 3 seeds   (2-25 h per cell)
#
# Run names: N=15 `ez_<arm>_<att>_s<seed>[_i5000]`, N>15 `ez<N>_<arm>_<att>_s<seed>`.
# Nothing here writes to an e30*/sc* directory.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

OUT=results/FINAL; LOGS=$OUT/logs; mkdir -p "$LOGS"
NUMERIC=(ez_vector ez_graph ez_vecgraph)
HEAVY=(ez_text ez_all)
ALL7=(BFSServerDowntime ServerDowntime Exfiltration BFSExfiltration DFSImpact BruteForce Inactive)
SCOREABLE=(BFSServerDowntime ServerDowntime Exfiltration BFSExfiltration)
PY=.venvs/modeling/bin/python
# Peak VRAM per arm (MB) for the scheduler. Numeric N=15 and the SCALE cells are
# measured; text/all are re-measured by `smoke` (the field postdates their runs).
export NEED_MB=${NEED_MB:-6000}
export NEED_MB_TEXT=${NEED_MB_TEXT:-30000}

case "${1:?stage required: smoke|queue|status|ppo|report|figures}" in

  smoke)
    # 2 prefill + 3 online episodes per arm. Prints the peak gpu_mem_mb so the
    # NEED table can be set before the queue is built.
    g="${CUDA_VISIBLE_DEVICES:-0}"; g="${g%%,*}"
    for a in ez_vector ez_graph ez_text ez_all; do
      CUDA_VISIBLE_DEVICES="$g" bash scripts/osc.sh smoke "$a" || exit 1
      $PY - "$(ls results/osc_smoke_$a/dreamer_*.json | head -n 1)" "$a" <<'PYEOF'
import json, sys
h = json.load(open(sys.argv[1]))["history"]
mem = max((r.get("gpu_mem_mb") or 0) for r in h)
lr = [r.get("ac_lr") for r in h if not r.get("prefill")]
print(f"  PEAK gpu_mem_mb {sys.argv[2]}: {mem:.0f}   ac_lr per iteration: {lr}")
PYEOF
    done
    # N=100, both arms, the FINAL configs (scale.sh smoke reports its own peak).
    CUDA_VISIBLE_DEVICES="$g" ARM_CFG_PREFIX=ez NAME_PREFIX=ez bash scripts/scale.sh smoke vector
    CUDA_VISIBLE_DEVICES="$g" ARM_CFG_PREFIX=ez NAME_PREFIX=ez bash scripts/scale.sh smoke graph
    echo "set NEED_MB_TEXT to the larger of the text/all peaks (+20%) before 'final.sh queue'"
    ;;

  queue)
    q="$OUT/queue.txt"
    {
      echo "# A ablation"
      # ez_vector x BFSSD at 1,050 episodes is block B's cell; only the long runs live here.
      ITERS=5000 bash scripts/osc.sh queue ez_vector BFSServerDowntime
      ITERS=5000 bash scripts/osc.sh queue e30g_vector BFSServerDowntime
      echo "# B modality numeric"
      for a in "${NUMERIC[@]}"; do for c in "${ALL7[@]}"; do
        bash scripts/osc.sh queue "$a" "$c"; done; done
      echo "# C modality text/all (1 seed)"
      for a in "${HEAVY[@]}"; do for c in "${SCOREABLE[@]}"; do
        SEEDS="1" bash scripts/osc.sh queue "$a" "$c"; done; done
      echo "# D scale"
      ARM_CFG_PREFIX=ez NAME_PREFIX=ez SEEDS="1 2 3" bash scripts/scale.sh queue
    } > "$q"
    n=$(grep -vc '^#' "$q" || true)
    dup=$(grep -v '^#' "$q" | awk '{print $2}' | sort | uniq -d | head -n 3)
    [ -z "$dup" ] || { echo "DUPLICATE run names in queue: $dup" >&2; exit 2; }
    echo "$q: $n pending jobs ($(grep -v '^#' "$q" | awk '{s+=$1} END{print s/1024}') GB total need)"
    echo "launch: CUDA_VISIBLE_DEVICES=0 bash scripts/run_queue.sh $q"
    ;;

  status)
    # Per block: complete / running / pending, derived the same way run_queue.sh does.
    q="$OUT/queue.txt"; [ -f "$q" ] || { echo "no $q -- run 'final.sh queue' first" >&2; exit 2; }
    blk=""; declare -A C=() R=() P=()
    while IFS= read -r line; do
      [[ "$line" == \#* ]] && { blk="${line#\# }"; continue; }
      [ -n "${line// }" ] || continue
      read -r _ name want _ <<< "$line"
      if pgrep -f "run.name=$name( |\$)" >/dev/null 2>&1; then R[$blk]=$(( ${R[$blk]:-0} + 1 ))
      else
        have=$(cat results/"$name"/dreamer_*.json 2>/dev/null | grep -c '"iteration":' || true)
        if [ "${have:-0}" -ge "$want" ]; then C[$blk]=$(( ${C[$blk]:-0} + 1 ))
        else P[$blk]=$(( ${P[$blk]:-0} + 1 )); fi
      fi
    done < "$q"
    for b in "A ablation" "B modality numeric" "C modality text/all (1 seed)" "D scale"; do
      printf '  %-32s complete %3d  running %3d  pending %3d\n' "$b" "${C[$b]:-0}" "${R[$b]:-0}" "${P[$b]:-0}"
    done
    ;;

  ppo)
    # Cyberwheel's own PPO at N=25/50/100: 18 trainings then 18 scorings. CPU.
    bash scripts/scale.sh ppo-configs
    bash scripts/scale.sh ppo train
    bash scripts/scale.sh ppo score
    ;;

  report)  PYTHONPATH=src exec $PY -m eval.final_report --tables "${@:2}" ;;
  figures) PYTHONPATH=src exec $PY -m eval.final_report --figures "${@:2}" ;;
  *) echo "unknown stage: $1" >&2; exit 2 ;;
esac
