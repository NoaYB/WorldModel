#!/usr/bin/env bash
# SCALE -- does the online-from-scratch sample-efficiency result hold as the
# network grows?  N = 15 (the finished e30n cells) / 25 / 50 / 100 hosts.
#
#   bash scripts/scale.sh meta                          # 1. per-N vocab/graph skeleton (seconds)
#   CUDA_VISIBLE_DEVICES=4 bash scripts/scale.sh smoke  # 2. N=100 wiring check (minutes)
#   bash scripts/scale.sh controls                      # 3. deploy_then_stop per (N, attacker), CPU
#   bash scripts/scale.sh ppo-configs                   # 4. 18 cyberwheel env yamls
#   bash scripts/scale.sh ppo [train|score] [N] [tag]   # 5. PPO baselines, CPU
#   CUDA_VISIBLE_DEVICES=4,5,7 bash scripts/scale.sh grid [arm] [attacker] [N]   # 6.
#   bash scripts/scale.sh table                         # 7. results/SCALE/TABLE.md
#   bash scripts/scale.sh figs                          # 8. results/SCALE/fig_curves / fig_scaling
#   bash scripts/scale.sh status                        # cell states (used by run_scalability_priority.sh)
#
# EVERY PER-N NUMBER LIVES IN THE TABLES BELOW and nowhere else. There are no
# ITERS=/TRAIN_RATIO= env knobs on purpose: exp0830.sh derived run.name from
# arm+attacker and let the budget vary underneath it, which is how two writers
# ended up on one file. Here run.name = sc<N>_<arm>_<attacker> and the budget
# is a function of N, so a name pins its recipe.
#
# THE BUDGET IS HELD CONSTANT IN ENVIRONMENT STEPS (52,500, prefill included)
# and in gradient steps per env step (0.64), not in episodes: an episode is 50
# steps at N=15 and 335 at N=100, and the result's x-axis is env steps.
#
#   results/e30n_{vector,graph}_*   the N=15 column, NEVER written here
#   results/sc<N>_<arm>_<attacker>  the new cells (driver.py writes there)
#   results/SCALE/                  controls, PPO curves, logs, TABLE.md
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

SWEEP=src/configs/runs/scale.yaml
OUT=results/SCALE
LOGS=$OUT/logs
mkdir -p "$LOGS"
DATA_ROOT=${CW_DATA_ROOT:-$PWD}
PY=.venvs/cyberwheel/bin/python
MODELS=cyberwheel/cyberwheel/data/models
ENVCFG=cyberwheel/cyberwheel/data/configs/environment

# --- the recipe, per N -------
SIZES=(100 50 25)                                    # LARGEST FIRST: the GPU-heavy cells go before the cheap ones
declare -A STEPS=([25]=85 [50]=170 [100]=335)          # 50 * N/15, to 5
declare -A DECOYS=([25]=8 [50]=17 [100]=33)            # round(N/3)
declare -A PREFILL=([25]=29 [50]=15 [100]=7)           # 2,500 env steps of random policy
declare -A ITERS=([25]=589 [50]=294 [100]=150)         # 52,500 / steps - prefill
declare -A TR=([25]=54 [50]=109 [100]=214)             # 32 * steps/50: 0.64 grad steps / env step
declare -A PPO_TS=([25]=5440000 [50]=10880000 [100]=21440000)   # 3.2M * steps/50: 500 updates

ARMS=(vector graph)
declare -A ARM=([vector]=e30n_vector [graph]=e30n_graph)   # the retnorm recipe (arm detection)
# FINAL-sweep overrides: which experiment yaml each arm
# runs, the run-name prefix, and seeds. The DEFAULTS reproduce the original
# SCALE grid exactly: e30n_<arm>, sc<N>_<arm>_<attacker>, one unseeded run.
#   ARM_CFG_PREFIX=ez NAME_PREFIX=ez SEEDS="1 2 3" bash scripts/scale.sh queue
ARM_CFG_PREFIX=${ARM_CFG_PREFIX:-ez}
NAME_PREFIX=${NAME_PREFIX:-ez}
SEEDS=${SEEDS:-"1 2 3"}
cfg_of () { echo "${ARM_CFG_PREFIX}_$1"; }
name_of () {   # $1=N $2=arm $3=attacker [$4=seed]
  local n="${NAME_PREFIX}$1_$2_$3"; [ -n "${4:-}" ] && n="${n}_s$4"; echo "$n"; }
# Split on purpose: `compute.seed=` is a Hydra override and must sit with the
# other positionals (run.name=, paths.data_dir=); `--seed` is an argparse flag
# and must come AFTER them -- argparse collects the positional list once, so a
# positional after a flag is "unrecognized arguments".
seed_override () { [ -n "${1:-}" ] && echo "compute.seed=$1" || true; }
seed_flag () { [ -n "${1:-}" ] && echo "--seed $(( $1 * 100003 ))" || true; }
seed_list () { if [ -n "$SEEDS" ]; then echo "$SEEDS"; else echo '""'; fi; }
COLS=(BFSServerDowntime ServerDowntime Exfiltration BFSExfiltration
      DFSImpact BruteForce Inactive)
PPO_TAGS=(sd bfssd exfil bfsexfil dfs brute)          # no Inactive: control is 0 there
declare -A TAG_ATT=([sd]=ServerDowntime [bfssd]=BFSServerDowntime
                    [exfil]=Exfiltration [bfsexfil]=BFSExfiltration
                    [dfs]=DFSImpact [brute]=BruteForce)
declare -A TAG_SRC=([sd]=g5_parity.yaml [bfssd]=g5_parity_bfssd.yaml
                    [exfil]=g5_parity_exfil.yaml [bfsexfil]=g5_parity_bfsexfil.yaml
                    [dfs]=g5_parity_dfs.yaml [brute]=g5_parity_brute.yaml)

data_dir () { echo "$DATA_ROOT/data_n$1"; }
upper () { echo "$1" | tr '[:lower:]' '[:upper:]'; }
# PPO naming. Seed "" or 1 = the original unsuffixed run (SCALE_N25_SD,
# scale_n25_sd.yaml, ppo_curve_n25_sd.json); any other seed gets _s<S> / _S<S>.
ppo_seed_sfx () { [ -n "${1:-}" ] && [ "$1" != 1 ] && echo "_s$1" || true; }
ppo_stem () { echo "n$1_$2$(ppo_seed_sfx "${3:-}")"; }                 # n25_sd_s2
ppo_yaml () { echo "scale_$(ppo_stem "$1" "$2" "${3:-}").yaml"; }
ppo_exp ()  { echo "SCALE_N$1_$(upper "$2")$(ppo_seed_sfx "${3:-}" | tr '[:lower:]' '[:upper:]')"; }
control_of () {   # $1=N $2=attacker -> the measured deploy_then_stop return
  awk -F'\t' -v n="$1" -v a="$2" '$1==n && $2==a {print $3}' "$OUT/controls.tsv" 2>/dev/null
}
# One background job per visible GPU, round-robin -- same as retnorm.sh:103-125.
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
  IFS=, read -r -a GPUS <<< "$CUDA_VISIBLE_DEVICES"
else GPUS=(0); fi
throttle () { while [ "$(jobs -rp | wc -l)" -ge "$1" ]; do wait -n || true; done; }

stage="${1:?stage required: meta|smoke|controls|ppo-configs|ppo|grid|status|table|figs}"; shift || true
case "$stage" in

  # ---------------------------------------------------------------------- #
  meta)
    # Builds each network once (the first time this repo touches 50/100-host)
    # and writes {meta.json, arrays.npz, edges.json} to a PER-N data root. The
    # real dataset root is refused by the entrypoint.
    for N in "${SIZES[@]}"; do
      d=$(data_dir "$N")
      echo "== N=$N -> $d/phase1"
      bash scripts/wm.sh scale_meta -c base "paths.data_dir=$d" \
        --sweep "$SWEEP" --run-id "sc${N}_ServerDowntime" 2>&1 | tee "$LOGS/meta_n$N.log"
      ls -l "$d"/phase1/meta.json "$d"/phase1/arrays.npz "$d"/phase1/edges.json
    done
    ;;

  # ---------------------------------------------------------------------- #
  smoke)
    # N=100 (the hardest case) on both arms, 5 episodes, one gradient step per
    # episode. Proves meta/vocab/edges/slots wiring end to end and MEASURES
    # collect_s and train_s, which size the grid. The only stage Claude runs.
    N=100; d=$(data_dir $N)
    [ -f "$d/phase1/meta.json" ] || { echo "no $d/phase1/meta.json -- run 'scale.sh meta' first" >&2; exit 2; }
    # `smoke graph` runs one arm. MEASURED 2026-09-02 on a shared GPU: vector
    # peaks at 9.6 GB; graph OOMs with ~26 GB free (GAT messages over 7,927
    # edges x 256 windows) -- give it a GPU with >= 35 GB free.
    arms=("${ARMS[@]}")
    if [ $# -gt 0 ] && [ -n "${ARM[$1]:-}" ]; then arms=("$1"); shift; fi
    for arm in "${arms[@]}"; do
      name="${NAME_PREFIX}${N}_${arm}_smoke"; log="$LOGS/smoke_${NAME_PREFIX}_$arm.log"
      echo "== smoke $name  gpu ${GPUS[0]}  cfg $(cfg_of "$arm")  $log"
      CUDA_VISIBLE_DEVICES="${GPUS[0]}" bash scripts/wm.sh dreamer -c "$(cfg_of "$arm")" \
        run.name="$name" "paths.data_dir=$d" \
        --from-scratch --no-seed --prefill 2 --iterations 3 --train-ratio 1 \
        --eval-every 0 --sweep "$SWEEP" --run-id "sc${N}_BFSServerDowntime" "$@" \
        > "$log" 2>&1 || { echo "  SMOKE FAILED -- see $log"; tail -n 30 "$log"; exit 1; }
      echo "-- CHECK ($arm):"
      grep -E "seed pool|PURE ONLINE|n_nodes=|actions \||_missing|vocab maps|edge_index|total wall-clock" "$log" || true
      $PY - "$(ls results/"$name"/dreamer_*.json | head -n 1)" "${ITERS[$N]}" "${PREFILL[$N]}" "${TR[$N]}" <<'PYEOF'
import json, statistics, sys
d = json.load(open(sys.argv[1])); iters, prefill, tr = map(int, sys.argv[2:5])
h = d["history"]; trained = [r for r in h if not r.get("prefill")]
c = d.get("config", {})
print(f"  rows={len(h)}  env_steps/row={sorted({r['env_steps'] for r in h})}  "
      f"n_nodes={c.get('n_nodes')}  n_actions={c.get('n_actions')}  n_seeded={c.get('n_seeded')}")
col = statistics.median(r["collect_s"] for r in h)
step = statistics.median(r["train_s"] for r in trained)      # train_ratio 1 -> one grad step
mem = max((r.get("gpu_mem_mb") or 0) for r in h)
print(f"  collect_s/episode={col:.1f}  train_s/grad-step={step:.2f}  peak gpu_mem_mb={mem:.0f}")
print(f"  -> grid cell at N=100 ({iters}+{prefill} episodes, train_ratio {tr}): "
      f"~{col*(iters+prefill)/3600:.1f} h collecting + ~{step*tr*iters/3600:.1f} h training")
PYEOF
    done
    ;;

  # ---------------------------------------------------------------------- #
  controls)
    # deploy_then_stop, 30 episodes, on the SAME run_id (seeds, k, network) the
    # online cell will use. CPU only; CONTROL_JOBS in parallel.
    for N in "${SIZES[@]}"; do for c in "${COLS[@]}"; do
      f="$OUT/control_n${N}_${c}.json"
      if [ -f "$f" ] && [ -z "${FORCE:-}" ]; then echo "  [$f] exists, skipping"; continue; fi
      throttle "${CONTROL_JOBS:-7}"
      echo "  -> sc${N}_${c}"
      # --policies LAST: its nargs='+' would swallow any trailing key=value.
      bash scripts/wm.sh g5 -c base --sweep "$SWEEP" --run-id "sc${N}_${c}" \
        --episodes 30 --out "$f" --policies deploy_then_stop \
        > "$LOGS/control_n${N}_${c}.log" 2>&1 &
    done; done
    wait
    # Collect into controls.tsv, asserting each file was scored on the run_id
    # its name claims and with the k the sweep asked for.
    $PY - "$OUT" <<'PYEOF'
import glob, json, os, sys
out = sys.argv[1]; rows = []; bad = 0
for p in sorted(glob.glob(os.path.join(out, "control_n*_*.json"))):
    d = json.load(open(p)); env = d.get("env", {})
    want = os.path.basename(p)[len("control_n"):-len(".json")]      # "<N>_<att>"
    N, att = want.split("_", 1)
    pol = (d.get("policies") or {}).get("deploy_then_stop", {})
    ctl = d.get("control_return")
    ok = env.get("run_id") == f"sc{N}_{att}" and pol.get("control_k") == env.get("control_k") and ctl is not None
    print(f"  {'OK      ' if ok else 'MISMATCH'} {os.path.basename(p):40s} env={env.get('run_id')} "
          f"k={pol.get('control_k')}/{env.get('control_k')} control={ctl}")
    if ok: rows.append((int(N), att, ctl))
    else: bad += 1
rows.sort()
with open(os.path.join(out, "controls.tsv"), "w") as fh:
    for N, att, ctl in rows: fh.write(f"{N}\t{att}\t{ctl}\n")
print(f"  -> {out}/controls.tsv  ({len(rows)} rows{', %d MISMATCH' % bad if bad else ''})")
sys.exit(1 if bad else 0)
PYEOF
    ;;

  # ---------------------------------------------------------------------- #
  ppo-configs)
    # One cyberwheel env yaml per (N, attacker), generated from the 15-host
    # parity file so every other key stays byte-identical. The five keys are
    # all at column 0 in the parity files; the comment mentions start with '#'.
    # SEEDS="2 3": extra yamls scale_n<N>_<tag>_s<S>.yaml with experiment
    # SCALE_N<N>_<TAG>_S<S> and `seed: S`. Seed 1 is the unsuffixed original
    # (its yaml already says `seed: 1`), so existing checkpoints are never touched.
    # N=100: `network_size_compatibility: medium` -- `small` caps the observation
    # at 100 host slots and 100 hosts + 33 decoys overflow it (IndexError 201).
    for N in "${SIZES[@]}"; do for tag in "${PPO_TAGS[@]}"; do for s in $(seed_list); do
      src="$ENVCFG/${TAG_SRC[$tag]}"; dst="$ENVCFG/$(ppo_yaml "$N" "$tag" "$s")"
      exp="$(ppo_exp "$N" "$tag" "$s")"
      size=small; [ "$N" -ge 100 ] && size=medium
      { echo "# GENERATED by scripts/scale.sh ppo-configs from ${TAG_SRC[$tag]} -- do not edit."
        echo "# N=$N hosts: num_steps ${STEPS[$N]}, max_decoys ${DECOYS[$N]}, total_timesteps ${PPO_TS[$N]} (500 updates at num_envs 128)."
        sed -e "s/^experiment_name: .*/experiment_name: $exp/" \
            -e "s/^seed: .*/seed: ${s:-1} # The seed to use for the experiment/" \
            -e "s/^network_size_compatibility: .*/network_size_compatibility: $size/" \
            -e "s/^network_config: .*/network_config: ${N}-host-network.yaml/" \
            -e "s/^num_steps: .*/num_steps: ${STEPS[$N]}/" \
            -e "s/^max_decoys: .*/max_decoys: ${DECOYS[$N]}/" \
            -e "s/^total_timesteps: .*/total_timesteps: ${PPO_TS[$N]}/" "$src"
      } > "$dst"
      echo "$(basename "$dst"): $(grep -E '^(experiment_name|seed|network_size_compatibility|network_config|num_steps|max_decoys|total_timesteps):' "$dst" | sed 's/ #.*//' | tr '\n' ' ')"
    done; done; done
    ;;

  # ---------------------------------------------------------------------- #
  ppo)
    # Mirrors run_ppo.sh. `ppo [train|score|all] [N] [tag]`.
    sub=all; sizes=("${SIZES[@]}"); tags=("${PPO_TAGS[@]}")
    while [ $# -gt 0 ]; do
      case "$1" in
        train|score|all) sub="$1" ;;
        *) if [ -n "${STEPS[$1]:-}" ]; then sizes=("$1")
           elif [ -n "${TAG_ATT[$1]:-}" ]; then tags=("$1")
           else echo "unknown ppo arg: $1" >&2; exit 2; fi ;;
      esac; shift
    done
    fail=0
    if [ "$sub" = all ] || [ "$sub" = train ]; then
      echo "== training PPO (cyberwheel's own, CPU, 128 async envs -- SEQUENTIAL) =="
      for N in "${sizes[@]}"; do for tag in "${tags[@]}"; do for s in $(seed_list); do
        exp="$(ppo_exp "$N" "$tag" "$s")"; y="$(ppo_yaml "$N" "$tag" "$s")"; lg="$LOGS/ppo_train_$(ppo_stem "$N" "$tag" "$s").log"
        [ -f "$ENVCFG/$y" ] || { echo "missing $ENVCFG/$y -- run 'scale.sh ppo-configs'" >&2; exit 2; }
        if [ -z "${FORCE:-}" ] && ls "$MODELS/$exp"/blue_*.pt >/dev/null 2>&1; then
          echo "  [$exp] checkpoints exist, skipping (FORCE=1 to retrain)"; continue; fi
        echo "  [$exp] training ..."
        if ! $PY -m cyberwheel train "$y" > "$lg" 2>&1; then
          echo "  [$exp] TRAIN FAILED -- see $lg"; fail=1; continue
        fi
        echo "  [$exp] done: $(ls "$MODELS/$exp"/blue_*.pt 2>/dev/null | wc -l) checkpoints"
      done; done; done
    fi
    if [ "$sub" = all ] || [ "$sub" = score ]; then
      echo "== scoring checkpoints on OUR seeds and controls =="
      for N in "${sizes[@]}"; do for tag in "${tags[@]}"; do for s in $(seed_list); do
        exp="$(ppo_exp "$N" "$tag" "$s")"; o="$OUT/ppo_curve_$(ppo_stem "$N" "$tag" "$s").json"; lg="$LOGS/ppo_score_$(ppo_stem "$N" "$tag" "$s").log"
        if [ -f "$o" ] && [ -z "${FORCE:-}" ]; then echo "  [$o] exists, skipping"; continue; fi
        throttle "${SCORE_JOBS:-3}"
        echo "  [$exp] scoring against sc${N}_${TAG_ATT[$tag]} ..."
        bash scripts/wm.sh g5 -c base --ppo-sweep --ppo-exp "$exp" \
          --sweep "$SWEEP" --run-id "sc${N}_${TAG_ATT[$tag]}" --episodes 30 \
          --out "$o" > "$lg" 2>&1 \
          || echo "  [$exp] SCORE FAILED -- see $lg" &
      done; done; done
      wait
    fi
    # VERIFY every curve was scored on its cell's run_id AND that its control
    # equals the one in controls.tsv (same seeds, same k -> identical).
    echo; echo "== curves on disk =="
    for N in "${sizes[@]}"; do for tag in "${tags[@]}"; do for s in $(seed_list); do
      o="$OUT/ppo_curve_$(ppo_stem "$N" "$tag" "$s").json"; att="${TAG_ATT[$tag]}"
      if [ -f "$o" ]; then
        $PY - "$o" "sc${N}_${att}" "$(control_of "$N" "$att")" <<'PYEOF'
import json, sys
d = json.load(open(sys.argv[1])); env, ctl = d.get("env"), d.get("control_return")
want = sys.argv[3]
ok_env = env == sys.argv[2]
ok_ctl = (want != "" and ctl is not None and abs(float(want) - float(ctl)) < 1e-6)
tag = "OK      " if (ok_env and ok_ctl) else "MISMATCH"
print(f"  {tag} {sys.argv[1].split('/')[-1]:28s} env={env} control={ctl} tsv={want or 'n/a'} "
      f"points={len(d.get('curve', []))}")
PYEOF
      else echo "  MISSING  $(basename "$o")"; fi
    done; done; done
    [ "$fail" = 0 ] || { echo; echo "one or more steps FAILED -- see $LOGS"; exit 1; }
    ;;

  # ---------------------------------------------------------------------- #
  grid)
    # 2 arms x 7 attackers x 3 sizes = 42 cells. Optional filters in any
    # order: an arm, an attacker, a size. Completed cells are skipped.
    [ -f "$OUT/controls.tsv" ] || { echo "no $OUT/controls.tsv -- run 'scale.sh controls' first" >&2; exit 2; }
    rows=("${ARMS[@]}"); cols=("${COLS[@]}"); sizes=("${SIZES[@]}")
    while [ $# -gt 0 ]; do
      if [ -n "${ARM[$1]:-}" ]; then rows=("$1")
      elif [[ " ${COLS[*]} " == *" $1 "* ]]; then cols=("$1")
      elif [ -n "${STEPS[$1]:-}" ]; then sizes=("$1")
      else break; fi
      shift
    done
    n=0
    for N in "${sizes[@]}"; do for r in "${rows[@]}"; do for c in "${cols[@]}"; do
    for s in $(seed_list); do s="${s//\"/}"
      name=$(name_of "$N" "$r" "$c" "$s")
      # DONE means the history has every row, not that a file exists: the
      # driver writes its JSON every iteration, so a crashed or killed cell
      # leaves a partial file behind. RUNNING is checked by process, so two
      # streams never start the same cell.
      if pgrep -f "run.name=$name( |\$)" >/dev/null 2>&1; then
        echo "  [$name] running in another stream, skipping"; continue
      fi
      want=$(( ${PREFILL[$N]} + ${ITERS[$N]} ))
      have=$(cat results/"$name"/dreamer_*.json 2>/dev/null | grep -c '"iteration":' || true)
      if [ "${have:-0}" -ge "$want" ] && [ -z "${FORCE:-}" ]; then
        echo "  [$name] complete ($have/$want episodes), skipping (FORCE=1 to re-run)"; continue
      fi
      [ "${have:-0}" -gt 0 ] && echo "  [$name] PARTIAL ($have/$want episodes) -- re-running from scratch"
      ctl=$(control_of "$N" "$c")
      [ -n "$ctl" ] || { echo "no control for N=$N $c in $OUT/controls.tsv" >&2; exit 2; }
      throttle "${#GPUS[@]}"
      g="${GPUS[$(( n % ${#GPUS[@]} ))]}"; n=$((n + 1))
      log="$LOGS/online_$name.log"
      echo "  -> $name  gpu $g  control $ctl  cfg $(cfg_of "$r")  $log"
      # Never --steps: num_steps comes from the sweep, with the rest of the recipe.
      # shellcheck disable=SC2046
      CUDA_VISIBLE_DEVICES="$g" bash scripts/wm.sh dreamer -c "$(cfg_of "$r")" \
        run.name="$name" $(seed_override "$s") "paths.data_dir=$(data_dir "$N")" \
        --from-scratch --no-seed --prefill "${PREFILL[$N]}" --iterations "${ITERS[$N]}" \
        --train-ratio "${TR[$N]}" --sweep "$SWEEP" --run-id "sc${N}_${c}" \
        --control-return "$ctl" $(seed_flag "$s") "$@" > "$log" 2>&1 &
    done; done; done; done
    wait
    echo "grid done -> $LOGS"
    ;;

  # ---------------------------------------------------------------------- #
  status)
    # Machine-readable cell states, one line each, for
    # scripts/run_scalability_priority.sh (and for a human `watch`):
    #   <name> <N> <arm> <attacker> <rows>/<want> complete|running|partial|missing
    for N in "${SIZES[@]}"; do for r in "${ARMS[@]}"; do for c in "${COLS[@]}"; do
    for s in $(seed_list); do s="${s//\"/}"
      name=$(name_of "$N" "$r" "$c" "$s"); want=$(( ${PREFILL[$N]} + ${ITERS[$N]} ))
      have=$(cat results/"$name"/dreamer_*.json 2>/dev/null | grep -c '"iteration":' || true)
      have=${have:-0}
      if pgrep -f "run.name=$name( |\$)" >/dev/null 2>&1; then st=running
      elif [ "$have" -ge "$want" ]; then st=complete
      elif [ "$have" -gt 0 ]; then st=partial
      else st=missing; fi
      echo "$name $N $r $c $have/$want $st"
    done; done; done; done
    ;;

  # ---------------------------------------------------------------------- #
  figs)
    # Learning curves per (attacker, N) + the scaling summary -> results/SCALE/fig_*.{png,pdf}
    PYTHONPATH=src exec .venvs/modeling/bin/python -m eval.scale_figures "$@"
    ;;

  # ---------------------------------------------------------------------- #
  table)
    PYTHONPATH=src exec .venvs/modeling/bin/python -m eval.scale_table \
      --out "$OUT/TABLE.md" "$@"
    ;;

  # ---------------------------------------------------------------------- #
  queue)
    # One line per pending cell for scripts/run_queue.sh -- the universal
    # scheduler. Same NEED table as run_scalability_priority.sh.
    #   bash scripts/scale.sh queue | CUDA_VISIBLE_DEVICES=3,5,6 bash scripts/run_queue.sh
    declare -A NEED=([graph_100]=45000 [graph_50]=18000 [vector_100]=11000
                     [vector_50]=7000  [graph_25]=6000  [vector_25]=5000)
    for N in "${SIZES[@]}"; do for r in "${ARMS[@]}"; do for c in "${COLS[@]}"; do
    for s in $(seed_list); do s="${s//\"/}"
      name=$(name_of "$N" "$r" "$c" "$s"); want=$(( ${PREFILL[$N]} + ${ITERS[$N]} ))
      have=$(cat results/"$name"/dreamer_*.json 2>/dev/null | grep -c '"iteration":' || true)
      [ "${have:-0}" -ge "$want" ] && [ -z "${FORCE:-}" ] && continue
      # The overrides travel INSIDE the command so the scheduler's bash -c sees
      # them; `grid` then derives the same name and skips/launches consistently.
      echo "${NEED[${r}_${N}]} $name $want ARM_CFG_PREFIX=$ARM_CFG_PREFIX NAME_PREFIX=$NAME_PREFIX SEEDS=$s bash scripts/scale.sh grid $r $c $N # run.name=$name"
    done; done; done; done
    ;;

  *) echo "unknown stage: $stage" >&2; exit 2 ;;
esac
