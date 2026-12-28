"""SCALE results: sample efficiency vs PPO as the network grows.

RUNS ONLY IN .venvs/modeling. Torch-free -- it reads JSON and YAML.

The cell is the same as exp0830_table's -- ENVIRONMENT STEPS to first reach the
`deploy_then_stop` control, both methods from zero -- with the host count N as
the new axis. N=15 is read from the finished e30n_* cells and
results/base/ppo_curve*.json; larger N from the sc<N>_* runs and results/SCALE/.
Prediction accuracy appears nowhere: its rank correlation with return is 0.0.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import yaml

from eval.exp0830_table import COLS, PPO, _steps_to_control, load_run, ppo_crossing

REPO = Path(__file__).resolve().parents[2]

SIZES = [15, 25, 50, 100]
ARMS = ["vector", "graph"]
PPO_TAG = {"ServerDowntime": "sd", "BFSServerDowntime": "bfssd",
           "Exfiltration": "exfil", "BFSExfiltration": "bfsexfil",
           "DFSImpact": "dfs", "BruteForce": "brute"}
# The N=15 recipe is phase1.yaml + the exp0830 defaults, not scale.yaml.
N15 = {"steps": 50, "max_decoys": 5, "control_k": 3,
       "network": "15-host-network.yaml"}


# --------------------------------------------------------------------------- #
def load_ours(N: int, arm: str, col: str, results: Path):
    if N == 15:
        return load_run(arm, col, results, prefix="e30n")
    hits = sorted(results.glob(f"sc{N}_{arm}_{col}/dreamer_*.json"))
    return json.loads(hits[0].read_text()) if hits else None


def ppo_path(N: int, col: str, results: Path):
    tag = PPO_TAG.get(col)
    if tag is None:
        return None
    if N == 15:
        return results / "base" / PPO[col]
    return results / "SCALE" / f"ppo_curve_n{N}_{tag}.json"


def cell_ours(d) -> str:
    """Same semantics as exp0830_table.render: -- / n/a (final) / NEVER / steps."""
    if d is None:
        return "--"
    ctl = d.get("control_return")
    h = d.get("history", [])
    if ctl is None or ctl <= 0:
        fin = sum(r["return"] for r in h[-10:]) / max(len(h[-10:]), 1) if h else 0
        return f"n/a ({fin:,.0f})"
    s = _steps_to_control(h, ctl)
    return "NEVER" if s is None else f"{s:,}"


def cell_ppo(p) -> str:
    if p is None:
        return "--"
    steps, _ = ppo_crossing(p)
    if steps is None:
        return "--"
    return f"{steps:,}" if isinstance(steps, int) else str(steps)


def sweep_facts(sweep: Path) -> dict[int, dict]:
    out: dict[int, dict] = {15: dict(N15)}
    for r in (yaml.safe_load(sweep.read_text()) or {}).get("runs", []):
        rid = r["run_id"]                       # sc<N>_<att>
        N = int(rid[2:].split("_", 1)[0])
        out.setdefault(N, {"steps": r["num_steps"], "max_decoys": r["max_decoys"],
                           "control_k": r.get("control_k"),
                           "network": r["network_config"]})
    return out


def meta_facts(data_root: Path, N: int) -> dict:
    d = data_root / ("data" if N == 15 else f"data_n{N}") / "phase1" / "meta.json"
    if not d.exists():
        return {}
    m = json.loads(d.read_text())
    return {"n_nodes": len(m.get("nodes", [])), "n_edges": m.get("n_edges"),
            "n_actions": len(m.get("action_vocab", [])),
            "n_hosts": m.get("n_hosts")}


def run_facts(d) -> dict:
    """Cost per ENV STEP, so N=15 (50-step episodes) and N=100 (335) compare."""
    h = d.get("history", [])
    tr = [r for r in h if not r.get("prefill")]

    def per_step(k):
        xs = [r[k] / max(r.get("env_steps", 1), 1) for r in tr if k in r]
        return statistics.median(xs) if xs else None

    mem = [r.get("gpu_mem_mb") for r in h if r.get("gpu_mem_mb")]
    cfg = d.get("config", {})
    return {"collect_s_per_step": per_step("collect_s"),
            "train_s_per_step": per_step("train_s"),
            "gpu_mem_mb": max(mem) if mem else None,
            "total_seconds": d.get("total_seconds"),
            "episodes": len(h),
            "env_steps": sum(r.get("env_steps", 0) for r in h),
            "n_nodes": cfg.get("n_nodes"), "n_actions": cfg.get("n_actions")}


def _f(x, fmt="{:.3f}"):
    return "--" if x is None else fmt.format(x)


# --------------------------------------------------------------------------- #
def render(results: Path, sweep: Path, data_root: Path) -> tuple[str, dict]:
    facts = sweep_facts(sweep)
    out = ["# SCALE — host scalability of online-from-scratch sample efficiency", "",
           "Environment steps to first reach `deploy_then_stop`, **both methods "
           "from zero**, on 15 / 25 / 50 / 100-host networks. Episode length and "
           "decoy budget scale with N; the online budget is 52,500 env steps at "
           "every N (prefill counted) and PPO gets 500 updates at every N.", ""]
    dump: dict = {"cells": {}, "facts": {}}

    # -- per attacker: N x {control, PPO, ours} ------------------------------ #
    for col in COLS:
        out += [f"## {col}", "",
                "| N | control | PPO (from scratch) | ours: vector | ours: graph |",
                "|---|---|---|---|---|"]
        for N in SIZES:
            runs = {a: load_ours(N, a, col, results) for a in ARMS}
            ctl = next((d.get("control_return") for d in runs.values() if d), None)
            if ctl is None:
                p = ppo_path(N, col, results)
                if p is not None and p.exists():
                    ctl = json.loads(p.read_text()).get("control_return")
            cells = {"control": ctl, "ppo": cell_ppo(ppo_path(N, col, results)),
                     **{a: cell_ours(runs[a]) for a in ARMS}}
            dump["cells"][f"{col}/{N}"] = cells
            out.append(f"| {N} | {_f(ctl, '{:,.1f}')} | {cells['ppo']} | "
                       + " | ".join(cells[a] for a in ARMS) + " |")
        out.append("")

    # -- per-N facts: what the network and the run cost --------------------- #
    out += ["## Per-N facts", "",
            "| N | hosts | nodes | edges | actions | steps/ep | max_decoys | control k "
            "| collect s/env-step (vec / graph) | train s/env-step (vec / graph) "
            "| peak GPU MB (vec / graph) | cells done (vec / graph) |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for N in SIZES:
        f = dict(facts.get(N, {})); f.update(meta_facts(data_root, N))
        per_arm = {a: [run_facts(d) for c in COLS
                       if (d := load_ours(N, a, c, results)) is not None] for a in ARMS}
        med = lambda a, k: (statistics.median(x[k] for x in per_arm[a] if x[k] is not None)  # noqa: E731
                            if any(x[k] is not None for x in per_arm[a]) else None)
        mx = lambda a, k: (max(x[k] for x in per_arm[a] if x[k] is not None)              # noqa: E731
                           if any(x[k] is not None for x in per_arm[a]) else None)
        n_nodes = f.get("n_nodes") or next((x["n_nodes"] for a in ARMS for x in per_arm[a]
                                            if x.get("n_nodes")), None)
        n_act = f.get("n_actions") or next((x["n_actions"] for a in ARMS for x in per_arm[a]
                                            if x.get("n_actions")), None)
        row = {"hosts": f.get("n_hosts") or N, "nodes": n_nodes, "edges": f.get("n_edges"),
               "actions": n_act, "steps": f.get("steps"), "max_decoys": f.get("max_decoys"),
               "control_k": f.get("control_k"),
               **{f"{k}_{a}": med(a, k) for a in ARMS
                  for k in ("collect_s_per_step", "train_s_per_step")},
               **{f"gpu_mem_mb_{a}": mx(a, "gpu_mem_mb") for a in ARMS},
               **{f"done_{a}": len(per_arm[a]) for a in ARMS}}
        dump["facts"][N] = row
        out.append(
            f"| {N} | {row['hosts']} | {_f(n_nodes, '{}')} | {_f(row['edges'], '{}')} | "
            f"{_f(n_act, '{}')} | {row['steps']} | {row['max_decoys']} | {row['control_k']} | "
            f"{_f(row['collect_s_per_step_vector'])} / {_f(row['collect_s_per_step_graph'])} | "
            f"{_f(row['train_s_per_step_vector'])} / {_f(row['train_s_per_step_graph'])} | "
            f"{_f(row['gpu_mem_mb_vector'], '{:,.0f}')} / {_f(row['gpu_mem_mb_graph'], '{:,.0f}')} | "
            f"{row['done_vector']} / {row['done_graph']} |")

    out += ["", "## Reading this table", "",
            "- `n/a (x)` — the control return is ≤ 0 (red never touched a decoy in "
            "30 control episodes), so a crossing is undefined by construction; `x` "
            "is the trailing-10 return at the end of the run.",
            "- `NEVER` — the control is positive and was not reached within the budget.",
            "- `--` — the cell has not been run (PPO has no Inactive row).",
            "- Prefill episodes are **counted** on the x-axis.",
            "- **Budget**: 52,500 env steps at every N (1,050 / 618 / 309 / 157 "
            "episodes), 0.64 gradient steps per env step at every N.",
            "- **Smoothing is in episodes, not env steps**: the crossing is a "
            "trailing-10-episode mean, i.e. 500 env steps of smoothing at N=15 and "
            "3,350 at N=100. The x-axis is comparable across N; the estimator is "
            "coarser at large N.",
            "- **PPO checkpoint spacing** grows with N too: 25 saves over the budget "
            "= every 128,000 / 217,600 / 435,200 / 857,600 env steps. PPO's crossing "
            "is a raw 30-episode checkpoint eval; ours is a trailing-10 online mean. "
            "Same control, different estimator.",
            "- **Control k = max_decoys − 2** at every N (3 / 6 / 15 / 31), so the "
            "control fills the same share of the decoy budget.",
            "- Costs are per **env step**, medians over trained iterations, then "
            "the median over that arm's cells; GPU MB is the peak over all cells.",
            "- N=15 rows are the finished `e30n_*` cells and `results/base/ppo_curve*`; "
            "they were not re-run.",
            ""]
    return "\n".join(out), dump


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", type=Path, default=REPO / "results")
    ap.add_argument("--sweep", type=Path, default=REPO / "src/configs/runs/scale.yaml")
    ap.add_argument("--data-root", type=Path, default=REPO,
                    help="holds data/ (N=15) and data_n<N>/ (per-N meta.json)")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    txt, dump = render(a.results, a.sweep, a.data_root)
    out = a.out or (a.results / "SCALE" / "TABLE.md")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(txt)
    out.with_suffix(".json").write_text(json.dumps(dump, indent=2, default=str))
    print(txt)
    print(f"\nwrote {out} and {out.with_suffix('.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
