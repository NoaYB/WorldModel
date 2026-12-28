"""EXP_0830 results: online-from-scratch sample efficiency vs PPO.

RUNS ONLY IN .venvs/modeling. Torch-free -- it reads JSON.

WHAT THIS REPORTS, AND WHAT IT REFUSES TO.
    The cell is ENVIRONMENT STEPS to first reach the `deploy_then_stop` control,
    for both methods, both starting from zero. Prediction accuracy appears
    nowhere: its rank correlation with return is 0.0 across the scoreable
    leave-one-out cells, so it is a diagnostic, never a result.

    `crossing_iteration` is UNDEFINED when the control is <= 0. BruteForce and
    DFSImpact have a control of exactly 0.0 -- red never touches a decoy there,
    so any non-negative policy would "cross" trivially. Those columns print
    `n/a` and carry a final-return instead. Printing NEVER there would read as a
    loss when the metric simply does not exist.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from eval.sweep_table import crossing_iteration

REPO = Path(__file__).resolve().parents[2]

ARMS = ["vector", "graph", "vecgraph", "text", "all"]
COLS = ["BFSServerDowntime", "ServerDowntime", "Exfiltration",
        "BFSExfiltration", "DFSImpact", "BruteForce", "Inactive"]
ENV = {"ServerDowntime": "p1_sd_perfect_random",
       "BFSServerDowntime": "p1_bfssd_perfect_late",
       "Exfiltration": "p1_exfil_perfect_random",
       "BFSExfiltration": "p1_bfsexfil_decoydet_heavy",
       "DFSImpact": "p1_dfs_perfect_random",
       "BruteForce": "p1_brute_perfect_random",
       "Inactive": "p1_inactive_control"}
PPO = {"BFSServerDowntime": "ppo_curve_bfs.json",
       "ServerDowntime": "ppo_curve.json",
       "Exfiltration": "ppo_curve_exfil.json",
       "BFSExfiltration": "ppo_curve_bfsexfil.json",
       "DFSImpact": "ppo_curve_dfs.json",
       "BruteForce": "ppo_curve_brute.json"}


def _steps_to_control(history, control):
    """Env steps up to and including the crossing iteration.

    Prefill iterations are included deliberately: they are random-policy
    episodes, but they are real environment interaction and PPO is charged for
    its equivalent. Excluding them would hand us a free warm-up.
    """
    i = crossing_iteration(history, control)
    if i is None:
        return None
    return int(sum(h.get("env_steps", 50) for h in history if h["iteration"] <= i))


def ppo_crossing(path: Path):
    """First PPO checkpoint whose eval mean exceeds its own control.

    NOTE THE ESTIMATOR ASYMMETRY, which sits inside every ratio below: PPO's
    number is a raw 30-episode evaluation at a saved checkpoint, ours is a
    trailing-10 mean over consecutive online episodes. Same control, different
    estimator. Stated rather than silently absorbed.
    """
    if not path.exists():
        return None, None
    d = json.loads(path.read_text())
    ctl = d.get("control_return")
    for r in d.get("curve", []):
        mean = r.get("mean", r.get("return", {}).get("mean"))
        if ctl is not None and mean is not None and mean > ctl:
            return int(r["env_steps"]), ctl
    return "NEVER", ctl


def load_run(arm: str, col: str, results: Path, prefix: str = "e30"):
    """Run directories live under results/<run.name>/, NOT under results/EXP_0830/.

    EXP_0830 holds only logs and the table; `driver.py` writes each run to
    `results/<cfg.run.name>/`. Pointing this at the experiment directory made
    every 'ours' row render as `--` while the PPO rows loaded fine -- an empty
    table that looked like missing runs rather than a wrong path.
    """
    name = f"{prefix}_{arm}_{col}"
    hits = sorted(results.glob(f"{name}/dreamer_*.json"))
    return json.loads(hits[0].read_text()) if hits else None


def render(results: Path, prefix: str = "e30") -> str:
    out = ["# EXP_0830 — online from scratch, sample efficiency vs PPO", "",
           "Environment steps to first reach `deploy_then_stop`. **Both methods "
           "start from zero**: empty replay buffer, randomly initialised "
           "weights, no offline data on either side.", ""]

    ppo_row, ctls = {}, {}
    for c in COLS:
        f = PPO.get(c)
        steps, ctl = ppo_crossing(results / "base" / f) if f else (None, None)
        ppo_row[c], ctls[c] = steps, ctl

    head = "| arm | " + " | ".join(COLS) + " |"
    out += [head, "|" + "---|" * (len(COLS) + 1)]
    out.append("| PPO (from scratch) | " + " | ".join(
        "--" if ppo_row[c] is None else f"{ppo_row[c]:,}"
        if isinstance(ppo_row[c], int) else str(ppo_row[c]) for c in COLS) + " |")

    for a in ARMS:
        cells = []
        for c in COLS:
            d = load_run(a, c, results, prefix)
            if d is None:
                cells.append("--"); continue
            ctl = d.get("control_return")
            if ctl is None or ctl <= 0:
                # Undefined, not a failure. Report where the curve ended.
                h = d.get("history", [])
                fin = sum(r["return"] for r in h[-10:]) / max(len(h[-10:]), 1) if h else 0
                cells.append(f"n/a ({fin:,.0f})")
                continue
            s = _steps_to_control(d.get("history", []), ctl)
            cells.append("NEVER" if s is None else f"{s:,}")
        out.append(f"| ours: {a} | " + " | ".join(cells) + " |")

    out += ["", "## Reading this table", "",
            "- `n/a (x)` — the control return is 0.0 (red never touches a decoy), "
            "so a crossing is undefined by construction. The number in "
            "parentheses is the trailing-10 return at the end of the run.",
            "- `NEVER` — the control is positive and was not reached within the "
            "budget. This is a real negative result.",
            "- `--` — the cell has not been run.",
            "- Prefill episodes are **counted** on the x-axis.",
            "- PPO's crossing is a raw 30-episode checkpoint eval; ours is a "
            "trailing-10 mean over consecutive online episodes. Same control, "
            "different estimator.",
            "", "Controls (measured `deploy_then_stop`): " +
            ", ".join(f"{c} {ctls.get(c)}" for c in COLS if ctls.get(c)), ""]
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", type=Path, default=REPO / "results",
                    help="root holding the per-run directories")
    ap.add_argument("--prefix", default="e30",
                    help="run-name prefix: e30 (baseline) or e30n (retnorm)")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    txt = render(a.results, a.prefix)
    out = a.out or (REPO / "results/EXP_0830/TABLE.md")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(txt)
    print(txt)
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
