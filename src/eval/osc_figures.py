"""OSC figures. RUNS ONLY IN .venvs/modeling.

One panel per (attacker, arm) with the seeds OVERLAID, two figures:

  1. trailing-10 return vs env steps (symlog y, log x) with the control line --
     what "settled" looks like, or does not, and how much three seeds disagree.
  2. rolling std-dev of that curve (window 100): a NARROWING band is settling,
     a flat band is the oscillation the task is about.
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from eval.osc_report import ARMS, CELLS, LABEL

REPO = Path(__file__).resolve().parents[2]
W = 10
COLORS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e"]


def runs(results: Path, arm: str, cell: str, suffix: str = ""):
    out = []
    for p in sorted(results.glob(f"{arm}_{cell}_s*{suffix}")):
        fs = sorted(glob.glob(str(p / "dreamer_*.json")))
        stem = p.name[:-len(suffix)] if suffix else p.name
        seed = stem.rsplit("_s", 1)[-1]
        if fs and seed.isdigit():
            out.append((seed, json.loads(Path(fs[0]).read_text())))
    return out


def trail(v, w=W):
    return np.convolve(v, np.ones(w) / w, mode="valid")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", type=Path, default=REPO / "results")
    ap.add_argument("--out", type=Path, default=REPO / "results/OSC")
    ap.add_argument("--window", type=int, default=100)
    ap.add_argument("--arms", nargs="*", default=ARMS)
    ap.add_argument("--cells", nargs="*", default=CELLS)
    ap.add_argument("--suffix", default="", help="run-name suffix, e.g. _i5000")
    a = ap.parse_args(argv)

    cells = [c for c in a.cells if any(runs(a.results, m, c, a.suffix) for m in a.arms)]
    if not cells:
        print("nothing to plot"); return 2
    for kind in ("curves", "rolling_sd"):
        fig, axes = plt.subplots(len(cells), len(a.arms),
                                 figsize=(3.6 * len(a.arms), 3.4 * len(cells)),
                                 squeeze=False, sharey="row")
        for i, c in enumerate(cells):
            for j, arm in enumerate(a.arms):
                ax = axes[i][j]; ctl = None
                for k, (seed, d) in enumerate(runs(a.results, arm, c, a.suffix)):
                    h = d["history"]; ctl = d.get("control_return", ctl)
                    r = np.array([x["return"] for x in h], dtype=float)
                    steps = np.cumsum([x.get("env_steps", 50) for x in h])
                    tr = trail(r); x = steps[W - 1:]
                    col = COLORS[k % len(COLORS)]
                    if kind == "curves":
                        ax.plot(x, tr, lw=0.9, color=col, alpha=.8, label=f"seed {seed}")
                    elif len(tr) > a.window:
                        sd = np.array([tr[t - a.window:t].std()
                                       for t in range(a.window, len(tr))])
                        ax.plot(x[a.window:], sd, lw=1.1, color=col, label=f"seed {seed}")
                if kind == "curves":
                    if ctl:
                        ax.axhline(ctl, color="k", ls="--", lw=1, label=f"control {ctl:g}")
                    ax.set_yscale("symlog", linthresh=1000)
                else:
                    ax.set_yscale("log")
                ax.set_xscale("log")
                ax.set_title(f"{c}\n{LABEL.get(arm, arm)}", fontsize=9)
                ax.grid(alpha=.3)
                if i == len(cells) - 1:
                    ax.set_xlabel("environment steps")
                if j == 0:
                    ax.set_ylabel("trailing-10 return" if kind == "curves"
                                  else f"rolling sd (w={a.window})")
                ax.legend(fontsize=6)
        fig.suptitle("OSC — one mechanism per arm, seeds overlaid"
                     + ("" if kind == "curves" else "; narrowing = settling"), fontsize=11)
        fig.tight_layout()
        a.out.mkdir(parents=True, exist_ok=True)
        f = a.out / f"osc_{kind}{a.suffix}.png"
        fig.savefig(f, dpi=130); plt.close(fig)
        print(f"wrote {f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
