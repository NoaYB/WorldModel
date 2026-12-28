"""SCALE figures: learning curves per (attacker, N) and the scaling summary.

RUNS ONLY IN .venvs/modeling. Torch-free -- JSON + matplotlib.

    bash scripts/scale.sh figs            # -> results/SCALE/fig_curves.{png,pdf}
                                          #    results/SCALE/fig_scaling.{png,pdf}

Two figures, return metrics only (accuracy appears nowhere):

  fig_curves   rows = attackers, columns = N. Trailing-10-episode return vs
               cumulative environment steps (log x), both arms from zero, the
               `deploy_then_stop` control as a dashed line, PPO's checkpoint
               curve on the same axis, and a dot where each arm first crosses
               the control -- the same estimator `scale_table` reports.
  fig_scaling  top: env steps to reach the control vs hosts, per scoreable
               attacker, ours vs PPO. bottom: what the network costs as it
               grows -- nodes/edges, train and collect seconds per env step,
               peak GPU memory -- one line per arm.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt          # noqa: E402
from matplotlib.ticker import NullFormatter, ScalarFormatter   # noqa: E402
import numpy as np                       # noqa: E402

from eval.exp0830_table import COLS, _steps_to_control, ppo_crossing   # noqa: E402
from eval.scale_table import (ARMS, SIZES, load_ours, meta_facts,       # noqa: E402
                              ppo_path, run_facts, sweep_facts)
from eval.sweep_table import CROSS_WINDOW, crossing_iteration           # noqa: E402

REPO = Path(__file__).resolve().parents[2]

# Categorical slots in fixed order (vector, graph, PPO); control and chrome in
# neutral ink so a colour never carries a second meaning.
C = {"vector": "#2a78d6", "graph": "#eb6834", "ppo": "#1baf7a",
     "control": "#898781", "ink": "#0b0b0b", "ink2": "#52514e",
     "grid": "#e1e0d9", "axis": "#c3c2b7", "surface": "#fcfcfb"}
SCOREABLE = ["BFSServerDowntime", "ServerDowntime", "Exfiltration", "BFSExfiltration"]
Y_FLOOR = -3000.0     # prefill episodes hit the -5000 cliff repeatedly; clip so
                      # the crossing region stays readable (stated on the figure).
                      # Returns scale with the decoy budget, so the floor is
                      # max(3000, 2 x control) per panel.
ANNOT_DY = {"vector": 6, "graph": -12}   # crossing labels never stack on each other


def _floor(ctl) -> float:
    return -max(-Y_FLOOR, 2.0 * ctl) if (ctl is not None and ctl > 0) else Y_FLOOR


def _hosts_axis(ax):
    """Log x with the four host counts as the only labels."""
    ax.set_xscale("log")
    ax.set_xticks(SIZES)
    ax.set_xticklabels([str(n) for n in SIZES])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.set_xlim(SIZES[0] * 0.8, SIZES[-1] * 1.25)


# --------------------------------------------------------------------------- #
def _style(ax):
    ax.set_facecolor(C["surface"])
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(C["axis"])
    ax.tick_params(colors=C["ink2"], labelsize=8)
    ax.grid(True, color=C["grid"], linewidth=0.6)
    ax.set_axisbelow(True)


def curve(d):
    """(cumulative env steps, trailing-window mean return, index of crossing)."""
    h = d.get("history", [])
    if not h:
        return np.array([]), np.array([]), None
    x = np.cumsum([r.get("env_steps", 0) for r in h])
    ret = np.array([r["return"] for r in h], dtype=float)
    w = CROSS_WINDOW
    y = np.array([ret[max(0, i - w + 1):i + 1].mean() for i in range(len(ret))])
    ctl = d.get("control_return")
    xi = None
    if ctl is not None and ctl > 0:
        it = crossing_iteration(h, ctl)
        if it is not None:
            xi = next(i for i, r in enumerate(h) if r["iteration"] == it)
    return x, y, xi


def _ppo_curve(p: Path):
    d = json.loads(p.read_text())
    xs = [r["env_steps"] for r in d.get("curve", [])]
    ys = [r.get("mean", (r.get("return") or {}).get("mean")) for r in d.get("curve", [])]
    return xs, ys, d.get("control_return")


# --------------------------------------------------------------------------- #
def fig_curves(results: Path, out: Path) -> None:
    nr, nc = len(COLS), len(SIZES)
    fig, axes = plt.subplots(nr, nc, figsize=(4.0 * nc, 2.5 * nr), squeeze=False)
    fig.patch.set_facecolor("white")
    legend = None
    for i, col in enumerate(COLS):
        for j, N in enumerate(SIZES):
            ax = axes[i][j]
            _style(ax)
            ctl, ymax, ymin, drew = None, 0.0, 0.0, False
            for arm in ARMS:
                d = load_ours(N, arm, col, results)
                if d is None:
                    continue
                if ctl is None:
                    ctl = d.get("control_return")
                x, y, xi = curve(d)
                if len(x) == 0:
                    continue
                ax.plot(x, y, color=C[arm], lw=2, label=f"ours: {arm}")
                drew = True
                ymax = max(ymax, float(np.nanmax(y)))
                ymin = min(ymin, float(np.nanmin(y)))
                if xi is not None:
                    ax.plot(x[xi], y[xi], "o", color=C[arm], ms=7,
                            mec="white", mew=1.5, zorder=5)
                    ax.annotate(f"{int(x[xi]):,}", (x[xi], y[xi]),
                                textcoords="offset points",
                                xytext=(5, ANNOT_DY[arm]), fontsize=7,
                                color=C[arm], zorder=6)
            p = ppo_path(N, col, results)
            if p is not None and p.exists():
                xs, ys, pctl = _ppo_curve(p)
                if xs:
                    ax.plot(xs, ys, color=C["ppo"], lw=1.5, ls=":", marker=".",
                            ms=4, label="PPO (checkpoint evals)")
                    drew = True
                    vals = [v for v in ys if v is not None]
                    ymax = max(ymax, max(vals)); ymin = min(ymin, min(vals))
                if ctl is None:
                    ctl = pctl
            if ctl is not None:
                ax.axhline(ctl, color=C["control"], lw=1.2, ls="--",
                           label="deploy_then_stop (control)")
                ymax = max(ymax, ctl)
                ax.annotate(f"{ctl:,.0f}", (1.0, ctl), xycoords=("axes fraction", "data"),
                            textcoords="offset points", xytext=(-2, 3), ha="right",
                            fontsize=7, color=C["control"])
            ax.set_xscale("log")
            ax.xaxis.set_minor_formatter(NullFormatter())   # no 2x10^3 clutter on short runs
            # symlog: returns span +20,000 (33 decoys x +100) to -50,000 (the
            # -5000 cliff hit ten times in one prefill episode); linear within
            # +-100 so zero and small values stay readable.
            ax.set_yscale("symlog", linthresh=100.0, linscale=0.5)
            ax.set_ylim(min(-1000.0, ymin * 1.5), max(ymax * 2.0, 200.0))
            if i == 0:
                ax.set_title(f"N = {N} hosts", fontsize=10, color=C["ink"])
            if j == 0:
                ax.set_ylabel(f"{col}\nreturn (trailing-10, symlog)", fontsize=8, color=C["ink"])
            if i == nr - 1:
                ax.set_xlabel("environment steps (log)", fontsize=8, color=C["ink2"])
            if not drew:
                ax.text(0.5, 0.5, "not run", transform=ax.transAxes, ha="center",
                        va="center", color=C["ink2"], fontsize=9)
                ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
                ax.xaxis.set_minor_formatter(NullFormatter())
                ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
            h, l = ax.get_legend_handles_labels()
            if legend is None or len(l) > len(legend[1]):
                legend = (h, l)
    fig.suptitle("SCALE — return vs environment steps, both methods from zero "
                 "(log x; symlog y, linear within ±100; dot = first crossing)",
                 fontsize=11, color=C["ink"], y=0.995)
    if legend:
        fig.legend(*legend, loc="upper center", ncol=4, frameon=False, fontsize=9,
                   bbox_to_anchor=(0.5, 0.982))
    fig.tight_layout(rect=(0, 0, 1, 0.962))
    fig.savefig(out, dpi=150)
    fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)


# --------------------------------------------------------------------------- #
def fig_scaling(results: Path, sweep: Path, data_root: Path, out: Path) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.5))
    fig.patch.set_facecolor("white")

    # -- top row: env steps to reach the control vs hosts ---------------------- #
    for j, col in enumerate(SCOREABLE):
        ax = axes[0][j]
        _style(ax)
        ymax = 1.0
        never = []          # (N, arm) where the control was positive but not reached
        for arm in ARMS:
            xs, ys = [], []
            for N in SIZES:
                d = load_ours(N, arm, col, results)
                if d is None:
                    continue
                ctl = d.get("control_return")
                if ctl is None or ctl <= 0:
                    continue
                s = _steps_to_control(d.get("history", []), ctl)
                if s is None:
                    never.append((N, arm))
                else:
                    xs.append(N); ys.append(s)
            if xs:
                ax.plot(xs, ys, "-o", color=C[arm], lw=2, ms=6, label=f"ours: {arm}")
                ymax = max(ymax, max(ys))
        pxs, pys = [], []
        for N in SIZES:
            p = ppo_path(N, col, results)
            if p is not None and p.exists():
                s, _ = ppo_crossing(p)
                if isinstance(s, int):
                    pxs.append(N); pys.append(s)
                elif s == "NEVER":
                    never.append((N, "ppo"))
        if pxs:
            ax.plot(pxs, pys, "-s", color=C["ppo"], lw=2, ms=6, label="PPO")
            ymax = max(ymax, max(pys))
        for N, who in never:
            ax.plot(N, ymax * 2.5, "x", color=C[who], ms=8, mew=2)
            ax.annotate("NEVER", (N, ymax * 2.5), textcoords="offset points",
                        xytext=(0, 6), ha="center", fontsize=7, color=C[who])
        _hosts_axis(ax); ax.set_yscale("log")
        ax.set_ylim(top=ymax * 5)
        ax.set_title(col, fontsize=10, color=C["ink"])
        ax.set_xlabel("hosts", fontsize=8, color=C["ink2"])
        if j == 0:
            ax.set_ylabel("env steps to reach control (log)", fontsize=8, color=C["ink"])
        if j == 0:
            ax.legend(frameon=False, fontsize=8)

    # -- bottom row: what the network costs as it grows ---------------------- #
    per = {N: {a: [run_facts(d) for c in COLS
                   if (d := load_ours(N, a, c, results)) is not None] for a in ARMS}
           for N in SIZES}
    meta = {N: meta_facts(data_root, N) for N in SIZES}

    def med(N, arm, key):
        xs = [f[key] for f in per[N][arm] if f.get(key) is not None]
        return statistics.median(xs) if xs else None

    def mx(N, arm, key):
        xs = [f[key] for f in per[N][arm] if f.get(key) is not None]
        return max(xs) if xs else None

    ax = axes[1][0]; _style(ax)
    for key, lab, mk in (("n_nodes", "IR nodes (hosts + decoy slots)", "o"),
                         ("n_edges", "edges", "s")):
        xs = [N for N in SIZES if meta[N].get(key)]
        ys = [meta[N][key] for N in xs]
        if xs:
            ax.plot(xs, ys, "-" + mk, color=C["ink2"] if key == "n_nodes" else C["ink"],
                    lw=2, ms=6, label=lab)
    _hosts_axis(ax); ax.set_yscale("log")
    ax.set_title("what the model sees", fontsize=10, color=C["ink"])
    ax.set_xlabel("hosts", fontsize=8, color=C["ink2"]); ax.set_ylabel("count (log)", fontsize=8)
    ax.legend(frameon=False, fontsize=8)

    panels = [("train_s_per_step", "train seconds per env step", med),
              ("collect_s_per_step", "collect seconds per env step", med),
              ("gpu_mem_mb", "peak GPU memory (MB)", mx)]
    for k, (key, lab, agg) in enumerate(panels, start=1):
        ax = axes[1][k]; _style(ax)
        for arm in ARMS:
            xs = [N for N in SIZES if agg(N, arm, key) is not None]
            ys = [agg(N, arm, key) for N in xs]
            if xs:
                ax.plot(xs, ys, "-o", color=C[arm], lw=2, ms=6, label=f"ours: {arm}")
                for x0, y0 in zip(xs, ys):
                    ax.annotate(f"{y0:,.0f}" if y0 >= 10 else f"{y0:.2f}", (x0, y0),
                                textcoords="offset points", xytext=(4, 4),
                                fontsize=7, color=C["ink2"])
        _hosts_axis(ax)
        ax.set_title(lab, fontsize=10, color=C["ink"])
        ax.set_xlabel("hosts", fontsize=8, color=C["ink2"])
        if k == 1:
            ax.legend(frameon=False, fontsize=8)
    axes[1][3].text(0.02, 0.02, "N=15 runs predate the gpu_mem field",
                    transform=axes[1][3].transAxes, fontsize=7, color=C["ink2"])

    fig.suptitle("SCALE — sample efficiency and cost vs network size "
                 "(52,500-env-step budget at every N; medians over cells)",
                 fontsize=11, color=C["ink"])
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out, dpi=150)
    fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)


# --------------------------------------------------------------------------- #
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", type=Path, default=REPO / "results")
    ap.add_argument("--sweep", type=Path, default=REPO / "src/configs/runs/scale.yaml")
    ap.add_argument("--data-root", type=Path, default=REPO)
    ap.add_argument("--out-dir", type=Path, default=None)
    a = ap.parse_args(argv)
    out = a.out_dir or (a.results / "SCALE")
    out.mkdir(parents=True, exist_ok=True)
    fig_curves(a.results, out / "fig_curves.png")
    fig_scaling(a.results, a.sweep, a.data_root, out / "fig_scaling.png")
    print(f"wrote {out}/fig_curves.png and {out}/fig_scaling.png (+ .pdf)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
