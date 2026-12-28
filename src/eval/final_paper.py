"""Paper artifact set for writeup/v2 (main: P1-P3 + Table 1; appendix: A1-A8 + Tables A2, A4).

RUNS ONLY IN .venvs/modeling, CPU, reads results on disk. One global style (serif
Times-compatible fonts, Okabe-Ito palette, fixed line style + marker per method) so
every figure looks like the paper. The crossing definition is the canonical
trailing-10 one (`eval.sweep_table.crossing_iteration`); trailing-50 is a DISPLAY
resolution only, every number stays trailing-10.

    PYTHONPATH=src python -m eval.final_paper            # everything
    PYTHONPATH=src python -m eval.final_paper --only P1 A2

Outputs: results/FINAL/paper/<name>.{png,pdf} and results/FINAL/paper/<table>.{tex,md,json}.
"""

from __future__ import annotations

import argparse
import re
import json
import statistics as st
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                   # noqa: E402
from matplotlib.lines import Line2D                               # noqa: E402
from matplotlib.ticker import NullFormatter, FuncFormatter        # noqa: E402
import numpy as np                                                # noqa: E402

from eval.final_report import (ARMS2, ARMS5, COLS, LADDER, SCOREABLE,   # noqa: E402
                               agg_cell, fmt_cell, ppo_agg, ppo_curve, ppo_file,
                               ppo_seed_files, ppo_steps, runs_for, steps_of)
from eval.scale_table import SIZES, meta_facts, run_facts          # noqa: E402
from eval.sweep_table import crossing_iteration                    # noqa: E402

REPO = Path(__file__).resolve().parents[2]
FULL = 5.5          # ICLR \textwidth in inches: figures are rendered at the width they are included
NARROW = 3.4        # 0.62\linewidth
BUDGET15 = 52_500
PPO_BUDGET = 3_200_000

# --------------------------------------------------------------------------- #
# style
# --------------------------------------------------------------------------- #
STYLE = {
    "font.family": "serif",
    "font.serif": ["Nimbus Roman", "TeX Gyre Termes", "Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10.5,
    "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 10,
    "figure.constrained_layout.use": True,
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.linewidth": 0.4, "grid.color": "#dddddd",
    "axes.edgecolor": "#444444", "axes.linewidth": 0.6,
    "legend.frameon": False,
}
PAL = {"vector": "#0072B2", "graph": "#E69F00", "vecgraph": "#009E73", "text": "#CC79A7",
       "all": "#56B4E9", "PPO": "#000000", "control": "#7F7F7F"}
LS = {"vector": "-", "graph": "--", "vecgraph": "-.", "text": ":", "all": (0, (5, 2)), "PPO": ":"}
MK = {"vector": "o", "graph": "s", "vecgraph": "^", "text": "D", "all": "v", "PPO": "x"}
NAME = {"vector": "CyberWorld (vector)", "graph": "CyberWorld (graph)",
        "vecgraph": "CyberWorld (vec+graph)", "text": "CyberWorld (text)",
        "all": "CyberWorld (multimodal)", "PPO": "PPO", "control": "control"}
SHORTNAME = {"vector": "vector", "graph": "graph", "vecgraph": "vec+graph", "text": "text",
             "all": "multimodal", "PPO": "PPO"}
ORDER = ["PPO"] + ARMS5
SINGLE_SEED = set()          # filled at runtime: arms with n == 1 at 15 hosts


def logfmt(x, _pos=None):
    if x <= 0:
        return ""
    e = np.log10(x)
    return f"$10^{{{int(round(e))}}}$" if abs(e - round(e)) < 1e-9 else ""


def kfmt(x):
    return f"{x / 1e6:.1f}M" if x >= 1e6 else f"{x / 1e3:.1f}k" if x >= 1e3 else f"{x:.0f}"


def save(fig, out: Path):
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".png"), dpi=200)
    fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)
    print(f"wrote {out.with_suffix('.pdf')}")


# --------------------------------------------------------------------------- #
# data helpers
# --------------------------------------------------------------------------- #
def hist_xy(d):
    h = d["history"]
    x = np.cumsum([q.get("env_steps", 50) for q in h]).astype(float)
    r = np.array([q["return"] for q in h], dtype=float)
    return x, r


def trail(r, w):
    return np.convolve(r, np.ones(w) / w, mode="valid") if len(r) >= w else np.array([])


def seed_curves(runs, w):
    """x (from the shortest run), mean, min, max of the trailing-w return over seeds."""
    cs = []
    for d in runs:
        x, r = hist_xy(d); t = trail(r, w)
        if len(t):
            cs.append((x[w - 1:], t))
    if not cs:
        return None
    n = min(len(c[1]) for c in cs)
    Y = np.array([c[1][:n] for c in cs])
    return cs[0][0][:n], Y.mean(0), Y.min(0), Y.max(0)


def ppo_seed_curves(pf):
    fs = ppo_seed_files(pf)
    if not fs:
        return None
    ds = [json.loads(f.read_text()) for f in fs]
    xs = [r["env_steps"] for r in ds[0]["curve"]]
    Y = [[r["mean"] for r in d["curve"]] for d in ds if [r["env_steps"] for r in d["curve"]] == xs]
    Y = np.array(Y)
    return np.array(xs, float), Y.mean(0), Y.min(0), Y.max(0), ds[0].get("control_return")


def cross_steps_w(d, w):
    """env steps to the control under a trailing-w definition (None if never)."""
    h = d["history"]; ctl = d.get("control_return")
    it = crossing_iteration(h, ctl, w)
    if it is None:
        return None
    return int(sum(q.get("env_steps", 50) for q in h if q["iteration"] <= it))


def gpu_hours(runs):
    v = [d["total_seconds"] / 3600 for d in runs if d.get("total_seconds")]
    return st.median(v) if v else None


def interp_y(x, y, x0):
    return float(np.interp(np.log10(x0), np.log10(x), y))


# --------------------------------------------------------------------------- #
# P1 -- RQ1 multi-resolution learning curves (1 x 4)
# --------------------------------------------------------------------------- #
def P1(R: Path, out: Path, with_gnnppo: bool = False):
    """RQ1 curves: CyberWorld (vector) vs PPO. `with_gnnppo` adds the
    representation-matched GNN-PPO baseline (graph observation + GAT encoder, PPO
    instead of the world model; online training return, trailing-10 crossing)."""
    fig, axes = plt.subplots(1, 4, figsize=(13, 2.8), sharey=True)
    for k, (ax, col) in enumerate(zip(axes, SCOREABLE)):
        runs = runs_for(R, "ez", "vector", col); pf = ppo_file(R, 15, col)
        c10 = seed_curves(runs, 10); c50 = seed_curves(runs, 50)
        ctl = runs[0].get("control_return") if runs else None
        if c10:
            ax.plot(c10[0], c10[1], color=PAL["vector"], lw=0.9, alpha=0.4, zorder=2)
        if c50:
            ax.fill_between(c50[0], c50[2], c50[3], color=PAL["vector"], alpha=0.15, lw=0)
            ax.plot(c50[0], c50[1], color=PAL["vector"], lw=2.0, zorder=3)
        if with_gnnppo:
            gr = runs_for(R, "gp", "graph", col)
            g10 = seed_curves(gr, 10); g50 = seed_curves(gr, 50)
            if g10:
                ax.plot(g10[0], g10[1], color=PAL["gnnppo"], lw=0.9, alpha=0.4, zorder=2)
            if g50:
                ax.fill_between(g50[0], g50[2], g50[3], color=PAL["gnnppo"], alpha=0.15, lw=0)
                ax.plot(g50[0], g50[1], color=PAL["gnnppo"], lw=2.0, ls="-", zorder=3)
            gs = [s for s in (steps_of(d) for d in gr) if isinstance(s, int)]
            if gs and ctl:
                xg = float(np.mean(gs))
                ax.plot([xg], [ctl], "o", color=PAL["gnnppo"], ms=7, mec="white", mew=1.2, zorder=5)
                ax.annotate(kfmt(xg) + ("" if len(gs) == len(gr) else f" ({len(gs)}/{len(gr)})"),
                            (xg, ctl), xytext=(6, -22), textcoords="offset points", ha="left",
                            fontsize=10, color=PAL["gnnppo"], fontweight="bold", bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85), zorder=6,
                            arrowprops=dict(arrowstyle="-", color=PAL["gnnppo"], lw=0.7, shrinkB=4))
        pc = ppo_seed_curves(pf)
        if pc:
            ax.fill_between(pc[0], pc[2], pc[3], color=PAL["PPO"], alpha=0.10, lw=0)
            ax.plot(pc[0], pc[1], color=PAL["PPO"], lw=1.2, ls=":", marker="x", ms=4, zorder=3)
        if ctl:
            ax.axhline(ctl, color=PAL["control"], ls="--", lw=1.0, zorder=1)
        # crossing markers (trailing-10 definition, unchanged)
        cs = [s for s in (steps_of(d) for d in runs) if isinstance(s, int)]
        if cs and c10 and ctl:
            xm = float(np.mean(cs)); ym = ctl
            ax.plot([xm], [ym], "o", color=PAL["vector"], ms=7, mec="white", mew=1.2, zorder=5)
            ax.annotate(kfmt(xm) + ("" if len(cs) == len(runs) else f" ({len(cs)}/{len(runs)})"),
                        (xm, ym), xytext=(0, 9), textcoords="offset points", ha="center",
                        fontsize=10, color=PAL["vector"], fontweight="bold", bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85), zorder=6)
        ps = ppo_steps(pf)
        if ps and pc:
            ax.plot([ps], [ctl], "x", color=PAL["PPO"], ms=9, mew=2, zorder=5)
            pa = ppo_agg(pf)
            ax.annotate(kfmt(ps) + (f" ({pa['crossed']}/{pa['n']})" if pa["crossed"] < pa["n"] else ""),
                        (ps, ctl), xytext=(-14, -48 if with_gnnppo else -30), textcoords="offset points",
                        ha="right", fontsize=10, color=PAL["PPO"], fontweight="bold", bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85), zorder=6)
        elif pc:
            ax.annotate("never", (pc[0][-1], ctl), xytext=(-14, -48 if with_gnnppo else -30), textcoords="offset points",
                        ha="right", fontsize=10, color=PAL["PPO"], fontweight="bold", bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85), zorder=6)
        ax.set_xscale("log"); ax.set_yscale("symlog", linthresh=100, linscale=0.5)
        ax.xaxis.set_major_formatter(FuncFormatter(logfmt)); ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_title(col); ax.set_xlabel("environment steps")
        if k == 0:
            ax.set_ylabel("episode return (symlog)")
    handles = [Line2D([], [], color=PAL["vector"], lw=2.0, label="CyberWorld (vector), trailing-50")]
    if with_gnnppo:
        handles.append(Line2D([], [], color=PAL["gnnppo"], lw=2.0, label="GNN-PPO, trailing-50"))
    handles += [Line2D([], [], color="#888888" if with_gnnppo else PAL["vector"], lw=0.9, alpha=0.5, label="trailing-10"),
                Line2D([], [], color="#888888" if with_gnnppo else PAL["vector"], marker="o", ls="", ms=7, mec="white", label="first crossing"),
                Line2D([], [], color=PAL["PPO"], lw=1.2, ls=":", marker="x", label="PPO checkpoint evaluation"),
                Line2D([], [], color=PAL["control"], lw=1, ls="--", label="control")]
    fig.legend(handles=handles, loc="outside lower center", ncol=len(handles))
    save(fig, out / ("P1_rq1_curves_with_gnn_ppo" if with_gnnppo else "P1_rq1_curves"))


# --------------------------------------------------------------------------- #
# P6 -- GNN-PPO baseline vs CyberWorld (graph): same observation, same encoder (1 x 4)
# --------------------------------------------------------------------------- #
import os as _os
WITH_GNNPPO = _os.environ.get("CW_GNNPPO", "0") == "1"   # gate the baseline in P2/P3/P5
PAL["gnnppo"] = "#D55E00"
NAME["gnnppo"] = "GNN-PPO"
SHORTNAME["gnnppo"] = "GNN-PPO"
LS["gnnppo"] = "-"
MK["gnnppo"] = "P"


def P6(R: Path, out: Path, N: int = 15):
    """P1's layout for the representation-matched baseline: CyberWorld (graph) and
    GNN-PPO (the graph arm's [N,5] observation and GAT encoder, standard PPO instead
    of the world model) on the four scoreable attackers. Both curves are the online
    training return, both crossings the trailing-10 definition, so unlike P1 there
    is no estimator asymmetry. `N` selects the size (run prefixes ez/gp)."""
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6), sharey=True)
    arms = [("graph", "ez"), ("gnnppo", "gp")]
    for k, (ax, col) in enumerate(zip(axes, SCOREABLE)):
        ctl = None
        for j, (m, pref) in enumerate(arms):
            runs = runs_for(R, pref, "graph", col, N)
            if not runs:
                continue
            ctl = ctl or runs[0].get("control_return")
            c10 = seed_curves(runs, 10); c50 = seed_curves(runs, 50)
            if c10:
                ax.plot(c10[0], c10[1], color=PAL[m], lw=0.9, alpha=0.4, zorder=2)
            if c50:
                ax.fill_between(c50[0], c50[2], c50[3], color=PAL[m], alpha=0.15, lw=0)
                ax.plot(c50[0], c50[1], color=PAL[m], lw=2.0, ls=LS["graph"] if m == "graph" else "-", zorder=3)
            cs = [s for s in (steps_of(d) for d in runs) if isinstance(s, int)]
            if cs and ctl:
                xm = float(np.mean(cs))
                ax.plot([xm], [ctl], MK["graph"] if m == "graph" else "o", color=PAL[m], ms=7,
                        mec="white", mew=1.2, zorder=5)
                ax.annotate(kfmt(xm) + ("" if len(cs) == len(runs) else f" ({len(cs)}/{len(runs)})"),
                            (xm, ctl), xytext=(0, 9 if j == 0 else -18), textcoords="offset points",
                            ha="center", fontsize=10, color=PAL[m], fontweight="bold")
            elif runs and ctl:
                ax.annotate("never", (c10[0][-1] if c10 else BUDGET15, ctl),
                            xytext=(-6, 9 if j == 0 else -18), textcoords="offset points",
                            ha="right", fontsize=10, color=PAL[m], fontweight="bold")
        if ctl:
            ax.axhline(ctl, color=PAL["control"], ls="--", lw=1.0, zorder=1)
        ax.set_xscale("log"); ax.set_yscale("symlog", linthresh=100, linscale=0.5)
        ax.xaxis.set_major_formatter(FuncFormatter(logfmt)); ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_title(col); ax.set_xlabel("environment steps")
        if k == 0:
            ax.set_ylabel("episode return (symlog)")
    fig.legend(handles=[Line2D([], [], color=PAL["graph"], lw=2.0, ls=LS["graph"], label="CyberWorld (graph), trailing-50"),
                        Line2D([], [], color=PAL["gnnppo"], lw=2.0, label="GNN-PPO, trailing-50"),
                        Line2D([], [], color="#888888", lw=0.9, alpha=0.6, label="trailing-10"),
                        Line2D([], [], color="#888888", marker="o", ls="", ms=7, mec="white", label="first crossing"),
                        Line2D([], [], color=PAL["control"], lw=1, ls="--", label="control")],
               loc="outside lower center", ncol=5)
    save(fig, out / ("P6_gnnppo_curves" if N == 15 else f"P6_gnnppo_curves_n{N}"))


# --------------------------------------------------------------------------- #
# P2 -- RQ2 representation trade-off (1 x 4 dot plots + GPU-hours strip)
# --------------------------------------------------------------------------- #
ATT_MK = {"BFSServerDowntime": "o", "ServerDowntime": "s", "Exfiltration": "^", "BFSExfiltration": "D"}


def P2(R: Path, out: Path):
    """RQ2 as four axes per representation: speed, reward after the crossing,
    stability, compute. Small hollow markers = attackers; large filled = mean over them."""
    fig, axes = plt.subplots(1, 4, figsize=(13, 2.9), sharey=True)
    order = (["PPO", "gnnppo"] if WITH_GNNPPO else ["PPO"]) + ARMS5
    ypos = {m: i for i, m in enumerate(order)}
    for m in ARMS5:
        if all(len(runs_for(R, "ez", m, col)) <= 1 for col in SCOREABLE):
            SINGLE_SEED.add(m)
    # per (method, attacker) statistics
    cells = {}
    for m in order:
        for col in SCOREABLE:
            if m == "PPO":
                pf = ppo_file(R, 15, col); pa = ppo_agg(pf); ret = _ppo_retention(pf)
                steps = pa.get("mean"); crossed, n = pa.get("crossed", 0), pa.get("n", 0)
                hours = None
            else:
                rr = (runs_for(R, "gp", "graph", col) if m == "gnnppo" else runs_for(R, "ez", m, col))
                ret = _ours_retention(rr)
                v = [x for x in (steps_of(d) for d in rr) if isinstance(x, int)]
                steps = float(np.mean(v)) if v else None; crossed, n = len(v), len(rr)
                hours = gpu_hours(rr)
            cells[(m, col)] = {"steps": steps, "crossed": crossed, "n": n,
                               "above": ret["above"] if ret else None,
                               "pen": ret["pen100"] if ret else None, "hours": hours}
    panels = [("steps", "env steps to reach the control", "(a) speed", "log"),
              ("above", "% of post-crossing episodes above the control", "(b) reward after crossing", "linear"),
              ("pen", "decoy-limit penalties per 100 late episodes", "(c) stability", "linear"),
              ("hours", "GPU-hours per cell", "(d) compute", "log")]
    for ax, (key, xlabel, title, scale) in zip(axes, panels):
        for m in order:
            y = ypos[m]; hollow = m in SINGLE_SEED
            vals = []
            for col in SCOREABLE:
                c = cells[(m, col)]; v = c[key]
                if key == "steps" and v is None and c["n"]:
                    ax.plot([PPO_BUDGET if m == "PPO" else BUDGET15], [y], "x", color=PAL[m], ms=8, mew=1.8, alpha=0.7)
                    continue
                if v is None:
                    continue
                vals.append(v)
                ax.plot([v], [y], ATT_MK[col], color=PAL[m], ms=5, mfc="white", mew=1.0, alpha=0.9)
            if vals:
                ax.plot([float(np.mean(vals))], [y], MK[m], color=PAL[m], ms=10,
                        mfc="white" if hollow else PAL[m], mew=1.8, zorder=4)
        if key == "steps":
            ax.axvline(BUDGET15, color=PAL["control"], ls="--", lw=1.0)
            ax.text(BUDGET15 * 1.2, -0.55, "budget", color=PAL["control"], va="top")
            ax.set_xscale("log"); ax.set_xlim(2e3, 8e6)
            ax.xaxis.set_major_formatter(FuncFormatter(logfmt)); ax.xaxis.set_minor_formatter(NullFormatter())
        elif key == "hours":
            ax.set_xscale("log"); ax.set_xlim(5, 300)
            ax.text(6, ypos["PPO"], "CPU", va="center", color=PAL["PPO"])
        elif key == "above":
            ax.set_xlim(0, 80)
        else:
            ax.set_xlim(-2, 85)
        ax.set_title(title); ax.set_xlabel(xlabel)
    axes[0].set_yticks(range(len(order))); axes[0].set_ylim(len(order) - 0.5, -0.7)
    axes[0].set_yticklabels([SHORTNAME[m] + ("†" if m in SINGLE_SEED else "") for m in order])
    fig.legend(handles=[Line2D([], [], color="#444444", marker=ATT_MK[c], ls="", ms=6, mfc="white", label=c) for c in SCOREABLE] +
                       [Line2D([], [], color="#444444", marker="o", ls="", ms=10, label="mean over attackers"),
                        Line2D([], [], color="#444444", marker="x", ls="", ms=8, mew=1.8, label="did not reach the control")],
               loc="outside lower center", ncol=6)
    save(fig, out / "P2_rq2_representation")


# --------------------------------------------------------------------------- #
# P3 -- RQ3 scaling: steps vs N and episodes vs N (1 x 2)
# --------------------------------------------------------------------------- #
def scale_arms():
    return [("vector", "ez"), ("graph", "ez")] + ([("gnnppo", "gp")] if WITH_GNNPPO else [])


def _scaling_panel(ax, R, mode: str, with_ppo: bool):
    for ai, (arm, pref) in enumerate(scale_arms()):
        X, Y, cens = [], [], {}
        for N in SIZES:
            for col in SCOREABLE:
                for d in runs_for(R, pref, "graph" if arm == "gnnppo" else arm, col, N):
                    v = steps_of(d)
                    if isinstance(v, int):
                        ep = d["history"][0].get("env_steps", 50)
                        X.append(N); Y.append(v if mode == "steps" else v / ep)
                    elif v == "NEVER":
                        cens[N] = cens.get(N, 0) + 1
        if not X:
            continue
        X, Y = np.array(X, float), np.array(Y, float)
        off = 1 + 0.05 * (ai - 1)
        ax.plot(X * off, Y, MK[arm], color=PAL[arm], ms=4.5, alpha=0.55, ls="", mec="none")
        a, b = np.polyfit(np.log(X), np.log(Y), 1)
        xx = np.array([12, 130]); yy = np.exp(b) * xx ** a
        ax.plot(xx, yy, color=PAL[arm], lw=2, ls=LS[arm], label=f"{NAME[arm]}: $\\propto N^{{{a:.2f}}}$")
        if mode == "steps":
            for N, c in cens.items():
                ax.plot([N * off], [BUDGET15], MK[arm], color=PAL[arm], ms=7, mfc="white", mew=1.5, ls="")
                ax.text(N * off, BUDGET15 * 1.4, f"{c}", ha="center", color=PAL[arm])
    if mode == "steps":
        ax.axhline(BUDGET15, color=PAL["control"], ls="--", lw=1.0)
        ax.text(12.5, BUDGET15 * 0.72, "budget (hollow = did not reach)", color=PAL["control"], va="top")
        if with_ppo:
            px, py = [], []
            for N in SIZES:
                v = [ppo_steps(ppo_file(R, N, c)) for c in SCOREABLE]; v = [x for x in v if x]
                if v:
                    px.append(N); py.append(st.mean(v))
            if px:
                ax.plot(px, py, MK["PPO"], color=PAL["PPO"], ms=9, mew=2, ls=":", lw=1.2, label="PPO (mean of cells that reached it)")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xticks(SIZES); ax.set_xticklabels(SIZES)
    ax.xaxis.set_minor_formatter(NullFormatter()); ax.yaxis.set_major_formatter(FuncFormatter(logfmt))
    ax.set_xlabel("hosts $N$")


def P3(R: Path, out: Path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))       # 9:16 per panel
    _scaling_panel(axes[0], R, "steps", True)
    axes[0].set_ylabel("env steps to reach the control"); axes[0].set_title("(a) interaction cost grows with $N$")
    axes[0].legend(loc="lower right")
    _scaling_panel(axes[1], R, "episodes", False)
    axes[1].set_ylabel("episodes to reach the control"); axes[1].set_title("(b) episodes stay near 100")
    axes[1].legend(loc="upper left")
    save(fig, out / "P3_rq3_scaling")


# --------------------------------------------------------------------------- #
# Table 1 -- representation design lessons
# --------------------------------------------------------------------------- #
OBSERVATION = {
    "PPO": "reaches the control only after $10^6$ steps, on {crossed} of {n} runs",
    "vector": "fastest on Exfiltration; ties graph elsewhere; weakest on the topology attacker",
    "graph": "only representation whose every seed reaches the control on BFSExfiltration",
    "vecgraph": "no gain over either parent; slowest numeric arm",
    "text": "reaches the control on every attacker at $\\sim$10$\\times$ the compute (single seed)",
    "all": "never reaches the control on the BFS attackers (single seed)",
}


def table_lessons(R: Path, out: Path):
    rows, dump = [], {}
    vec_h = gpu_hours([d for col in SCOREABLE for d in runs_for(R, "ez", "vector", col)])
    for m in ORDER:
        if m == "PPO":
            crossed, n, steps, bfs = 0, 0, [], "--"
            for col in SCOREABLE:
                pf = ppo_file(R, 15, col)
                for f in ppo_seed_files(pf):
                    n += 1; s = ppo_steps(f)
                    if s:
                        crossed += 1; steps.append(s)
                if col == "BFSExfiltration":
                    pa = ppo_agg(pf); bfs = f"{pa.get('crossed', 0)}/{pa.get('n', 0)}"
            seeds = "3"; relh, mem = "CPU", "--"
        else:
            crossed, n, steps, bfs = 0, 0, [], "--"
            rr_all = []
            for col in SCOREABLE:
                rr = runs_for(R, "ez", m, col); rr_all += rr; n += len(rr)
                vals = [s for s in (steps_of(d) for d in rr) if isinstance(s, int)]
                crossed += len(vals); steps += vals
                if col == "BFSExfiltration":
                    bfs = f"{len(vals)}/{len(rr)}"
            ns = sorted({len(runs_for(R, "ez", m, col)) for col in SCOREABLE})
            seeds = "/".join(str(x) for x in ns)
            h = gpu_hours(rr_all); relh = f"{h / vec_h:.1f}$\\times$" if h and vec_h else "--"
            mems = [run_facts(d)["gpu_mem_mb"] for d in rr_all]; mems = [x for x in mems if x]
            mem = f"{st.median(mems) / 1024:.1f}" if mems else "--"
        med = f"{st.median(steps):,.0f}".replace(",", "{,}") if steps else "--"
        dag = "$^\\dagger$" if m in ARMS5 and seeds == "1" else ""
        rows.append((NAME[m] + dag, seeds, f"{crossed}/{n}", med, bfs, relh, mem, OBSERVATION[m].format(crossed=crossed, n=n)))
        dump[m] = {"seeds": seeds, "crossed": crossed, "n": n, "median_steps": st.median(steps) if steps else None,
                   "bfsexfil": bfs, "rel_gpu_h": relh, "peak_mem_gb": mem}
    tex = [r"\begin{table}[t]", r"\centering",
           r"\caption{What the representation study teaches, 15 hosts. Crossed = runs (4 attackers $\times$ seeds) "
           r"that reached the control within the $52.5$k-step budget ($3.2$M for PPO); median steps = median over "
           r"the runs that crossed, so it must be read together with the success count; topology = success on "
           r"BFSExfiltration, the attacker whose target order follows the topology; GPU-h relative to the vector "
           r"representation (median wall-clock per cell); memory = median peak GPU memory. $\dagger$: single seed.}",
           r"\label{tab:lessons}", "", r"\begin{adjustbox}{max width=\textwidth,center}", r"\small",
           r"\setlength{\tabcolsep}{3.5pt}", r"\begin{tabular}{lcccccl p{5.2cm}}", r"\toprule",
           r"representation & seeds & crossed & median steps & topology & GPU-h & GB & observation \\", r"\midrule"]
    for r in rows:
        tex.append(" & ".join(r) + r" \\")
        if r[0].startswith("PPO"):
            tex.append(r"\midrule")
    tex += [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", r"\end{table}"]
    (out / "T1_lessons.tex").write_text("\n".join(tex) + "\n")
    md = ["| representation | seeds | crossed | median steps | topology | GPU-h | GB | observation |", "|---|---|---|---|---|---|---|---|"]
    md += ["| " + " | ".join(r) + " |" for r in rows]
    (out / "T1_lessons.md").write_text("\n".join(md) + "\n")
    (out / "T1_lessons.json").write_text(json.dumps(dump, indent=2))
    print("wrote", out / "T1_lessons.tex")


# --------------------------------------------------------------------------- #
# Table A2 -- retention statistics
# --------------------------------------------------------------------------- #
def _ours_retention(runs):
    above, late, pen = [], [], 0
    n_late = 0
    for d in runs:
        h = [q for q in d["history"] if not q.get("prefill")]; ctl = d.get("control_return")
        it = crossing_iteration(d["history"], ctl, 10)
        if it is not None:
            post = [q for q in h if q["iteration"] > it]
            if post:
                above.append(100 * sum(q["return"] > ctl for q in post) / len(post))
        tail = h[-200:]
        late += [q["return"] for q in tail]; n_late += len(tail)
        pen += sum(q.get("decoy_limit_exceeded", 0) for q in tail)
    if not late:
        return None
    return {"above": st.mean(above) if above else None, "late_median": st.median(late),
            "pen100": 100 * pen / n_late, "n": len(runs)}


def _ppo_retention(pf):
    fs = ppo_seed_files(pf)
    if not fs:
        return None
    above, late, pen, n_late = [], [], 0, 0
    for f in fs:
        d = json.loads(f.read_text()); ctl = d.get("control_return"); cv = d.get("curve", [])
        first = next((i for i, r in enumerate(cv) if r["mean"] > ctl), None)
        if first is not None:
            post = [x for r in cv[first:] for x in r.get("returns", [])]
            if post:
                above.append(100 * sum(x > ctl for x in post) / len(post))
        for r in cv[-3:]:
            late += r.get("returns", []); n_late += len(r.get("returns", [])); pen += r.get("limit_hits", 0)
    if not late:
        return None
    return {"above": st.mean(above) if above else None, "late_median": st.median(late),
            "pen100": 100 * pen / n_late, "n": len(fs)}


def _ret_cell(c):
    if c is None:
        return "--"
    ab = "--" if c["above"] is None else f"{c['above']:.0f}\\%"
    lm = f"{c['late_median']:,.0f}".replace(",", "{,}")
    lm = f"$-{lm[1:]}$" if lm.startswith("-") else lm
    return f"{ab} / {lm} / {c['pen100']:.1f}"


def table_retention(R: Path, out: Path):
    cells = {}
    for col in SCOREABLE:
        cells[col] = {"PPO": _ppo_retention(ppo_file(R, 15, col))}
        if WITH_GNNPPO:
            cells[col]["gnnppo"] = _ours_retention(runs_for(R, "gp", "graph", col))
        for m in ARMS5:
            cells[col][m] = _ours_retention(runs_for(R, "ez", m, col))
    tex = [r"\begin{table}[h]", r"\centering",
           r"\caption{Retention after the first crossing, 15 hosts. Each cell: share of post-crossing episodes "
           r"above the control / median return of the last 200 training episodes / decoy-limit penalties per 100 "
           r"of those episodes. CyberWorld statistics are taken at the end of its $52.5$k-step budget with the "
           r"stochastic training policy; PPO's are its 30-episode checkpoint evaluations after its own crossing "
           r"and its last three checkpoints, i.e.\ after up to $3.2$M steps. The two columns therefore measure "
           r"retention under very different budgets and are not bolded. $\dagger$: single seed.}",
           r"\label{tab:retention}", "", r"\begin{adjustbox}{max width=\textwidth,center}", r"\small",
           r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{l" + "r" * len(SCOREABLE) + "}", r"\toprule",
           " & " + " & ".join(SCOREABLE) + r" \\", r"\midrule"]
    md = ["| method | " + " | ".join(SCOREABLE) + " |", "|---|" + "---|" * len(SCOREABLE)]
    for m in (["PPO", "gnnppo"] if WITH_GNNPPO else ["PPO"]) + ARMS5:
        dag = "$^\\dagger$" if m in ARMS5 and any(c and c["n"] == 1 for c in (cells[col][m] for col in SCOREABLE)) else ""
        line = NAME[m] + dag + " & " + " & ".join(_ret_cell(cells[col][m]) for col in SCOREABLE) + r" \\"
        tex.append(line)
        if m == ("gnnppo" if WITH_GNNPPO else "PPO"):
            tex.append(r"\midrule")
        md.append(f"| {NAME[m]} | " + " | ".join(_ret_cell(cells[col][m]).replace("\\%", "%") for col in SCOREABLE) + " |")
    tex += [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", r"\end{table}"]
    (out / "A2_retention.tex").write_text("\n".join(tex) + "\n")
    (out / "A2_retention.md").write_text("\n".join(md) + "\n")
    (out / "A2_retention.json").write_text(json.dumps(cells, indent=2))
    print("wrote", out / "A2_retention.tex")


# --------------------------------------------------------------------------- #
# Table A4 -- mechanistic ablation (3 rows, 5,000 episodes)
# --------------------------------------------------------------------------- #
def table_ablation_mech(R: Path, out: Path):
    t3 = json.loads((R / "FINAL" / "T3_ablation.json").read_text())
    rows = [("e30n_vector_i5000", "return normalisation only"), ("e30g_vector_i5000", "+ balanced reward loss"),
            ("ez_vector_i5000", "full configuration")]
    def pm(rs, k):
        v = [r[k] for r in rs if r.get(k) is not None]
        if not v:
            return "--"
        m, s = st.mean(v), (st.pstdev(v) if len(v) > 1 else 0)
        f = lambda x: f"{x:,.0f}".replace(",", "{,}")
        mm = f(m); mm = f"$-{mm[1:]}$" if mm.startswith("-") else mm
        return f"{mm} $\\pm$ {f(s)}"
    tex = [r"\begin{table}[h]", r"\centering",
           r"\caption{What the training configuration changes, \texttt{vector} $\times$ BFSServerDowntime at "
           r"5{,}000 episodes, 3 seeds, mean $\pm$ sd. Steps to control (trailing-10 definition); post-crossing "
           r"sd of the trailing-10 return; median return of the last 200 episodes; decoy-limit penalties per run. "
           r"The full ablation over every ingredient and both budgets is \autoref{tab:ablation}.}",
           r"\label{tab:ablation_mech}", "", r"\begin{adjustbox}{max width=\textwidth,center}", r"\small",
           r"\begin{tabular}{lrrrr}", r"\toprule",
           r"training configuration & steps to control $\downarrow$ & post-crossing sd $\downarrow$ & late median $\uparrow$ & penalties $\downarrow$ \\",
           r"\midrule"]
    for key, lab in rows:
        rs = t3.get(key, [])
        tex.append(f"{lab} & {pm(rs, 'cross_steps')} & {pm(rs, 'post_sd')} & {pm(rs, 'late_median')} & {pm(rs, 'cliff')} \\\\")
    tex += [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", r"\end{table}"]
    (out / "A4_ablation_mech.tex").write_text("\n".join(tex) + "\n")
    print("wrote", out / "A4_ablation_mech.tex")


# --------------------------------------------------------------------------- #
# A1 -- performance profile
# --------------------------------------------------------------------------- #
def A1(R: Path, out: Path):
    fig, ax = plt.subplots(figsize=(FULL, 3.6))
    grid = np.logspace(3, 6.7, 300)
    for m in ARMS5 + (["gnnppo"] if WITH_GNNPPO else []):
        pts = []
        for col in SCOREABLE:
            for d in (runs_for(R, "gp", "graph", col) if m == "gnnppo" else runs_for(R, "ez", m, col)):
                s = steps_of(d); pts.append((float(s), True) if isinstance(s, int) else (BUDGET15, False))
        if not pts:
            continue
        y = [np.mean([ok and s <= g for s, ok in pts]) for g in grid]
        ax.plot(grid, y, color=PAL[m], lw=1.8, ls=LS[m], label=f"{NAME[m]} (n={len(pts)})")
    pts = []
    for col in SCOREABLE:
        for f in ppo_seed_files(ppo_file(R, 15, col)):
            s = ppo_steps(f); pts.append((float(s), True) if s else (PPO_BUDGET, False))
    if pts:
        y = [np.mean([ok and s <= g for s, ok in pts]) for g in grid]
        ax.plot(grid, y, color=PAL["PPO"], lw=1.8, ls=LS["PPO"], label=f"PPO (n={len(pts)})")
    ax.axvline(BUDGET15, color=PAL["control"], ls="--", lw=0.9)
    ax.text(BUDGET15 * 1.1, 0.03, "CyberWorld budget", fontsize=10, color=PAL["control"])
    ax.set_xscale("log"); ax.xaxis.set_major_formatter(FuncFormatter(logfmt)); ax.set_ylim(0, 1.02)
    ax.set_xlabel(r"environment steps $\tau$"); ax.set_ylabel(r"fraction of runs at the control by $\tau$")
    ax.legend(loc="outside right upper" if False else "center left", bbox_to_anchor=(1.01, 0.5))
    save(fig, out / "A1_profile")


# --------------------------------------------------------------------------- #
# A2 -- smoothing-window sensitivity
# --------------------------------------------------------------------------- #
def A2(R: Path, out: Path):
    fig, axes = plt.subplots(1, 2, figsize=(FULL, 3.6))
    ax = axes[0]
    runs = runs_for(R, "ez", "vector", "BFSServerDowntime")
    if runs:
        d = runs[0]; x, r = hist_xy(d); ctl = d.get("control_return")
        ax.plot(x, r, color="#bbbbbb", lw=0.6, label="raw episode return")
        for w, lw, c in ((10, 1.0, "#9ecae1"), (50, 1.8, PAL["vector"]), (100, 2.2, "#08306b")):
            t = trail(r, w); ax.plot(x[w - 1:], t, color=c, lw=lw, label=f"trailing-{w}")
        if ctl:
            ax.axhline(ctl, color=PAL["control"], ls="--", lw=0.9, label="control")
        ax.set_xscale("log"); ax.set_yscale("symlog", linthresh=100, linscale=0.5)
        ax.xaxis.set_major_formatter(FuncFormatter(logfmt)); ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_title("(a) one trajectory"); ax.set_xlabel("environment steps")
        ax.set_ylabel("episode return (symlog)")
    ax = axes[1]
    W = [10, 25, 50, 100]
    for i, col in enumerate(SCOREABLE):
        rr = runs_for(R, "ez", "vector", col); ms, sds, ks = [], [], []
        for w in W:
            v = [cross_steps_w(d, w) for d in rr]; v = [s for s in v if s]
            ms.append(st.mean(v) if v else np.nan); sds.append(st.pstdev(v) if len(v) > 1 else 0); ks.append(len(v))
        ax.errorbar(np.array(W) * (1 + 0.04 * (i - 1.5)), ms, yerr=sds, fmt="-o", ms=5, lw=1.6, capsize=2,
                    color=["#0072B2", "#E69F00", "#009E73", "#CC79A7"][i], label=col)
        for w, m, k in zip(W, ms, ks):
            if k < len(rr):
                ax.text(w, m * 1.2, f"{k}/{len(rr)}", fontsize=10, ha="center")
    ax.set_xscale("log"); ax.set_xticks(W); ax.set_xticklabels(W); ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_yscale("log"); ax.yaxis.set_major_formatter(FuncFormatter(logfmt))
    ax.set_title("(b) first crossing vs window"); ax.set_xlabel("window $W$ (episodes)")
    ax.set_ylabel("env steps to reach the control")
    h0, l0 = axes[0].get_legend_handles_labels(); h1, l1 = axes[1].get_legend_handles_labels()
    fig.legend(h0 + h1, l0 + l1, loc="outside lower center", ncol=3)
    save(fig, out / "A2_smoothing")


# --------------------------------------------------------------------------- #
# A3 -- all representation curves (4 x 5)
# --------------------------------------------------------------------------- #
def _curve_panel(ax, runs, pf, arm, show_ppo=True):
    c10 = seed_curves(runs, 10); c50 = seed_curves(runs, 50)
    if c10:
        ax.plot(c10[0], c10[1], color=PAL[arm], lw=0.7, alpha=0.4)
    if c50:
        ax.fill_between(c50[0], c50[2], c50[3], color=PAL[arm], alpha=0.15, lw=0)
        ax.plot(c50[0], c50[1], color=PAL[arm], lw=1.6)
    if show_ppo and pf:
        pc = ppo_seed_curves(pf)
        if pc:
            ax.plot(pc[0], pc[1], color=PAL["PPO"], lw=1.0, ls=":", marker="x", ms=3)
    ctl = next((d.get("control_return") for d in runs), None)
    if ctl and ctl > 0:
        ax.axhline(ctl, color=PAL["control"], ls="--", lw=0.9)
    ax.set_xscale("log"); ax.set_yscale("symlog", linthresh=100, linscale=0.5)
    ax.xaxis.set_major_formatter(FuncFormatter(logfmt)); ax.xaxis.set_minor_formatter(NullFormatter())


def A3(R: Path, out: Path):
    arms = ARMS5 + (["gnnppo"] if WITH_GNNPPO else [])
    fig, axes = plt.subplots(len(SCOREABLE), len(arms), figsize=(3.2 * len(arms), 2.7 * len(SCOREABLE)),
                             sharey="row", squeeze=False)
    for i, col in enumerate(SCOREABLE):
        for j, arm in enumerate(arms):
            ax = axes[i][j]
            rr = runs_for(R, "gp", "graph", col) if arm == "gnnppo" else runs_for(R, "ez", arm, col)
            _curve_panel(ax, rr, ppo_file(R, 15, col), arm)
            if i == 0:
                ax.set_title(NAME[arm] + (f" (n={len(rr)})" if rr else ""))
            if j == 0:
                ax.set_ylabel(f"{col}\nreturn (symlog)")
            if i == len(SCOREABLE) - 1:
                ax.set_xlabel("environment steps")
    fig.legend(handles=[Line2D([], [], color="#444444", lw=1.6, label="trailing-50 (seed mean, band = min/max)"),
                        Line2D([], [], color="#444444", lw=0.7, alpha=0.5, label="trailing-10"),
                        Line2D([], [], color=PAL["PPO"], lw=1, ls=":", marker="x", label="PPO checkpoint evaluation"),
                        Line2D([], [], color=PAL["control"], lw=1, ls="--", label="control")],
               loc="outside lower center", ncol=4)
    save(fig, out / "A3_modality_curves")


# --------------------------------------------------------------------------- #
# A4 -- crossing-step heatmap (representations x attackers)
# --------------------------------------------------------------------------- #
def A4(R: Path, out: Path):
    fig, ax = plt.subplots(figsize=(FULL, 3.0)); ax.grid(False)
    M = np.full((len(ARMS5), len(SCOREABLE)), np.nan); K = [[""] * len(SCOREABLE) for _ in ARMS5]
    for i, arm in enumerate(ARMS5):
        for j, col in enumerate(SCOREABLE):
            rr = runs_for(R, "ez", arm, col); v = [s for s in (steps_of(d) for d in rr) if isinstance(s, int)]
            if v:
                M[i, j] = np.log10(st.mean(v))
            K[i][j] = f"{len(v)}/{len(rr)}" if rr else ""
    lo, hi = np.nanmin(M), np.nanmax(M); cmap = plt.get_cmap("Blues")
    for i in range(len(ARMS5)):
        for j in range(len(SCOREABLE)):
            if np.isnan(M[i, j]):
                ax.add_patch(plt.Rectangle((j, i), 1, 1, color="#eeeeee"))
                ax.text(j + .5, i + .5, "did not reach\n" + K[i][j], ha="center", va="center", fontsize=10, color="#555555")
            else:
                t = (M[i, j] - lo) / max(hi - lo, 1e-9)
                ax.add_patch(plt.Rectangle((j, i), 1, 1, color=cmap(0.2 + 0.7 * (1 - t))))
                ax.text(j + .5, i + .5, f"{10 ** M[i, j] / 1e3:.1f}k\n{K[i][j]}", ha="center", va="center",
                        fontsize=10, color="white" if t < 0.45 else "#111111")
    ax.set_xlim(0, len(SCOREABLE)); ax.set_ylim(len(ARMS5), 0)
    ax.set_xticks(np.arange(len(SCOREABLE)) + .5); ax.set_xticklabels(SCOREABLE)
    ax.set_yticks(np.arange(len(ARMS5)) + .5); ax.set_yticklabels([SHORTNAME[a] for a in ARMS5])
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    save(fig, out / "A4_heatmap")


# --------------------------------------------------------------------------- #
# A5 -- compute scaling (memory, seconds per env step, IR size)
# --------------------------------------------------------------------------- #
def A5(R: Path, out: Path, data_root: Path):
    fig, axes = plt.subplots(1, 3, figsize=(FULL, 2.9))
    for ax, (key, lab, title) in zip(axes[:2], [("gpu_mem_mb", "GPU memory (GB)", "(a) memory"),
                                               ("train_s_per_step", "train s / env step", "(b) compute")]):
        for arm in ARMS2:
            xs, ys, lo, hi = [], [], [], []
            for N in SIZES:
                v = [run_facts(d)[key] for col in COLS for d in runs_for(R, "ez", arm, col, N)]; v = [x for x in v if x]
                if key == "gpu_mem_mb":
                    v = [x / 1024 for x in v]
                if v:
                    xs.append(N); ys.append(st.median(v)); lo.append(min(v)); hi.append(max(v))
            if xs:
                ax.plot(xs, ys, color=PAL[arm], lw=2, ls=LS[arm], marker=MK[arm], ms=5, label=NAME[arm])
                ax.fill_between(xs, lo, hi, color=PAL[arm], alpha=0.15, lw=0)
        ax.set_xscale("log"); ax.set_xticks(SIZES); ax.set_xticklabels(SIZES); ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel("hosts $N$"); ax.set_ylabel(lab); ax.set_title(title); ax.set_ylim(bottom=0)
    ax = axes[2]
    nodes, edges = [], []
    for N in SIZES:
        m = meta_facts(data_root, N); nodes.append(m.get("n_nodes")); edges.append(m.get("n_edges"))
    ax.plot(SIZES, nodes, "-o", color="#444444", lw=2, ms=5, label="IR nodes")
    ax.plot(SIZES, edges, "--s", color="#999999", lw=2, ms=5, label="edges")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xticks(SIZES); ax.set_xticklabels(SIZES)
    ax.xaxis.set_minor_formatter(NullFormatter()); ax.yaxis.set_major_formatter(FuncFormatter(logfmt))
    ax.set_xlabel("hosts $N$"); ax.set_ylabel("count"); ax.set_title("(c) IR size")
    h0, l0 = axes[0].get_legend_handles_labels(); h2, l2 = axes[2].get_legend_handles_labels()
    fig.legend(h0 + h2, l0 + l2, loc="outside lower center", ncol=4)
    save(fig, out / "A5_compute")


# --------------------------------------------------------------------------- #
# A6 -- all scaling curves (attackers x N)
# --------------------------------------------------------------------------- #
def A6(R: Path, out: Path):
    fig, axes = plt.subplots(len(COLS), len(SIZES), figsize=(3.2 * len(SIZES), 2.4 * len(COLS)), squeeze=False)
    for i, col in enumerate(COLS):
        for j, N in enumerate(SIZES):
            ax = axes[i][j]
            for arm, pref in scale_arms():
                _curve_panel(ax, runs_for(R, pref, "graph" if arm == "gnnppo" else arm, col, N),
                             ppo_file(R, N, col) if arm == "vector" else None, arm)
            if i == 0:
                ax.set_title(f"$N = {N}$ hosts")
            if j == 0:
                ax.set_ylabel(f"{col}\nreturn (symlog)")
            if i == len(COLS) - 1:
                ax.set_xlabel("environment steps")
    fig.legend(handles=[Line2D([], [], color=PAL["vector"], lw=1.6, label=NAME["vector"]),
                        Line2D([], [], color=PAL["graph"], lw=1.6, label=NAME["graph"]),
                        *([Line2D([], [], color=PAL["gnnppo"], lw=1.6, label=NAME["gnnppo"])] if WITH_GNNPPO else []),
                        Line2D([], [], color=PAL["PPO"], lw=1, ls=":", marker="x", label="PPO checkpoint evaluation"),
                        Line2D([], [], color=PAL["control"], lw=1, ls="--", label="control")],
               loc="outside lower center", ncol=4)
    save(fig, out / "A6_scale_curves")


# --------------------------------------------------------------------------- #
# A7 -- stability diagnostics; A8 -- cumulative penalties
# --------------------------------------------------------------------------- #
def _ladder_runs(R, prefix):
    return runs_for(R, prefix, "vector", "BFSServerDowntime", suffix="_i5000") or \
        runs_for(R, prefix, "vector", "BFSServerDowntime")


def A7(R: Path, out: Path):
    pairs = [("e30n", "return normalisation only", PAL["control"]), ("ez", "full configuration", PAL["vector"])]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.0))
    ax = axes[0]; ctl = None
    for pfx, lab, c in pairs:
        for k, d in enumerate(_ladder_runs(R, pfx)):
            x, r = hist_xy(d); ctl = d.get("control_return", ctl); t = trail(r, 50)
            ax.plot(x[49:], t, color=c, lw=1.0, alpha=0.8, label=lab if k == 0 else None)
    if ctl:
        ax.axhline(ctl, color="k", ls="--", lw=1.0, label="control")
    ax.set_xscale("log"); ax.set_yscale("symlog", linthresh=100, linscale=0.5)
    ax.xaxis.set_major_formatter(FuncFormatter(logfmt)); ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_title("(a) trailing-50 return, seeds overlaid"); ax.set_xlabel("environment steps"); ax.legend()
    ax = axes[1]
    for pfx, lab, c in pairs:
        for k, d in enumerate(_ladder_runs(R, pfx)):
            x, r = hist_xy(d); t = trail(r, 10); w = 100
            if len(t) > w:
                sd = np.array([t[i - w:i].std() for i in range(w, len(t))])
                ax.plot(x[9 + w:], sd, color=c, lw=1.0, alpha=0.8, label=lab if k == 0 else None)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.xaxis.set_major_formatter(FuncFormatter(logfmt))
    ax.set_title("(b) rolling sd of the trailing-10 return"); ax.set_xlabel("environment steps"); ax.legend()
    ax = axes[2]; labels, real, imag = [], [], []
    for arm, lab in LADDER:
        lab = {"return norm. only": "return normalisation only", "full training config.": "full configuration"}.get(lab, lab)
        rr = runs_for(R, "ez" if arm == "ez_vector" else arm.rsplit("_", 1)[0], "vector", "BFSServerDowntime")
        rk, ik = [], []
        for d in rr:
            h = [q for q in d["history"] if not q.get("prefill") and "ac_return" in q]
            pen = [q for q in h if q.get("decoy_limit_exceeded", 0) > 0]
            if pen:
                rk.append(st.median(q["return"] for q in pen)); ik.append(st.median(q["ac_return"] for q in pen))
        if rk:
            labels.append(lab); real.append(st.mean(rk)); imag.append(st.mean(ik))
    y = np.arange(len(labels))
    ax.barh(y - 0.2, real, 0.4, color=PAL["control"], label="real return on penalty episodes")
    ax.barh(y + 0.2, imag, 0.4, color=PAL["vector"], label="imagined return on the same episodes")
    ax.set_yticks(y); ax.set_yticklabels(labels); ax.set_xscale("symlog", linthresh=1000)
    ax.axvline(0, color="k", lw=0.8); ax.legend(loc="lower right")
    ax.set_title("(c) imagined vs real return on penalty episodes"); ax.set_xlabel("median episode return (symlog)")
    save(fig, out / "A7_stability")


def A8(R: Path, out: Path):
    fig, ax = plt.subplots(figsize=(FULL, 3.6))
    colors = ["#7F7F7F", "#0072B2", "#E69F00", "#009E73", "#CC79A7", "#000000"]
    for j, (arm, lab) in enumerate(LADDER):
        lab = {"return norm. only": "return normalisation only", "full training config.": "full configuration"}.get(lab, lab)
        rr = _ladder_runs(R, arm.split("_")[0])
        if not rr or all(len(d["history"]) < 2000 for d in rr):
            continue
        curves = []
        for d in rr:
            x, _ = hist_xy(d); y = np.cumsum([q.get("decoy_limit_exceeded", 0) for q in d["history"]])
            ax.plot(x, y, color=colors[j], lw=0.5, alpha=0.35); curves.append((x, y))
        n = min(len(c[1]) for c in curves)
        ax.plot(curves[0][0][:n], np.mean([c[1][:n] for c in curves], axis=0), color=colors[j],
                lw=2.0 if arm == "ez_vector" else 1.3, label=f"{lab} (n={len(rr)})")
    ax.set_xlabel("environment steps"); ax.set_ylabel("cumulative decoy-limit penalties")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5))
    save(fig, out / "A8_penalties")


# --------------------------------------------------------------------------- #
# P5 -- BFSExfiltration across N: vector vs graph reward curves (1 x 4), Figure 3's
# visual language; TR -- the single main-text reward table (end-of-training return).
# --------------------------------------------------------------------------- #
LATE = 200


def P5(R: Path, out: Path):
    col = "BFSExfiltration"
    fig, axes = plt.subplots(1, len(SIZES), figsize=(13, 2.75))     # ~9:16 per panel
    for k, (ax, N) in enumerate(zip(axes, SIZES)):
        ctl = None
        for arm, pref in scale_arms():
            runs = runs_for(R, pref, "graph" if arm == "gnnppo" else arm, col, N)
            c10 = seed_curves(runs, 10); c50 = seed_curves(runs, 50)
            if c10:
                ax.plot(c10[0], c10[1], color=PAL[arm], lw=0.8, alpha=0.35, zorder=2)
            if c50:
                ax.fill_between(c50[0], c50[2], c50[3], color=PAL[arm], alpha=0.15, lw=0)
                ax.plot(c50[0], c50[1], color=PAL[arm], lw=2.0, ls=LS[arm], zorder=3)
            ctl = ctl or next((d.get("control_return") for d in runs), None)
            cs = [s for s in (steps_of(d) for d in runs) if isinstance(s, int)]
            if runs and ctl and cs:
                xm = float(np.mean(cs))
                ax.plot([xm], [ctl], MK[arm], color=PAL[arm], ms=7, mec="white", mew=1.2, zorder=5)
                dy = {"vector": 9, "graph": -17, "gnnppo": -34}[arm]
                ax.annotate(kfmt(xm) + (f" ({len(cs)}/{len(runs)})" if len(cs) < len(runs) else ""),
                            (xm, ctl), xytext=(0, dy), textcoords="offset points",
                            ha="center", fontsize=10, color=PAL[arm], fontweight="bold")
            elif runs and ctl:
                ax.annotate(f"{SHORTNAME[arm]}: never (0/{len(runs)})",
                            (0.03, 0.90 - 0.11 * [a for a, _ in scale_arms()].index(arm)),
                            xycoords="axes fraction", ha="left", va="top", fontsize=10,
                            color=PAL[arm], fontweight="bold")
        if ctl:
            ax.axhline(ctl, color=PAL["control"], ls="--", lw=1.0, zorder=1)
        ax.set_xscale("log"); ax.set_yscale("symlog", linthresh=100, linscale=0.5)
        ax.xaxis.set_major_formatter(FuncFormatter(logfmt)); ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_title(f"BFSExfiltration, $N={N}$ hosts"); ax.set_xlabel("environment steps")
        if k == 0:
            ax.set_ylabel("episode return (symlog)")
    fig.legend(handles=[Line2D([], [], color=PAL["vector"], lw=2.0, ls=LS["vector"], label="CyberWorld (vector), trailing-50"),
                        Line2D([], [], color=PAL["graph"], lw=2.0, ls=LS["graph"], label="CyberWorld (graph), trailing-50"),
                        *([Line2D([], [], color=PAL["gnnppo"], lw=2.0, label="GNN-PPO, trailing-50")] if WITH_GNNPPO else []),
                        Line2D([], [], color="#444444", lw=0.8, alpha=0.5, label="trailing-10"),
                        Line2D([], [], color="#444444", marker="o", ls="", ms=7, mec="white", label="first crossing (seeds)"),
                        Line2D([], [], color=PAL["control"], lw=1, ls="--", label="control")],
               loc="outside lower center", ncol=6)
    save(fig, out / "P5_bfsexfil_scale")



def P4(R: Path, out: Path):
    """World-model fidelity per representation on the two targets every arm shares:
    state-bit loss (change-weighted BCE) and reward-head loss (balanced two-hot CE),
    smoothed over 25 iterations; seed mean with min/max band; 2 x 4."""
    from eval.fidelity import _curve
    fig, axes = plt.subplots(2, len(SCOREABLE), figsize=(13, 4.4), sharex=True)
    for j, col in enumerate(SCOREABLE):
        for arm in ARMS5:
            runs = runs_for(R, "ez", arm, col)
            for i, key in enumerate(("wm_state", "wm_reward")):
                c = _curve(runs, key)
                if c:
                    axes[i][j].plot(c[0], c[1], color=PAL[arm], ls=LS[arm], lw=1.8, zorder=3)
                    axes[i][j].fill_between(c[0], c[2], c[3], color=PAL[arm], alpha=0.12, lw=0)
        axes[0][j].set_title(col); axes[1][j].set_xlabel("online iteration (episodes)")
        for i in range(2):
            axes[i][j].set_yscale("log")
    axes[0][0].set_ylabel("state-bit loss (BCE)"); axes[1][0].set_ylabel("reward-head loss (two-hot CE)")
    fig.legend(handles=[Line2D([], [], color=PAL[a], ls=LS[a], lw=1.8, label=NAME[a]) for a in ARMS5],
               loc="outside lower center", ncol=5)
    save(fig, out / "P4_fidelity_reward")

def _texnum(cell: str) -> str:
    """fmt_cell's markdown string -> LaTeX."""
    t = cell.replace(",", "{,}").replace("±", "$\\pm$").replace(" †", "$^\\dagger$")
    return t


def _ppo_row(tex_path: Path, prefix: str) -> str:
    for line in tex_path.read_text().split("\n"):
        if line.startswith(prefix):
            return line
    raise ValueError(f"no {prefix!r} row in {tex_path}")


def table_modality_g(R: Path, out: Path, writeup: Path):
    """writeup/tables/T1_modality.tex with a GNN-PPO row under PPO; the rest regenerated
    from the runs with fmt_cell, so it matches results/FINAL/T1_modality.md."""
    src = writeup / "tables" / "T1_modality.tex"
    if not src.exists():
        print(f"skip: {src} not found"); return
    txt = src.read_text()
    dst = writeup / "tables_w_gnn_ppo" / "T1_modality.tex"; dst.parent.mkdir(exist_ok=True)
    head = txt[: txt.index("\\midrule") + len("\\midrule")]
    ppo = _ppo_row(src, "PPO (from scratch)")
    rows = {"gnnppo": [], **{a: [] for a in ARMS5}}
    means = {col: {} for col in SCOREABLE}
    for col in SCOREABLE:
        for a in ["gnnppo"] + ARMS5:
            rr = runs_for(R, "gp", "graph", col) if a == "gnnppo" else runs_for(R, "ez", a, col)
            c = agg_cell(rr); rows[a].append(_texnum(fmt_cell(c)))
            if c.get("crossed"):
                means[col][a] = c["mean"]
    best = {col: min(means[col], key=means[col].get) for col in SCOREABLE if means[col]}
    body = [ppo, "\\midrule"]
    for a in ["gnnppo"] + ARMS5:
        lab = "GNN-PPO (from scratch)" if a == "gnnppo" else f"ours: {SHORTNAME[a]}"
        cells = [("\\textbf{" + c + "}") if best.get(col) == a else c for col, c in zip(SCOREABLE, rows[a])]
        body.append(f"{lab} & " + " & ".join(cells) + " \\\\")
        if a == "gnnppo":
            body.append("\\midrule")
    tail = txt[txt.index("\\bottomrule"):]
    cap_old = "Bold: lowest mean in the column. PPO: raw 30-episode\ncheckpoint evaluations, 3 seeds."
    cap_new = ("Bold: lowest mean in the column. PPO: raw 30-episode\ncheckpoint evaluations, 3 seeds. "
               "GNN-PPO: the graph arm's observation and GAT encoder trained with PPO instead of the world model, "
               "online training return, 3 seeds.")
    head = head.replace(cap_old, cap_new) if cap_old in head else head
    dst.write_text(head + "\n" + "\n".join(body) + "\n" + tail)
    print("wrote", dst)


SHORT_T2_CAPTION = r'''\caption{Environment steps until the trailing-10 return first exceeds the control, all methods from scratch with a 52{,}500-step budget at every $N$. Mean $\pm$ sd over 3 seeds; $(k/n)$: seeds that crossed. Bold: fastest of GNN-PPO, vector and graph with all seeds crossed. PPO: 3 seeds at $N \le 25$, one at $N{=}50$, none at $N{=}100$; GNN-PPO: 3 seeds, two BFSServerDowntime seeds unfinished at $N{=}100$.}'''


def table_scale_g(R: Path, out: Path, writeup: Path):
    """writeup/tables/T2_scale.tex with a GNN-PPO column between PPO and the CyberWorld arms."""
    src = writeup / "tables" / "T2_scale.tex"
    if not src.exists():
        print(f"skip: {src} not found"); return
    txt = src.read_text()
    dst = writeup / "tables_w_gnn_ppo" / "T2_scale.tex"; dst.parent.mkdir(exist_ok=True)
    j = json.loads((REPO / "results/FINAL/T2_scale.json").read_text())["cells"]
    lines = []
    for col in SCOREABLE:
        lines.append("\\multirow{4}{*}{" + col + "}")
        for N in SIZES:
            ppo = j[f"{col}/{N}"]["ppo"]; ppo_t = _texnum(ppo)
            cells, means = {}, {}
            for a, pref in [("vector", "ez"), ("graph", "ez"), ("gnnppo", "gp")]:
                c = agg_cell(runs_for(R, pref, "graph" if a == "gnnppo" else a, col, N))
                cells[a] = _texnum(fmt_cell(c))
                if c.get("crossed") == c.get("n") and c.get("crossed"):
                    means[a] = c["mean"]
            best = min(means, key=means.get) if means else None
            def tx(a):
                return ("\\textbf{" + cells[a] + "}") if a == best else cells[a]
            lines.append(f" & {N} & {ppo_t} & {tx('gnnppo')} & {tx('vector')} & {tx('graph')} \\\\")
        lines.append("\\midrule")
    lines[-1] = "\\bottomrule"
    head = txt[: txt.index("\\begin{tabular}")]
    head = re.sub(r"\\caption\{.*?\}\n\\label", lambda m: SHORT_T2_CAPTION + "\n\\label", head, count=1, flags=re.S)
    head = head.replace("Bold: the\nfaster of the two arms where all three seeds crossed.",
                        "Bold: the fastest of GNN-PPO, vector and graph where all three of its seeds crossed.")
    head = head.replace("PPO: 3 seeds at $N{=}15$ and $25$,\none seed at $N{=}50$, not run at $N{=}100$.",
                        "PPO: 3 seeds at $N{=}15$ and $25$,\none seed at $N{=}50$, not run at $N{=}100$. GNN-PPO: 3 seeds; at $N{=}100$ two "
                        "BFSServerDowntime seeds had not finished.")
    body = ("\\begin{tabular}{llrrrr}\n\\toprule\nattacker & $N$ & PPO & GNN-PPO & ours: vector & ours: graph \\\\\n\\midrule\n"
            + "\n".join(lines) + "\n\\end{tabular}\n\\end{adjustbox}\n\\end{table}\n")
    dst.write_text(head + body)
    print("wrote", dst)


def _num(v: float) -> str:
    s = f"{v:,.0f}".replace(",", "{,}")
    return f"$-{s[1:]}$" if s.startswith("-") else s


def table_reward(R: Path, out: Path):
    """End-of-training reward, 15 hosts: mean +- sd of the raw episode return over the
    last LATE training episodes of every seed (seeds pooled); PPO over the 30-episode
    evaluations of its last three checkpoints. Same definition as T4_stability's late
    columns; no derived score."""
    rows = ["PPO"] + ARMS5
    cells, ctl_of = {}, {}
    for col in SCOREABLE:
        rets = []
        for f in ppo_seed_files(ppo_file(R, 15, col)):
            d = json.loads(f.read_text())
            rets += [x for c in d.get("curve", [])[-3:] for x in c.get("returns", [])]
        cells[("PPO", col)] = (st.mean(rets), st.pstdev(rets), 3) if rets else None
        for arm in ARMS5:
            runs = runs_for(R, "ez", arm, col); rets = []
            for d in runs:
                h = [q for q in d["history"] if not q.get("prefill")][-LATE:]
                rets += [q["return"] for q in h]
                ctl_of[col] = ctl_of.get(col) or d.get("control_return")
            cells[(arm, col)] = (st.mean(rets), st.pstdev(rets), len(runs)) if rets else None
    best = {col: max(cells[(r, col)][0] for r in rows if cells[(r, col)]) for col in SCOREABLE}
    tex = [r"\begin{table}[t]", r"\centering",
           r"\caption{Defensive reward at the end of training, 15 hosts: mean $\pm$ sd of the raw "
           r"episode return over the last 200 training episodes of every seed (CyberWorld, seeds pooled, "
           r"stochastic training policy, $52.5$k-step budget) or over the 30-episode evaluations of the "
           r"last three checkpoints of every seed (PPO, after up to $3.2$M steps). The first row is the "
           r"return of the \texttt{deploy\_then\_stop} control. $\dagger$: single seed. Bold: highest "
           r"mean in the column.}",
           r"\label{tab:reward}", "", r"\begin{adjustbox}{max width=\textwidth,center}", r"\small",
           r"\setlength{\tabcolsep}{5pt}", r"\begin{tabular}{l" + "r" * len(SCOREABLE) + "}", r"\toprule",
           " & " + " & ".join(SCOREABLE) + r" \\", r"\midrule",
           "control & " + " & ".join(_num(ctl_of[c]) for c in SCOREABLE) + r" \\", r"\midrule"]
    for r in rows:
        lab = "PPO (from scratch)" if r == "PPO" else f"ours: {SHORTNAME[r]}"
        cs = []
        for col in SCOREABLE:
            c = cells[(r, col)]
            if c is None:
                cs.append("--"); continue
            t = f"{_num(c[0])} $\\pm$ {_num(c[1])}" + (r"$^\dagger$" if c[2] == 1 else "")
            cs.append(r"\textbf{" + t + "}" if c[0] == best[col] else t)
        tex.append(lab + " & " + " & ".join(cs) + r" \\")
        if r == "PPO":
            tex.append(r"\midrule")
    tex += [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", r"\end{table}"]
    (out / "T_reward.tex").write_text("\n".join(tex) + "\n")
    print("wrote", out / "T_reward.tex")


# --------------------------------------------------------------------------- #
ITEMS = {"P1": P1, "P2": P2, "P3": P3, "A1": A1, "A2": A2, "A3": A3, "A4": A4, "A5": A5, "A6": A6, "A7": A7, "A8": A8,
         "P4": P4, "P5": P5, "P6": P6, "TR": table_reward,
         "P1G": lambda R, out: P1(R, out, with_gnnppo=True),
         "P6_25": lambda R, out: P6(R, out, 25), "P6_50": lambda R, out: P6(R, out, 50),
         "P6_100": lambda R, out: P6(R, out, 100),
         "T1": table_lessons, "TA2": table_retention, "TA4": table_ablation_mech,
         "T1G": lambda R, out: table_modality_g(R, out, REPO / "writeup"),
         "T2G": lambda R, out: table_scale_g(R, out, REPO / "writeup")}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", type=Path, default=REPO / "results")
    ap.add_argument("--out", type=Path, default=REPO / "results/FINAL/paper")
    ap.add_argument("--data-root", type=Path, default=REPO)
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args(argv)
    plt.rcParams.update(STYLE); a.out.mkdir(parents=True, exist_ok=True)
    # P2 must run before T1 so the single-seed set is known; tables first is fine too
    order = a.only or ["P2", "P1", "P3", "TA2", "TA4", "A1", "A2", "A3", "A4", "A5", "A6", "A7", "A8"]
    for k in order:
        fn = ITEMS[k]
        try:
            fn(a.results, a.out, a.data_root) if k == "A5" else fn(a.results, a.out)
        except Exception as e:                                          # one failure must not kill the set
            print(f"{k} FAILED: {type(e).__name__}: {e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
