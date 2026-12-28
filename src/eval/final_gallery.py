"""FINAL gallery: candidate visualisations beyond F1-F5. RUNS ONLY IN .venvs/modeling.

Torch-free, CPU only: reads results/<run>/dreamer_*.json, results/FINAL/T*.json and
the PPO curves. Every candidate is one function `g<NN>_<name>(ctx) -> None` that
writes results/FINAL/gallery/G<NN>_<name>.{png,pdf}.

    PYTHONPATH=src python -m eval.final_gallery              # all
    PYTHONPATH=src python -m eval.final_gallery --only 01 07 # a subset

Forms borrowed from the world-model literature (EMERALD, IRIS, TWM, TWISTER,
Dedieu et al.): headline bars with method-family colours, ladder-of-improvements
curves, performance profiles / probability of improvement / bootstrap CIs
(Agarwal et al.), swimmer plots, Pareto (cost vs performance), heatmaps,
distributions instead of tables, radar for multi-metric ablations.

Never reports prediction accuracy. Return-derived metrics only.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics as st
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                   # noqa: E402
from matplotlib.ticker import NullFormatter, FuncFormatter        # noqa: E402
import numpy as np                                                # noqa: E402

from eval.final_report import (ARMS2, ARMS5, C, COLS, LADDER, SCOREABLE,  # noqa: E402
                               _save, _style, band, ppo_agg, ppo_curve,
                               ppo_file, ppo_steps, runs_for, steps_of)
from eval.scale_table import SIZES                               # noqa: E402
from eval.sweep_table import CROSS_WINDOW                        # noqa: E402

REPO = Path(__file__).resolve().parents[2]
ARM_LABEL = {"vector": "vector", "graph": "graph", "vecgraph": "vec+graph",
             "text": "text", "all": "all (multimodal)"}
SHORT = {"BFSServerDowntime": "BFS-SD", "ServerDowntime": "SD",
         "Exfiltration": "Exfil", "BFSExfiltration": "BFS-Exfil",
         "DFSImpact": "DFS", "BruteForce": "Brute", "Inactive": "Inactive"}
LADDER_C = ["#898781", "#2a78d6", "#eb6834", "#2e9e4f", "#8e5bd9", "#0b0b0b"]
RNG = np.random.default_rng(0)
PPO_HATCH = "////"


# --------------------------------------------------------------------------- #
# context: everything loaded once
# --------------------------------------------------------------------------- #
class Ctx:
    def __init__(self, results: Path, out: Path, p15: str, pN: str):
        self.results, self.out, self.p15, self.pN = results, out, p15, pN
        self.out.mkdir(parents=True, exist_ok=True)
        self._runs: dict = {}
        t3 = results / "FINAL" / "T3_ablation.json"
        self.t3 = json.loads(t3.read_text()) if t3.exists() else {}
        t2 = results / "FINAL" / "T2_scale.json"
        self.t2 = json.loads(t2.read_text()) if t2.exists() else {}

    def runs(self, arm: str, col: str, N: int = 15, suffix: str = "") -> list[dict]:
        """Complete runs only (>= 50k env steps): in-flight seeds are excluded."""
        key = (arm, col, N, suffix)
        if key not in self._runs:
            rr = runs_for(self.results, self.p15 if N == 15 else self.pN, arm, col, N, suffix)
            self._runs[key] = [d for d in rr if env_total(d) >= 50_000]
        return self._runs[key]

    def ladder_runs(self, prefix: str, suffix: str = "") -> list[dict]:
        key = ("ladder", prefix, suffix)
        if key not in self._runs:
            rr = runs_for(self.results, prefix, "vector", "BFSServerDowntime", 15, suffix)
            self._runs[key] = [d for d in rr if env_total(d) >= 50_000]
        return self._runs[key]


def env_total(d) -> int:
    return int(sum(q.get("env_steps", 50) for q in d.get("history", [])))


def budget_of(d) -> int:
    return env_total(d)


def cross_or_budget(d) -> tuple[float, bool]:
    """(env steps to control, crossed?) -- NEVER is right-censored at the budget."""
    s = steps_of(d)
    if isinstance(s, int):
        return float(s), True
    return float(budget_of(d)), False


def ppo_budget(p: Path | None) -> float | None:
    xs, _, _ = ppo_curve(p)
    return float(xs[-1]) if xs else None


def logfmt(x, _pos=None):
    if x <= 0:
        return ""
    e = int(round(math.log10(x)))
    return f"$10^{{{e}}}$" if abs(math.log10(x) - e) < 1e-9 else f"{x:,.0f}"


def trailing(d, w: int = CROSS_WINDOW):
    r = np.array([q["return"] for q in d["history"]], dtype=float)
    x = np.cumsum([q.get("env_steps", 50) for q in d["history"]])
    if len(r) < w:
        return x, r
    tr = np.convolve(r, np.ones(w) / w, mode="valid")
    return x[w - 1:], tr


def boot_ci(vals, fn=np.mean, n=2000, alpha=0.05):
    v = np.asarray(vals, dtype=float)
    if len(v) == 0:
        return np.nan, np.nan, np.nan
    bs = [fn(RNG.choice(v, size=len(v), replace=True)) for _ in range(n)]
    return fn(v), np.quantile(bs, alpha / 2), np.quantile(bs, 1 - alpha / 2)


def iqm(v):
    v = np.sort(np.asarray(v, dtype=float))
    k = int(len(v) * 0.25)
    return v[k:len(v) - k].mean() if len(v) - 2 * k > 0 else v.mean()


def _legend(ax, **kw):
    ax.legend(frameon=False, fontsize=8, **kw)


# --------------------------------------------------------------------------- #
# G01 teaser: headline bars (EMERALD fig. 1 form) -- efficiency + stability
# --------------------------------------------------------------------------- #
def _late_share(ctx: Ctx, col: str):
    """(PPO, vector, graph) peak 30-episode mean return, as a multiple of the control."""
    from eval.final_stability import ours_late, ppo_late
    out = {}
    c = ppo_late(ppo_file(ctx.results, 15, col)); out["PPO"] = (c["mean"] / c["ctl"]) if c else None
    for arm in ARMS2:
        c = ours_late(ctx.runs(arm, col)); out[arm] = (c["mean"] / c["ctl"]) if c else None
    return out


def _scaling_fit(ax, ctx: Ctx, mode: str, with_ppo: bool):
    for arm in ARMS2:
        X, Y = [], []
        for N in SIZES:
            for col in SCOREABLE:
                for d in ctx.runs(arm, col, N):
                    s, ok = cross_or_budget(d)
                    if ok:
                        ep = d["history"][0].get("env_steps", 50)
                        X.append(N); Y.append(s if mode == "steps" else s / ep)
        if not X:
            continue
        X, Y = np.array(X, float), np.array(Y, float)
        ax.scatter(X * (1 + 0.04 * (ARMS2.index(arm) - 0.5)), Y, s=12, color=C[arm], alpha=.5, lw=0)
        a, b = np.polyfit(np.log(X), np.log(Y), 1)
        xx = np.array([12, 120]); ax.plot(xx, np.exp(b) * xx ** a, color=C[arm], lw=2,
                                          label=f"{arm}: $\\propto N^{{{a:.2f}}}$")
    if with_ppo:
        px, py = [], []
        for N in SIZES:
            v = [ppo_steps(ppo_file(ctx.results, N, c)) for c in SCOREABLE]
            v = [x for x in v if x]
            if v: px.append(N); py.append(st.mean(v))
        if px: ax.plot(px, py, "s:", color=C["ppo"], lw=1.5, label="PPO")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xticks(SIZES); ax.set_xticklabels(SIZES)
    ax.xaxis.set_minor_formatter(NullFormatter()); ax.yaxis.set_major_formatter(FuncFormatter(logfmt))
    ax.set_xlabel("hosts N", fontsize=9)


def g01_teaser(ctx: Ctx):
    """Summary strip: (a) steps to control vs PPO, (b) scaling in steps, (c) scaling in
    episodes, (d) share of end-of-training episodes above the control vs PPO."""
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4), gridspec_kw={"width_ratios": [1.3, 1]})
    ax = axes[0]; _style(ax)
    xs = np.arange(len(SCOREABLE)); w = 0.38
    for i, col in enumerate(SCOREABLE):
        pf = ppo_file(ctx.results, 15, col)
        ps = ppo_steps(pf); pb = ppo_budget(pf); pa = ppo_agg(pf)
        om = [s for s, ok in (cross_or_budget(d) for d in ctx.runs("vector", col)) if ok]
        if ps is not None:
            ax.bar(i - w / 2, ps, w, color=C["ppo"], label="PPO (from scratch)" if i == 0 else None)
            kn = f" ({pa['crossed']}/{pa['n']})" if pa.get("crossed", 0) < pa.get("n", 0) else ""
            ax.text(i - w / 2, ps * 1.25, f"{ps / 1e6:.1f}M{kn}", ha="center", fontsize=7, color=C["ink"])
        elif pb:
            ax.bar(i - w / 2, pb, w, color="none", edgecolor=C["ppo"], hatch=PPO_HATCH, lw=1,
                   label="PPO: never within budget" if i == 0 else None)
            ax.text(i - w / 2, pb * 1.25, f">{pb / 1e6:.1f}M", ha="center", fontsize=7, color=C["ink"])
        if om:
            m = st.mean(om); sd = st.pstdev(om) if len(om) > 1 else 0
            ax.bar(i + w / 2, m, w, color=C["vector"], label="CyberWorld (vector)" if i == 0 else None)
            ax.errorbar(i + w / 2, m, yerr=sd, color=C["ink"], capsize=2, lw=1)
            ax.text(i + w / 2, m * 1.35, f"{m / 1e3:.1f}k", ha="center", fontsize=7, color=C["ink"])
            ref = ps if ps is not None else pb
            if ref:
                ax.text(i, 1.4e7 if i % 2 == 0 else 4.5e7, ("≥" if ps is None else "") + f"{ref / m:,.0f}×\nfewer",
                        ha="center", va="bottom", fontsize=7.5, color=C["ink"], fontweight="bold")
    ax.set_yscale("log"); ax.yaxis.set_major_formatter(FuncFormatter(logfmt))
    ax.set_xticks(xs); ax.set_xticklabels([SHORT[c] for c in SCOREABLE], fontsize=9)
    ax.set_ylabel("env steps to reach the control (log)", fontsize=9)
    ax.set_title("(a) sample efficiency, 15 hosts", fontsize=10, loc="left")
    ax.set_ylim(1e3, 3e8)
    ax.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3)
    ax = axes[1]; _style(ax); w = 0.26
    meths = [("PPO", C["ppo"], "PPO"), ("vector", C["vector"], "CyberWorld (vector)"),
             ("graph", C["graph"], "CyberWorld (graph)")]
    for i, col in enumerate(SCOREABLE):
        sh = _late_share(ctx, col)
        for j, (k, colr, lab) in enumerate(meths):
            v = sh.get(k)
            if v is None:
                continue
            ax.bar(i + (j - 1) * w, v, w * 0.92, color=colr, label=lab if i == 0 else None)
    ax.set_xticks(range(len(SCOREABLE))); ax.set_xticklabels([SHORT[c] for c in SCOREABLE], fontsize=9)
    ax.axhline(1.0, color=C["control"], ls="--", lw=1)
    ax.set_ylabel("peak 30-episode return / control", fontsize=8)
    ax.set_title("(b) peak defensive reward, 15 hosts", fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3)
    fig.tight_layout(); _save(fig, ctx.out / "G01_teaser.png")


# --------------------------------------------------------------------------- #
# G02 ratio bars: PPO steps / ours steps, all arms, log y (EMERALD bar form)
# --------------------------------------------------------------------------- #
def g02_ratio_bars(ctx: Ctx):
    fig, ax = plt.subplots(figsize=(8, 3.4)); _style(ax)
    n = len(ARMS5); w = 0.8 / n
    for j, arm in enumerate(ARMS5):
        for i, col in enumerate(SCOREABLE):
            pf = ppo_file(ctx.results, 15, col)
            ref = ppo_steps(pf); lower = ref is None
            if lower:
                ref = ppo_budget(pf)
            rr = ctx.runs(arm, col)
            v = [s for s, ok in (cross_or_budget(d) for d in rr) if ok]
            if not rr or not ref:
                continue
            x = i - 0.4 + w * (j + 0.5)
            if v:
                r = ref / st.mean(v)
                ax.bar(x, r, w * 0.92, color=C[arm], label=ARM_LABEL[arm] if i == 0 else None,
                       hatch=PPO_HATCH if lower else None, edgecolor="white", lw=0.5)
                tag = f"{r:,.0f}×" + ("+" if lower else "")
                if len(v) < len(rr):
                    tag += f" ({len(v)}/{len(rr)})"
                ax.text(x, r * 1.15, tag, ha="center", fontsize=6, rotation=90, color=C["ink"])
            else:
                ax.text(x, 1.2, "never", ha="center", fontsize=6, rotation=90, color=C["ink2"])
    ax.axhline(1, color=C["control"], ls="--", lw=1)
    ax.set_yscale("log"); ax.set_ylim(0.8, 3e4); ax.yaxis.set_major_formatter(FuncFormatter(logfmt))
    ax.set_xticks(range(len(SCOREABLE))); ax.set_xticklabels([SHORT[c] for c in SCOREABLE])
    ax.set_ylabel("PPO env steps / ours (log)", fontsize=9)
    ax.set_title("Sample-efficiency gain over PPO by representation (hatched: PPO never crossed, "
                 "ratio is a lower bound)", fontsize=9, loc="left")
    from matplotlib.patches import Patch
    ax.legend([Patch(color=C[a]) for a in ARMS5], [ARM_LABEL[a] for a in ARMS5], frameon=False,
              fontsize=8, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout(); _save(fig, ctx.out / "G02_ratio_bars.png")


# --------------------------------------------------------------------------- #
# G03 performance profile: fraction of runs that reach the control by step x
# --------------------------------------------------------------------------- #
def g03_performance_profile(ctx: Ctx):
    fig, ax = plt.subplots(figsize=(6, 3.6)); _style(ax)
    grid = np.logspace(3, 6.7, 300)
    for arm in ARMS5:
        pts = []
        for col in SCOREABLE:
            pts += [cross_or_budget(d) for d in ctx.runs(arm, col)]
        if not pts:
            continue
        y = [np.mean([ok and s <= g for s, ok in pts]) for g in grid]
        ax.plot(grid, y, color=C[arm], lw=2, label=f"{ARM_LABEL[arm]} (n={len(pts)})")
    pts = []
    for col in SCOREABLE:
        pf = ppo_file(ctx.results, 15, col)
        s = ppo_steps(pf)
        pts.append((s, True) if s else (ppo_budget(pf) or 3.2e6, False))
    y = [np.mean([ok and s <= g for s, ok in pts]) for g in grid]
    ax.plot(grid, y, color=C["ppo"], lw=2, ls=":", label=f"PPO (n={len(pts)})")
    ax.axvline(52_500, color=C["control"], ls="--", lw=1)
    ax.text(52_500 * 1.1, 0.03, "our budget\n52.5k steps", fontsize=7, color=C["ink2"])
    ax.set_xscale("log"); ax.xaxis.set_major_formatter(FuncFormatter(logfmt))
    ax.set_xlabel("env steps τ", fontsize=9); ax.set_ylabel("fraction of runs that reach the control by τ", fontsize=9)
    ax.set_ylim(0, 1.02)
    ax.set_title("Performance profile over the 4 scoreable attackers × seeds (15 hosts)", fontsize=9, loc="left")
    _legend(ax, loc="lower right")
    fig.tight_layout(); _save(fig, ctx.out / "G03_performance_profile.png")


# --------------------------------------------------------------------------- #
# G04 aggregate metrics with bootstrap CIs (IRIS / TWM fig. form)
# --------------------------------------------------------------------------- #
def g04_aggregate_ci(ctx: Ctx):
    fig, axes = plt.subplots(1, 3, figsize=(10, 2.8), sharey=True)
    arms = list(ARMS5)
    for k, (name, fn) in enumerate([("median", np.median), ("IQM", iqm), ("mean", np.mean)]):
        ax = axes[k]; _style(ax)
        for j, arm in enumerate(arms):
            v = []
            for col in SCOREABLE:
                v += [math.log10(s) for s, _ in (cross_or_budget(d) for d in ctx.runs(arm, col))]
            if not v:
                continue
            m, lo, hi = boot_ci(v, fn)
            ax.plot([10 ** lo, 10 ** hi], [j, j], color=C[arm], lw=6, alpha=.35, solid_capstyle="butt")
            ax.plot([10 ** m], [j], "|", color=C[arm], ms=14, mew=2)
        ax.set_xscale("log"); ax.set_xlim(3e3, 8e4)
        ax.set_xticks([5e3, 1e4, 2e4, 5e4]); ax.set_xticklabels(["5k", "10k", "20k", "50k"])
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_title(f"{name} env steps to control", fontsize=9)
        ax.set_yticks(range(len(arms))); ax.set_yticklabels([ARM_LABEL[a] for a in arms], fontsize=8)
        ax.invert_yaxis(); ax.axvline(52_500, color=C["control"], ls="--", lw=1)
    fig.suptitle("Aggregate steps-to-control with 95% stratified bootstrap CIs "
                 "(runs that never crossed are censored at the 52.5k budget)", fontsize=9, x=0.02, ha="left")
    fig.tight_layout(); _save(fig, ctx.out / "G04_aggregate_ci.png")


# --------------------------------------------------------------------------- #
# G05 probability of improvement vs the vector arm (Agarwal et al.)
# --------------------------------------------------------------------------- #
def g05_prob_improvement(ctx: Ctx):
    fig, ax = plt.subplots(figsize=(6, 2.8)); _style(ax)
    base = {col: [cross_or_budget(d)[0] for d in ctx.runs("vector", col)] for col in SCOREABLE}
    others = [a for a in ARMS5 if a != "vector"]
    for j, arm in enumerate(others):
        wins = []
        for col in SCOREABLE:
            for s, _ in (cross_or_budget(d) for d in ctx.runs(arm, col)):
                for b in base[col]:
                    wins.append(1.0 if s < b else 0.5 if s == b else 0.0)
        if not wins:
            continue
        m, lo, hi = boot_ci(wins)
        ax.plot([lo, hi], [j, j], color=C[arm], lw=6, alpha=.35, solid_capstyle="butt")
        ax.plot([m], [j], "|", color=C[arm], ms=14, mew=2)
        ax.text(1.02, j, f"{m:.2f} (n={len(wins)})", va="center", fontsize=7, color=C["ink2"])
    ax.axvline(0.5, color=C["control"], ls="--", lw=1)
    ax.set_xlim(0, 1); ax.set_yticks(range(len(others))); ax.set_yticklabels([ARM_LABEL[a] for a in others], fontsize=8)
    ax.invert_yaxis(); ax.set_xlabel("P(arm exceeds the control before vector)", fontsize=9)
    ax.set_title("P(improvement) vs the vector arm, pairs matched by attacker", fontsize=9, loc="left")
    fig.tight_layout(); _save(fig, ctx.out / "G05_prob_improvement.png")


# --------------------------------------------------------------------------- #
# G06 heatmaps: arms × attackers (N=15) and N × attackers (vector / graph)
# --------------------------------------------------------------------------- #
def _heat(ax, M, K, rows, cols, title):
    cmap = plt.get_cmap("Blues")
    vals = np.array([[np.nan if v is None else math.log10(v) for v in r] for r in M])
    finite = vals[np.isfinite(vals)]
    lo, hi = (finite.min(), finite.max()) if finite.size else (3, 5)
    for i in range(len(rows)):
        for j in range(len(cols)):
            v = vals[i, j]; k = K[i][j]
            if np.isnan(v):
                ax.add_patch(plt.Rectangle((j, i), 1, 1, color="#eeede8"))
                ax.text(j + .5, i + .5, "never" if k else "–", ha="center", va="center", fontsize=7, color=C["ink2"])
            else:
                t = (v - lo) / max(hi - lo, 1e-9)
                ax.add_patch(plt.Rectangle((j, i), 1, 1, color=cmap(0.15 + 0.75 * (1 - t))))
                ax.text(j + .5, i + .5, f"{10 ** v / 1e3:.1f}k\n{k}", ha="center", va="center", fontsize=7,
                        color="white" if t < 0.45 else C["ink"])
    ax.set_xlim(0, len(cols)); ax.set_ylim(len(rows), 0)
    ax.set_xticks(np.arange(len(cols)) + .5); ax.set_xticklabels(cols, fontsize=8)
    ax.set_yticks(np.arange(len(rows)) + .5); ax.set_yticklabels(rows, fontsize=8)
    ax.set_title(title, fontsize=9, loc="left"); ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)


def g06_heatmaps(ctx: Ctx):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), gridspec_kw={"width_ratios": [1, 1.6]})
    M, K = [], []
    for arm in ARMS5:
        r, k = [], []
        for col in SCOREABLE:
            rr = ctx.runs(arm, col)
            v = [s for s, ok in (cross_or_budget(d) for d in rr) if ok]
            r.append(st.mean(v) if v else None); k.append(f"{len(v)}/{len(rr)}" if rr else "")
        M.append(r); K.append(k)
    _heat(axes[0], M, K, [ARM_LABEL[a] for a in ARMS5], [SHORT[c] for c in SCOREABLE],
          "env steps to control (darker = fewer), 15 hosts")
    M, K, rows = [], [], []
    for arm in ARMS2:
        for N in SIZES:
            r, k = [], []
            for col in SCOREABLE:
                rr = ctx.runs(arm, col, N)
                v = [s for s, ok in (cross_or_budget(d) for d in rr) if ok]
                r.append(st.mean(v) if v else None); k.append(f"{len(v)}/{len(rr)}" if rr else "")
            M.append(r); K.append(k); rows.append(f"{arm} N={N}")
    _heat(axes[1], M, K, rows, [SHORT[c] for c in SCOREABLE], "scaling: env steps to control by N")
    fig.tight_layout(); _save(fig, ctx.out / "G06_heatmaps.png")


# --------------------------------------------------------------------------- #
# G07 ladder of improvements (Dedieu et al. fig. 4 form)
# --------------------------------------------------------------------------- #
def g07_ladder(ctx: Ctx):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    for k, (suffix, title) in enumerate([("", "1,050 episodes"), ("_i5000", "5,000 episodes")]):
        ax = axes[k]; _style(ax); ctl = None
        for j, (arm, lab) in enumerate(LADDER):
            rr = ctx.ladder_runs(arm.split("_")[0], suffix)
            if not rr:
                continue
            curves = [trailing(d, 50) for d in rr]
            n = min(len(c[1]) for c in curves)
            x = curves[0][0][:n]; m = np.mean([c[1][:n] for c in curves], axis=0)
            ax.plot(x, m, color=LADDER_C[j], lw=2.0 if arm == "ez_vector" else 1.2,
                    label=f"{lab} (n={len(rr)})", zorder=3 if arm == "ez_vector" else 2)
            ctl = ctl or rr[0].get("control_return")
        if ctl:
            ax.axhline(ctl, color=C["control"], ls="--", lw=1, label="control")
        ax.set_yscale("symlog", linthresh=100, linscale=0.5)
        ax.set_xlabel("env steps", fontsize=9); ax.set_ylabel("trailing-50 return, seed mean (symlog)", fontsize=9)
        ax.set_title(f"Ladder of improvements, vector × BFS-SD, {title}", fontsize=9, loc="left")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=8, ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.1, 1, 1)); _save(fig, ctx.out / "G07_ladder.png")


# --------------------------------------------------------------------------- #
# G08 radar of the ablation metrics (normalised, higher = better)
# --------------------------------------------------------------------------- #
def g08_radar(ctx: Ctx):
    metrics = [("cross_steps", "fast crossing", -1), ("post_median", "post median", 1),
               ("post_sd", "low post sd", -1), ("pct_above", "% above control", 1),
               ("late_sd", "low late sd", -1), ("cliff", "few limit penalties", -1)]
    rungs = [(a, l) for a, l in LADDER if f"{a}_i5000" in ctx.t3]
    vals = {a: [st.mean([r[m] for r in ctx.t3[f"{a}_i5000"] if r.get(m) is not None]) for m, _, _ in metrics]
            for a, _ in rungs}
    arr = np.array([vals[a] for a, _ in rungs], dtype=float)
    norm = np.zeros_like(arr)
    for j, (_, _, sgn) in enumerate(metrics):
        col = arr[:, j] * sgn
        norm[:, j] = (col - col.min()) / max(col.max() - col.min(), 1e-9)
    ang = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist(); ang += ang[:1]
    fig = plt.figure(figsize=(5.2, 4.6)); ax = plt.subplot(111, polar=True)
    for i, (a, lab) in enumerate(rungs):
        v = norm[i].tolist() + norm[i][:1].tolist()
        colr = LADDER_C[[x for x, _ in LADDER].index(a)]
        ax.plot(ang, v, color=colr, lw=2 if a == "ez_vector" else 1.2, label=lab)
        ax.fill(ang, v, color=colr, alpha=.08)
    ax.set_xticks(ang[:-1]); ax.set_xticklabels([l for _, l, _ in metrics], fontsize=8)
    ax.set_yticks([0.5, 1.0]); ax.set_yticklabels(["", "best"], fontsize=7); ax.set_ylim(0, 1.05)
    ax.set_title("Ablation at 5,000 episodes\n(six metrics, min–max normalised per axis)", fontsize=9, pad=18)
    ax.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=3)
    fig.tight_layout(); _save(fig, ctx.out / "G08_radar.png")


# --------------------------------------------------------------------------- #
# G09 swimmer plot: every (arm, attacker, seed) run, time to cross
# --------------------------------------------------------------------------- #
def g09_swimmer(ctx: Ctx):
    rows = []
    for col in SCOREABLE:
        for arm in ARMS5:
            for d in ctx.runs(arm, col):
                s, ok = cross_or_budget(d); rows.append((col, arm, s, ok))
        pf = ppo_file(ctx.results, 15, col); s = ppo_steps(pf)
        rows.append((col, "ppo", float(s) if s else (ppo_budget(pf) or 3.2e6), bool(s)))
    fig, ax = plt.subplots(figsize=(7, 0.16 * len(rows) + 1.2)); _style(ax)
    y = 0; ticks, labels = [], []
    for col in SCOREABLE:
        grp = [r for r in rows if r[0] == col]
        y0 = y
        for _, arm, s, ok in grp:
            colr = C[arm]
            ax.plot([1e3, s], [y, y], color=colr, lw=1.2, alpha=.7)
            ax.plot([s], [y], "o" if ok else "o", color=colr if ok else "white",
                    mec=colr, ms=4, mew=1.2)
            y += 1
        ticks.append((y0 + y - 1) / 2); labels.append(SHORT[col]); y += 1
    ax.set_xscale("log"); ax.xaxis.set_major_formatter(FuncFormatter(logfmt))
    ax.set_yticks(ticks); ax.set_yticklabels(labels, fontsize=8); ax.invert_yaxis()
    ax.axvline(52_500, color=C["control"], ls="--", lw=1)
    ax.set_xlabel("env steps to reach the control (open marker = never, censored at budget)", fontsize=8)
    from matplotlib.lines import Line2D
    ax.legend([Line2D([0], [0], color=C[a], lw=2) for a in ARMS5 + ["ppo"]],
              [ARM_LABEL.get(a, "PPO") for a in ARMS5 + ["ppo"]], frameon=False, fontsize=7,
              loc="lower right", ncol=2)
    ax.set_title("Every run at 15 hosts: seeds are individual rows", fontsize=9, loc="left")
    fig.tight_layout(); _save(fig, ctx.out / "G09_swimmer.png")


# --------------------------------------------------------------------------- #
# G10 scaling with power-law fits + episodes-to-control view
# --------------------------------------------------------------------------- #
def g10_scaling_fits(ctx: Ctx):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for k, (ax, mode) in enumerate(zip(axes, ["steps", "episodes"])):
        _style(ax)
        for arm in ARMS2:
            X, Y = [], []
            for N in SIZES:
                for col in SCOREABLE:
                    for d in ctx.runs(arm, col, N):
                        s, ok = cross_or_budget(d)
                        if ok:
                            ep = d["history"][0].get("env_steps", 50)
                            X.append(N); Y.append(s if mode == "steps" else s / ep)
            if not X:
                continue
            X, Y = np.array(X, float), np.array(Y, float)
            ax.scatter(X * (1 + 0.04 * (ARMS2.index(arm) - 0.5)), Y, s=14, color=C[arm], alpha=.55, lw=0)
            a, b = np.polyfit(np.log(X), np.log(Y), 1)
            xx = np.array([12, 120]); ax.plot(xx, np.exp(b) * xx ** a, color=C[arm], lw=2,
                                              label=f"{arm}: $\\propto N^{{{a:.2f}}}$")
        if mode == "steps":
            px, py = [], []
            for N in SIZES:
                v = [ppo_steps(ppo_file(ctx.results, N, c)) for c in SCOREABLE]
                v = [x for x in v if x]
                if v: px.append(N); py.append(st.mean(v))
            if px: ax.plot(px, py, "s:", color=C["ppo"], lw=1.5, label="PPO (mean of crossed cells)")
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xticks(SIZES); ax.set_xticklabels(SIZES)
        ax.xaxis.set_minor_formatter(NullFormatter()); ax.yaxis.set_major_formatter(FuncFormatter(logfmt))
        ax.set_xlabel("hosts N", fontsize=9)
        ax.set_ylabel("env steps to control" if mode == "steps" else "episodes to control", fontsize=9)
        ax.set_title("(a) power-law fit over crossed runs" if k == 0 else
                     "(b) in episodes (episode length grows with N)", fontsize=9, loc="left")
    for ax in axes:
        h, l = ax.get_legend_handles_labels()
        ax.legend(h, l, frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3)
    fig.tight_layout(); _save(fig, ctx.out / "G10_scaling_fits.png")


# --------------------------------------------------------------------------- #
# G11 Pareto: GPU-hours per cell vs env steps to control (EMERALD FPS-vs-score)
# --------------------------------------------------------------------------- #
def g11_pareto(ctx: Ctx):
    fig, ax = plt.subplots(figsize=(6, 3.8)); _style(ax)
    for arm in ARMS5:
        for N in ([15] if arm not in ARMS2 else SIZES):
            cost, steps, ncross, ntot = [], [], 0, 0
            for col in SCOREABLE:
                for d in ctx.runs(arm, col, N):
                    if d.get("total_seconds"):
                        cost.append(d["total_seconds"] / 3600)
                    s, ok = cross_or_budget(d); ntot += 1
                    if ok: steps.append(s); ncross += 1
            if not cost or not steps:
                continue
            x, y = st.mean(cost), st.mean(steps)
            ax.scatter(x, y, s=40 + 30 * SIZES.index(N), color=C[arm], edgecolor="white", lw=1, zorder=3)
            place = {("vector", 15): (6, 5, "left"), ("vector", 25): (6, -9, "left"),
                     ("vector", 50): (6, 5, "left"), ("vector", 100): (6, 5, "left"),
                     ("graph", 15): (-6, 5, "right"), ("graph", 25): (6, -9, "left"),
                     ("graph", 50): (-6, -9, "right"), ("graph", 100): (6, 5, "left"),
                     ("vecgraph", 15): (6, 5, "left"), ("text", 15): (-6, 5, "right"),
                     ("all", 15): (-6, -9, "right")}
            dx, dy, ha = place.get((arm, N), (6, 5, "left"))
            ax.annotate(f"{ARM_LABEL[arm]}" + (f" N={N}" if N != 15 else "") + f"  {ncross}/{ntot}",
                        (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=7, color=C["ink"], ha=ha)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.yaxis.set_major_formatter(FuncFormatter(logfmt))
    ax.set_xlabel("wall-clock GPU-hours per cell (log)", fontsize=9)
    ax.set_ylabel("env steps to control, mean of crossed runs (log)", fontsize=9)
    ax.set_title("Cost vs sample efficiency (lower-left is better; marker size = N)", fontsize=9, loc="left")
    fig.tight_layout(); _save(fig, ctx.out / "G11_pareto.png")


# --------------------------------------------------------------------------- #
# G12 distributions instead of a table: late-run returns per ladder rung
# --------------------------------------------------------------------------- #
def g12_late_return_violins(ctx: Ctx):
    fig, ax = plt.subplots(figsize=(7, 3.4)); _style(ax)
    data, labels, colors = [], [], []
    for j, (arm, lab) in enumerate(LADDER):
        rr = ctx.ladder_runs(arm.split("_")[0], "_i5000")
        if not rr:
            continue
        v = np.concatenate([trailing(d)[1][-200:] for d in rr])
        data.append(v); labels.append(f"{lab}\n(n={len(rr)})"); colors.append(LADDER_C[j])
    parts = ax.violinplot(data, positions=range(len(data)), showmedians=True, showextrema=False, widths=0.8)
    for body, c in zip(parts["bodies"], colors):
        body.set_facecolor(c); body.set_alpha(.45); body.set_edgecolor(c)
    parts["cmedians"].set_color(C["ink"])
    ctl = next((d.get("control_return") for d in ctx.ladder_runs("ez", "_i5000")), 986.7)
    ax.axhline(ctl, color=C["control"], ls="--", lw=1, label="control")
    ax.set_yscale("symlog", linthresh=500, linscale=0.6)
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, fontsize=7)
    ax.set_ylabel("trailing-10 return, last 200 of 5,000 episodes (symlog)", fontsize=8)
    ax.set_title("Post-training return distribution per ablation rung, seeds pooled", fontsize=9, loc="left")
    _legend(ax, loc="lower left")
    fig.tight_layout(); _save(fig, ctx.out / "G12_late_return_violins.png")


# --------------------------------------------------------------------------- #
# G13 rank bump chart: which representation wins where
# --------------------------------------------------------------------------- #
def g13_bump(ctx: Ctx):
    fig, ax = plt.subplots(figsize=(6.5, 3.2)); _style(ax)
    ranks = {a: [] for a in ARMS5}
    for col in SCOREABLE:
        sc = {}
        for arm in ARMS5:
            rr = ctx.runs(arm, col)
            v = [s for s, ok in (cross_or_budget(d) for d in rr) if ok]
            sc[arm] = (st.mean(v) if v else float("inf"), -len(v))
        order = sorted(ARMS5, key=lambda a: sc[a])
        for r, a in enumerate(order):
            ranks[a].append(r + 1)
    for arm in ARMS5:
        ax.plot(range(len(SCOREABLE)), ranks[arm], "-o", color=C[arm], lw=2, ms=7, mec="white", mew=1)
        ax.text(len(SCOREABLE) - 0.85, ranks[arm][-1], ARM_LABEL[arm], fontsize=8, va="center", color=C["ink"])
    ax.set_xticks(range(len(SCOREABLE))); ax.set_xticklabels([SHORT[c] for c in SCOREABLE])
    ax.set_yticks(range(1, len(ARMS5) + 1)); ax.invert_yaxis(); ax.set_ylabel("rank by mean steps to control")
    ax.set_xlim(-0.3, len(SCOREABLE) - 0.3)
    ax.set_title("Rank of each representation per attacker (ties broken by seeds crossed)", fontsize=9, loc="left")
    fig.tight_layout(); _save(fig, ctx.out / "G13_bump.png")


# --------------------------------------------------------------------------- #
# G14 cliff diagnostic scatter: imagined vs real return per episode
# --------------------------------------------------------------------------- #
def g14_cliff_scatter(ctx: Ctx):
    pairs = [("e30n", "return norm. only"), ("e30g", "+ balanced reward loss"), ("ez", "full training config.")]
    fig, axes = plt.subplots(1, len(pairs), figsize=(3.4 * len(pairs), 3.4), sharey=True)
    for ax, (pfx, lab) in zip(axes, pairs):
        _style(ax)
        rr = ctx.ladder_runs(pfx, "_i5000") or ctx.ladder_runs(pfx)
        real, imag, cliff = [], [], []
        for d in rr:
            for q in d["history"]:
                if q.get("prefill") or "ac_return" not in q:
                    continue
                real.append(q["return"]); imag.append(q["ac_return"])
                cliff.append(q.get("decoy_limit_exceeded", 0) > 0)
        real, imag, cliff = np.array(real), np.array(imag), np.array(cliff)
        ax.scatter(real[~cliff], imag[~cliff], s=4, color=C["axis"], alpha=.4, lw=0, label="episode")
        ax.scatter(real[cliff], imag[cliff], s=6, color=C["graph"], alpha=.6, lw=0, label="decoy-limit penalty (−5,000)")
        lim = [-2e4, 2e4]; ax.plot(lim, lim, color=C["control"], ls="--", lw=1)
        ax.set_xscale("symlog", linthresh=100); ax.set_yscale("symlog", linthresh=100)
        ax.set_xlim(lim); ax.set_ylim(-2e3, 2e4)
        ax.set_xlabel("real episode return", fontsize=8)
        ax.set_title(f"{lab} (n={len(rr)})", fontsize=9, loc="left")
        rho = np.corrcoef(np.sign(real) * np.log1p(np.abs(real)), np.sign(imag) * np.log1p(np.abs(imag)))[0, 1]
        ax.text(0.03, 0.93, f"ρ = {rho:.2f}", transform=ax.transAxes, fontsize=8, color=C["ink"])
    axes[0].set_ylabel("imagined return (actor's λ-return)", fontsize=8); _legend(axes[0], loc="lower right")
    fig.suptitle("Does imagination see the −5,000 decoy-limit penalty? Real vs imagined return, vector × BFS-SD",
                 fontsize=9, x=0.02, ha="left")
    fig.tight_layout(); _save(fig, ctx.out / "G14_cliff_scatter.png")


# --------------------------------------------------------------------------- #
# G15 success-rate bars: seeds that reach the control within budget
# --------------------------------------------------------------------------- #
def g15_success_bars(ctx: Ctx):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), gridspec_kw={"width_ratios": [1, 1.3]})
    ax = axes[0]; _style(ax); n = len(ARMS5); w = 0.8 / n
    for j, arm in enumerate(ARMS5):
        for i, col in enumerate(SCOREABLE):
            rr = ctx.runs(arm, col)
            if not rr:
                continue
            f = np.mean([ok for _, ok in (cross_or_budget(d) for d in rr)])
            ax.bar(i - 0.4 + w * (j + 0.5), f, w * 0.92, color=C[arm], label=ARM_LABEL[arm] if i == 0 else None)
            ax.text(i - 0.4 + w * (j + 0.5), f + 0.02, f"{len(rr)}", ha="center", fontsize=6, color=C["ink2"])
    ax.set_ylim(0, 1.08); ax.set_xticks(range(len(SCOREABLE))); ax.set_xticklabels([SHORT[c] for c in SCOREABLE])
    ax.set_ylabel("fraction of seeds that reach the control", fontsize=8)
    ax.set_title("(a) 15 hosts, by representation (n above bar)", fontsize=9, loc="left")
    _legend(ax, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.14))
    ax = axes[1]; _style(ax); groups = [(a, N) for a in ARMS2 for N in SIZES]; w = 0.8 / len(groups)
    for j, (arm, N) in enumerate(groups):
        for i, col in enumerate(SCOREABLE):
            rr = ctx.runs(arm, col, N)
            if not rr:
                continue
            f = np.mean([ok for _, ok in (cross_or_budget(d) for d in rr)])
            alpha = 0.35 + 0.65 * (SIZES.index(N) / (len(SIZES) - 1))
            ax.bar(i - 0.4 + w * (j + 0.5), f, w * 0.92, color=C[arm], alpha=alpha,
                   label=f"{arm} N={N}" if i == 0 else None)
    ax.set_ylim(0, 1.08); ax.set_xticks(range(len(SCOREABLE))); ax.set_xticklabels([SHORT[c] for c in SCOREABLE])
    ax.set_title("(b) scaling: darker = larger N", fontsize=9, loc="left")
    _legend(ax, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.14))
    fig.tight_layout(); _save(fig, ctx.out / "G15_success_bars.png")


# --------------------------------------------------------------------------- #
# G16 cumulative cliff hits over training: bar vs balanced vs recipe
# --------------------------------------------------------------------------- #
def g16_cumulative_cliff(ctx: Ctx):
    fig, ax = plt.subplots(figsize=(6, 3.4)); _style(ax)
    for j, (arm, lab) in enumerate(LADDER):
        rr = ctx.ladder_runs(arm.split("_")[0], "_i5000")
        if not rr:
            continue
        curves = []
        for d in rr:
            h = d["history"]
            x = np.cumsum([q.get("env_steps", 50) for q in h])
            y = np.cumsum([q.get("decoy_limit_exceeded", 0) for q in h])
            ax.plot(x, y, color=LADDER_C[j], lw=0.6, alpha=.35)
            curves.append((x, y))
        n = min(len(c[1]) for c in curves)
        ax.plot(curves[0][0][:n], np.mean([c[1][:n] for c in curves], axis=0), color=LADDER_C[j],
                lw=2 if arm == "ez_vector" else 1.4, label=f"{lab} (n={len(rr)})")
    ax.set_xlabel("env steps", fontsize=9); ax.set_ylabel("cumulative −5,000 decoy-limit penalties", fontsize=9)
    ax.set_title("Cumulative decoy-limit penalties (thin: seeds, thick: mean)", fontsize=9, loc="left")
    _legend(ax, loc="upper left")
    fig.tight_layout(); _save(fig, ctx.out / "G16_cumulative_cliff.png")


# --------------------------------------------------------------------------- #
# G17 text/all vs numeric: crossing step with a cost axis (dumbbell)
# --------------------------------------------------------------------------- #
def g17_dumbbell(ctx: Ctx):
    fig, ax = plt.subplots(figsize=(6.5, 3)); _style(ax)
    for i, col in enumerate(SCOREABLE):
        pts = []
        for arm in ARMS5:
            rr = ctx.runs(arm, col)
            v = [s for s, ok in (cross_or_budget(d) for d in rr) if ok]
            if rr:
                pts.append((arm, st.mean(v) if v else None, len(v), len(rr)))
        xs = [p[1] for p in pts if p[1]]
        if len(xs) > 1:
            ax.plot([min(xs), max(xs)], [i, i], color=C["axis"], lw=2, zorder=1)
        for arm, m, k, n in pts:
            if m is None:
                ax.plot([60_000], [i], "x", color=C[arm], ms=7, mew=1.5, zorder=2)
            else:
                ax.plot([m], [i], "o", color=C[arm], ms=9, mec="white", mew=1, zorder=3,
                        label=ARM_LABEL[arm] if i == 0 else None)
                if k < n:
                    ax.text(m, i + 0.28, f"{k}/{n}", ha="center", fontsize=6, color=C["ink2"])
    ax.axvline(52_500, color=C["control"], ls="--", lw=1)
    ax.text(52_500, 1.0, "budget", fontsize=7, color=C["ink2"], ha="center", va="top", transform=ax.get_xaxis_transform())
    ax.set_xscale("log"); ax.set_xlim(3e3, 8e4); ax.set_xticks([5e3, 1e4, 2e4, 5e4])
    ax.set_xticklabels(["5k", "10k", "20k", "50k"]); ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_yticks(range(len(SCOREABLE))); ax.set_yticklabels([SHORT[c] for c in SCOREABLE], fontsize=8); ax.invert_yaxis()
    ax.set_xlabel("env steps to reach the control (× = never within budget)", fontsize=8)
    ax.set_title("Spread between representations per attacker (dumbbell)", fontsize=9, loc="left")
    _legend(ax, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.22))
    fig.tight_layout(); _save(fig, ctx.out / "G17_dumbbell.png")


# --------------------------------------------------------------------------- #
# G19 representation: heatmap (top) + end-of-training return distributions (bottom)
# --------------------------------------------------------------------------- #
def g19_representation(ctx: Ctx):
    from eval.final_stability import ours_late, ppo_late
    fig = plt.figure(figsize=(12, 6.0))
    gs = fig.add_gridspec(2, 4, height_ratios=[0.8, 1.2], hspace=0.45, wspace=0.12,
                          left=0.09, right=0.98, top=0.95, bottom=0.14)
    ax = fig.add_subplot(gs[0, :])
    M, K = [], []
    for arm in ARMS5:
        r, k = [], []
        for col in SCOREABLE:
            rr = ctx.runs(arm, col)
            v = [s for s, ok in (cross_or_budget(d) for d in rr) if ok]
            r.append(st.mean(v) if v else None); k.append(f"{len(v)}/{len(rr)}" if rr else "")
        M.append(r); K.append(k)
    _heat(ax, M, K, [ARM_LABEL[a] for a in ARMS5], [SHORT[c] for c in SCOREABLE],
          "(a) env steps to reach the control, 15 hosts (darker = fewer; k/n = seeds crossed)")
    rows = ["PPO"] + ARMS5
    axes = [fig.add_subplot(gs[1, j]) for j in range(len(SCOREABLE))]
    for j, (ax, col) in enumerate(zip(axes, SCOREABLE)):
        _style(ax)
        data, colors, labels = [], [], []
        for r in rows:
            c = ppo_late(ppo_file(ctx.results, 15, col)) if r == "PPO" else ours_late(ctx.runs(r, col))
            if not c:
                continue
            data.append(c["returns"]); colors.append(C["ppo"] if r == "PPO" else C[r])
            labels.append("PPO" if r == "PPO" else ARM_LABEL[r].replace(" (multimodal)", ""))
        parts = ax.violinplot(data, positions=range(len(data)), showmedians=True, showextrema=False, widths=0.85)
        for body, cc in zip(parts["bodies"], colors):
            body.set_facecolor(cc); body.set_alpha(.5); body.set_edgecolor(cc)
        parts["cmedians"].set_color(C["ink"])
        ctl = next((d.get("control_return") for d in ctx.runs("vector", col)), None)
        if ctl:
            ax.axhline(ctl, color=C["control"], ls="--", lw=1, label="control")
        ax.set_yscale("symlog", linthresh=500, linscale=0.6); ax.set_ylim(-1.2e5, 5e3)
        ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, fontsize=7, rotation=30, ha="right")
        ax.text(0.03, 0.97, SHORT[col], transform=ax.transAxes, fontsize=9, ha="left", va="top")
        if j > 0:
            ax.set_yticklabels([])
    axes[0].set_ylabel("episode return (symlog)", fontsize=8)
    _legend(axes[0], loc="lower left")
    fig.text(0.09, 0.535, "(b) end-of-training episode return per method (bar = median; dashed = control)",
             fontsize=9, ha="left", va="bottom")
    _save(fig, ctx.out / "G19_representation.png")


# --------------------------------------------------------------------------- #
# G20 scale evidence: steps-to-control vs N per attacker + return curves attackers x N
# --------------------------------------------------------------------------- #
def g20_scale_evidence(ctx: Ctx):
    from eval.final_report import _draw_cell, agg_cell
    nA, nN = len(SCOREABLE), len(SIZES)
    fig = plt.figure(figsize=(12.5, 2.5 * (nA + 1)))
    gs = fig.add_gridspec(nA + 1, nN, height_ratios=[1.15] + [1] * nA, hspace=0.45, wspace=0.28,
                          left=0.07, right=0.99, top=0.95, bottom=0.05)
    fig.text(0.07, 0.965, "(a) env steps to reach the control vs hosts, per attacker", fontsize=9, ha="left")
    for j, col in enumerate(SCOREABLE):
        ax = fig.add_subplot(gs[0, j]); _style(ax); ymax = 1
        for arm in ARMS2:
            xs, ms, sds = [], [], []
            for N in SIZES:
                c = agg_cell(ctx.runs(arm, col, N))
                if c.get("mean"):
                    xs.append(N); ms.append(c["mean"]); sds.append(c["sd"] or 0.0)
            if xs:
                ax.errorbar(xs, ms, yerr=sds, fmt="-o", color=C[arm], lw=2, ms=5, capsize=3, label=f"ours: {arm}")
                ymax = max(ymax, max(m + s for m, s in zip(ms, sds)))
        px, py = [], []
        for N in SIZES:
            s = ppo_steps(ppo_file(ctx.results, N, col))
            if isinstance(s, int): px.append(N); py.append(s)
        if px:
            ax.plot(px, py, "-s", color=C["ppo"], lw=2, ms=5, label="PPO"); ymax = max(ymax, max(py))
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xticks(SIZES); ax.set_xticklabels(SIZES)
        ax.xaxis.set_minor_formatter(NullFormatter()); ax.yaxis.set_major_formatter(FuncFormatter(logfmt))
        ax.set_ylim(top=ymax * 4); ax.set_xlabel("hosts", fontsize=8)
        ax.set_title(SHORT[col], fontsize=9, loc="left")
        if j == 0:
            ax.set_ylabel("env steps (log)", fontsize=8); _legend(ax, loc="upper left")
    for i, col in enumerate(SCOREABLE):
        for j, N in enumerate(SIZES):
            ax = fig.add_subplot(gs[i + 1, j])
            _draw_cell(ax, ctx.runs("vector", col, N), ppo_file(ctx.results, N, col), "vector", C["vector"], ctl_label=(i == 0 and j == 0))
            _draw_cell(ax, ctx.runs("graph", col, N), None, "graph", C["graph"], ctl_label=False)
            if i == 0:
                ax.set_title(("(b) return vs env steps, " if j == 0 else "") + f"N = {N}", fontsize=9, loc="left")
            if j == 0:
                ax.set_ylabel(f"{SHORT[col]}\nreturn (symlog)", fontsize=8)
            if i == nA - 1:
                ax.set_xlabel("env steps (log)", fontsize=8)
            if i == 0 and j == 0:
                ax.legend(frameon=False, fontsize=6, loc="lower right")
    _save(fig, ctx.out / "G20_scale_evidence.png")


# --------------------------------------------------------------------------- #
# G21 scaling summary: one row -- steps vs N, episodes vs N, GPU memory, train s/step
# --------------------------------------------------------------------------- #
def g21_scaling_summary(ctx: Ctx):
    from eval.scale_table import run_facts
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.3))
    ax = axes[0]; _style(ax); _scaling_fit(ax, ctx, "steps", True)
    ax.set_ylabel("env steps to reach the control", fontsize=9)
    ax.set_title("(a) interaction cost vs N", fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)
    ax = axes[1]; _style(ax); _scaling_fit(ax, ctx, "episodes", False)
    ax.set_ylabel("episodes to reach the control", fontsize=9)
    ax.set_title("(b) episodes vs N", fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    for k, (key, lab, title) in enumerate([("gpu_mem_mb", "peak GPU memory (GB)", "(c) memory vs N"),
                                           ("train_s_per_step", "training seconds per env step", "(d) compute vs N")]):
        ax = axes[2 + k]; _style(ax)
        for arm in ARMS2:
            xs, ys, lo, hi = [], [], [], []
            for N in SIZES:
                v = [run_facts(d)[key] for col in COLS for d in ctx.runs(arm, col, N)]
                v = [x for x in v if x]
                if key == "gpu_mem_mb":
                    v = [x / 1024 for x in v]
                if v:
                    xs.append(N); ys.append(st.median(v)); lo.append(min(v)); hi.append(max(v))
            if xs:
                ax.plot(xs, ys, "-o", color=C[arm], lw=2, ms=5, label=f"ours: {arm}")
                ax.fill_between(xs, lo, hi, color=C[arm], alpha=.15, lw=0)
        ax.set_xscale("log"); ax.set_xticks(SIZES); ax.set_xticklabels(SIZES)
        ax.xaxis.set_minor_formatter(NullFormatter()); ax.set_xlabel("hosts N", fontsize=9)
        ax.set_ylabel(lab, fontsize=9); ax.set_title(title, fontsize=10, loc="left"); ax.set_ylim(bottom=0)
        ax.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    fig.tight_layout(); _save(fig, ctx.out / "G21_scaling_summary.png")


GALLERY = {
    "01": ("teaser: headline bars (efficiency, stability, scaling)", g01_teaser),
    "02": ("PPO/ours ratio bars per attacker and arm, log y", g02_ratio_bars),
    "03": ("performance profile: fraction of runs crossed by env step", g03_performance_profile),
    "04": ("aggregate median/IQM/mean with bootstrap CIs", g04_aggregate_ci),
    "05": ("probability of improvement over the vector arm", g05_prob_improvement),
    "06": ("heatmaps: arms x attackers, N x attackers", g06_heatmaps),
    "07": ("ladder of improvements curves, 1,050 and 5,000 episodes", g07_ladder),
    "08": ("radar of six stability metrics per ablation rung", g08_radar),
    "09": ("swimmer plot: every run, seeds as rows", g09_swimmer),
    "10": ("scaling with power-law fits, steps and episodes", g10_scaling_fits),
    "11": ("Pareto: GPU-hours per cell vs steps to control", g11_pareto),
    "12": ("violins of late-run return per ablation rung", g12_late_return_violins),
    "13": ("rank bump chart of representations per attacker", g13_bump),
    "14": ("cliff scatter: imagined vs real return", g14_cliff_scatter),
    "15": ("success-rate bars (seeds crossed) by arm and by N", g15_success_bars),
    "16": ("cumulative cap violations over training", g16_cumulative_cliff),
    "17": ("dumbbell: spread between arms per attacker", g17_dumbbell),
    "19": ("representation: heatmap + end-of-training return distributions", g19_representation),
    "20": ("scale evidence: steps vs N per attacker + return curves attackers x N", g20_scale_evidence),
    "21": ("scaling summary row: steps, episodes, memory, compute vs N", g21_scaling_summary),
}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", type=Path, default=REPO / "results")
    ap.add_argument("--out", type=Path, default=REPO / "results/FINAL/gallery")
    ap.add_argument("--prefix15", default="ez"); ap.add_argument("--prefixN", default="ez")
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args(argv)
    ctx = Ctx(a.results, a.out, a.prefix15, a.prefixN)
    plt.rcParams.update({"font.size": 9, "axes.titleweight": "normal", "figure.facecolor": C["surface"],
                         "axes.facecolor": C["surface"], "savefig.facecolor": C["surface"]})
    keys = a.only or list(GALLERY)
    index = ["# FINAL gallery — candidate visualisations", "",
             "Generated by `src/eval/final_gallery.py` from results on disk (no GPU).", ""]
    for k in keys:
        desc, fn = GALLERY[k]
        try:
            fn(ctx); status = "ok"
        except Exception as e:                       # one bad candidate must not kill the rest
            status = f"FAILED: {type(e).__name__}: {e}"
            print(f"G{k} {status}")
        index.append(f"- **G{k}** — {desc} ({status})")
    (a.out / "README.md").write_text("\n".join(index) + "\n")
    print(f"wrote {a.out / 'README.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
