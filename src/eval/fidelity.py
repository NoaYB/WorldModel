"""World-model fidelity from the online run histories ONLY (no checkpoint, no env).

Everything here is read from results/<run>/dreamer_*.json, the per-iteration log the
online loop writes. Per iteration it holds the world-model losses on that iteration's
replay batch (`wm_state`: change-weighted BCE over the four role bits, `wm_reward`:
balanced two-hot CE, `wm_kl_raw`), the G3 open-loop probe every 25 iterations
(`g3`: changed-bit accuracy at horizon 10 after a 4-step warm-up, prior only), and,
per collected episode, the real return, the imagined lambda-return the actor
optimised that iteration (`ac_return`) and whether the episode hit the -5,000 cap.

CAVEATS THAT TRAVEL WITH EVERY NUMBER
  * losses are on each arm's OWN on-policy buffer: arms see different data;
  * `g3` is scored on 8 replay batches and its n_changed is not stored;
  * nothing here is held-out. A held-out table needs a checkpoint pass.

    PYTHONPATH=src python -m eval.fidelity        # -> results/FINAL/fidelity/
"""

from __future__ import annotations

import argparse
import json
import statistics as st
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                   # noqa: E402
from matplotlib.lines import Line2D                               # noqa: E402
import numpy as np                                                # noqa: E402

from eval.final_paper import LS, MK, NAME, PAL, SHORTNAME, STYLE, save   # noqa: E402
from eval.final_report import ARMS2, ARMS5, SCOREABLE, runs_for    # noqa: E402
from eval.scale_table import SIZES                                 # noqa: E402

REPO = Path(__file__).resolve().parents[2]
LATE = 100          # iterations averaged for the "late" statistics
G3_LAST = 4         # g3 probes averaged (probes are every 25 iterations)


# --------------------------------------------------------------------------- #
def _rows(d):
    return [q for q in d["history"] if not q.get("prefill")]


def run_stats(d) -> dict:
    h = _rows(d)
    late = h[-LATE:]
    g3 = [q["g3"] for q in h if q.get("g3") is not None][-G3_LAST:]
    pen = [q for q in h if q.get("decoy_limit_exceeded", 0) > 0 and "ac_return" in q]
    clean = [q for q in h if q.get("decoy_limit_exceeded", 0) == 0 and "ac_return" in q]
    both = [q for q in h if "ac_return" in q]
    corr = (float(np.corrcoef([q["return"] for q in both], [q["ac_return"] for q in both])[0, 1])
            if len(both) > 2 else float("nan"))
    return {
        "state": st.mean(q["wm_state"] for q in late if "wm_state" in q),
        "reward": st.mean(q["wm_reward"] for q in late if "wm_reward" in q),
        "kl_raw": st.mean(q["wm_kl_raw"] for q in late if "wm_kl_raw" in q),
        "g3": st.mean(g3) if g3 else float("nan"),
        "n_pen": len(pen),
        "gap_pen": (st.median(q["ac_return"] for q in pen) - st.median(q["return"] for q in pen)) if pen else float("nan"),
        "gap_clean": (st.median(q["ac_return"] for q in clean) - st.median(q["return"] for q in clean)) if clean else float("nan"),
        "corr": corr,
    }


def cell(R: Path, arm: str, col: str, N: int = 15) -> dict | None:
    runs = runs_for(R, "ez", arm, col, N)
    if not runs:
        return None
    ss = [run_stats(d) for d in runs]
    out = {"n": len(ss)}
    for k in ss[0]:
        v = [s[k] for s in ss if s[k] == s[k]]          # drop NaN
        out[k] = (st.mean(v), st.pstdev(v) if len(v) > 1 else 0.0) if v else (float("nan"), 0.0)
    return out


# --------------------------------------------------------------------------- #
def _pm(m, s, fmt):
    return f"{m:{fmt}} ± {s:{fmt}}"


def table_15(R: Path, out: Path):
    """Markdown + tex: arms x attackers at N=15, late-window shared-target fidelity."""
    md = ["# World-model fidelity at N=15, from run histories (last 100 iterations; 3 seeds, "
          "text/multimodal 1 seed)", "",
          "state = change-weighted BCE over the 4 role bits (lower better); reward = balanced two-hot CE; "
          "g3 = open-loop changed-bit accuracy at horizon 10 (mean of last 4 probes, n_changed unknown); "
          "gap = median imagined return minus median real return on the episodes that hit the -5,000 cap "
          "(0 = the model knows the cliff; large positive = it does not); n_pen = such episodes.", ""]
    tex = [r"\begin{table}[t]\centering\small\setlength{\tabcolsep}{4pt}",
           r"\begin{tabular}{llrrrrr}", r"\toprule",
           r"attacker & arm & state BCE & reward CE & g3 & imagined$-$real on cap episodes & $n_{\mathrm{cap}}$ \\", r"\midrule"]
    for col in SCOREABLE:
        md += [f"## {col}", "", "| arm | n | state BCE | reward CE | g3 (h=10) | gap on cap episodes | n_cap | corr(imag, real) |",
               "|---|--:|--:|--:|--:|--:|--:|--:|"]
        for i, arm in enumerate(ARMS5):
            c = cell(R, arm, col)
            if not c:
                continue
            md.append(f"| {SHORTNAME[arm]} | {c['n']} | {_pm(*c['state'], '.4f')} | {_pm(*c['reward'], '.3f')} | "
                      f"{_pm(*c['g3'], '.2f')} | {_pm(*c['gap_pen'], ',.0f')} | {c['n_pen'][0]:.0f} | {_pm(*c['corr'], '.2f')} |")
            lab = (col if i == 0 else "")
            tex.append(f"{lab} & {SHORTNAME[arm]}{'$^\\dagger$' if c['n'] == 1 else ''} & "
                       f"{c['state'][0]:.4f} & {c['reward'][0]:.3f} & {c['g3'][0]:.2f} & "
                       f"{c['gap_pen'][0]:,.0f} & {c['n_pen'][0]:.0f} \\\\")
        md.append("")
        tex.append(r"\midrule")
    tex[-1] = r"\bottomrule"
    tex += [r"\end{tabular}", r"\end{table}"]
    (out / "fidelity_n15.md").write_text("\n".join(md) + "\n")
    (out / "fidelity_n15.tex").write_text("\n".join(tex) + "\n")
    print("\n".join(md))


def table_scale(R: Path, out: Path):
    md = ["# Vector vs graph across N, from run histories (late window; 3 seeds)", "",
          "| attacker | N | arm | state BCE | reward CE | g3 (h=10) | gap on cap episodes | n_cap |", "|---|--:|---|--:|--:|--:|--:|--:|"]
    for col in SCOREABLE:
        for N in SIZES:
            for arm in ARMS2:
                c = cell(R, arm, col, N)
                if not c:
                    continue
                md.append(f"| {col} | {N} | {arm} | {_pm(*c['state'], '.4f')} | {_pm(*c['reward'], '.3f')} | "
                          f"{_pm(*c['g3'], '.2f')} | {_pm(*c['gap_pen'], ',.0f')} | {c['n_pen'][0]:.0f} |")
    (out / "fidelity_scale.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


# --------------------------------------------------------------------------- #
def _curve(runs, key, w=25):
    """iteration-aligned mean +- min/max of a smoothed history key over seeds."""
    cs = []
    for d in runs:
        h = _rows(d); y = np.array([q[key] for q in h if key in q], float)
        if len(y) >= w:
            cs.append(np.convolve(y, np.ones(w) / w, mode="valid"))
    if not cs:
        return None
    n = min(map(len, cs)); Y = np.array([c[:n] for c in cs])
    return np.arange(w - 1, w - 1 + n), Y.mean(0), Y.min(0), Y.max(0)


def _g3_curve(runs):
    cs = []
    for d in runs:
        pts = [(q["iteration"], q["g3"]) for q in _rows(d) if q.get("g3") is not None]
        if pts:
            cs.append(pts)
    if not cs:
        return None
    n = min(map(len, cs)); X = np.array([p[0] for p in cs[0][:n]]); Y = np.array([[p[1] for p in c[:n]] for c in cs])
    return X, Y.mean(0), Y.min(0), Y.max(0)


def fig_arms(R: Path, out: Path):
    """Shared-target losses over training, 5 arms x 4 attackers at N=15: state row, reward row."""
    fig, axes = plt.subplots(2, len(SCOREABLE), figsize=(13, 4.6), sharex=True)
    for j, col in enumerate(SCOREABLE):
        for arm in ARMS5:
            runs = runs_for(R, "ez", arm, col)
            for i, key in enumerate(("wm_state", "wm_reward")):
                c = _curve(runs, key)
                if c:
                    axes[i][j].plot(c[0], c[1], color=PAL[arm], ls=LS[arm], lw=1.6)
                    axes[i][j].fill_between(c[0], c[2], c[3], color=PAL[arm], alpha=0.12, lw=0)
        axes[0][j].set_title(col); axes[1][j].set_xlabel("online iteration (episodes)")
        for i in range(2):
            axes[i][j].set_yscale("log")
    axes[0][0].set_ylabel("state BCE (changed bits ×5)"); axes[1][0].set_ylabel("reward two-hot CE")
    fig.legend(handles=[Line2D([], [], color=PAL[a], ls=LS[a], lw=1.6, label=NAME[a]) for a in ARMS5],
               loc="outside lower center", ncol=5)
    save(fig, out / "fidelity_arms_n15")


def fig_bfsexfil_scale(R: Path, out: Path):
    """BFSExfiltration, vector vs graph, N columns: state loss, reward loss, g3, imagined-vs-real gap."""
    col = "BFSExfiltration"
    fig, axes = plt.subplots(3, len(SIZES), figsize=(13, 6.2), sharex="col")
    for j, N in enumerate(SIZES):
        for arm in ARMS2:
            runs = runs_for(R, "ez", arm, col, N)
            for i, key in enumerate(("wm_state", "wm_reward")):
                c = _curve(runs, key)
                if c:
                    axes[i][j].plot(c[0], c[1], color=PAL[arm], ls=LS[arm], lw=1.8, label=NAME[arm])
                    axes[i][j].fill_between(c[0], c[2], c[3], color=PAL[arm], alpha=0.12, lw=0)
                    axes[i][j].set_yscale("log")
            g = _g3_curve(runs)
            if g:
                axes[2][j].plot(g[0], g[1], color=PAL[arm], ls=LS[arm], lw=1.8, marker=MK[arm], ms=3)
                axes[2][j].fill_between(g[0], g[2], g[3], color=PAL[arm], alpha=0.12, lw=0)
        axes[0][j].set_title(f"BFSExfiltration, $N={N}$"); axes[2][j].set_xlabel("online iteration (episodes)")
        axes[2][j].set_ylim(0, 1.05)
    axes[0][0].set_ylabel("state BCE"); axes[1][0].set_ylabel("reward CE"); axes[2][0].set_ylabel("g3: open-loop changed-bit acc. (h=10)")
    fig.legend(handles=[Line2D([], [], color=PAL[a], ls=LS[a], lw=1.8, label=NAME[a]) for a in ARMS2],
               loc="outside lower center", ncol=2)
    save(fig, out / "fidelity_bfsexfil_scale")


def fig_cliff(R: Path, out: Path):
    """Imagined vs real return on cap episodes, per arm and attacker at N=15 (the reward-model
    fidelity that matters for control), plus the same for vector/graph across N on BFSExfiltration."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.6), gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axes[0]; w = 0.15
    for i, arm in enumerate(ARMS5):
        xs, ys, es = [], [], []
        for j, col in enumerate(SCOREABLE):
            c = cell(R, arm, col)
            if c and c["gap_pen"][0] == c["gap_pen"][0]:
                xs.append(j + (i - 2) * w); ys.append(c["gap_pen"][0]); es.append(c["gap_pen"][1])
        ax.bar(xs, ys, w, yerr=es, color=PAL[arm], label=SHORTNAME[arm], error_kw={"lw": 0.8})
    ax.axhline(0, color="#444444", lw=0.8)
    ax.set_xticks(range(len(SCOREABLE))); ax.set_xticklabels(SCOREABLE)
    ax.set_ylabel("median imagined − real return\non −5,000-cap episodes"); ax.set_yscale("symlog", linthresh=1000, linscale=0.6)
    ax.set_title("(a) $N{=}15$: how much the model overestimates cap episodes"); ax.legend(ncol=5, fontsize=8, loc="upper left")
    ax = axes[1]
    for arm in ARMS2:
        xs, ys, es = [], [], []
        for N in SIZES:
            c = cell(R, arm, "BFSExfiltration", N)
            if c and c["gap_pen"][0] == c["gap_pen"][0]:
                xs.append(N); ys.append(c["gap_pen"][0]); es.append(c["gap_pen"][1])
        ax.errorbar(xs, ys, yerr=es, color=PAL[arm], ls=LS[arm], marker=MK[arm], lw=1.8, ms=6, capsize=3, label=NAME[arm])
    ax.set_xscale("log"); ax.set_xticks(SIZES); ax.set_xticklabels(SIZES); ax.set_yscale("symlog", linthresh=1000, linscale=0.6)
    ax.axhline(0, color="#444444", lw=0.8); ax.set_xlabel("hosts $N$"); ax.set_title("(b) BFSExfiltration across $N$"); ax.legend(fontsize=8)
    save(fig, out / "fidelity_cliff")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", type=Path, default=REPO / "results")
    ap.add_argument("--out", type=Path, default=REPO / "results/FINAL/fidelity")
    a = ap.parse_args(argv)
    plt.rcParams.update(STYLE); a.out.mkdir(parents=True, exist_ok=True)
    table_15(a.results, a.out); table_scale(a.results, a.out)
    fig_arms(a.results, a.out); fig_bfsexfil_scale(a.results, a.out); fig_cliff(a.results, a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
