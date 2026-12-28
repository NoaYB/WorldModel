"""T4 -- reward stability of every baseline at 15 hosts. RUNS ONLY IN .venvs/modeling, CPU.

"Stable" is measured on RAW episode returns at the end of training, never on
prediction accuracy: for our arms the last 200 training episodes of each seed
(seeds pooled); for PPO the 30-episode evaluations of its last 3 checkpoints
(seeds pooled). Reported per attacker:

    late mean / sd     mean and sd of the episode return
    %>ctl              share of those episodes above the deploy_then_stop control
    cap / 100 ep       -5,000 cap violations per 100 episodes

Writes results/FINAL/T4_stability.{md,json,tex} and gallery/G18_late_return_by_arm.{png,pdf}.
"""

from __future__ import annotations

import argparse
import json
import statistics as st
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                   # noqa: E402
import numpy as np                                                # noqa: E402

from eval.final_gallery import ARM_LABEL, SHORT, Ctx, _legend     # noqa: E402
from eval.final_report import ARMS5, C, SCOREABLE, _save, _style, ppo_file, ppo_seed_files  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
LATE = 200
PPO_CKPTS = 3


W = 30   # PPO checkpoints are 30-episode evaluations; ours uses the best 30-episode training window


def _best_window(rets):
    r = np.array(rets, float)
    if len(r) < W:
        return None, None
    m = np.convolve(r, np.ones(W) / W, mode="valid"); i = int(m.argmax())
    return i, i + W


def ours_late(runs: list[dict]) -> dict | None:
    """Peak: per seed, the best 30-episode window of raw training returns; seeds pooled."""
    rets, cliff, ctl, peaks, at = [], 0, None, [], []
    for d in runs:
        h = [q for q in d["history"] if not q.get("prefill")]
        i, j = _best_window([q["return"] for q in h])
        if i is None:
            continue
        win = h[i:j]; rets += [q["return"] for q in win]
        cliff += sum(q.get("decoy_limit_exceeded", 0) for q in win)
        peaks.append(st.mean(q["return"] for q in win))
        pre = len(d["history"]) - len(h)
        at.append(sum(q.get("env_steps", 50) for q in d["history"][:pre + j]))
        ctl = ctl or d.get("control_return")
    if not rets:
        return None
    return {"n_seeds": len(peaks), "n_ep": len(rets), "mean": st.mean(peaks),
            "sd": st.pstdev(peaks) if len(peaks) > 1 else 0.0, "median": st.median(rets),
            "above": 100.0 * sum(r > ctl for r in rets) / len(rets) if ctl else None,
            "cap100": 100.0 * cliff / len(rets), "ctl": ctl, "returns": rets,
            "at_steps": st.mean(at)}


def ppo_late(p: Path | None) -> dict | None:
    """Peak: per seed, the checkpoint whose 30-episode evaluation mean is highest; seeds pooled."""
    fs = ppo_seed_files(p)
    if not fs:
        return None
    rets, cliff, ctl, peaks, at = [], 0, None, [], []
    for f in fs:
        d = json.loads(f.read_text()); ctl = ctl or d.get("control_return")
        cv = d.get("curve", [])
        if not cv:
            continue
        c = max(cv, key=lambda r: r["mean"])
        rets += c.get("returns", []); cliff += c.get("limit_hits", 0)
        peaks.append(c["mean"]); at.append(c["env_steps"])
    if not rets:
        return None
    return {"n_seeds": len(peaks), "n_ep": len(rets), "mean": st.mean(peaks),
            "sd": st.pstdev(peaks) if len(peaks) > 1 else 0.0, "median": st.median(rets),
            "above": 100.0 * sum(r > ctl for r in rets) / len(rets) if ctl else None,
            "cap100": 100.0 * cliff / len(rets), "ctl": ctl, "returns": rets,
            "at_steps": st.mean(at)}


def fmt(c: dict | None, key: str) -> str:
    if c is None:
        return "--"
    v = c[key]
    if v is None:
        return "--"
    return f"{v:,.0f}" if key in ("mean", "sd", "median") else f"{v:.0f}" if key == "above" else f"{v:.1f}"


def tex_cell(c: dict | None) -> str:
    if c is None:
        return "--"
    m = f"{c['mean']:,.0f}".replace(",", "{,}"); sd = f"{c['sd']:,.0f}".replace(",", "{,}")
    m = f"$-{m[1:]}$" if m.startswith("-") else m
    steps = f"{c['at_steps'] / 1e6:.1f}M" if c["at_steps"] >= 1e6 else f"{c['at_steps'] / 1e3:.0f}k"
    return f"{m} $\\pm$ {sd} @ {steps}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", type=Path, default=REPO / "results")
    ap.add_argument("--out", type=Path, default=REPO / "results/FINAL")
    ap.add_argument("--prefix15", default="ez")
    a = ap.parse_args(argv)
    ctx = Ctx(a.results, a.out / "gallery", a.prefix15, a.prefix15)
    rows = ["PPO"] + ARMS5
    cells: dict[str, dict[str, dict | None]] = {}
    for col in SCOREABLE:
        cells[col] = {"PPO": ppo_late(ppo_file(a.results, 15, col))}
        for arm in ARMS5:
            cells[col][arm] = ours_late(ctx.runs(arm, col))

    # ---- markdown + json ---------------------------------------------------
    md = ["# T4 — Peak defensive reward (15 hosts): best 30-episode window per seed", "",
          f"Raw episode returns: ours = last {LATE} training episodes per seed (seeds pooled); "
          f"PPO = 30-episode evaluations of its last {PPO_CKPTS} checkpoints (seeds pooled). "
          "`%>ctl` = share of those episodes above the control; `cap/100` = −5,000 decoy-limit "
          "penalties per 100 episodes.", ""]
    for col in SCOREABLE:
        ctl = next((c["ctl"] for c in cells[col].values() if c), None)
        md += [f"## {col} (control {ctl})", "",
               "| method | seeds | episodes | late mean | late median | late sd | %>ctl | cap/100 |",
               "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for r in rows:
            c = cells[col][r]
            md.append(f"| {ARM_LABEL.get(r, r)} | {c['n_seeds'] if c else '--'} | {c['n_ep'] if c else '--'} | "
                      f"{fmt(c, 'mean')} | {fmt(c, 'median')} | {fmt(c, 'sd')} | {fmt(c, 'above')} | {fmt(c, 'cap100')} |")
        md.append("")
    (a.out / "T4_stability.md").write_text("\n".join(md) + "\n")
    (a.out / "T4_stability.json").write_text(json.dumps(
        {col: {r: ({k: v for k, v in c.items() if k != "returns"} if c else None)
               for r, c in cells[col].items()} for col in SCOREABLE}, indent=2))

    # ---- tex ---------------------------------------------------------------
    tex = [r"\begin{table}[t]", r"\centering",
           r"\caption{Peak defensive reward, 15 hosts: the best 30-episode mean return each method "
           r"reaches, mean $\pm$ sd over seeds, and the environment steps at which it is reached "
           r"(\texttt{@}). PPO: the checkpoint with the highest 30-episode evaluation mean within its "
           r"$3.2$M-step budget. CyberWorld: the best 30-episode window of training episodes within its "
           r"$52.5$k-step budget, exploration noise included. Bold: highest peak in the column.}",
           r"\label{tab:reward}", "",
           r"\begin{adjustbox}{", r"    max width=\textwidth,", r"    max totalheight=0.82\textheight,",
           r"    keepaspectratio,", r"    center", r"}", "", r"\small", r"\setlength{\tabcolsep}{4pt}",
           r"\begin{tabular}{l" + "r" * len(SCOREABLE) + "}", r"\toprule",
           " & " + " & ".join(SCOREABLE) + r" \\", r"\midrule"]
    best = {col: max((cells[col][r]["mean"] for r in rows if cells[col][r]), default=None) for col in SCOREABLE}
    for r in rows:
        lab = "PPO (from scratch)" if r == "PPO" else f"ours: {ARM_LABEL[r]}"
        cs = []
        for col in SCOREABLE:
            c = cells[col][r]; t = tex_cell(c)
            cs.append(r"\textbf{" + t + "}" if c and c["mean"] == best[col] else t)
        tex.append(lab + " & " + " & ".join(cs) + r" \\")
        if r == "PPO":
            tex.append(r"\midrule")
    tex += [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", r"\end{table}"]
    (a.out / "tex" / "T4_stability.tex").parent.mkdir(exist_ok=True)
    (a.out / "tex" / "T4_stability.tex").write_text("\n".join(tex) + "\n")

    # ---- G18: late-return violins per method and attacker ------------------
    fig, axes = plt.subplots(1, len(SCOREABLE), figsize=(3.1 * len(SCOREABLE), 3.4), sharey=True)
    for ax, col in zip(axes, SCOREABLE):
        _style(ax)
        data, colors, labels = [], [], []
        for r in rows:
            c = cells[col][r]
            if not c:
                continue
            data.append(c["returns"]); colors.append(C["ppo"] if r == "PPO" else C[r])
            labels.append("PPO" if r == "PPO" else ARM_LABEL[r].replace(" (multimodal)", ""))
        parts = ax.violinplot(data, positions=range(len(data)), showmedians=True, showextrema=False, widths=0.85)
        for body, cc in zip(parts["bodies"], colors):
            body.set_facecolor(cc); body.set_alpha(.5); body.set_edgecolor(cc)
        parts["cmedians"].set_color(C["ink"])
        ctl = next((c["ctl"] for c in cells[col].values() if c), None)
        if ctl:
            ax.axhline(ctl, color=C["control"], ls="--", lw=1, label="control")
        ax.set_yscale("symlog", linthresh=500, linscale=0.6)
        ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, fontsize=7, rotation=30, ha="right")
        ax.set_title(SHORT[col], fontsize=9, loc="left")
    axes[0].set_ylabel("episode return in the best 30-episode window (symlog)", fontsize=7)
    _legend(axes[0], loc="lower left")
    fig.tight_layout(); _save(fig, a.out / "gallery" / "G18_late_return_by_arm.png")
    print("\n".join(md)); print(f"wrote {a.out / 'T4_stability.md'} and tex/T4_stability.tex")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
