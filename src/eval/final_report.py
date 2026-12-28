"""FINAL deliverables: 3 tables + 5 figures from the seeded `ez` sweep.

RUNS ONLY IN .venvs/modeling. Torch-free: JSON + YAML + matplotlib.

    bash scripts/final.sh report     # T1 modality, T2 scalability, T3 ablation  -> results/FINAL/T*.md (+ .json)
    bash scripts/final.sh figures    # F1..F5                                    -> results/FINAL/F*.{png,pdf}

Every number is a RETURN metric -- env steps to first reach `deploy_then_stop`,
or the post-crossing return distribution. Prediction accuracy appears nowhere.
Seeds are aggregated as mean +- sd with the count that crossed; a cell with
one seed is printed as a single number and flagged n=1.

Run discovery. N=15: `results/<prefix>_<arm>_<attacker>_s<seed>/` (the FINAL
sweep) or the unseeded `<prefix>_<arm>_<attacker>/` (old grids, `--prefix15
e30n` reproduces the RETNORM grid for a dry run). N>15: `<prefixN><N>_<arm>_<att>[_s<seed>]`
(`--prefixN sc` reads the old SCALE cells). PPO: `results/base/ppo_curve*.json`
at N=15, `results/SCALE/ppo_curve_n<N>_<tag>.json` above.
"""

from __future__ import annotations

import argparse
import json
import statistics as st
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                   # noqa: E402
from matplotlib.ticker import NullFormatter, ScalarFormatter      # noqa: E402
import numpy as np                                                # noqa: E402

from eval.exp0830_table import COLS, PPO, _steps_to_control, ppo_crossing   # noqa: E402
from eval.osc_cliff import corr as _corr                                     # noqa: E402
from eval.osc_report import LABEL as OSC_LABEL, run_stats                    # noqa: E402
from eval.scale_table import (PPO_TAG, SIZES, meta_facts, run_facts,        # noqa: E402
                              sweep_facts)
from eval.sweep_table import CROSS_WINDOW, crossing_iteration                # noqa: E402

REPO = Path(__file__).resolve().parents[2]
ARMS5 = ["vector", "graph", "vecgraph", "text", "all"]
ARMS2 = ["vector", "graph"]
SCOREABLE = ["BFSServerDowntime", "ServerDowntime", "Exfiltration", "BFSExfiltration"]
C = {"vector": "#2a78d6", "graph": "#eb6834", "vecgraph": "#2e9e4f", "text": "#8e5bd9",
     "all": "#d1a51a", "ppo": "#1b1b1b", "control": "#898781", "ink": "#0b0b0b",
     "ink2": "#52514e", "grid": "#e1e0d9", "axis": "#c3c2b7", "surface": "#ffffff"}
SEEDC = ["#2a78d6", "#eb6834", "#2e9e4f", "#8e5bd9", "#d1a51a"]
LADDER = [("e30n_vector", "return norm. only"), ("e30g_vector", "+ balanced reward loss"),
          ("e30l_vector", "+ cosine lr decay"), ("e30u_vector", "+ lr warmup"),
          ("e30w_vector", "+ trajectory weight"), ("ez_vector", "full training config.")]


# --------------------------------------------------------------------------- #
# run discovery and per-run metrics
# --------------------------------------------------------------------------- #
def _load(d: Path):
    fs = sorted(d.glob("dreamer_*.json"))
    return json.loads(fs[0].read_text()) if fs else None


def runs_for(results: Path, prefix: str, arm: str, col: str, N: int = 15,
             suffix: str = "") -> list[dict]:
    """Every seed of one cell, plus the unseeded run if that is all there is."""
    base = f"{prefix}_{arm}_{col}" if N == 15 else f"{prefix}{N}_{arm}_{col}"
    out = []
    for p in sorted(results.glob(f"{base}_s[0-9]*{suffix}")):
        stem = p.name[:-len(suffix)] if suffix else p.name
        if stem.rsplit("_s", 1)[-1].isdigit() and (d := _load(p)) and _complete(d):
            out.append(d)
    if not out and not suffix and (d := _load(results / base)):
        out.append(d)
    return out


MIN_ENV_STEPS = 50_000     # every cell's budget is 52,500 env steps (prefill included)


def _complete(d) -> bool:
    """An in-flight seed (a partial history) must not enter a band, a mean, or a
    'never crossed' count. The budget is the same at every N, so one threshold."""
    return sum(q.get("env_steps", 50) for q in d.get("history", [])) >= MIN_ENV_STEPS


def steps_of(d) -> int | None | str:
    """env steps to control | None (undefined control) | 'NEVER'."""
    ctl = d.get("control_return")
    if ctl is None or ctl <= 0:
        return None
    s = _steps_to_control(d.get("history", []), ctl)
    return "NEVER" if s is None else s


def final_return(d) -> float:
    h = d.get("history", [])[-CROSS_WINDOW:]
    return sum(r["return"] for r in h) / max(len(h), 1)


def agg_cell(runs: list[dict]) -> dict:
    """mean/sd of steps over seeds that crossed, plus how many did."""
    if not runs:
        return {"n": 0}
    vals = [steps_of(d) for d in runs]
    if all(v is None for v in vals):
        fin = [final_return(d) for d in runs]
        return {"n": len(runs), "undefined": True, "final": st.mean(fin)}
    ok = [v for v in vals if isinstance(v, int)]
    return {"n": len(runs), "crossed": len(ok),
            "mean": st.mean(ok) if ok else None,
            "sd": (st.pstdev(ok) if len(ok) > 1 else 0.0) if ok else None,
            "final": st.mean(final_return(d) for d in runs)}


def fmt_cell(c: dict) -> str:
    if c.get("n", 0) == 0:
        return "--"
    if c.get("undefined"):
        return f"n/a ({c['final']:,.0f})"
    if c["crossed"] == 0:
        return f"NEVER (0/{c['n']})"
    s = f"{c['mean']:,.0f}" if c["n"] == 1 else f"{c['mean']:,.0f} ± {c['sd']:,.0f}"
    tag = "" if c["crossed"] == c["n"] else f" ({c['crossed']}/{c['n']})"
    return s + tag + (" †" if c["n"] == 1 else "")


def ppo_file(results: Path, N: int, col: str) -> Path | None:
    if N == 15:
        return results / "base" / PPO[col] if col in PPO else None
    tag = PPO_TAG.get(col)
    return results / "SCALE" / f"ppo_curve_n{N}_{tag}.json" if tag else None


def ppo_seed_files(p: Path | None) -> list[Path]:
    """The seed-1 curve (unsuffixed) plus its `_s<N>` siblings written by
    `SEEDS="2 3" scale.sh ppo` / `run_ppo.sh`. Same aggregation as our cells."""
    if p is None:
        return []
    fs = [p] if p.exists() else []
    return fs + sorted(p.parent.glob(p.stem + "_s[0-9]*.json"))


def ppo_agg(p: Path | None) -> dict:
    fs = ppo_seed_files(p)
    if not fs:
        return {"n": 0}
    vals = [ppo_crossing(f)[0] for f in fs]
    ok = [v for v in vals if isinstance(v, int)]
    return {"n": len(fs), "crossed": len(ok),
            "mean": st.mean(ok) if ok else None,
            "sd": (st.pstdev(ok) if len(ok) > 1 else 0.0) if ok else None}


def ppo_cell(p: Path | None) -> str:
    c = ppo_agg(p)
    if c["n"] == 0:
        return "--"
    if c["crossed"] == 0:
        return "NEVER" if c["n"] == 1 else f"NEVER (0/{c['n']})"
    s = f"{c['mean']:,.0f}" if c["n"] == 1 else f"{c['mean']:,.0f} ± {c['sd']:,.0f}"
    tag = "" if c["crossed"] == c["n"] else f" ({c['crossed']}/{c['n']})"
    return s + tag


def ppo_steps(p: Path | None) -> int | None:
    """Mean crossing over PPO seeds, or None (nothing crossed / no file)."""
    m = ppo_agg(p).get("mean")
    return None if m is None else int(round(m))


def ppo_curve(p: Path | None):
    """Checkpoint curve averaged over PPO seeds on the seed-1 env-step grid;
    seeds whose grid differs are skipped."""
    fs = ppo_seed_files(p)
    if not fs:
        return None, None, None
    ds = [json.loads(f.read_text()) for f in fs]
    xs = [r["env_steps"] for r in ds[0].get("curve", [])]
    ys_all = []
    for d in ds:
        cv = d.get("curve", [])
        if [r["env_steps"] for r in cv] != xs:
            continue
        ys_all.append([r.get("mean", (r.get("return") or {}).get("mean")) for r in cv])
    ys = [st.mean(col) for col in zip(*ys_all)] if ys_all else []
    return xs, ys, ds[0].get("control_return")


def band(runs: list[dict]):
    """(x, mean, lo, hi) of the trailing-10 return over seeds, on the common
    iteration grid (env_steps per iteration is identical within a cell)."""
    ys, x = [], None
    for d in runs:
        h = d["history"]
        r = np.array([q["return"] for q in h], dtype=float)
        if len(r) < CROSS_WINDOW:
            continue
        tr = np.convolve(r, np.ones(CROSS_WINDOW) / CROSS_WINDOW, mode="valid")
        xx = np.cumsum([q.get("env_steps", 50) for q in h])[CROSS_WINDOW - 1:]
        if x is None or len(xx) < len(x):
            x = xx
        ys.append(tr)
    if not ys:
        return None
    n = min(len(y) for y in ys)
    Y = np.stack([y[:n] for y in ys])
    return x[:n], Y.mean(0), Y.min(0), Y.max(0)


def _style(ax):
    ax.set_facecolor(C["surface"])
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(C["axis"])
    ax.tick_params(colors=C["ink2"], labelsize=8)
    ax.grid(True, color=C["grid"], linewidth=0.6)
    ax.set_axisbelow(True)


def _save(fig, out: Path):
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)
    print(f"wrote {out} (+ .pdf)")


def _draw_cell(ax, runs, ppo, label_arm, color, ctl_label=True):
    """One panel: seed band of one arm, PPO curve, control line. Returns ctl."""
    ctl = None
    if ppo is not None:
        xs, ys, pctl = ppo_curve(ppo)
        if xs:
            ax.plot(xs, ys, color=C["ppo"], lw=1.6, ls=":", marker=".", ms=4,
                    label="PPO (from scratch)", zorder=2)
            ctl = pctl
    b = band(runs)
    if b is not None:
        x, m, lo, hi = b
        ax.fill_between(x, lo, hi, color=color, alpha=.18, lw=0)
        ax.plot(x, m, color=color, lw=1.8, label=f"ours: {label_arm} (n={len(runs)})", zorder=3)
        ctl = runs[0].get("control_return", ctl)
    if ctl is not None and ctl > 0:
        ax.axhline(ctl, color=C["control"], ls="--", lw=1.1,
                   label="deploy_then_stop (control)" if ctl_label else None)
    ax.set_xscale("log")
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_yscale("symlog", linthresh=100.0, linscale=0.5)
    _style(ax)
    return ctl


# --------------------------------------------------------------------------- #
# tables
# --------------------------------------------------------------------------- #
def table_modality(results: Path, p15: str, out: Path) -> dict:
    rows, dump = [], {}
    head = "| arm | " + " | ".join(COLS) + " |"
    rows += ["# T1 — Modality: environment steps to reach the control (N=15, from scratch)", "",
             "Mean ± sd over seeds of the first crossing of `deploy_then_stop`; "
             "`(k/n)` = seeds that crossed when not all did; `n/a (x)` = control is 0, "
             "`x` is the final trailing-10 return; `†` = single seed. PPO from scratch "
             "on the same environment, raw 30-episode checkpoint evals.", "",
             head, "|" + "---|" * (len(COLS) + 1)]
    rows.append("| PPO (from scratch) | " + " | ".join(
        ppo_cell(ppo_file(results, 15, c)) for c in COLS) + " |")
    for a in ARMS5:
        cells = []
        for c in COLS:
            cell = agg_cell(runs_for(results, p15, a, c))
            dump[f"{a}/{c}"] = cell
            cells.append(fmt_cell(cell))
        rows.append(f"| ours: {a} | " + " | ".join(cells) + " |")
    ctls = {c: next((d.get("control_return") for a in ARMS5
                     for d in runs_for(results, p15, a, c)), None) for c in COLS}
    rows += ["", "Controls: " + ", ".join(f"{c} {v}" for c, v in ctls.items() if v), ""]
    out.write_text("\n".join(rows))
    out.with_suffix(".json").write_text(json.dumps(dump, indent=2, default=str))
    return dump


def table_scale(results: Path, p15: str, pN: str, sweep: Path, data_root: Path,
                out: Path) -> dict:
    rows = ["# T2 — Scalability: steps to reach the control vs network size", "",
            "Both methods from zero at every N; 52,500-env-step budget at every N. "
            "Mean ± sd over seeds; `(k/n)` seeds crossed; `†` single seed.", ""]
    dump: dict = {"cells": {}, "facts": {}}
    for col in COLS:
        rows += [f"## {col}", "", "| N | control | PPO | ours: vector | ours: graph |",
                 "|---|---|---|---|---|"]
        for N in SIZES:
            cells = {}
            ctl = None
            for a in ARMS2:
                rr = runs_for(results, p15 if N == 15 else pN, a, col, N)
                cells[a] = agg_cell(rr)
                ctl = ctl or next((d.get("control_return") for d in rr), None)
            pf = ppo_file(results, N, col)
            if ctl is None and pf and pf.exists():
                ctl = json.loads(pf.read_text()).get("control_return")
            dump["cells"][f"{col}/{N}"] = {"control": ctl, "ppo": ppo_cell(pf), **cells}
            rows.append(f"| {N} | {'--' if ctl is None else f'{ctl:,.1f}'} | {ppo_cell(pf)} | "
                        f"{fmt_cell(cells['vector'])} | {fmt_cell(cells['graph'])} |")
        rows.append("")
    facts = sweep_facts(sweep)
    rows += ["## Per-N facts", "",
             "| N | hosts | nodes | edges | actions | steps/ep | max_decoys | "
             "train s/env-step (vec / graph) | peak GPU MB (vec / graph) | runs (vec / graph) |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for N in SIZES:
        f = dict(facts.get(N, {})); f.update(meta_facts(data_root, N))
        per = {a: [run_facts(d) for c in COLS
                   for d in runs_for(results, p15 if N == 15 else pN, a, c, N)] for a in ARMS2}
        med = lambda a, k: (st.median(x[k] for x in per[a] if x.get(k) is not None)   # noqa: E731
                            if any(x.get(k) is not None for x in per[a]) else None)
        mx = lambda a, k: (max(x[k] for x in per[a] if x.get(k) is not None)          # noqa: E731
                           if any(x.get(k) is not None for x in per[a]) else None)
        n_nodes = f.get("n_nodes") or next((x["n_nodes"] for a in ARMS2 for x in per[a]
                                            if x.get("n_nodes")), None)
        row = {"hosts": f.get("n_hosts") or N, "nodes": n_nodes, "edges": f.get("n_edges"),
               "actions": f.get("n_actions"), "steps": f.get("steps"),
               "max_decoys": f.get("max_decoys"),
               **{f"train_{a}": med(a, "train_s_per_step") for a in ARMS2},
               **{f"mem_{a}": mx(a, "gpu_mem_mb") for a in ARMS2},
               **{f"runs_{a}": len(per[a]) for a in ARMS2}}
        dump["facts"][N] = row
        g = lambda v, fm="{}": "--" if v is None else fm.format(v)                    # noqa: E731
        rows.append(f"| {N} | {row['hosts']} | {g(n_nodes)} | {g(row['edges'])} | "
                    f"{g(row['actions'])} | {g(row['steps'])} | {g(row['max_decoys'])} | "
                    f"{g(row['train_vector'], '{:.3f}')} / {g(row['train_graph'], '{:.3f}')} | "
                    f"{g(row['mem_vector'], '{:,.0f}')} / {g(row['mem_graph'], '{:,.0f}')} | "
                    f"{row['runs_vector']} / {row['runs_graph']} |")
    out.write_text("\n".join(rows) + "\n")
    out.with_suffix(".json").write_text(json.dumps(dump, indent=2, default=str))
    return dump


def table_ablation(results: Path, out: Path) -> dict:
    rows = ["# T3 — Ablation / stability on vector × BFSServerDowntime (3 seeds)", "",
            "Post-crossing statistics of the trailing-10 return (control 986.7). "
            "`%above` = share of post-crossing episodes above the control; `late` = "
            "last 200 episodes; penalties = −5,000 decoy-limit penalties per run.", ""]
    dump = {}
    for suffix, title in (("", "1,050 episodes (52.5k env steps)"),
                          ("_i5000", "5,000 episodes (250k env steps)")):
        rows += [f"## {title}", "",
                 "| arm | seeds | crossed | cross env-steps | post median | post sd | %above | "
                 "late median | late sd | limit penalties |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for arm, label in LADDER:
            rr = runs_for(results, arm.rsplit("_", 1)[0], "vector", "BFSServerDowntime",
                          suffix=suffix) if arm != "ez_vector" else \
                 runs_for(results, "ez", "vector", "BFSServerDowntime", suffix=suffix)
            if not rr:
                continue
            ss = [run_stats(d) for d in rr]
            crossed = [s for s in ss if s["cross_it"] is not None]

            def pm(k, fm=".0f"):
                v = [s[k] for s in ss if s.get(k) is not None]
                if not v:
                    return "--"
                return f"{st.mean(v):{fm}}" if len(v) == 1 else f"{st.mean(v):{fm}} ± {st.pstdev(v):{fm}}"
            dump[f"{arm}{suffix}"] = ss
            rows.append(f"| {label} | {len(ss)} | {len(crossed)}/{len(ss)} | {pm('cross_steps')} | "
                        f"{pm('post_median')} | {pm('post_sd')} | {pm('pct_above')} | "
                        f"{pm('late_median')} | {pm('late_sd')} | {pm('cliff')} |")
        rows.append("")
    out.write_text("\n".join(rows))
    out.with_suffix(".json").write_text(json.dumps(dump, indent=2, default=str))
    return dump


# --------------------------------------------------------------------------- #
# figures
# --------------------------------------------------------------------------- #
def fig_headline(results: Path, p15: str, out: Path):
    fig, axes = plt.subplots(1, len(SCOREABLE), figsize=(3.4 * len(SCOREABLE), 3.3),
                             squeeze=False, sharey=True)
    fig.patch.set_facecolor("white")
    for k, col in enumerate(SCOREABLE):
        ax = axes[0][k]
        _draw_cell(ax, runs_for(results, p15, "vector", col), ppo_file(results, 15, col),
                   "vector", C["vector"], ctl_label=(k == 0))
        ax.set_title(col, fontsize=10, color=C["ink"])
        ax.set_xlabel("environment steps (log)", fontsize=9, color=C["ink2"])
        if k == 0:
            ax.set_ylabel("return (trailing-10, symlog)", fontsize=9, color=C["ink2"])
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=8, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    _save(fig, out)


def fig_modality(results: Path, p15: str, out: Path):
    fig, axes = plt.subplots(len(SCOREABLE), len(ARMS5),
                             figsize=(3.3 * len(ARMS5), 2.6 * len(SCOREABLE)),
                             squeeze=False, sharey="row")
    fig.patch.set_facecolor("white")
    for i, col in enumerate(SCOREABLE):
        for j, arm in enumerate(ARMS5):
            ax = axes[i][j]
            rr = runs_for(results, p15, arm, col)
            _draw_cell(ax, rr, ppo_file(results, 15, col), arm, C[arm], ctl_label=(j == 0))
            if not rr:
                ax.text(0.5, 0.5, "not run", transform=ax.transAxes, ha="center",
                        va="center", color=C["ink2"])
            if i == 0:
                ax.set_title(arm, fontsize=10, color=C["ink"])
            if j == 0:
                ax.set_ylabel(f"{col}\nreturn (symlog)", fontsize=8, color=C["ink"])
            if i == len(SCOREABLE) - 1:
                ax.set_xlabel("environment steps (log)", fontsize=8, color=C["ink2"])
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, 0.985))
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    _save(fig, out)


def _hosts_axis(ax):
    ax.set_xscale("log"); ax.set_xticks(SIZES); ax.set_xticklabels([str(n) for n in SIZES])
    ax.xaxis.set_minor_formatter(NullFormatter()); ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.set_xlim(SIZES[0] * 0.8, SIZES[-1] * 1.25)


def fig_scaling(results: Path, p15: str, pN: str, sweep: Path, data_root: Path, out: Path):
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.6))
    fig.patch.set_facecolor("white")
    for j, col in enumerate(SCOREABLE):
        ax = axes[0][j]; _style(ax); ymax = 1.0
        for arm in ARMS2:
            xs, ms, sds = [], [], []
            for N in SIZES:
                c = agg_cell(runs_for(results, p15 if N == 15 else pN, arm, col, N))
                if c.get("mean") is not None:
                    xs.append(N); ms.append(c["mean"]); sds.append(c["sd"] or 0.0)
            if xs:
                ax.errorbar(xs, ms, yerr=sds, fmt="-o", color=C[arm], lw=2, ms=6,
                            capsize=3, label=f"ours: {arm}")
                ymax = max(ymax, max(m + s for m, s in zip(ms, sds)))
        pxs, pys = [], []
        for N in SIZES:
            s = ppo_steps(ppo_file(results, N, col))
            if isinstance(s, int):
                pxs.append(N); pys.append(s)
        if pxs:
            ax.plot(pxs, pys, "-s", color=C["ppo"], lw=2, ms=6, label="PPO")
            ymax = max(ymax, max(pys))
        _hosts_axis(ax); ax.set_yscale("log"); ax.set_ylim(top=ymax * 4)
        ax.set_title(col, fontsize=10, color=C["ink"])
        ax.set_xlabel("hosts", fontsize=8, color=C["ink2"])
        if j == 0:
            ax.set_ylabel("env steps to reach control (log)", fontsize=8, color=C["ink"])
            ax.legend(frameon=False, fontsize=8)
    # bottom row: ratio PPO/ours, cost, memory, nodes
    per = {N: {a: [run_facts(d) for c in COLS
                   for d in runs_for(results, p15 if N == 15 else pN, a, c, N)] for a in ARMS2}
           for N in SIZES}
    meta = {N: meta_facts(data_root, N) for N in SIZES}
    ax = axes[1][0]; _style(ax)
    for arm in ARMS2:
        xs, ys = [], []
        for N in SIZES:
            rat = []
            for col in SCOREABLE:
                c = agg_cell(runs_for(results, p15 if N == 15 else pN, arm, col, N))
                s = ppo_steps(ppo_file(results, N, col))
                if c.get("mean") and isinstance(s, int):
                    rat.append(s / c["mean"])
            if rat:
                xs.append(N); ys.append(st.median(rat))
        if xs:
            ax.plot(xs, ys, "-o", color=C[arm], lw=2, ms=6, label=f"ours: {arm}")
    _hosts_axis(ax); ax.set_yscale("log")
    ax.set_title("PPO steps / our steps (median over attackers)", fontsize=9, color=C["ink"])
    ax.set_xlabel("hosts", fontsize=8, color=C["ink2"]); ax.legend(frameon=False, fontsize=8)
    panels = [("train_s_per_step", "train seconds per env step", st.median),
              ("gpu_mem_mb", "peak GPU memory (MB)", max)]
    for k, (key, lab, agg) in enumerate(panels, start=1):
        ax = axes[1][k]; _style(ax)
        for arm in ARMS2:
            xs = [N for N in SIZES if any(f.get(key) for f in per[N][arm])]
            ys = [agg([f[key] for f in per[N][arm] if f.get(key)]) for N in xs]
            if xs:
                ax.plot(xs, ys, "-o", color=C[arm], lw=2, ms=6, label=f"ours: {arm}")
        _hosts_axis(ax); ax.set_title(lab, fontsize=9, color=C["ink"])
        ax.set_xlabel("hosts", fontsize=8, color=C["ink2"])
    ax = axes[1][3]; _style(ax)
    for key, lab, mk in (("n_nodes", "IR nodes", "o"), ("n_edges", "edges", "s")):
        xs = [N for N in SIZES if meta[N].get(key)]
        if xs:
            ax.plot(xs, [meta[N][key] for N in xs], "-" + mk, color=C["ink2"], lw=2, ms=6, label=lab)
    _hosts_axis(ax); ax.set_yscale("log"); ax.set_title("what the model sees", fontsize=9)
    ax.set_xlabel("hosts", fontsize=8, color=C["ink2"]); ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    _save(fig, out)


def fig_scale_curves(results: Path, p15: str, pN: str, out: Path):
    nr, nc = len(COLS), len(SIZES)
    fig, axes = plt.subplots(nr, nc, figsize=(3.9 * nc, 2.4 * nr), squeeze=False)
    fig.patch.set_facecolor("white")
    for i, col in enumerate(COLS):
        for j, N in enumerate(SIZES):
            ax = axes[i][j]; drew = False
            for arm in ARMS2:
                rr = runs_for(results, p15 if N == 15 else pN, arm, col, N)
                if rr:
                    _draw_cell(ax, rr, ppo_file(results, N, col) if arm == "vector" else None,
                               arm, C[arm], ctl_label=(arm == "vector"))
                    drew = True
            if not drew:
                _style(ax)
                ax.text(0.5, 0.5, "not run", transform=ax.transAxes, ha="center",
                        va="center", color=C["ink2"])
            if i == 0:
                ax.set_title(f"N = {N} hosts", fontsize=10, color=C["ink"])
            if j == 0:
                ax.set_ylabel(f"{col}\nreturn (symlog)", fontsize=8, color=C["ink"])
            if i == nr - 1:
                ax.set_xlabel("environment steps (log)", fontsize=8, color=C["ink2"])
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, 0.99))
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    _save(fig, out)


def fig_stability(results: Path, out: Path):
    pairs = [("e30n", "return norm. only"), ("ez", "full training config.")]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    fig.patch.set_facecolor("white")
    # (a) seeds overlaid at 5,000 episodes (fallback 1,050)
    ax = axes[0]; _style(ax); ctl = None
    for (pfx, lab), col in zip(pairs, (C["control"], C["vector"])):
        rr = runs_for(results, pfx, "vector", "BFSServerDowntime", suffix="_i5000") or \
             runs_for(results, pfx, "vector", "BFSServerDowntime")
        for k, d in enumerate(rr):
            h = d["history"]; ctl = d.get("control_return", ctl)
            r = np.array([q["return"] for q in h], dtype=float)
            tr = np.convolve(r, np.ones(10) / 10, mode="valid")
            x = np.cumsum([q.get("env_steps", 50) for q in h])[9:]
            ax.plot(x, tr, color=col, lw=0.9, alpha=.75, label=lab if k == 0 else None)
    if ctl:
        ax.axhline(ctl, color="k", ls="--", lw=1, label=f"control {ctl:g}")
    ax.set_xscale("log"); ax.set_yscale("symlog", linthresh=1000)
    ax.set_title("(a) return norm. only vs full config., seeds overlaid", fontsize=10)
    ax.set_xlabel("environment steps (log)", fontsize=8); ax.legend(frameon=False, fontsize=8)
    # (b) rolling sd
    ax = axes[1]; _style(ax)
    for (pfx, lab), col in zip(pairs, (C["control"], C["vector"])):
        rr = runs_for(results, pfx, "vector", "BFSServerDowntime", suffix="_i5000") or \
             runs_for(results, pfx, "vector", "BFSServerDowntime")
        for k, d in enumerate(rr):
            h = d["history"]
            r = np.array([q["return"] for q in h], dtype=float)
            tr = np.convolve(r, np.ones(10) / 10, mode="valid")
            x = np.cumsum([q.get("env_steps", 50) for q in h])[9:]
            w = 100
            if len(tr) > w:
                sd = np.array([tr[t - w:t].std() for t in range(w, len(tr))])
                ax.plot(x[w:], sd, color=col, lw=1.1, alpha=.8, label=lab if k == 0 else None)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_title("(b) rolling sd of the return (window 100)", fontsize=10)
    ax.set_xlabel("environment steps (log)", fontsize=8); ax.legend(frameon=False, fontsize=8)
    # (c) does imagination see the cliff: imagined vs real return on cliff episodes
    ax = axes[2]; _style(ax)
    labels, real, imag = [], [], []
    for arm, lab in LADDER:
        rr = runs_for(results, "ez" if arm == "ez_vector" else arm.rsplit("_", 1)[0],
                      "vector", "BFSServerDowntime")
        if not rr:
            continue
        rk, ik = [], []
        for d in rr:
            h = [q for q in d["history"] if not q.get("prefill") and "ac_return" in q]
            cliff = [q for q in h if q.get("decoy_limit_exceeded", 0) > 0]
            if cliff:
                rk.append(st.median(q["return"] for q in cliff))
                ik.append(st.median(q["ac_return"] for q in cliff))
        if rk:
            labels.append(lab); real.append(st.mean(rk)); imag.append(st.mean(ik))
    if labels:
        y = np.arange(len(labels))
        ax.barh(y - 0.2, real, 0.4, color=C["control"], label="real return, penalty episodes")
        ax.barh(y + 0.2, imag, 0.4, color=C["vector"], label="imagined return, penalty episodes")
        ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=8)
        ax.set_xscale("symlog", linthresh=1000); ax.axvline(0, color="k", lw=0.8)
        ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.set_title("(c) does imagination see the −5,000 decoy-limit penalty?", fontsize=10)
    ax.set_xlabel("median episode return on penalty episodes (symlog)", fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    _save(fig, out)


# --------------------------------------------------------------------------- #
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", type=Path, default=REPO / "results")
    ap.add_argument("--out", type=Path, default=REPO / "results/FINAL")
    ap.add_argument("--prefix15", default="ez", help="N=15 run prefix (ez | e30n for a dry run)")
    ap.add_argument("--prefixN", default="ez", help="N>15 run prefix (ez | sc for a dry run)")
    ap.add_argument("--sweep", type=Path, default=REPO / "src/configs/runs/scale.yaml")
    ap.add_argument("--data-root", type=Path, default=REPO)
    ap.add_argument("--tables", action="store_true")
    ap.add_argument("--figures", action="store_true")
    a = ap.parse_args(argv)
    if not a.tables and not a.figures:
        a.tables = a.figures = True
    a.out.mkdir(parents=True, exist_ok=True)
    if a.tables:
        table_modality(a.results, a.prefix15, a.out / "T1_modality.md")
        table_scale(a.results, a.prefix15, a.prefixN, a.sweep, a.data_root, a.out / "T2_scale.md")
        table_ablation(a.results, a.out / "T3_ablation.md")
        for t in ("T1_modality", "T2_scale", "T3_ablation"):
            print(f"wrote {a.out / t}.md")
    if a.figures:
        fig_headline(a.results, a.prefix15, a.out / "F1_headline.png")
        fig_modality(a.results, a.prefix15, a.out / "F2_modality.png")
        fig_scaling(a.results, a.prefix15, a.prefixN, a.sweep, a.data_root, a.out / "F3_scaling.png")
        fig_scale_curves(a.results, a.prefix15, a.prefixN, a.out / "F4_scale_curves.png")
        fig_stability(a.results, a.out / "F5_stability.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
