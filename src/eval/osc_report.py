"""OSC verdict: which DreamerV3 mechanism settles the post-crossing oscillation?

RUNS ONLY IN .venvs/modeling. Torch-free -- reads JSON.

Every arm is one mechanism applied ALONE on top of the retnorm baseline
(e30n_vector), 3 seeds each, so an effect is attributable to that mechanism.
The metric is what happens AFTER the first crossing -- median, spread and time
above the control -- never steps-to-cross (crossing already works) and never
prediction accuracy (rank correlation with return is 0.0).

Variance alone cannot tell "stable and good" from "stuck and bad": the base
BFSSD run had a LOWER post-sd than retnorm while sitting at a median of -3,085.
So the median is printed beside the spread, always.
"""

from __future__ import annotations

import argparse
import glob
import json
import statistics as st
from pathlib import Path

from eval.sweep_table import CROSS_WINDOW, crossing_iteration

REPO = Path(__file__).resolve().parents[2]
ARMS = ["e30n_vector", "e30w_vector", "e30s_vector", "e30c_vector", "e30f_vector",
        "e30u_vector", "e30l_vector", "e30e_vector", "e30g_vector", "e30h_vector"]
LABEL = {"e30n_vector": "retnorm (bar)", "e30w_vector": "+traj_weight",
         "e30s_vector": "+slowreg", "e30c_vector": "+grad_clip 10",
         "e30f_vector": "full recipe", "e30u_vector": "+lr warmup",
         "e30l_vector": "+lr cosine decay", "e30e_vector": "reward: events",
         "e30g_vector": "reward: balanced regr.", "e30h_vector": "reward: hybrid",
         # FINAL recipe + EMERALD arms
         "ez_vector": "FINAL GRU (bar)", "ez_k8_vector": "GRU + 8 tokens",
         "ez_tssm64_vector": "TSSM ctx64 (pooled)", "ez_tssm64k8_vector": "TSSM ctx64 + 8 tokens",
         "ez_tssm16_vector": "TSSM ctx16", "ez_tssm32_vector": "TSSM ctx32",
         "ez_tssm128_vector": "TSSM ctx128",
         "ez_graph": "FINAL GRU graph", "ez_vecgraph": "FINAL GRU vec+graph",
         "ez_text": "FINAL GRU text", "ez_all": "FINAL GRU all",
         "ez_tssm16_graph": "TSSM ctx16 graph", "ez_tssm16_vecgraph": "TSSM ctx16 vec+graph",
         "ez_tssm16_text": "TSSM ctx16 text", "ez_tssm16_all": "TSSM ctx16 all"}
CELLS = ["BFSServerDowntime", "Exfiltration"]
LATE = 200            # episodes at the end of the run for the "late" statistics


def load(run: str, results: Path):
    fs = sorted(glob.glob(str(results / run / "dreamer_*.json")))
    return json.loads(Path(fs[0]).read_text()) if fs else None


def trailing(r, w=CROSS_WINDOW):
    return [sum(r[i - w + 1:i + 1]) / w for i in range(w - 1, len(r))]


def run_stats(d: dict) -> dict:
    h = d["history"]
    r = [x["return"] for x in h]
    ctl = d.get("control_return")
    tr = trailing(r)
    i = crossing_iteration(h, ctl)
    out = {"n": len(r), "ctl": ctl, "cross_it": i,
           "cross_steps": None, "post_median": None, "post_sd": None,
           "pct_above": None, "late_median": None, "late_sd": None,
           "final": tr[-1] if tr else None,
           "cliff": sum(x.get("decoy_limit_exceeded", 0) for x in h)}
    if i is None:
        return out
    out["cross_steps"] = int(sum(x.get("env_steps", 50) for x in h if x["iteration"] <= i))
    post = tr[max(i - (CROSS_WINDOW - 1), 0):]
    late = tr[-LATE:]
    out.update({
        "post_median": st.median(post),
        "post_sd": st.pstdev(post) if len(post) > 1 else 0.0,
        "pct_above": 100.0 * sum(1 for v in post if v > ctl) / max(len(post), 1),
        "late_median": st.median(late),
        "late_sd": st.pstdev(late) if len(late) > 1 else 0.0,
    })
    return out


def agg(vals):
    v = [x for x in vals if x is not None]
    if not v:
        return None, None
    return st.mean(v), (st.pstdev(v) if len(v) > 1 else 0.0)


def fmt(x, spec=".0f"):
    return "--" if x is None else format(x, spec)


def fmt_pm(m, s, spec=".0f"):
    return "--" if m is None else f"{format(m, spec)} ± {format(s, spec)}"


def collect(results: Path, arms, cells, suffix: str = ""):
    """Runs named <arm>_<cell>_s<N><suffix>. The suffix selects a budget
    (`_i5000`); the default selects only the 1000-episode runs."""
    rows = []
    for c in cells:
        for a in arms:
            for p in sorted(results.glob(f"{a}_{c}_s*{suffix}")):
                stem = p.name[:-len(suffix)] if suffix else p.name
                seed = stem.rsplit("_s", 1)[-1]
                if not seed.isdigit():
                    continue
                d = load(p.name, results)
                if not d:
                    continue
                rows.append({"arm": a, "cell": c, "seed": int(seed), "run": p.name,
                             **run_stats(d)})
    return rows


def render(rows, arms, cells) -> str:
    md = ["# OSC — post-crossing stability, per mechanism, over seeds", "",
          "Each arm is ONE mechanism on top of `e30n_vector` (retnorm). Numbers are "
          "the trailing-10 return after the first crossing of the control. "
          "`%above` = share of post-crossing episodes above the control. "
          "`late` = last 200 episodes. Prefill is counted in env steps.", ""]
    for c in cells:
        cr = [r for r in rows if r["cell"] == c]
        if not cr:
            continue
        ctl = next((r["ctl"] for r in cr if r["ctl"]), None)
        md += [f"## {c}  (control {ctl})", "",
               "| arm | seeds | crossed | cross env-steps | post median | post sd | "
               "%above | late median | late sd | cliff hits |",
               "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for a in arms:
            ar = [r for r in cr if r["arm"] == a]
            if not ar:
                continue
            crossed = [r for r in ar if r["cross_it"] is not None]
            cs = agg([r["cross_steps"] for r in ar])
            pm = agg([r["post_median"] for r in ar])
            ps = agg([r["post_sd"] for r in ar])
            pa = agg([r["pct_above"] for r in ar])
            lm = agg([r["late_median"] for r in ar])
            ls = agg([r["late_sd"] for r in ar])
            ch = agg([r["cliff"] for r in ar])
            md.append(f"| **{LABEL.get(a, a)}** | {len(ar)} | {len(crossed)}/{len(ar)} | "
                      f"{fmt_pm(*cs)} | {fmt_pm(*pm)} | {fmt_pm(*ps)} | "
                      f"{fmt_pm(*pa, '.0f')} | {fmt_pm(*lm)} | {fmt_pm(*ls)} | "
                      f"{fmt_pm(*ch)} |")
        md += ["", "<details><summary>per seed</summary>", "",
               "| run | crossed at | cross env-steps | post median | post sd | %above | "
               "late median | late sd | final | cliff hits |",
               "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for r in cr:
            md.append(f"| {r['run']} | {fmt(r['cross_it'])} | {fmt(r['cross_steps'])} | "
                      f"{fmt(r['post_median'])} | {fmt(r['post_sd'])} | "
                      f"{fmt(r['pct_above'])} | {fmt(r['late_median'])} | "
                      f"{fmt(r['late_sd'])} | {fmt(r['final'])} | {r['cliff']} |")
        md += ["", "</details>", ""]

        # The verdict, mechanically: an arm counts only if every seed crossed and
        # the mean post-median is above the control. Among those, rank by late
        # sd (lower) and %above (higher). Both are printed; the reader decides.
        ok = []
        for a in arms:
            ar = [r for r in cr if r["arm"] == a]
            if not ar or any(r["cross_it"] is None for r in ar):
                continue
            pm, _ = agg([r["post_median"] for r in ar])
            if pm is None or (ctl is not None and pm <= ctl):
                continue
            ok.append((a, agg([r["late_sd"] for r in ar])[0],
                       agg([r["pct_above"] for r in ar])[0]))
        if ok:
            by_sd = sorted(ok, key=lambda t: t[1])
            by_ab = sorted(ok, key=lambda t: -t[2])
            md += [f"**{c}:** lowest late sd = `{LABEL[by_sd[0][0]]}` "
                   f"({by_sd[0][1]:.0f}); highest %above = `{LABEL[by_ab[0][0]]}` "
                   f"({by_ab[0][2]:.0f}%). Arms whose median sits at or below the "
                   f"control are excluded from this line (stuck, not stable).", ""]
        else:
            md += [f"**{c}:** no arm has every seed crossed with a post median above "
                   f"the control yet.", ""]
    md += ["## Reading this", "",
           "- The bar is `retnorm (bar)`: its seed spread is the noise floor any "
           "mechanism must clear. A difference inside one sd of the bar is not a result.",
           "- `post sd` down AND `%above` up AND median above control = settled.",
           "- `post sd` down with median at/below control = stuck. Not a fix.",
           "- If `full recipe` still oscillates on every seed, the DreamerV3 recipe "
           "is complete and the finding is about the reward geometry "
           "(+100 vs a −5000 cliff), not the optimiser.", ""]
    return "\n".join(md)


def repro(results: Path) -> int:
    base = load("e30_vector_BFSServerDowntime", results)
    rep = load("e30r2_vector_BFSServerDowntime", results)
    if not base or not rep:
        print("need both e30_vector_BFSServerDowntime and e30r2_vector_BFSServerDowntime")
        return 2
    x = [r["return"] for r in base["history"]]
    y = [r["return"] for r in rep["history"]]
    n = min(len(x), len(y))
    print(f"baseline n={len(x)}  repro n={len(y)}")
    if x[:n] == y[:n]:
        print("IDENTICAL -- the OSC changes did not move the default path")
        return 0
    d = next(i for i in range(n) if x[i] != y[i])
    print(f"DIFFERENT at iteration {d}: {x[d]} vs {y[d]}")
    print("The default path changed. No arm comparison is valid until this is explained.")
    return 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", type=Path, default=REPO / "results")
    ap.add_argument("--out", type=Path, default=REPO / "results/OSC/REPORT.md")
    ap.add_argument("--arms", nargs="*", default=ARMS)
    ap.add_argument("--cells", nargs="*", default=CELLS)
    ap.add_argument("--repro", action="store_true",
                    help="only check the default path is unchanged")
    ap.add_argument("--suffix", default="",
                    help="run-name suffix selecting a budget, e.g. _i5000")
    a = ap.parse_args(argv)
    if a.repro:
        return repro(a.results)
    if a.suffix and a.out == REPO / "results/OSC/REPORT.md":
        a.out = REPO / f"results/OSC/REPORT{a.suffix}.md"
    rows = collect(a.results, a.arms, a.cells, a.suffix)
    if not rows:
        print(f"no runs under {a.results} matching <arm>_<cell>_s<N>"); return 2
    txt = render(rows, a.arms, a.cells)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(txt)
    (a.out.parent / "osc.json").write_text(json.dumps(rows, indent=2))
    print(txt)
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
