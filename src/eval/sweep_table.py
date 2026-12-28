"""Assemble the zero-shot sweep into one table. RUNS IN .venvs/modeling.

`bash scripts/sweep.sh table`

Reads only what the earlier stages wrote and computes nothing new -- the same
discipline as entrypoints/evaluate_wm.py, and for the same reason: Phase 0's
train/eval metric disagreement came from recomputing a number in a second place.

A point that has not been measured is printed as `--`, never as a zero or an
omitted row. A curve with a silent hole in it reads as a curve.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

log = logging.getLogger(__name__)

CURVE = ["div_n1", "div_n2", "div_n3", "div_n4"]


def _load(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


CROSS_WINDOW = 10


def crossing_iteration(history: list[dict], control: float | None,
                       window: int = CROSS_WINDOW) -> int | None:
    """First iteration whose trailing-`window` mean return beats the control.

    THE CANONICAL DEFINITION of "adapted". `online/driver.py` imports this rather
    than keeping its own copy: a table and a driver disagreeing about what
    adaptation means is exactly the class of bug that produced the empty column
    this function exists to fill.

    A single episode above the bar is noise -- returns on one attacker span
    thousands -- so the bar is a trailing mean.

    Returns None when the crossing is UNDEFINED, which is not the same as "never
    crossed". `control <= 0` is undefined: BruteForce and DFSImpact have a control
    return of exactly 0 because red never touches a decoy, so any policy scoring
    >= 0 would "cross" trivially and the number would mean nothing.
    """
    if control is None or control <= 0 or len(history) < window:
        return None
    r = [h["return"] for h in history]
    for i in range(window - 1, len(r)):
        if sum(r[i - window + 1:i + 1]) / window > control:
            return int(history[i]["iteration"])
    return None


def _longest_measured(ce: dict) -> tuple[int | None, float | None]:
    """(horizon, changed_accuracy) at the longest horizon with CHANGED cells.

    `changed_accuracy` is NaN when n_changed is 0: nothing changed over that
    horizon, so there was nothing to be right or wrong about. Printing that as a
    number would turn "unmeasured" into "bad".
    """
    ok = [int(k) for k, m in ce.items()
          if m.get("n_changed") and m["changed_accuracy"] == m["changed_accuracy"]]
    if not ok:
        return None, None
    h = max(ok)
    return h, ce[str(h)]["changed_accuracy"]


def collect(results: Path, tag: str) -> dict:
    """Everything measured for one sweep point."""
    d = results / tag
    wm = _load(d / "worldmodel.json") or {}
    ss = wm.get("split_summary") or {}
    held = wm.get("heldout") or {}
    hce = held.get("compounding_error") or {}
    row = {
        "tag": tag,
        "train_families": ss.get("train_families") or [],
        "heldout_families": ss.get("heldout_families") or held.get("families") or [],
        "n_train_episodes": ss.get("n_train_episodes"),
        "budget": ss.get("budget"),
        "val_changed": wm.get("best_changed_accuracy"),
        "heldout_changed": held.get("changed_accuracy"),
        "heldout_baseline": held.get("baseline_changed_accuracy"),
        # G4b: does IMAGINATION survive the shift, or only copy-forward?
        # Longest horizon that actually had CHANGED cells -- changed_accuracy is
        # NaN when n_changed is 0, and reporting that as a low score would be a
        # measurement claim about a split that measured nothing.
        "heldout_g3": (_g3 := _longest_measured(hce))[1],
        "heldout_g3_horizon": _g3[0],
        "heldout_g3_batches": held.get("compounding_error_batches"),
        "heldout_g3_skipped": held.get("compounding_error_skipped_batches"),
        "per_family": {},
    }
    for fam in row["heldout_families"]:
        e = {}
        g5 = _load(d / f"g5_{fam}.json")
        if g5:
            e["ratio_to_control"] = g5.get("ratio_to_control")
            e["worldmodel_return"] = g5.get("worldmodel_return")
            e["control_return"] = g5.get("control_return")
            pol = (g5.get("policies") or {})
            for k in ("worldmodel", "deploy_then_stop"):
                hi = (pol.get(k) or {}).get("hosts_impacted")
                if hi:
                    e[f"hosts_impacted_{k}"] = hi.get("mean")
        # Match the adapt run to THIS family by the env run_id recorded in the
        # g5 file, not by filename. A curve point holds out two families and so
        # has two dreamer files; globbing and overwriting assigned both runs to
        # both families.
        env_run = ((g5 or {}).get("env") or {}).get("run_id")
        for f in sorted(d.glob(f"dreamer_{tag}_*.json")):
            dr = _load(f) or {}
            if env_run and (dr.get("config") or {}).get("run_id") != env_run:
                continue
            hist = dr.get("history") or []
            if not hist:
                continue
            e["adapt_iterations"] = len(hist)
            e["adapt_first_return"] = hist[0].get("return")
            e["adapt_last10_mean"] = (
                sum(h["return"] for h in hist[-10:]) / len(hist[-10:]))
            e["adapt_best10_mean"] = max(
                sum(h["return"] for h in hist[i:i + 10]) / len(hist[i:i + 10])
                for i in range(max(1, len(hist) - 9)))
            # DERIVED, not read. The stored value is null for every run made
            # before driver._control_return was fixed: it searched for
            # g5_<run_id>.json while the g5 stage writes g5_<family>.json, found
            # nothing, and recorded no crossing. The histories were always
            # intact, so the number recomputes offline.
            ctl = e.get("control_return")
            stored = dr.get("episodes_to_control")
            derived = crossing_iteration(hist, ctl)
            if stored is not None and derived is not None and stored != derived:
                log.warning("%s/%s: stored crossing %s != derived %s -- using "
                            "derived", tag, fam, stored, derived)
            e["episodes_to_control"] = derived if stored is None else stored
            # "measured and never got there" is a RESULT; "undefined or not run"
            # is an absence. Collapsing them hides the one adaptation failure.
            e["crossing_defined"] = ctl is not None and ctl > 0
            e["seconds_to_control"] = dr.get("seconds_to_control")
            e["env_steps_to_control"] = dr.get("env_steps_to_control")
            e["total_seconds"] = dr.get("total_seconds")
        row["per_family"][fam] = e
    return row


def _cross(e: dict) -> str:
    """A number, `NEVER` (measured, did not cross), or `--` (undefined/not run)."""
    if not e.get("crossing_defined"):
        return "--"
    v = e.get("episodes_to_control")
    return str(v) if v is not None else "NEVER"


def _f(x, spec=".3f", dash="--"):
    if x is None or (isinstance(x, float) and x != x):     # None or NaN
        return dash
    return format(x, spec)


def render(rows: list[dict]) -> str:
    md = ["# Zero-shot transfer across attacker families", "",
          "Every point trains on a FIXED episode budget split evenly across its "
          "families, so a difference along the curve is diversity and not data "
          "volume. `--` means not measured; it is never a zero.", ""]

    curve = [r for r in rows if r["tag"] in CURVE]
    if curve:
        md += ["## The diversity curve", "",
               "| point | train families | N | train eps | val changed | "
               "held-out changed | vs copy-prev | held-out G3 |",
               "|---|---|---:|---:|---:|---:|---:|---:|"]
        for r in sorted(curve, key=lambda r: r["tag"]):
            md.append(
                f"| {r['tag']} | {', '.join(r['train_families']) or '--'} | "
                f"{len(r['train_families'])} | {_f(r['n_train_episodes'], 'd')} | "
                f"{_f(r['val_changed'], '.4f')} | {_f(r['heldout_changed'], '.4f')} | "
                f"{_f(r['heldout_baseline'], '.4f')} | "
                f"{_f(r['heldout_g3'], '.3f')}"
                + (f" (h={r['heldout_g3_horizon']})" if r["heldout_g3"] else "")
                + " |")
        md += ["", "### Zero-shot and adaptation, in the real environment", "",
               "| point | attacker | zero-shot return | control | **ratio** | "
               "**eps to control** | sec | env steps | hosts impacted (wm / ctl) |",
               "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
        for r in sorted(curve, key=lambda r: r["tag"]):
            for fam, e in sorted(r["per_family"].items()):
                md.append(
                    f"| {r['tag']} | {fam} | {_f(e.get('worldmodel_return'), '.1f')} | "
                    f"{_f(e.get('control_return'), '.1f')} | "
                    f"**{_f(e.get('ratio_to_control'))}** | "
                    f"**{_cross(e)}** | {_f(e.get('seconds_to_control'), '.0f')} | "
                    f"{_f(e.get('env_steps_to_control'), 'd')} | "
                    f"{_f(e.get('hosts_impacted_worldmodel'), '.1f')} / "
                    f"{_f(e.get('hosts_impacted_deploy_then_stop'), '.1f')} |")
        md.append("")

    loo = [r for r in rows if r["tag"].startswith("loo_")]
    if loo:
        md += ["## Leave-one-out breadth", "",
               "Each attacker held out in turn, trained on the other five at the "
               "same budget. This is the per-attacker table one held-out family "
               "cannot give.", "",
               "| held out | held-out changed | vs copy-prev | held-out G3 | "
               "zero-shot | control | **ratio** | **eps to control** | best-10 |",
               "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for r in sorted(loo, key=lambda r: r["tag"]):
            fam = (r["heldout_families"] or ["?"])[0]
            e = r["per_family"].get(fam, {})
            md.append(
                f"| {fam} | {_f(r['heldout_changed'], '.4f')} | "
                f"{_f(r['heldout_baseline'], '.4f')} | {_f(r['heldout_g3'])} | "
                f"{_f(e.get('worldmodel_return'), '.1f')} | "
                f"{_f(e.get('control_return'), '.1f')} | "
                f"**{_f(e.get('ratio_to_control'))}** | "
                f"**{_cross(e)}** | {_f(e.get('adapt_best10_mean'), '.0f')} |")
        md.append("")

    seeds = [r for r in rows if "_s" in r["tag"] and r["tag"].split("_s")[-1].isdigit()]
    if seeds:
        md += ["## Seeds on the headline point", "",
               "`compute.seed` reseeds the EPISODE SPLIT as well as the weights "
               "(worldmodel.py:150), so this is init+split variance -- not "
               "initialisation noise.", "",
               "| tag | held-out changed | zero-shot ratio |", "|---|---:|---:|"]
        for r in sorted(seeds, key=lambda r: r["tag"]):
            ratios = [e.get("ratio_to_control") for e in r["per_family"].values()
                      if e.get("ratio_to_control") is not None]
            md.append(f"| {r['tag']} | {_f(r['heldout_changed'], '.4f')} | "
                      f"{_f(sum(ratios) / len(ratios) if ratios else None)} |")
        md.append("")

    md += ["## How to read this", "",
           "**Every number here is n=1.** Three seeds on the headline point give "
           "frozen zero-shot ratios of 1.35 / 0.81 / -26.92 while the world model "
           "holds to three decimals (G2 0.8337/0.8322/0.8357) -- so the variance "
           "lives entirely in the actor. Adaptation has NEVER been run across "
           "seeds, so the `eps to control` column carries no error bars either.",
           "",
           "**`eps to control` is derived, not stored.** It is the first episode "
           "whose trailing-10 mean beats the control. `NEVER` means measured and "
           "did not cross in the run's length; `--` means undefined -- which "
           "includes every row where the control itself scores 0.",
           "",
           "**Ratio to control is the number.** Cyberwheel has no absolute "
           "\"solved\" threshold the way LunarLander has 200 -- the reward "
           "function, episode length, network and red strategy are all config "
           "choices, so a raw return is meaningless on its own. "
           "`deploy_then_stop` is strategy-AGNOSTIC, so it costs the same on "
           "every attacker and the ratio is comparable across families.",
           "",
           "**Zero-shot and adaptation are different claims.** The zero-shot "
           "column is measured with weights FROZEN. `eps to control` comes from "
           "the Dreamer loop, which trains on episodes from the target attacker "
           "-- that is adaptation by construction and is not a zero-shot number.",
           "",
           "**Held-out G3 is the one that gates the actor.** The actor learns "
           "entirely inside imagined rollouts, so one-step held-out accuracy can "
           "look healthy on copy-forward alone while there is nothing to imagine "
           "with. If `heldout_g3_batches` is small relative to "
           "`heldout_g3_skipped`, the number is unmeasured, not low.",
           "",
           "**Reward measures decoy engagement, not damage prevented.** "
           "`reward_red_delay` pays +100 when red hits a decoy and has NO term "
           "for red compromising a real host. `hosts impacted` is the "
           "supplementary column that says whether defending meant defending.",
           ]
    return "\n".join(md) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Assemble the zero-shot sweep")
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--tags", nargs="*", default=None)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    tags = a.tags or sorted(
        p.name for p in a.results.iterdir()
        if p.is_dir() and (p.name.startswith(("div_n", "loo_")))
        and (p / "worldmodel.json").exists())
    if not tags:
        log.error("no sweep points under %s -- run `sweep.sh curve` first",
                  a.results)
        return 2
    rows = [collect(a.results, t) for t in tags]
    out = a.out or a.results / "sweep" / "TABLE.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render(rows))
    (out.parent / "sweep.json").write_text(json.dumps(rows, indent=2, default=str))
    log.info("%d points -> %s", len(rows), out)
    print(render(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
