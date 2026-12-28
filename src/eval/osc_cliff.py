"""Does imagination see the cliff? RUNS IN .venvs/modeling, torch-free.

Per run, from dreamer_*.json history only: real `return` vs imagined
`ac_return` (the lambda-return the actor optimised that iteration), split by
whether the episode hit the -5000 cap (`decoy_limit_exceeded` > 0).

If imagined return is flat and positive while real return crashes on cliff
episodes, the world model does not represent the cliff and the actor cannot
learn to avoid it inside imagination.  If imagined return drops with the real
one, the model sees it and the cycling is on the actor side.
"""
from __future__ import annotations
import argparse, glob, json, statistics as st
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]

def corr(x, y):
    if len(x) < 3: return None
    mx, my = st.mean(x), st.mean(y)
    sx, sy = st.pstdev(x), st.pstdev(y)
    if sx == 0 or sy == 0: return None
    return sum((a-mx)*(b-my) for a, b in zip(x, y)) / (len(x)*sx*sy)

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--glob", default="results/e30[nwscfulegh]_vector_BFSServerDowntime_s[0-9]")
    a = ap.parse_args(argv)
    print(f"{'run':40s} {'n':>5s} {'cliff%':>6s} | {'real:clean':>10s} {'real:cliff':>10s} | "
          f"{'imag:clean':>10s} {'imag:cliff':>10s} {'imag<0%':>7s} | {'corr':>5s}")
    for d in sorted(glob.glob(str(REPO / a.glob))):
        fs = sorted(glob.glob(f"{d}/dreamer_*.json"))
        if not fs: continue
        h = [r for r in json.load(open(fs[0]))["history"] if not r.get("prefill") and "ac_return" in r]
        if not h: continue
        real = [r["return"] for r in h]; imag = [r["ac_return"] for r in h]
        cliff = [r.get("decoy_limit_exceeded", 0) > 0 for r in h]
        rc = [v for v, c in zip(real, cliff) if not c]; rk = [v for v, c in zip(real, cliff) if c]
        ic = [v for v, c in zip(imag, cliff) if not c]; ik = [v for v, c in zip(imag, cliff) if c]
        med = lambda v: f"{st.median(v):10.0f}" if v else f"{'--':>10s}"
        c = corr(real, imag)
        print(f"{Path(d).name:40s} {len(h):5d} {100*sum(cliff)/len(h):5.0f}% | {med(rc)} {med(rk)} | "
              f"{med(ic)} {med(ik)} {100*sum(v<0 for v in imag)/len(imag):6.0f}% | "
              f"{('--' if c is None else f'{c:5.2f}'):>5s}")
    print("\nreal/imag = median episode return, real vs imagined (ac_return), on clean vs cliff episodes")
    print("imag<0%  = share of iterations where the imagined return was negative at all")
    print("corr     = per-episode correlation of imagined vs real return")
if __name__ == "__main__":
    raise SystemExit(main())
