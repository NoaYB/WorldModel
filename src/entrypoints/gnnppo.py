"""CLI for the GNN-PPO baseline. RUNS IN .venvs/modeling.

    PYTHONPATH=src .venvs/modeling/bin/python -m entrypoints.gnnppo -c gp_graph \
        run.name=gp_graph_BFSServerDowntime_s1 compute.seed=1 \
        --iterations 1050 --sweep src/configs/runs/phase1.yaml \
        --run-id p1_bfssd_perfect_late --control-return 986.7 --seed 100003

Same flags as `entrypoints.dreamer` where they apply; there is no --prefill,
--train-ratio or --eval-every because PPO has no replay, no random prefill and
no imagination gate. `--iterations` is the TOTAL number of episodes and must
equal the world-model arm's prefill + iterations for the same cell.
Implementation in `online/ppo_driver.py`.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from config import schema
from online.ppo_driver import run

REPO = Path(__file__).resolve().parents[2]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="GNN-PPO baseline (graph encoder + PPO, no world model)")
    p.add_argument("--stage", default="gnnppo")
    p.add_argument("--iterations", type=int, default=1050,
                   help="episodes collected and trained on; = prefill + iterations of the matching world-model cell")
    p.add_argument("--control-return", type=float, default=None,
                   help="deploy_then_stop return on this attacker (the crossing bar)")
    p.add_argument("--keep-last", type=int, default=1, help="checkpoints retained per run; 0 = keep all")
    p.add_argument("--run-id", default=None)
    p.add_argument("--sweep", type=Path, default=None)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--seed", type=int, default=None, help="environment seed (S * 100003 by convention)")
    p.add_argument("--cyberwheel-python", type=Path, default=REPO / ".venvs/cyberwheel/bin/python")
    schema.add_cli(p)
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    return run(schema.from_cli(args), args)


if __name__ == "__main__":
    sys.exit(main())
