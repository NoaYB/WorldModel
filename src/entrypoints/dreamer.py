"""CLI for the concurrent (DreamerV3-style) arm. RUNS IN .venvs/modeling.

    bash scripts/dreamer.sh smoke     # 2 iterations, no training -- proves the pipe
    bash scripts/dreamer.sh run       # the loop

Spawns `entrypoints/env_server` in the cyberwheel venv; one stack per process.
Implementation in `online/driver.py`; rationale in `src/online/README.md`.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from config import schema
from online.driver import run

REPO = Path(__file__).resolve().parents[2]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Concurrent world-model training")
    p.add_argument("--stage", default="dreamer")
    p.add_argument("--iterations", type=int, default=200)
    # DreamerV3's replay ratio: gradient steps per collected episode. 0 collects
    # without training, which is how we check the loop reproduces the offline
    # evaluation rather than perturbing it.
    p.add_argument("--train-ratio", type=int, default=8)
    p.add_argument("--behaviour", action="store_true", default=True,
                   help="also take actor-critic steps (default on)")
    p.add_argument("--no-behaviour", dest="behaviour", action="store_false")
    p.add_argument("--eval-every", type=int, default=25,
                   help="iterations between G3 re-measurement + checkpoint")
    p.add_argument("--capacity", type=int, default=None,
                   help="max ONLINE episodes retained (the seeded pretraining "
                        "pool is never evicted); default unbounded")
    p.add_argument("--replay-mix", type=float, default=0.5,
                   help="online share of every batch. Uniform sampling over the "
                        "union would make on-policy data vanish -- one new "
                        "episode against 5,795 seeded ones is 0.017%% of the "
                        "buffer")
    p.add_argument("--control-return", type=float, default=None,
                   help="deploy_then_stop return on this attacker, the "
                        "adaptation yardstick; default: read it from the g5 "
                        "results for the same experiment and run-id")
    p.add_argument("--resume-offline", action="store_true", default=True,
                   help="warm-start the world model from the offline checkpoint")
    p.add_argument("--from-scratch", dest="resume_offline", action="store_false")
    # --from-scratch alone is NOT online-from-scratch. It skips the CHECKPOINT;
    # the replay buffer is seeded from arrays.npz regardless (driver.py:249), so
    # half of every batch would still be offline data. Every dreamer_*.json on
    # disk has n_seeded > 0 -- this repo has never run a genuinely from-zero
    # loop. Both flags together are what makes the PPO comparison symmetric.
    p.add_argument("--no-seed", action="store_true",
                   help="start with an EMPTY buffer: no offline episodes at "
                        "all. Use WITH --from-scratch for a true online run")
    # DreamerV3 prefills with a random policy before the first gradient step.
    # Without it the first update sees a single 50-step episode. These steps are
    # real environment interaction and ARE counted on the x-axis.
    p.add_argument("--prefill", type=int, default=0,
                   help="episodes collected with a RANDOM policy before "
                        "training starts (DreamerV3 prefill)")
    # environment child
    # DISK IS A REAL CONSTRAINT. Each online checkpoint is the world model plus
    # Adam's moments (2x params) plus actor/critic and their optimisers -- ~1 GB
    # on the `all` arm. Written every --eval-every iterations, a 1000-episode
    # cell produced ~40 GB, and a 35-cell grid ~1.4 TB. That filled the disk and
    # killed runs mid-flight with an unhelpful `torch.save` iostream error.
    p.add_argument("--keep-last", type=int, default=1,
                   help="online checkpoints to retain per run; older ones are "
                        "deleted as new ones land. 0 = keep everything")
    p.add_argument("--run-id", default=None)
    p.add_argument("--sweep", type=Path, default=None)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--cyberwheel-python", type=Path,
                   default=REPO / ".venvs/cyberwheel/bin/python")
    schema.add_cli(p)
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    return run(schema.from_cli(args), args)


if __name__ == "__main__":
    sys.exit(main())
