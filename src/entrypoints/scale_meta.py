"""Per-N replay skeleton for the SCALE experiment. RUNS ONLY IN .venvs/cyberwheel.

    bash scripts/wm.sh scale_meta -c base paths.data_dir=data_n100 \
        --sweep src/configs/runs/scale.yaml --run-id sc100_ServerDowntime

WHY THIS EXISTS
    The online loop is from-scratch (--no-seed --from-scratch) but it still reads
    three files from `{data_dir}/phase1/`:

        meta.json    the FROZEN action vocabulary   (online/replay.py:108-110)
        arrays.npz   the seed pool, which --no-seed leaves empty
        edges.json   the host graph for the graph arm (models/build.py:72-92)

    All three are keyed to ONE network: the vocab has 1 + 2*subnets keys and
    the edges index the adapter's node order. A 25/50/100-host network needs its
    own data_dir, and rendering an offline dataset to obtain three small files
    would be the wrong tool. This builds the env once, reads the legal action ids
    and the topology, and writes exactly those files.

THE VOCABULARY IS COMPLETE BY CONSTRUCTION
    `build_action_vocab` (data/sequences.py:97-113) discovers keys from episodes,
    so a short rollout could miss an action and silently shrink the actor's
    output head. Here every legal id of the live env becomes a key, in the same
    `<verb>#<id>` format (sequences.action_key) and the same sort order, so
    `env_server._build_action_map` accepts it unchanged.

WHAT IT REFUSES
    Writing into the real offline dataset root, or over a meta.json that lists
    episodes: both would turn a 5,795-episode dataset into an empty one.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from config import schema

log = logging.getLogger(__name__)
REPO = Path(__file__).resolve().parents[2]



def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Per-N meta/arrays/edges skeleton")
    ap.add_argument("--stage", default="scale_meta")
    ap.add_argument("--sweep", type=Path, required=True)
    ap.add_argument("--run-id", required=True,
                    help="any run of the target size; only its network/max_decoys matter")
    ap.add_argument("--force", action="store_true",
                    help="overwrite a meta.json that already lists episodes")
    schema.add_cli(ap)
    args = ap.parse_args(argv)
    cfg = schema.from_cli(args)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    from obs.adapters.cyberwheel import build_topology
    from obs.render.graph import DEFAULT_CANVAS
    from sim.blue_policies import _legal, action_semantics
    from sim.env_factory import build_env, env_summary
    from sim.rollout import load_sweep

    data = Path(cfg.paths.data_dir)
    out = data / "phase1"
    meta_path = out / "meta.json"
    if meta_path.exists():
        old = json.loads(meta_path.read_text())
        if old.get("episodes") and not args.force:
            raise SystemExit(
                f"{meta_path} lists {len(old['episodes'])} episodes -- not a "
                f"scale_meta skeleton. --force to overwrite anyway.")

    configs = {c.run_id: c for c in load_sweep(args.sweep)}
    if args.run_id not in configs:
        raise SystemExit(f"unknown run-id {args.run_id!r}; have {sorted(configs)}")
    rc = configs[args.run_id]
    slots = rc.adapter_slots()
    if rc.max_decoys > slots:
        raise SystemExit(f"{rc.run_id}: max_decoys {rc.max_decoys} > slots_per_zone "
                         f"{slots}; a deployed decoy would be dropped from the obs")

    # -- the live env: legal ids and their verbs ---------------------------- #
    env, network = build_env(rc)
    env.reset(seed=rc.seed)
    legal = _legal(env.blue_action_mask)
    sem = action_semantics(env)
    unnamed = [i for i in legal if i not in sem]
    if unnamed:
        raise SystemExit(f"legal action ids without a verb: {unnamed}")
    vocab = sorted(f"{sem[i]}#{i}" for i in legal)
    summary = env_summary(env, network)
    if len(vocab) != summary["blue_legal_actions"]:
        raise SystemExit(f"vocab has {len(vocab)} keys but the env reports "
                         f"{summary['blue_legal_actions']} legal actions")

    # -- the topology, in the adapter's node order --------------------------- #
    topo = build_topology(rc.network_config, slots)
    n_hosts, n_sub = summary["n_hosts"], summary["n_subnets"]
    if len(topo.zone_order) != n_sub:
        raise SystemExit(f"topology has {len(topo.zone_order)} zones "
                         f"{topo.zone_order} but the env has {n_sub} subnets "
                         f"{summary['subnets']}")
    expected = n_hosts + n_sub * slots
    if topo.n_nodes != expected:
        raise SystemExit(f"topology has {topo.n_nodes} nodes, expected "
                         f"{n_hosts} hosts + {n_sub} zones x {slots} slots = {expected}")

    # -- write --------------------------------------------------------------- #
    out.mkdir(parents=True, exist_ok=True)
    nodes = list(topo.nodes)
    meta = {
        "action_vocab": vocab,
        "episodes": [],                       # nothing offline: --no-seed only
        "nodes": nodes,
        "zones": {n: topo.zones[n] for n in nodes},
        "n_edges": len(topo.edges),
        "network_config": rc.network_config,
        "canvas": list(DEFAULT_CANVAS),
        "n_frames": 0,
        "n_texts": 0,
        # SCALE facts, so a table can read the recipe off the data root.
        "source": "scale_meta",
        "sweep": str(args.sweep),
        "run_id": rc.run_id,
        "n_hosts": n_hosts,
        "n_subnets": n_sub,
        "n_actions": len(vocab),
        "slots_per_zone": slots,
        "max_decoys": rc.max_decoys,
        "num_steps": rc.num_steps,
        "control_k": rc.control_k,
    }
    meta_path.write_text(json.dumps(meta, indent=2))
    # One placeholder array: `from_npz` only reads keys named in
    # meta["episodes"], so the archive's contents are never touched; the
    # placeholder just keeps it a non-empty, unambiguous zip.
    np.savez_compressed(out / "arrays.npz",
                        __scale_meta_placeholder__=np.zeros(1, np.float32))
    # Same shape as entrypoints/edges.py writes, so load_edge_index needs no
    # special case.
    (out / "edges.json").write_text(json.dumps({
        "network_config": rc.network_config,
        "nodes": nodes,
        "zones": {n: topo.zones[n] for n in nodes},
        "zone_order": list(topo.zone_order),
        "edges": [[int(i), int(j), float(w)] for i, j, w in topo.edges],
    }, indent=2))

    print(f"{rc.run_id}: {rc.network_config}  hosts={n_hosts}  subnets={n_sub}  "
          f"slots/zone={slots}  nodes={topo.n_nodes}  edges={len(topo.edges)}  "
          f"actions={len(vocab)}  steps={rc.num_steps}  max_decoys={rc.max_decoys}  "
          f"control_k={rc.control_k}  -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
