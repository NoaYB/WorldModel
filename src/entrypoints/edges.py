"""Write the host graph to disk, once. RUNS IN .venvs/cyberwheel.

`bash scripts/modality.sh edges`

WHY THIS EXISTS AS ITS OWN STAGE
    `meta.json` records `n_edges: 137` but not the edges themselves, so the graph
    the adapter already builds is thrown away before any model sees it. The
    alternative -- regenerating meta.json through `wm.sh frames` -- re-adapts 1.5
    GB of JSONL to recover something that does not depend on episodes at all.

    `build_topology` (obs/adapters/cyberwheel.py:106-145) derives edges from the
    NETWORK YAML and the node order alone: same-zone hosts are mutually adjacent,
    plus the explicit `interfaces` bridges between zones. Nothing here reads a
    trajectory, so this is seconds, not minutes.

    It runs in the cyberwheel venv only because the network YAML is a package
    resource (`cyberwheel.data.configs.network`). That is a config read, not a
    simulation -- the same reason `render_frames` lives on that side.

THE NODE ORDER IS THE CONTRACT
    `edge_index` indexes into the SAME node ordering that `arrays.npz` uses for
    its `[T, N, F]` vectors -- zone by zone, hosts sorted, then reserved decoy
    slots. This file records `nodes` alongside the edges so a reader can verify
    that rather than assume it; `modality.sh` asserts it against meta.json.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from config import schema

log = logging.getLogger(__name__)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Dump the host graph for the GNN arm")
    ap.add_argument("--stage", default="edges")
    ap.add_argument("--network", default=None,
                    help="network YAML; default: the one meta.json was built with")
    ap.add_argument("--out", type=Path, default=None)
    schema.add_cli(ap)
    args = ap.parse_args(argv)
    cfg = schema.from_cli(args)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    from obs.adapters.cyberwheel import build_topology

    d = Path(cfg.paths.data_dir) / "phase1"
    meta = json.loads((d / "meta.json").read_text())
    net = args.network or meta.get("network_config") or "15-host-network.yaml"

    topo = build_topology(net)
    nodes = list(topo.nodes)

    # The graph must line up with the arrays the model is actually fed. A silent
    # mismatch here would train a GNN on edges describing a different network,
    # which no loss would ever reveal.
    if meta.get("nodes") and list(meta["nodes"]) != nodes:
        raise SystemExit(
            f"node order disagrees with meta.json: topology has {len(nodes)} "
            f"nodes, meta has {len(meta['nodes'])}. First divergence at "
            f"{next((i for i, (a, b) in enumerate(zip(nodes, meta['nodes'])) if a != b), 'n/a')}. "
            f"Rebuild with the network meta.json was made from ({meta.get('network_config')})."
        )
    if meta.get("n_edges") is not None and meta["n_edges"] != len(topo.edges):
        log.warning("meta.json says n_edges=%s, topology built %d -- using the "
                    "topology", meta["n_edges"], len(topo.edges))

    # Stored UNDIRECTED as built. The encoder symmetrises; keeping one direction
    # here means the file says exactly what build_topology produced.
    out = args.out or d / "edges.json"
    out.write_text(json.dumps({
        "network_config": net,
        "nodes": nodes,
        "zones": {n: topo.zones[n] for n in nodes},
        "zone_order": list(topo.zone_order),
        "edges": [[int(i), int(j), float(w)] for i, j, w in topo.edges],
    }, indent=2))
    per_zone = {z: sum(1 for n in nodes if topo.zones[n] == z)
                for z in topo.zone_order}
    log.info("%d nodes, %d zones %s, %d undirected edges -> %s",
             len(nodes), len(per_zone), per_zone, len(topo.edges), out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
