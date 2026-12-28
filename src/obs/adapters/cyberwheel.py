"""Cyberwheel -> IR. THE ONLY SIMULATOR-AWARE FILE IN THE PIPELINE.

Consumes `handoff.schema.Transition` records (JSONL on disk) and emits
`ir.Episode`. Everything downstream sees only the IR.

Three decisions here are load-bearing; each fixes something Phase 0 got wrong.

TOPOLOGY IS SPARSE AND REAL, NOT AN INFERRED CLIQUE.
    The visualization study built adjacency by connecting every host pair with a
    weight, which is a complete graph. A near-clique's normalized Laplacian has a
    degenerate spectrum (measured lam_max = 1.119 against 2.0 for a real sparse
    graph), so every spectral view computed on it was structureless by
    construction, and the two explicit host-to-host interfaces -- the exact edges
    red uses to cross subnets -- were drowned among 400+ fabricated ones.
    Here: hosts on the same subnet share a switch and ARE mutually adjacent;
    hosts on different subnets are NOT, unless the config declares an interface
    between them. 15-host network: ~32 edges instead of 105.

THE NODE SET IS FIXED AT EPISODE START, AND DECOYS LIVE IN RESERVED SLOTS.
    Phase 0 took the union of hosts over the whole episode, which means step 0's
    table already had a row for a decoy blue would not deploy until step 40 --
    future information (plan L8). Instead the node set is the real hosts from the
    network config (which blue knows: it is blue's own network) plus a fixed
    number of anonymous per-zone decoy slots. A decoy is bound to the lowest free
    slot in its zone WHEN IT FIRST APPEARS and released when removed, so the
    binding is causal.

GROUND TRUTH IS ROUTED TO `Annotations`, WHICH NO RENDERER CAN REACH.
    The TRUE channel (`impacted`, `on_host`, `killchain_step`, ...) never touches
    an `Observation`.
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from handoff.schema import HOST_FIELDS, OBSERVED, STRUCTURAL, TRUE, Transition
from obs.ir import (
    Action,
    Annotations,
    Episode,
    Event,
    Observation,
    ObsSchema,
    Role,
    Topology,
)
from obs.observability import ObservabilityError

__all__ = ["CyberwheelAdapter", "adapt", "build_topology", "DEFAULT_SLOTS_PER_ZONE"]

DEFAULT_SLOTS_PER_ZONE = 5
"""Reserved decoy slots per subnet. Must be >= the sweep's `max_decoys`, or a
deployed decoy has nowhere to go and is dropped from the observation."""

SLOT_PREFIX = "__slot__"

# Defender-observable per-node fields, and what each MEANS portably.
# Everything in the TRUE channel is deliberately absent.
_OBSERVABLE_ROLES: Mapping[str, Role] = {
    "alert_now": Role.ACTIVITY,
    "alert_ever": Role.HISTORY,
    "is_decoy": Role.DEFENDER_ASSET,
    "present": Role.AVAILABILITY,
    "isolated": Role.AVAILABILITY,
}
_OBSERVABLE_FIELDS: tuple[str, ...] = (
    "present", "is_decoy", "isolated", "alert_now", "alert_ever",
)

_HIDDEN_FIELDS: tuple[str, ...] = tuple(
    f.name for f in HOST_FIELDS if f.channel == TRUE
)

SCHEMA = ObsSchema(fields=_OBSERVABLE_FIELDS, roles=_OBSERVABLE_ROLES)


# --------------------------------------------------------------------------- #
# Topology from the real network config
# --------------------------------------------------------------------------- #
def _load_network_config(name: str) -> dict:
    """Read a Cyberwheel network YAML. Imported lazily: this function is the only
    thing here that needs cyberwheel importable, and it runs sim-side only."""
    import yaml
    from importlib.resources import files

    path = files("cyberwheel.data.configs.network").joinpath(name)
    with open(path) as fh:
        return yaml.safe_load(fh)


def build_topology(
    network_config: str = "15-host-network.yaml",
    slots_per_zone: int = DEFAULT_SLOTS_PER_ZONE,
) -> Topology:
    """Sparse, real adjacency plus reserved decoy slots.

    Edges:
      * same zone            -> adjacent (one switch), weight 1.0
      * declared `interfaces` -> adjacent (the cross-subnet bridges), weight 1.0
      * anything else        -> NOT adjacent; traffic goes via the router, which
                                is two hops and not a direct edge
    """
    cfg = _load_network_config(network_config)
    zone_members: dict[str, list[str]] = {}
    for _router, zones in (cfg.get("topology") or {}).items():
        for zone, members in zones.items():
            zone_members.setdefault(zone, []).extend(members)

    if not zone_members:  # fall back to per-host subnet declarations
        for host, body in (cfg.get("hosts") or {}).items():
            zone_members.setdefault(body["subnet"], []).append(host)

    zone_order = tuple(sorted(zone_members))
    nodes: list[str] = []
    zones: dict[str, str] = {}
    for z in zone_order:
        for h in sorted(zone_members[z]):
            nodes.append(h)
            zones[h] = z
    # Reserved decoy slots: fixed count, known before the episode starts, so the
    # node set never depends on what blue will later deploy.
    for z in zone_order:
        for k in range(slots_per_zone):
            slot = f"{SLOT_PREFIX}{z}_{k}"
            nodes.append(slot)
            zones[slot] = z

    idx = {n: i for i, n in enumerate(nodes)}
    edges: list[tuple[int, int, float]] = []
    for z in zone_order:
        members = [n for n in nodes if zones[n] == z]
        for a in range(len(members)):
            for b in range(a + 1, len(members)):
                edges.append((idx[members[a]], idx[members[b]], 1.0))
    for a, lst in (cfg.get("interfaces") or {}).items():
        for b in lst:
            if a in idx and b in idx and zones[a] != zones[b]:
                edges.append((idx[a], idx[b], 1.0))

    return Topology(
        nodes=tuple(nodes), zones=zones, edges=tuple(edges), zone_order=zone_order
    )


# --------------------------------------------------------------------------- #
# Decoy -> slot binding, causal
# --------------------------------------------------------------------------- #
class _SlotBinder:
    """Binds each decoy to a reserved slot on FIRST SIGHT, frees it on removal.

    Causal by construction: the binding at step t depends only on steps <= t, so
    the node layout carries no information about decoys blue has not yet placed.
    """

    def __init__(self, topology: Topology, slots_per_zone: int) -> None:
        self._free: dict[str, list[int]] = {
            z: list(range(slots_per_zone)) for z in topology.zone_order
        }
        self._bound: dict[str, str] = {}          # decoy name -> slot node name
        self._zones = topology.zone_order
        self.dropped = 0

    def step(self, decoys: Mapping[str, str]) -> dict[str, str]:
        """`decoys` maps decoy host name -> its zone. Returns name -> slot node."""
        for gone in [d for d in self._bound if d not in decoys]:
            slot = self._bound.pop(gone)
            zone = slot[len(SLOT_PREFIX):].rsplit("_", 1)[0]
            self._free[zone].append(int(slot.rsplit("_", 1)[1]))
            self._free[zone].sort()
        for name in sorted(d for d in decoys if d not in self._bound):
            zone = decoys[name] if decoys[name] in self._free else self._zones[0]
            if not self._free[zone]:
                self.dropped += 1        # more decoys than reserved slots
                continue
            self._bound[name] = f"{SLOT_PREFIX}{zone}_{self._free[zone].pop(0)}"
        return dict(self._bound)


# --------------------------------------------------------------------------- #
# The adapter
# --------------------------------------------------------------------------- #
class CyberwheelAdapter:
    sim_name = "cyberwheel"

    def __init__(
        self,
        network_config: str = "15-host-network.yaml",
        slots_per_zone: int = DEFAULT_SLOTS_PER_ZONE,
    ) -> None:
        self.network_config = network_config
        self.slots_per_zone = slots_per_zone
        self._topology = build_topology(network_config, slots_per_zone)

    @property
    def topology(self) -> Topology:
        return self._topology

    def adapt(self, raw: Iterable[Transition], **_: Any) -> Episode:
        trs = list(raw)
        if not trs:
            raise ValueError("cannot adapt an empty episode")
        topo = self._topology
        node_index = {n: i for i, n in enumerate(topo.nodes)}
        binder = _SlotBinder(topo, self.slots_per_zone)

        observations: list[Observation] = []
        hidden = np.zeros((len(trs), topo.n_nodes, len(_HIDDEN_FIELDS)), np.float32)
        rewards = np.zeros(len(trs), np.float32)

        for t, tr in enumerate(trs):
            hosts: Mapping[str, Mapping[str, Any]] = tr.state.get("hosts", {})
            decoys = {
                h: (row.get("subnet") or topo.zone_order[0])
                for h, row in hosts.items()
                if row.get("is_decoy") and row.get("present")
            }
            bound = binder.step(decoys)

            values = np.zeros((topo.n_nodes, len(_OBSERVABLE_FIELDS)), np.float32)
            for host, row in hosts.items():
                node = bound.get(host, host)
                i = node_index.get(node)
                if i is None:          # a real host absent from the config, or an
                    continue           # unbound decoy -- both simply not shown
                for j, f in enumerate(_OBSERVABLE_FIELDS):
                    values[i, j] = float(bool(row.get(f)))
                for j, f in enumerate(_HIDDEN_FIELDS):
                    v = row.get(f)
                    hidden[t, i, j] = float(v) if isinstance(v, (int, float, bool)) else 0.0

            observations.append(
                Observation(
                    t=t,
                    topology=topo,
                    schema=SCHEMA,
                    values=values,
                    event=_event(tr, bound),
                    action=_defender_action(tr, bound),
                    scalars={
                        "n_decoys": float(
                            (tr.state.get("globals") or {}).get("num_decoys_deployed", 0)
                        ),
                        # Per-step reward EVENTS, decoded from the scalar reward.
                        # Simulator-specific by design: this adapter is where
                        # Cyberwheel's reward semantics are declared, the way
                        # SCHEMA declares its observation fields.
                        **reward_events(float((tr.meta or {}).get("blue_reward", 0.0))),
                    },
                )
            )
            rewards[t] = float((tr.meta or {}).get("blue_reward", 0.0))

        return Episode(
            sim=self.sim_name,
            episode_id=trs[0].episode_id,
            topology=topo,
            schema=SCHEMA,
            observations=tuple(observations),
            rewards=rewards,
            annotations=Annotations(fields=_HIDDEN_FIELDS, values=hidden),
            meta={
                "network_config": self.network_config,
                "slots_per_zone": self.slots_per_zone,
                "decoys_dropped": binder.dropped,
            },
        )


# Cyberwheel's blue reward (`reward/blue_reward_functions.py::reward_red_delay`) is
# a sum of EVENTS with fixed magnitudes: +100 when red succeeds against a decoy,
# -5000 when a deploy is refused at the decoy cap, plus the blue action's own
# cost (0 for every action but remove_decoy, -1). Under this config the observed
# reward support is {-5000, -4900, -1, 0, 99, 100}, so both events decode
# EXACTLY from the scalar. The weights are exported for the reward combiner in
# imagination: the world model predicts WHETHER each event happens, the
# environment says what it is worth.
REWARD_EVENTS: dict[str, float] = {"touch": 100.0, "cap": -5000.0}


def reward_events(r: float) -> dict[str, float]:
    """`blue_reward -> {"ev_touch": 0/1, "ev_cap": 0/1}`, exact under reward_red_delay."""
    cap = 1.0 if r <= -2500.0 else 0.0
    touch = 1.0 if (r - REWARD_EVENTS["cap"] * cap) >= 50.0 else 0.0
    return {"ev_touch": touch, "ev_cap": cap}


def _event(tr: Transition, bound: Mapping[str, str]) -> Event | None:
    """Build the canonical detection token.

    Reads ONLY the source host and the detected flag. `dst` and `techniques` are
    present in the raw alert and are deliberately not read (plan L1/L2): blue's
    sensor reports alert bits keyed on the source, and the destination would name
    red's next target.
    """
    if not tr.alerts:
        return None
    a = tr.alerts[0]
    if "src_host" not in a and "src" not in a:
        raise ObservabilityError(
            f"alert has no source host (keys: {sorted(a)}). The source is blue's "
            f"entire attacker-derived signal; silently emitting src=None would "
            f"gut the text channel without failing."
        )
    src = a.get("src_host") or a.get("src")
    if src is not None:
        src = bound.get(src, src)
        if src.startswith(SLOT_PREFIX):
            src = "decoy"                # slot identity is not meaningful to blue
    # Cyberwheel's detector exposes NO observable event type. `techniques` and
    # `dst_hosts` are present in the raw alert and are deliberately not read
    # (plan L1/L2), and `services` is empty in practice. So the only honest kind
    # is the bare fact that a sensor fired. The field is kept because CAGE 4's
    # detections may carry an observable type.
    return Event(kind="alert", src=src, detected=bool(a.get("detected", True)))


def _defender_action(tr: Transition, bound: Mapping[str, str]) -> Action:
    """Blue's action only. Reading `action['red']` here would be plan L7."""
    act = tr.action or {}
    if "blue" not in act:
        raise ObservabilityError(
            "transition has no action['blue']; refusing to fall back to the "
            "attacker's action"
        )
    blue = act["blue"]
    target = blue.get("target")
    if isinstance(target, str):
        target = bound.get(target, target)
        if target.startswith(SLOT_PREFIX):
            target = "decoy"
    # `id` is observable to blue -- it is the action blue itself chose -- and it
    # is the ONLY field carrying the subnet argument. Dropping it here is what
    # made the model's action space 3-wide instead of 7.
    raw_id = blue.get("id")
    return Action(
        name=str(blue.get("name", "")),
        target=target,
        id=None if raw_id is None else int(raw_id),
    )


def adapt(
    raw: Iterable[Transition],
    network_config: str = "15-host-network.yaml",
    slots_per_zone: int = DEFAULT_SLOTS_PER_ZONE,
) -> Episode:
    """Convenience wrapper; builds a fresh adapter (topology is cached per call)."""
    return CyberwheelAdapter(network_config, slots_per_zone).adapt(raw)
