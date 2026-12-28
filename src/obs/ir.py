"""Simulator-independent observation IR.

Everything downstream of an adapter consumes ONLY this module. No Cyberwheel
type, no CAGE 4 type, and no torch tensor may appear here -- that is what lets
`src/obs/adapters/cyberwheel.py` be the single simulator-aware file in the whole
pipeline, and what lets CAGE 4 arrive later as an adapter rather than a rewrite.

Two design decisions carry most of the weight:

1. ROLES, NOT FIELD NAMES.
   Keying renderers on `alert_now` / `is_decoy` would hard-code Cyberwheel's
   vocabulary. CAGE 4 exposes different fields (suspicious processes, sessions,
   connections). So each adapter declares an `ObsSchema` mapping ITS OWN field
   names onto the fixed `Role` vocabulary below, and the renderers consume roles.
   A new simulator supplies a mapping; both channels keep working unchanged.

2. HIDDEN STATE IS SEPARATED AT THE TYPE LEVEL, NOT BY CONVENTION.
   `Observation` -- the only thing a renderer is given -- has no field that can
   carry ground truth. Hidden state lives on `Annotations`, hanging off
   `Episode`, and no renderer accepts one. Phase 0 leaked the TRUE channel into
   the model input because the guard was a convention; here it is a type error.

Events are deliberately impoverished: `(kind, src, detected)`. There is no `dst`
and no `technique` (leaks L1/L2 in the plan). In stock Cyberwheel blue observes
alert BITS KEYED ON THE SOURCE HOST -- the destination reveals where red is
headed, which no defender-side observation provides. The IR cannot represent it,
so no renderer can emit it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Mapping, Sequence

import numpy as np

__all__ = [
    "Role",
    "ObsSchema",
    "Topology",
    "Event",
    "Action",
    "Observation",
    "Annotations",
    "Episode",
]


# --------------------------------------------------------------------------- #
# The portable role vocabulary
# --------------------------------------------------------------------------- #
class Role(str, Enum):
    """What a defender-observable per-node field MEANS, independent of simulator.

    Renderers switch on these. Adding a simulator means mapping its fields onto
    them, never editing a renderer.
    """

    ACTIVITY = "activity"
    """Transient attacker-derived signal at this node, THIS step.

    Cyberwheel: `alert_now`. CAGE 4 (later): suspicious activity this step.
    Note this is the sparsest and most informative channel -- in Cyberwheel it is
    effectively a one-hot pointer to red's position, lagged one step, because
    alerts key on the source host of red's last action.
    """

    HISTORY = "history"
    """Monotone accumulation of past ACTIVITY at this node.

    Cyberwheel: `alert_ever`. A ratchet: once set it never clears, so its raster
    is a filling-in process rather than an event stream.
    """

    DEFENDER_ASSET = "defender_asset"
    """Node is something the defender placed or owns the disposition of.

    Cyberwheel: `is_decoy`. Always observable -- the defender put it there.
    """

    AVAILABILITY = "availability"
    """Node exists / is reachable. Cyberwheel: `present`, `isolated`."""


@dataclass(frozen=True)
class ObsSchema:
    """Maps one simulator's field names onto `Role`s.

    `fields` is ordered and indexes the columns of `Observation.values`.
    """

    fields: tuple[str, ...]
    roles: Mapping[str, Role]

    def __post_init__(self) -> None:
        missing = [f for f in self.fields if f not in self.roles]
        if missing:
            raise ValueError(
                f"ObsSchema: no Role declared for {missing}. Every observable "
                f"field needs a role, or renderers silently drop it."
            )
        unknown = [f for f in self.roles if f not in self.fields]
        if unknown:
            raise ValueError(f"ObsSchema: roles for unknown fields {unknown}")

    def index(self, name: str) -> int:
        return self.fields.index(name)

    def columns(self, role: Role) -> tuple[int, ...]:
        """Column indices carrying `role`. Empty tuple if the simulator has none
        -- callers must tolerate that, since not every simulator has every role."""
        return tuple(i for i, f in enumerate(self.fields) if self.roles[f] is role)


# --------------------------------------------------------------------------- #
# Structure
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Topology:
    """Network structure. Static within an episode.

    `edges` is index-based and undirected, from the simulator's REAL routing
    config -- not an inferred clique. `zones` groups nodes (subnets), and is the
    coarse structure Cyberwheel and CAGE 4 both have.
    """

    nodes: tuple[str, ...]
    zones: Mapping[str, str]                      # node -> zone
    edges: tuple[tuple[int, int, float], ...]     # (i, j, weight)
    zone_order: tuple[str, ...] = ()              # stable render order

    def __post_init__(self) -> None:
        missing = [n for n in self.nodes if n not in self.zones]
        if missing:
            raise ValueError(f"Topology: nodes without a zone: {missing[:5]}")
        n = len(self.nodes)
        for i, j, _ in self.edges:
            if not (0 <= i < n and 0 <= j < n):
                raise ValueError(f"Topology: edge index out of range ({i},{j}) n={n}")
        if not self.zone_order:
            object.__setattr__(self, "zone_order", tuple(sorted(set(self.zones.values()))))

    @property
    def n_nodes(self) -> int:
        return len(self.nodes)

    def index(self, node: str) -> int:
        return self.nodes.index(node)


@dataclass(frozen=True)
class Event:
    """A canonical detection token.

    DELIBERATELY MISSING: `dst` and `technique` (plan L1/L2). Blue's observation
    in stock Cyberwheel is alert bits keyed on the SOURCE host; the destination
    tells the defender where the attacker is going next, which no real
    defender-side sensor in this environment provides. Not representable here.
    """

    kind: str
    src: str | None
    detected: bool


@dataclass(frozen=True)
class Action:
    """The DEFENDER's action. There is no field for the attacker's (plan L7).

    The attacker's action is not observable and must never condition the model,
    so the IR gives it nowhere to live.
    """

    name: str
    target: str | None = None
    # The raw Cyberwheel action id. `name` alone is a COARSENING: the real blue
    # action is (verb, subnet) and only the id carries the subnet. `target` does
    # not -- it is populated for successful deploys and is None for every
    # remove_decoy and every failed deploy, so a vocab keyed on it silently
    # collapses all three removes into one class. See sequences.build_action_vocab.
    id: int | None = None


# --------------------------------------------------------------------------- #
# One timestep -- the ONLY thing a renderer is given
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Observation:
    """Exactly what the defender may see at step `t`.

    There is no field on this class capable of carrying ground truth. That is the
    point: `render_text(obs)` and `render_graph(obs)` take an `Observation`, so a
    hidden-state leak is a type error rather than a code-review miss.
    """

    t: int
    topology: Topology
    schema: ObsSchema
    values: np.ndarray            # [n_nodes, n_fields], float32, defender-visible
    event: Event | None
    action: Action                # the defender's own previous action
    scalars: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        want = (self.topology.n_nodes, len(self.schema.fields))
        if self.values.shape != want:
            raise ValueError(f"Observation.values {self.values.shape} != {want}")

    def field_(self, name: str) -> np.ndarray:
        """One named field, [n_nodes]."""
        return self.values[:, self.schema.index(name)]

    def by_role(self, role: Role) -> np.ndarray:
        """All columns carrying `role`, reduced to [n_nodes] by max.

        Reduction is deliberate: renderers ask "is there ACTIVITY at this node",
        not "which of the simulator's activity-ish fields fired". A simulator
        with three activity fields renders the same way as one with a single bit.
        Returns zeros when the simulator has no field in that role.
        """
        cols = self.schema.columns(role)
        if not cols:
            return np.zeros(self.topology.n_nodes, dtype=np.float32)
        return self.values[:, list(cols)].max(axis=1)


# --------------------------------------------------------------------------- #
# Ground truth -- analysis only, structurally unreachable from a renderer
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Annotations:
    """Hidden simulator state, for ANALYSIS AND LABELLING ONLY.

    Used to locate anomaly windows, to compute oracle ceilings, and to score
    predictions. NEVER an input, and never reachable from an `Observation`.

    Kept off `Observation` on purpose -- see the module docstring.
    """

    fields: tuple[str, ...]
    values: np.ndarray            # [T, n_nodes, n_fields]

    def field_(self, name: str) -> np.ndarray:
        """[T, n_nodes] for one hidden field."""
        return self.values[:, :, self.fields.index(name)]


@dataclass(frozen=True)
class Episode:
    """One trajectory in IR form."""

    sim: str
    episode_id: str
    topology: Topology
    schema: ObsSchema
    observations: tuple[Observation, ...]
    rewards: np.ndarray                       # [T], defender reward -- TARGET ONLY
    annotations: Annotations | None = None    # hidden; analysis only
    meta: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if len(self.rewards) != len(self.observations):
            raise ValueError(
                f"rewards {len(self.rewards)} != observations {len(self.observations)}"
            )
        if self.annotations is not None:
            a = self.annotations.values.shape
            want = (len(self.observations), self.topology.n_nodes, len(self.annotations.fields))
            if a != want:
                raise ValueError(f"annotations {a} != {want}")

    @property
    def T(self) -> int:
        return len(self.observations)

    def stacked(self) -> np.ndarray:
        """[T, n_nodes, n_fields] of observable values."""
        return np.stack([o.values for o in self.observations])

    def actions(self) -> tuple[Action, ...]:
        return tuple(o.action for o in self.observations)


# --------------------------------------------------------------------------- #
def observable_transitions(ep: Episode, role: Role = Role.ACTIVITY) -> list[int]:
    """Steps where `role` moved between nodes -- the one meaningful transition.

    Selected from OBSERVABLE data only (plan L12): window selection must never
    consult `annotations`, or the choice of training windows leaks the answer.

    In Cyberwheel this recovers the "alert baton" handing off from one host to
    the next, which is red performing lateral movement -- revealed one step late,
    when red next acts from the new host.
    """
    out: list[int] = []
    for t in range(1, ep.T):
        prev = ep.observations[t - 1].by_role(role) > 0
        cur = ep.observations[t].by_role(role) > 0
        if cur.any() and not np.array_equal(prev, cur):
            out.append(t)
    return out
