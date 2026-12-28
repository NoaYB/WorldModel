"""The handoff contract: the ONLY module imported by both venvs.

Hard constraints (CLAUDE.md):
  * stdlib ONLY -- no numpy, no torch, no cyberwheel. Importing this module must
    never be able to drag a component stack across the venv boundary.
  * No pickle. Ever. JSON/JSONL on this side, npz/PNG/txt handled in io.py.

Everything on disk keys off (episode_id, t). See `key()`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from typing import Any

SCHEMA_VERSION = "0.1.0"

# --------------------------------------------------------------------------- #
# Channels
# --------------------------------------------------------------------------- #
# TRUE       - ground truth from env.red_agent.history (KnownHostInfo). This is
#              the state that actually evolves; see ARCHITECTURE.md 1.3(c,d).
#              A real defender cannot observe it.
# STRUCTURAL - from env.network. Near-static within an episode (decoys and
#              isolation are the only things that move).
# OBSERVED   - what blue actually sees: the alert bits un-padded from blue's
#              201-vector and re-keyed to host names, plus the decoy count.
TRUE = "true"
STRUCTURAL = "structural"
OBSERVED = "observed"
CHANNELS = (TRUE, STRUCTURAL, OBSERVED)

# Field types
BOOL = "bool"
INT = "int"
CAT = "cat"


@dataclass(frozen=True)
class FieldSpec:
    """One column of the per-host state table."""
    name: str
    channel: str
    dtype: str
    # `static` fields never change within an episode. They are logged (the model
    # needs them as context) but excluded from the headline metrics by default,
    # because a field that never changes inflates both per-field accuracy and
    # whole-state exact-match without saying anything about dynamics.
    static: bool = False
    vocab: tuple[str, ...] | None = None
    doc: str = ""


# --------------------------------------------------------------------------- #
# Per-host fields
# --------------------------------------------------------------------------- #
# Sources, all verified against the real code:
#   KnownHostInfo   cyberwheel/red_agents/red_agent_base.py:73-111
#   Host            cyberwheel/network/host.py:39-68
#   blue obs vector cyberwheel/observation/blue_observation.py:32-61
HOST_FIELDS: tuple[FieldSpec, ...] = (
    # ---- TRUE: red's knowledge graph. The security-relevant dynamics. -------
    FieldSpec("known", TRUE, BOOL,
              doc="host appears in red_agent.history.hosts"),
    FieldSpec("sweeped", TRUE, BOOL,
              doc="KnownHostInfo.sweeped -- host's subnet was pingswept"),
    FieldSpec("scanned", TRUE, BOOL,
              doc="KnownHostInfo.scanned -- host was portscanned"),
    FieldSpec("discovered", TRUE, BOOL,
              doc="KnownHostInfo.discovered"),
    FieldSpec("escalated", TRUE, BOOL,
              doc="KnownHostInfo.escalated -- privilege escalation succeeded"),
    FieldSpec("impacted", TRUE, BOOL,
              doc="KnownHostInfo.impacted -- THE headline security event"),
    FieldSpec("on_host", TRUE, BOOL,
              doc="red agent is currently resident here"),
    FieldSpec("killchain_step", TRUE, INT,
              doc="KnownHostInfo.last_step, in [-1, 2]"),
    FieldSpec("known_type", TRUE, CAT, vocab=("Unknown", "User", "Server"),
              doc="KnownHostInfo.type -- what red believes the host is"),

    # ---- STRUCTURAL: from the Network object. ------------------------------
    # present/is_decoy/isolated are NOT static -- blue creates and removes
    # decoys, and IsolateDecoy flips isolated. Everything else is fixed at build.
    #
    # `present` exists because the host set is NOT constant within an episode:
    # DeployDecoyHost adds a uuid-named Host to network.hosts mid-episode and
    # RemoveDecoyHost deletes it. Rather than restrict the table to the
    # reset-time hosts (which would make is_decoy a dead always-False column and
    # hide blue's only real effect on state), every Transition's state and
    # next_state are aligned to the UNION of their host keys, with absent hosts
    # filled by an explicit absent row. That keeps state/next_state
    # host-for-host comparable, which is what changed_host_fields() needs.
    FieldSpec("present", STRUCTURAL, BOOL,
              doc="host exists in network.hosts at this step"),
    FieldSpec("is_decoy", STRUCTURAL, BOOL,
              doc="Host.decoy -- caused by blue's own action, see open Q2"),
    FieldSpec("isolated", STRUCTURAL, BOOL, doc="Host.isolated"),
    FieldSpec("os", STRUCTURAL, CAT, static=True,
              vocab=("windows", "linux", "macos"), doc="Host.os"),
    FieldSpec("host_type", STRUCTURAL, CAT, static=True,
              doc="HostType.name, e.g. workstation / server"),
    FieldSpec("subnet", STRUCTURAL, CAT, static=True, doc="Host.subnet.name"),

    # ---- OBSERVED: blue's actual sensor. -----------------------------------
    FieldSpec("alert_now", OBSERVED, BOOL,
              doc="obs_vec[i]     -- alert this step, cleared every step"),
    FieldSpec("alert_ever", OBSERVED, BOOL,
              doc="obs_vec[i+N]   -- sticky within the episode"),
)

GLOBAL_FIELDS: tuple[FieldSpec, ...] = (
    FieldSpec("num_decoys_deployed", OBSERVED, INT, doc="obs_vec[-1]"),
    FieldSpec("red_current_host", TRUE, CAT, doc="red_agent.current_host.name"),
    FieldSpec("n_unimpacted_servers", TRUE, INT,
              doc="len(red_agent.unimpacted_servers)  art_agent.py:96"),
    FieldSpec("n_unknowns", TRUE, INT,
              doc="len(red_agent.unknowns)"),
)

HOST_FIELDS_BY_NAME = {f.name: f for f in HOST_FIELDS}
GLOBAL_FIELDS_BY_NAME = {f.name: f for f in GLOBAL_FIELDS}


def host_fields(channels: tuple[str, ...] = CHANNELS,
                include_static: bool = True) -> tuple[FieldSpec, ...]:
    """Select per-host fields by channel. This is the single knob behind the two
    open decisions in ARCHITECTURE.md 7 -- switching the prediction target is a
    config change, not a code fork."""
    return tuple(f for f in HOST_FIELDS
                 if f.channel in channels and (include_static or not f.static))


def global_fields(channels: tuple[str, ...] = CHANNELS) -> tuple[FieldSpec, ...]:
    return tuple(f for f in GLOBAL_FIELDS if f.channel in channels)


# --------------------------------------------------------------------------- #
# Keying
# --------------------------------------------------------------------------- #
def key(episode_id: str, t: int) -> str:
    """The one canonical key. Structured state, text, image, and the npz rows all
    resolve to this string, so alignment is checkable from any direction."""
    return f"{episode_id}/{t}"


def frame_name(episode_id: str, t: int) -> str:
    """PNG basename. episode_id is like 'run007/ep0003' -> 'ep0003_t007.png'."""
    return f"{episode_id.split('/')[-1]}_t{t:03d}.png"


def text_name(episode_id: str, t: int) -> str:
    return f"{episode_id.split('/')[-1]}_t{t:03d}.txt"


# --------------------------------------------------------------------------- #
# The record
# --------------------------------------------------------------------------- #
@dataclass
class Transition:
    """One environment step. One JSON object per line in the trajectory JSONL.

    `state` and `next_state` are both:
        {"hosts": {name: {field: value}}, "globals": {field: value}}

    `action` carries BOTH agents' actions. Blue's is what a real defender knows;
    red's is not observable and exists so the "+red-action oracle" diagnostic in
    ARCHITECTURE.md 7 decision (3) can be run without regenerating data.
    """
    episode_id: str
    t: int
    state: dict[str, Any]
    action: dict[str, Any]
    next_state: dict[str, Any]
    alerts: list[dict[str, Any]] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))

    @staticmethod
    def from_json(line: str) -> "Transition":
        d = json.loads(line)
        return Transition(
            episode_id=d["episode_id"],
            t=d["t"],
            state=d["state"],
            action=d["action"],
            next_state=d["next_state"],
            alerts=d.get("alerts", []),
            meta=d.get("meta", {}),
        )

    @property
    def key(self) -> str:
        return key(self.episode_id, self.t)

    def changed_host_fields(
        self, fields: tuple[FieldSpec, ...] | None = None
    ) -> list[tuple[str, str]]:
        """(host, field) pairs that actually changed this step.

        This is the primitive behind the gate's headline metric: persist is wrong
        on exactly these, so this is where a real dynamics model has to win.
        """
        fields = fields if fields is not None else HOST_FIELDS
        out = []
        for host, before in self.state.get("hosts", {}).items():
            after = self.next_state.get("hosts", {}).get(host)
            if after is None:
                continue
            for f in fields:
                if before.get(f.name) != after.get(f.name):
                    out.append((host, f.name))
        return out

    def is_changed(self, fields: tuple[FieldSpec, ...] | None = None) -> bool:
        return len(self.changed_host_fields(fields)) > 0


def field_spec_document(host_vocabs: dict[str, list[str]] | None = None) -> dict:
    """Serializable description of the schema -> data/.../field_spec.json.

    The cyberwheel venv writes it; the modeling venv reads it to build identical
    per-field heads. This is how the two sides agree on encoding without sharing
    any runtime state or importing each other.
    """
    host_vocabs = host_vocabs or {}

    def dump(f: FieldSpec) -> dict:
        d = {"name": f.name, "channel": f.channel, "dtype": f.dtype,
             "static": f.static, "doc": f.doc}
        vocab = list(f.vocab) if f.vocab else host_vocabs.get(f.name)
        if vocab is not None:
            d["vocab"] = sorted(vocab)
        return d

    return {
        "schema_version": SCHEMA_VERSION,
        "channels": list(CHANNELS),
        "host_fields": [dump(f) for f in HOST_FIELDS],
        "global_fields": [dump(f) for f in GLOBAL_FIELDS],
    }
