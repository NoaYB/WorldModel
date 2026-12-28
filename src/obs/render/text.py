"""IR -> natural-language telemetry. One of the two model-input modalities.

Consumes `ir.Observation`, which structurally cannot carry ground truth, and
switches on `Role` rather than on field names -- so a simulator that calls its
activity channel something else renders identically once its adapter declares
the mapping.

Template lineage: Trident Fig.10 (p.22), with three deliberate departures.

  1. BLUE-SIDE FRAMING. Trident narrates the attacker's knowledge. We narrate
     what the defender's sensors report, because that is the input a defender-side
     world model actually gets.

  2. NO DESTINATION, NO TECHNIQUE (plan L1/L2). Phase 0 emitted
     "activity from host1 toward host1 using unknown technique". Both halves are
     leaks: in stock Cyberwheel blue observes alert BITS KEYED ON THE SOURCE
     HOST, so the destination names the attacker's next target and the technique
     names what it did. The IR has no field for either, and the wording here
     never implies one.

  3. DIFFS LOOK BACKWARD. Changes are computed prev -> current, never
     current -> next. Phase 0 diffed into `next_state`, which put the prediction
     target in the prompt.

Every string this module returns is passed through `assert_text_observable`
before being returned, so a leak fails here rather than at read-time in a metric.
"""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np

from obs.ir import Observation, Role
from obs.observability import assert_text_observable

__all__ = ["render", "display_name"]

_SLOT_PREFIX = "__slot__"


def display_name(node: str, index: int | None = None) -> str:
    """Human-readable node name.

    Reserved decoy slots carry an internal name (`__slot__dmz_subnet_2`) that is
    an implementation detail of the layout, not something a defender would see.
    They render as anonymous decoys.
    """
    if node.startswith(_SLOT_PREFIX):
        body = node[len(_SLOT_PREFIX):]
        zone, _, k = body.rpartition("_")
        return f"decoy-{zone}-{k}"
    return node


def _host_clause(
    obs: Observation, i: int
) -> str | None:
    """One host's observable condition, or None if it is not present."""
    avail = obs.by_role(Role.AVAILABILITY)
    if avail[i] <= 0:
        return None
    act = obs.by_role(Role.ACTIVITY)[i] > 0
    hist = obs.by_role(Role.HISTORY)[i] > 0
    asset = obs.by_role(Role.DEFENDER_ASSET)[i] > 0

    if act:
        state = "raising an alert right now"
    elif hist:
        state = "quiet now but alerted earlier this episode"
    else:
        state = "no alerts this episode"

    zone = obs.topology.zones[obs.topology.nodes[i]]
    kind = "decoy" if asset else "host"
    return f"  {display_name(obs.topology.nodes[i])} ({kind}, {zone}); {state}."


def _changes(obs: Observation, prev: Observation | None) -> list[str]:
    """What moved since the PREVIOUS step. Never consults a later step (L10)."""
    if prev is None:
        return []
    out: list[str] = []
    names = obs.topology.nodes

    a_now, a_prev = obs.by_role(Role.ACTIVITY), prev.by_role(Role.ACTIVITY)
    h_now, h_prev = obs.by_role(Role.HISTORY), prev.by_role(Role.HISTORY)
    d_now, d_prev = obs.by_role(Role.DEFENDER_ASSET), prev.by_role(Role.DEFENDER_ASSET)
    v_now, v_prev = obs.by_role(Role.AVAILABILITY), prev.by_role(Role.AVAILABILITY)

    for i, name in enumerate(names):
        nm = display_name(name)
        # elif, not two ifs: HISTORY and ACTIVITY both flip on a node's first
        # alert, and emitting both clauses just says the same thing twice.
        if h_now[i] > 0 and h_prev[i] <= 0:
            out.append(f"{nm} alerted for the first time this episode")
        elif a_now[i] > 0 and a_prev[i] <= 0:
            out.append(f"{nm} began alerting again")
        elif a_now[i] <= 0 and a_prev[i] > 0:
            out.append(f"{nm} stopped alerting")
        if d_now[i] > 0 and d_prev[i] <= 0:
            out.append(f"{nm} appeared (decoy deployed)")
        elif v_now[i] <= 0 and v_prev[i] > 0:
            out.append(f"{nm} was removed")
    return out


def render(
    obs: Observation,
    prev: Observation | None = None,
    *,
    sim: str = "",
    allow_hidden: bool = False,
    brief: bool = True,
) -> str:
    """Render one timestep as defender-facing telemetry prose.

    `prev` supplies the change list. `allow_hidden` exists only so the oracle
    diagnostic can reuse this function; it does not add hidden content, it only
    relaxes the assertion, and any result produced with it must be labelled as
    the oracle rather than the gate.
    """
    topo = obs.topology
    act = obs.by_role(Role.ACTIVITY)
    hist = obs.by_role(Role.HISTORY)
    avail = obs.by_role(Role.AVAILABILITY)

    alerting = [display_name(topo.nodes[i]) for i in np.where(act > 0)[0]]
    n_live = int((avail > 0).sum())
    n_ever = int((hist > 0).sum())
    n_decoys = int(obs.scalars.get("n_decoys", 0))

    src = ""
    if alerting:
        plural = "s" if len(alerting) != 1 else ""
        src = f" (source host{plural}: {', '.join(alerting)})"

    lines: list[str] = [
        f"### Step {obs.t}" + (f" — {sim}" if sim else ""),
        f"Defender view: {len(alerting)} alert(s) raised this step{src}; "
        f"{n_ever} of {n_live} hosts have alerted at some point this episode; "
        f"{n_decoys} decoy(s) currently deployed.",
        f"Defender action: {obs.action.name or 'none'}"
        + (f" targeting {display_name(obs.action.target)}" if obs.action.target else "")
        + ".",
    ]

    # The alert line names the SOURCE and whether a sensor fired. Nothing else is
    # observable -- see the module docstring.
    if obs.event is not None and obs.event.src:
        seen = "detected by the sensor" if obs.event.detected else "not detected"
        lines.append(f"Alert: activity originating from {display_name(obs.event.src)} — {seen}.")

    changed = _changes(obs, prev)
    if changed:
        lines.append("Changes since the previous step: " + "; ".join(changed) + ".")

    lines.append("Host telemetry:")
    if not brief:
        for i in range(topo.n_nodes):
            clause = _host_clause(obs, i)
            if clause is not None:
                lines.append(clause)
    else:
        # BRIEF: GROUP hosts by state instead of giving each one a line.
        #
        # The full listing spends one templated line per host --
        #   "  dmz0 (host, dmz_subnet); quiet now but alerted earlier this episode."
        # -- roughly 11 Qwen tokens to carry the 2 observable bits (alert_now,
        # alert_ever). Measured over 3,000 records it is 428 tokens at the median.
        #
        # Two separate redundancies, and only the second is the big one:
        #
        #   1. Hosts that never alerted repeat an identical clause. Dropping them
        #      alone gets 428 -> 237 tokens (1.8x). Less than it looks, because
        #      once an episode is underway most hosts have `alert_ever` set, so
        #      the surviving lines are the majority.
        #   2. The TEMPLATE ITSELF. `(host, dmz_subnet)` is a function of the
        #      name -- dmz0 is in dmz_subnet in every episode and every step --
        #      and the state clause is one of exactly three strings. Naming the
        #      group once and listing members costs ~3 tokens per host instead
        #      of ~11.
        #
        # Grouping is therefore the real fix, and it is LOSSLESS for the bits we
        # predict: every present host lands in exactly one alert group, and a
        # decoy is identifiable from its own name (`display_name` renders slots
        # as `decoy-<zone>-<k>`), so `is_decoy` survives without a `kind` field.
        #
        # Quiet NON-decoy hosts are counted per zone rather than named: their
        # state is implied by absence, and the per-zone counts keep the roster
        # shape visible (a 5/5/5 network still reads differently from 1/1/13).
        # Quiet DECOYS are named anyway -- they are blue's own placements, they
        # appear and vanish mid-episode, and the +100 reward is exactly "red
        # touched one of these", so they must never dissolve into a count.
        asset = obs.by_role(Role.DEFENDER_ASSET)
        now, earlier, decoys = [], [], []
        quiet: dict[str, int] = {}
        for i in range(topo.n_nodes):
            if avail[i] <= 0:
                continue
            nm = display_name(topo.nodes[i])
            if act[i] > 0:
                now.append(nm)
            elif hist[i] > 0:
                earlier.append(nm)
            elif asset[i] > 0:
                decoys.append(nm)
            else:
                z = topo.zones[topo.nodes[i]]
                quiet[z] = quiet.get(z, 0) + 1

        parts = []
        if now:
            parts.append(f"alerting now: {', '.join(now)}")
        if earlier:
            parts.append(f"alerted earlier this episode: {', '.join(earlier)}")
        if decoys:
            parts.append(f"decoys deployed and quiet: {', '.join(decoys)}")
        if quiet:
            per = ", ".join(f"{n} in {z}" for z, n in sorted(quiet.items()))
            parts.append(f"{sum(quiet.values())} other host(s) with no alerts "
                         f"this episode ({per})")
        lines[-1] = "Host telemetry: " + ("; ".join(parts) if parts else "none") + "."

    text = "\n".join(lines)
    assert_text_observable(text, allow_hidden=allow_hidden)
    return text
