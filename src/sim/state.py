"""Live Cyberwheel env -> structured state dict. RUNS ONLY IN .venvs/cyberwheel.

Kept separate from rollout.py because render_text.py, render_image.py and the
JSONL writer all consume this, and because this is the ONE place blue's opaque
201-vector gets un-padded and re-keyed to host names.

Sources (all verified against the real code):
  KnownHostInfo    red_agents/red_agent_base.py:73-111   <- the state that MOVES
  Host             network/host.py:39-68
  blue obs vector  observation/blue_observation.py:32-61

Why red's history and not Host.is_compromised: Host.is_compromised is dead state
in stock Cyberwheel -- it is written False at host.py:52 and network_base.py:661
and its setter is called only from cyberwheel/legacy/. The ART agent never
touches it. See ARCHITECTURE.md 1.3(c,d).
"""

from __future__ import annotations

from typing import Any

from handoff.schema import HOST_FIELDS, OBSERVED, STRUCTURAL, TRUE


def _absent_row() -> dict[str, Any]:
    """Canonical row for a host that does not exist at this step.

    Every field gets an explicit value so state/next_state rows are always
    directly comparable field-for-field -- no None-vs-False ambiguity when a
    decoy is deployed or removed mid-episode.
    """
    return {
        # TRUE
        "known": False, "sweeped": False, "scanned": False, "discovered": False,
        "escalated": False, "impacted": False, "on_host": False,
        "killchain_step": -1, "known_type": "Unknown",
        # STRUCTURAL
        "present": False, "is_decoy": False, "isolated": False,
        "os": "windows", "host_type": "unknown", "subnet": "unknown",
        # OBSERVED
        "alert_now": False, "alert_ever": False,
    }


# Public alias. sim/scenarios.py and the notebooks build synthetic states from
# this, which is how the renderer can be demoed without a live Cyberwheel env.
absent_row = _absent_row


def _obs_indices(env) -> tuple[dict[str, int], int]:
    """(host name -> obs index, barrier).

    We read blue's OWN mapping rather than recomputing sorted(network.hosts),
    because the mapping is frozen at reset (blue_observation.py:33) when decoys
    have been removed by network.reset(). Recomputing mid-episode would shift
    every index the moment blue deploys a decoy and silently mis-attribute every
    alert bit.
    """
    obsv = env.blue_agent.observation
    mapping = dict(obsv.mapping)
    barrier = obsv.len_alerts // 2
    return mapping, barrier


def extract(env, obs_vec=None) -> dict[str, Any]:
    """Structured state of the env *right now*.

    obs_vec is blue's observation. If None we read it off the agent, which holds
    the same array (create_obs_vector mutates and returns self.obs_vec).
    """
    network = env.network
    history = env.red_agent.history
    khi_by_host = getattr(history, "hosts", {}) or {}

    mapping, barrier = _obs_indices(env)
    if obs_vec is None:
        obs_vec = env.blue_agent.observation.obs_vec

    hosts: dict[str, dict[str, Any]] = {}

    for name, host in network.hosts.items():
        row = _absent_row()
        row["present"] = True

        # -- STRUCTURAL ------------------------------------------------------
        row["is_decoy"] = bool(getattr(host, "decoy", False))
        row["isolated"] = bool(getattr(host, "isolated", False))
        row["os"] = str(getattr(host, "os", "windows"))
        ht = getattr(host, "host_type", None)
        row["host_type"] = str(getattr(ht, "name", None) or "unknown")
        subnet = getattr(host, "subnet", None)
        row["subnet"] = str(getattr(subnet, "name", None) or "unknown")

        # -- TRUE: red's knowledge graph -------------------------------------
        khi = khi_by_host.get(name)
        if khi is not None:
            row["known"] = True
            row["sweeped"] = bool(getattr(khi, "sweeped", False))
            row["scanned"] = bool(getattr(khi, "scanned", False))
            row["discovered"] = bool(getattr(khi, "discovered", False))
            row["escalated"] = bool(getattr(khi, "escalated", False))
            row["impacted"] = bool(getattr(khi, "impacted", False))
            row["on_host"] = bool(getattr(khi, "on_host", False))
            row["killchain_step"] = int(getattr(khi, "last_step", -1))
            row["known_type"] = str(getattr(khi, "type", "Unknown"))

        # -- OBSERVED: un-pad blue's vector ----------------------------------
        # Hosts absent from `mapping` (i.e. decoys created after reset) can
        # never have a bit set: blue_observation.py:49-50 drops any alert whose
        # src_host is not in the mapping. False is the truthful value, not a
        # placeholder.
        idx = mapping.get(name)
        if idx is not None and idx < barrier:
            row["alert_now"] = bool(int(obs_vec[idx]) == 1)
            row["alert_ever"] = bool(int(obs_vec[idx + barrier]) == 1)

        hosts[name] = row

    # `on_host` from KnownHostInfo is unreliable -- red_agent_base.py:111 hard
    # codes self.on_host = False in __init__ regardless of the constructor arg,
    # so it is only ever True if something explicitly sets it later. The agent's
    # own current_host pointer is authoritative, so we trust that instead.
    cur = getattr(env.red_agent, "current_host", None)
    cur_name = str(getattr(cur, "name", "")) if cur is not None else ""
    if cur_name in hosts:
        hosts[cur_name]["on_host"] = True

    globals_ = {
        "num_decoys_deployed": int(obs_vec[-1]) if len(obs_vec) else 0,
        "red_current_host": cur_name or "unknown",
        "n_unimpacted_servers": _hsl_len(getattr(env.red_agent, "unimpacted_servers", None)),
        "n_unknowns": _hsl_len(getattr(env.red_agent, "unknowns", None)),
    }

    return {"hosts": hosts, "globals": globals_}


def _hsl_len(hsl) -> int:
    """len() of a HybridSetList, defensively (InactiveRedAgent may not fill them)."""
    if hsl is None:
        return 0
    try:
        return int(len(hsl))
    except TypeError:
        return int(len(getattr(hsl, "data_set", ()) or ()))


def align(state: dict, next_state: dict) -> tuple[dict, dict]:
    """Fill both states to the UNION of their host keys.

    Required because DeployDecoyHost adds a host mid-step and RemoveDecoyHost
    deletes one, so state and next_state can disagree about which hosts exist.
    Aligning here means changed_host_fields() sees a decoy appearing as
    present False->True rather than silently skipping it.
    """
    names = set(state["hosts"]) | set(next_state["hosts"])
    for s in (state, next_state):
        for n in names:
            s["hosts"].setdefault(n, _absent_row())
    return state, next_state


def host_vocabs(states: list[dict]) -> dict[str, list[str]]:
    """Observed vocabulary per categorical field -> field_spec.json.

    The cyberwheel venv writes what it actually saw; the modeling venv reads it
    and builds identical heads. Neither imports the other.
    """
    out: dict[str, set] = {}
    cat_fields = [f.name for f in HOST_FIELDS if f.dtype == "cat"]
    for st in states:
        for row in st.get("hosts", {}).values():
            for fname in cat_fields:
                out.setdefault(fname, set()).add(str(row.get(fname, "")))
    return {k: sorted(v) for k, v in out.items()}


def summarize(state: dict) -> dict:
    """Small human-readable rollup, used by the text renderer and stats."""
    hosts = state.get("hosts", {})
    live = [h for h in hosts.values() if h.get("present")]
    return {
        "n_hosts": len(live),
        "n_decoys": sum(1 for h in live if h.get("is_decoy")),
        "n_known": sum(1 for h in live if h.get("known")),
        "n_scanned": sum(1 for h in live if h.get("scanned")),
        "n_escalated": sum(1 for h in live if h.get("escalated")),
        "n_impacted": sum(1 for h in live if h.get("impacted")),
        "n_alert_now": sum(1 for h in live if h.get("alert_now")),
        "n_alert_ever": sum(1 for h in live if h.get("alert_ever")),
    }
