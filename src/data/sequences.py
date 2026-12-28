"""Episodes -> BPTT windows. Torch-free, so it stays importable from either venv.

The RSSM is trained on SEQUENCES, not single transitions, which is the whole
point: the visualization study measured that blue's observation carries almost
nothing at one step (alert channels move 0.0000 at the moment of compromise) and
becomes informative only over a window (AUC 0.707 -> 0.864 as W goes 1 -> 32).
A one-step dataset cannot express the thing we are trying to model.

WINDOW LENGTH IS A REAL PARAMETER, NOT A DETAIL
    The killchain spans ~3 steps on one host, and lead time from a host's first
    alert to its compromise has median 2. A window shorter than that CANNOT
    contain the evidence, so `seq_len` is validated against it in config. AUC was
    still rising at W=32, so treat any chosen length as a lower bound.

LEAK POSTURE
    L12: windows are selected by episode and index ONLY -- never by consulting a
         hidden field. Choosing windows around known compromises would hand the
         model the label through the sampling distribution.
    L14: a window never straddles a split boundary, because it never straddles an
         episode. Splits are episode-level (or run-level for the cross-strategy
         test), never step-level: consecutive states are near-duplicates, so a
         step-level split leaks most of the answer across the boundary.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np

from obs.ir import Episode, Role

__all__ = ["Window", "build_windows", "split_episodes", "episode_arrays",
           "build_action_vocab", "action_key", "load_families",
           "strategy_family"]

# There is deliberately NO module-level ACTION_VOCAB constant. Three disagreeing
# copies used to exist (here, data/encoding.py, model/dataset.py) in three
# different orders, none of which matched what training actually used. Blue's
# action space is built from config at runtime and its size depends on the
# network's subnet count, so it is not knowable from source. The vocabulary is
# ALWAYS discovered from data by `build_action_vocab` and recorded in meta.json,
# which is the single authority.


def action_key(action) -> str:
    """Vocabulary key for one defender action: the verb AND its subnet argument.

    Keyed on the raw Cyberwheel action id, because `name` alone is a coarsening
    and `target` cannot substitute for it. Cyberwheel's blue action space is
    (verb x subnet) -- on the 3-subnet networks used here that is 7 legal ids:
    0=nothing, 1-3=deploy_decoy@subnet, 4-6=remove_decoy@subnet.

    `target` is NOT usable as the argument: it is populated only for SUCCESSFUL
    deploys and is None for every remove_decoy and every failed deploy, so a
    vocab keyed on it collapses all three removes into a single class. Measured
    on sd_perfect_random/ep0000: ids 4, 5 and 6 all report target=None.

    Phase 0 keyed on `name`, giving a 3-wide action space. The RSSM was then
    conditioned on an action that could not say WHERE a decoy went, and the
    actor could not emit an executable env action at all.
    """
    if action.id is None:
        raise ValueError(
            f"action {action.name!r} has no id -- the subnet argument is missing. "
            "Trajectories written before Action.id was plumbed through "
            "obs/adapters/cyberwheel._defender_action cannot be encoded; "
            "re-run `bash scripts/wm.sh frames` against JSONL that carries "
            "action.blue.id (rollout.py:83 has always written it)."
        )
    return f"{action.name}#{int(action.id)}"


# Validation episodes held aside per family under a budgeted split. Capped
# because the families are wildly unbalanced -- DFSImpact has 4,200 episodes and
# four others have 220 -- and a flat 15% would hand DFS a 630-episode validation
# set while the rest got 33, making the val metric mostly a DFS measurement.
VAL_PER_FAMILY_CAP = 20

# Column order of the `events` array. The NAMES are generic (a simulator
# declares which of its reward terms are events, in its adapter, as
# `scalars["ev_<name>"]`); the weights live with the simulator's reward
# declaration and reach the model through config (`worldmodel.event_weights`).
EVENT_NAMES: tuple[str, ...] = ("touch", "cap")


@dataclass(frozen=True)
class Window:
    """A contiguous slice of one episode. Never spans two episodes."""

    episode_id: str
    start: int
    end: int                       # exclusive

    @property
    def length(self) -> int:
        return self.end - self.start


def build_action_vocab(episodes: Iterable[Episode]) -> tuple[str, ...]:
    """Discover the action set from the data rather than assuming it.

    Returns keys of the form `<verb>#<id>`. There is no fallback: an empty or
    id-less vocabulary means the encode stage is broken, and silently returning
    a 3-name default is what let Phase 0 train a full world model on a
    coarsened action space without anyone noticing.
    """
    keys = {
        action_key(o.action)
        for ep in episodes
        for o in ep.observations
        if o.action.name
    }
    if not keys:
        raise ValueError("no defender actions found in any episode")
    return tuple(sorted(keys))


def episode_arrays(
    ep: Episode, action_vocab: Sequence[str]
) -> dict[str, np.ndarray]:
    """One episode -> the arrays a trainer needs. All observable except `bits`
    targets, which are also observable -- the model predicts what it can see.

    Returns:
        vector    [T, N, F]  observable field values (the encoder input)
        bits      [T, N, 4]  prediction target: availability/asset/activity/history
        bits_prev [T, N, 4]  the CURRENT value, for change-weighting
        action    [T, A]     one-hot DEFENDER action that LED TO this step,
                             i.e. a_{t-1}, shifted -- see the note at the shift
                             below. All-zero at t=0. `taken_action` is the
                             unshifted a_t, for anyone scoring what blue did.
        taken_action [T, A]  one-hot action chosen FROM this step's state (a_t)
        reward    [T]        defender reward -- TARGET only, never encoded
        cont      [T]        1.0 except the final step
    """
    T, N = ep.T, ep.topology.n_nodes
    vector = ep.stacked().astype(np.float32)

    bits = np.stack(
        [
            np.stack([o.by_role(Role.AVAILABILITY) > 0,
                      o.by_role(Role.DEFENDER_ASSET) > 0,
                      o.by_role(Role.ACTIVITY) > 0,
                      o.by_role(Role.HISTORY) > 0], axis=1)
            for o in ep.observations
        ]
    ).astype(np.float32)

    # bits_prev[t] is the state the model is departing FROM. bits_prev[0] repeats
    # bits[0] because there is no earlier step -- never bits[1], which would be
    # the target itself (that is exactly the Phase-0 leak, L10).
    bits_prev = np.concatenate([bits[:1], bits[:-1]], axis=0)

    # THE SHIFT. RSSM.observe documents its own contract as "action[t] is
    # a_{t-1}, the action that LED to observation t -- the caller is responsible
    # for that shift" (rssm.py:162-163), and this function is that caller.
    #
    # The adapter pairs observation t with the action taken FROM state t
    # (adapters/cyberwheel.py:234-249 reads `values` from tr.state and `action`
    # from tr.action). Feeding that through unshifted trains
    # img_step(state_{t-1}, a_t) -> s_t: the prior is conditioned on an action
    # that has not been executed yet at the state it is predicting, and the
    # action's real effect on s_{t+1} reaches the model only indirectly through
    # the GRU. Imagination has always used the correct convention -- `imagine`
    # picks an action from the current state and applies it forward
    # (rssm.py:188-192) -- so training and imagination disagreed, and G3 and the
    # actor both live on the imagination side.
    #
    # taken[t] = a_t (the action chosen FROM state t); action[t] = a_{t-1}.
    a_index = {a: i for i, a in enumerate(action_vocab)}
    taken = np.zeros((T, len(action_vocab)), np.float32)
    for t, o in enumerate(ep.observations):
        j = a_index.get(action_key(o.action))
        if j is not None:
            taken[t, j] = 1.0
    # action[0] is all-zero: nothing preceded the first observation. That is a
    # distinct code from every one-hot, so the model can tell "no prior action"
    # from "the prior action was `nothing`" -- which are different facts.
    action = np.concatenate([np.zeros((1, len(action_vocab)), np.float32),
                             taken[:-1]], axis=0)

    cont = np.ones(T, np.float32)
    cont[-1] = 0.0

    # REWARD EVENTS and the decoy count, read from the adapter's per-step
    # scalars. Zeros when the adapter did not emit them (JSONL written before
    # the events existed), so old data still renders; the event head is then
    # simply never enabled on it.
    events = np.zeros((T, len(EVENT_NAMES)), np.float32)
    n_decoys = np.zeros(T, np.float32)
    for t, o in enumerate(ep.observations):
        sc = getattr(o, "scalars", None) or {}
        for j, name in enumerate(EVENT_NAMES):
            events[t, j] = float(sc.get(f"ev_{name}", 0.0))
        n_decoys[t] = float(sc.get("n_decoys", 0.0))
    return {
        "vector": vector,
        "bits": bits,
        "bits_prev": bits_prev,
        "action": action,
        "taken_action": taken,
        "reward": ep.rewards.astype(np.float32),
        "cont": cont,
        "events": events,
        "n_decoys": n_decoys,
    }


def build_windows(
    episodes: Mapping[str, Episode], seq_len: int, stride: int | None = None
) -> list[Window]:
    """Tile each episode with fixed-length windows.

    Selection uses ONLY the episode id and the index (L12). Short episodes -- the
    DFS runs terminate at ~5 steps when the target pool empties -- yield a single
    truncated window rather than being silently dropped, because those runs are
    disproportionately rich in changed transitions.
    """
    stride = stride or seq_len
    out: list[Window] = []
    for ep_id, ep in episodes.items():
        if ep.T < 2:
            continue
        if ep.T <= seq_len:
            out.append(Window(ep_id, 0, ep.T))
            continue
        for s in range(0, ep.T - seq_len + 1, stride):
            out.append(Window(ep_id, s, s + seq_len))
    return out


def strategy_family(run_id: str) -> str:
    """`dfs` | `bfs` | `other`, from the run id.

    Red's BFS variants are the breadth-first counterparts of the depth-first
    ones: `bfssd_*` to `sd_*`, `bfsexfil_*` to `exfil_*`. Same goals, same
    topology, same detectors -- only the traversal order differs, which is
    exactly what gate G4 holds out. The `p1_` prefix is the Phase-1 rescale of
    the same arm and carries the same family.
    """
    r = run_id[3:] if run_id.startswith("p1_") else run_id
    if r.startswith("bfs"):
        return "bfs"
    if r.startswith("dfs"):
        return "dfs"
    return "other"


def load_families(data_dir, run_ids: Iterable[str]) -> dict[str, str]:
    """run_id -> ATTACKER FAMILY, read from the rollout's own run_config.json.

    The family is `env_summary.red_strategy` -- Cyberwheel's actual red strategy
    class -- except when red was inactive, which is not an attacker and gets its
    own label (those runs record a leftover `red_strategy: ServerDowntime` that
    nothing ever used, so the strategy field alone would mislabel them).

    Two other candidates were rejected:
      * the run-id prefix (`strategy_family` above). It collapses ServerDowntime,
        Exfiltration, BruteForce and the inactive control into a single bucket
        `other`, so five of the six strategies on disk are indistinguishable and
        no hold-out except BFS is expressible.
      * `run_config.strategy_family`. That is the same dfs/bfs/other tag, hand-
        written into the sweep YAML, and `sim/env_factory.py:128-133` says of it
        "the sim never reads it".

    Reads JSON off disk and imports nothing -- safe from either venv. A run whose
    run_config.json is missing falls back to `strategy_family`, so a directory
    written before this existed still splits, just coarsely.
    """
    root = Path(data_dir) / "trajectories"
    out: dict[str, str] = {}
    for r in run_ids:
        p = root / r / "run_config.json"
        if not p.exists():
            out[r] = strategy_family(r)
            continue
        d = json.loads(p.read_text())
        env = d.get("env_summary") or {}
        rc = d.get("run_config") or {}
        cls = env.get("red_agent_class") or rc.get("red_agent_class") or ""
        if "Inactive" in cls:
            out[r] = "Inactive"
        else:
            out[r] = (env.get("red_strategy") or rc.get("red_strategy")
                      or strategy_family(r))
    return out


def split_episodes(
    episode_ids: Sequence[str],
    fracs: tuple[float, float, float] = (0.7, 0.15, 0.15),
    by: str = "episode",
    seed: int = 1337,
    families: Mapping[str, str] | None = None,
    heldout: Sequence[str] = (),
    train_families: Sequence[str] | None = None,
    budget: int | None = None,
    exclude_runs: Sequence[str] = (),
) -> dict[str, str]:
    """episode_id -> 'train' | 'val' | 'test' | 'ignore'.

    `by='episode'` shuffles episodes. `by='run'` holds out whole RUNS AT RANDOM
    -- useful, but NOT gate G4: a random run split puts DFS and BFS on both
    sides. `by='family'` is G4 and the zero-shot sweep: whole ATTACKER FAMILIES
    are held out, so the test set is an attacker the model never saw.

    Family arguments (all optional; omitting every one of them reproduces the
    original BFS-only behaviour exactly, which is what keeps `results/base`
    comparable):
        families        run_id -> family. Default: `strategy_family`, the
                        coarse dfs/bfs/other prefix rule. `load_families` gives
                        the real six-way strategy labels.
        heldout         family names that become the TEST set. Default ('bfs',).
        train_families  restrict the training pool to these families. Runs in
                        neither list are labelled 'ignore' and drop out of every
                        set -- `entrypoints/worldmodel.py` filters on the exact
                        strings 'train'/'val'/'test', so this needs no call-site
                        change.
        budget          total TRAINING episodes, split EVENLY across the
                        training families. Validation is held aside separately
                        and does not count against it. This is what separates
                        diversity from data volume: without it, training on four
                        families is just "more data" than training on one.
        exclude_runs    runs dropped entirely, e.g. the 25-host network, whose
                        node count differs and which `policy_eval` cannot then
                        evaluate a policy on.

    BUDGETED SELECTION IS A PREFIX, DELIBERATELY. Episodes are sorted and the
    first `budget/n_families` of each family are taken, so a family's training
    set at a small allocation is a strict SUBSET of its set at a larger one. The
    UNION is not nested across N (at fixed budget, more families means fewer
    episodes each -- that is the whole point), but each family's contribution is,
    so a change along the curve is diversity rather than a resampling artifact.
    Validation is held aside from the END of each family, sized from the
    FAMILY's own episode count and never from the per-N allocation, so the val
    set is IDENTICAL at every N. That is what makes the val metric comparable
    along the curve -- sizing it from the allocation instead made both the train
    and val sets move with N, and then nothing along the curve was comparable.
    """
    ids = list(episode_ids)

    if by == "family":
        # GATE G4 and the diversity sweep. `by="run"` never implemented this --
        # it shuffles run NAMES, so DFS and BFS both land on both sides and the
        # resulting "cross-strategy PASS" measures nothing.
        drop = set(exclude_runs)
        runs = [r for r in sorted({i.split("/")[0] for i in ids}) if r not in drop]
        fam = (dict(families) if families is not None
               else {r: strategy_family(r) for r in runs})
        missing = [r for r in runs if r not in fam]
        if missing:
            raise ValueError(f"no family label for runs {missing}")

        held = tuple(heldout)
        if not held:
            if families is not None:
                raise ValueError(
                    "by='family' with an explicit family map needs "
                    "data.heldout_families -- which attacker is held out is "
                    "the experiment, not something to default")
            held = ("bfs",)                      # BACK-COMPAT: the original G4
        unknown = set(held) - set(fam.values())
        if unknown:
            raise ValueError(
                f"held-out families {sorted(unknown)} match no run; "
                f"available: {sorted(set(fam.values()))}")

        test_runs = [r for r in runs if fam[r] in held]
        pool = [r for r in runs if fam[r] not in held]
        if train_families is not None:
            keep = set(train_families)
            overlap = keep & set(held)
            if overlap:
                raise ValueError(
                    f"families {sorted(overlap)} are both trained on and held "
                    f"out -- that is not a zero-shot experiment")
            pool = [r for r in pool if fam[r] in keep]
        if not test_runs or not pool:
            raise ValueError(
                f"family split needs runs on both sides; got test={test_runs} "
                f"pool={pool} over families {sorted(set(fam.values()))}")

        if budget is None:
            # Unbudgeted: whole runs to val, exactly as before.
            order = list(pool)
            rng = np.random.default_rng(seed)
            rng.shuffle(order)
            n_va = max(1, int(len(order) * fracs[1]))
            assign = {r: "val" for r in order[:n_va]}
            assign |= {r: "train" for r in order[n_va:]}
            assign |= {r: "test" for r in test_runs}
            return {i: assign.get(i.split("/")[0], "ignore") for i in ids}

        pool_set, test_set = set(pool), set(test_runs)
        by_fam: dict[str, list[str]] = {}
        for e in sorted(ids):
            r = e.split("/")[0]
            if r in pool_set:
                by_fam.setdefault(fam[r], []).append(e)
        fams = sorted(by_fam)
        per = budget // len(fams)
        if per < 1:
            raise ValueError(
                f"budget {budget} over {len(fams)} families leaves {per} "
                f"training episodes each")

        out: dict[str, str] = {}
        short = []
        for f in fams:
            eps = by_fam[f]
            # Sized from the family, NOT from `per`: independent of N.
            n_va = max(1, min(VAL_PER_FAMILY_CAP, int(round(len(eps) * fracs[1]))))
            val, trainable = eps[-n_va:], eps[:-n_va]
            if len(trainable) < per:
                short.append((f, len(eps), len(trainable)))
                continue
            for e in trainable[:per]:
                out[e] = "train"
            for e in val:
                out[e] = "val"
        if short:
            raise ValueError(
                f"budget {budget} over {len(fams)} families needs {per} training "
                f"episodes each; too few available (family, total, trainable): "
                f"{short}")
        for e in ids:
            if e.split("/")[0] in test_set:
                out[e] = "test"
        return {i: out.get(i, "ignore") for i in ids}

    if by == "run":
        runs = sorted({i.split("/")[0] for i in ids})
        rng = np.random.default_rng(seed)
        rng.shuffle(runs)
        n_tr = max(1, int(len(runs) * fracs[0]))
        n_va = max(1, int(len(runs) * fracs[1])) if len(runs) - n_tr > 1 else 0
        assign = {r: "train" for r in runs[:n_tr]}
        assign |= {r: "val" for r in runs[n_tr:n_tr + n_va]}
        assign |= {r: "test" for r in runs[n_tr + n_va:]}
        return {i: assign[i.split("/")[0]] for i in ids}

    rng = np.random.default_rng(seed)
    order = list(ids)
    rng.shuffle(order)
    n_tr = int(len(order) * fracs[0])
    n_va = int(len(order) * fracs[1])
    out = {i: "train" for i in order[:n_tr]}
    out |= {i: "val" for i in order[n_tr:n_tr + n_va]}
    out |= {i: "test" for i in order[n_tr + n_va:]}
    return out
