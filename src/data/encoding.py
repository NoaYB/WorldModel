"""JSONL -> arrays. TORCH-FREE ON PURPOSE.

numpy only, so numpy-only consumers (eval/baselines) never pull torch into their
process. src/data/datasets.py wraps this in torch.utils.data; this module knows
nothing about torch.

TWO VIEWS of the same data, sharing one encoder so metrics stay comparable:

  build_cells()     one row per (transition, host) -- the Phase-0 view. Used by
                    baselines and by the legacy parallel-head predictor.
  build_sequences() one row per TRANSITION, ragged: hosts x fields flattened into
                    a sequence. Used by the autoregressive state decoder.

`sequences_to_cells()` flattens the sequence view back to the cell view, so
eval/metrics.py scores every architecture through identical code.

SPLIT IS BY EPISODE (or by RUN), never by step: consecutive states are
near-duplicates, so a step-level split leaks most of the answer.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from handoff import io as hio
from handoff.schema import CHANNELS, HOST_FIELDS, OBSERVED, STRUCTURAL, TRUE

# PHASE-0 ONLY, and a COARSENING. The real blue action is (verb x subnet); this
# keeps the verb and drops the subnet. Frozen deliberately: the Phase-0 predictor
# numbers in results/ were produced with this encoding and widening it here would
# move them silently. Phase 1 discovers the true vocabulary from data instead --
# see data.sequences.build_action_vocab, which is the authority. Do not reuse this.
BLUE_ACTIONS = ("nothing", "deploy_decoy", "remove_decoy")


# --------------------------------------------------------------------------- #
@dataclass
class FieldSpec:
    """Target-field layout, shared by every view and every architecture."""
    names: list[str]
    vocabs: dict[str, list]
    n_classes: list[int]
    static_mask: np.ndarray

    @property
    def n_fields(self) -> int:
        return len(self.names)

    @property
    def max_classes(self) -> int:
        return max(self.n_classes)


@dataclass
class CellView:
    """[N, F] arrays, one row per (transition, host)."""
    keys: list[str]
    episodes: list[str]
    runs: list[str]
    hosts: list[str]
    y_prev: np.ndarray
    y_true: np.ndarray
    x_num: np.ndarray
    text_paths: list[str]
    spec: FieldSpec

    def __len__(self) -> int:
        return len(self.keys)


@dataclass
class SequenceView:
    """One entry per transition; ragged over hosts."""
    keys: list[str]
    episodes: list[str]
    runs: list[str]
    hosts: list[list[str]]        # per transition
    y_prev: list[np.ndarray]      # each [n_hosts, F]
    y_true: list[np.ndarray]
    x_num: list[np.ndarray]       # each [n_hosts, D]  (per-host numeric features)
    text_paths: list[str]
    spec: FieldSpec

    def __len__(self) -> int:
        return len(self.keys)


# --------------------------------------------------------------------------- #
def _target_fields(target_channels, include_static: bool):
    fs = [f for f in HOST_FIELDS if f.channel in target_channels]
    return fs if include_static else [f for f in fs if not f.static]


def _collect_vocabs(transitions, fields) -> dict[str, list]:
    """Class list per field, from BOTH state and next_state -- a value that only
    ever appears as a target still needs an index, or the model cannot emit it."""
    seen: dict[str, set] = {f.name: set() for f in fields}
    for tr in transitions:
        for st in (tr.state, tr.next_state):
            for row in st.get("hosts", {}).values():
                for f in fields:
                    seen[f.name].add(row.get(f.name))
    out = {}
    for f in fields:
        out[f.name] = ([False, True] if f.dtype == "bool"
                       else sorted(seen[f.name], key=lambda v: (v is None, str(v))))
    return out


def _host_features(tr, host: str, input_fields, vocabs, show_truth: bool) -> np.ndarray:
    """Numeric encoding for one host. INPUT FIELDS ONLY -- never the target
    fields. Encoding the focus host's true-channel values here would hand the
    model the hidden state (ARCHITECTURE.md 7)."""
    st = tr.state
    row = st["hosts"].get(host, {})
    parts = []
    for f in input_fields:
        vocab = vocabs.get(f.name, [])
        v = np.zeros(len(vocab), dtype=np.float32)
        val = row.get(f.name)
        if val in vocab:
            v[vocab.index(val)] = 1.0
        parts.append(v)

    g = st.get("globals", {})
    live = [r for r in st.get("hosts", {}).values() if r.get("present")]
    parts.append(np.array([
        float(g.get("num_decoys_deployed", 0)), float(len(live)),
        float(sum(1 for r in live if r.get("alert_now"))),
        float(sum(1 for r in live if r.get("alert_ever"))),
        float(sum(1 for r in live if r.get("is_decoy"))),
        float(bool(row.get("alert_now"))), float(bool(row.get("alert_ever"))),
        float(bool(row.get("is_decoy"))),
    ], dtype=np.float32))

    blue = (tr.action or {}).get("blue", {})
    a = np.zeros(len(BLUE_ACTIONS) + 1, dtype=np.float32)
    name = blue.get("name") or ""
    a[BLUE_ACTIONS.index(name) if name in BLUE_ACTIONS else len(BLUE_ACTIONS)] = 1.0
    parts.append(a)
    parts.append(np.array([float(bool(blue.get("success")))], dtype=np.float32))

    if show_truth:              # ORACLE DIAGNOSTIC ONLY
        parts.append(np.array([
            float(g.get("n_unimpacted_servers", 0)), float(g.get("n_unknowns", 0)),
            float(sum(1 for r in live if r.get("impacted"))),
            float(sum(1 for r in live if r.get("escalated"))),
            float(bool(row.get("on_host"))),
            float(g.get("red_current_host") == host),
        ], dtype=np.float32))
    return np.concatenate(parts)


def _prepare(data_root, runs, target_channels, input_channels, include_static, limit):
    for c in tuple(target_channels) + tuple(input_channels):
        if c not in CHANNELS:
            raise ValueError(f"unknown channel {c!r}; valid: {CHANNELS}")
    transitions = list(hio.iter_runs(data_root, runs))
    if limit:
        transitions = transitions[:limit]
    if not transitions:
        raise SystemExit(f"no transitions under {data_root}/trajectories")

    tgt = _target_fields(target_channels, include_static)
    if not tgt:
        raise ValueError(f"no target fields for channels={target_channels}")
    inp = [f for f in HOST_FIELDS if f.channel in input_channels]
    vocabs = _collect_vocabs(transitions, list({f.name: f for f in tgt + inp}.values()))

    spec = FieldSpec(
        names=[f.name for f in tgt], vocabs=vocabs,
        n_classes=[len(vocabs[f.name]) for f in tgt],
        static_mask=np.array([f.static for f in tgt], dtype=bool))
    return transitions, spec, inp, tgt, (TRUE in input_channels)


def build_cells(data_root, runs=None, target_channels=(TRUE,),
                input_channels=(OBSERVED, STRUCTURAL), include_static=False,
                limit=None) -> CellView:
    trs, spec, inp, tgt, show_truth = _prepare(
        data_root, runs, target_channels, input_channels, include_static, limit)
    keys, eps, rns, hosts, tp, yp, yt, xs = [], [], [], [], [], [], [], []
    for tr in trs:
        path = (tr.meta or {}).get("text_path", "")
        run = (tr.meta or {}).get("run_id", "")
        for host in sorted(tr.state.get("hosts", {})):
            before = tr.state["hosts"][host]
            after = tr.next_state.get("hosts", {}).get(host)
            if after is None:
                continue
            keys.append(tr.key); eps.append(tr.episode_id); rns.append(run)
            hosts.append(host); tp.append(path)
            yp.append([spec.vocabs[n].index(before.get(n))
                       if before.get(n) in spec.vocabs[n] else 0 for n in spec.names])
            yt.append([spec.vocabs[n].index(after.get(n))
                       if after.get(n) in spec.vocabs[n] else 0 for n in spec.names])
            xs.append(_host_features(tr, host, inp, spec.vocabs, show_truth))
    return CellView(keys, eps, rns, hosts,
                    np.array(yp, dtype=np.int64), np.array(yt, dtype=np.int64),
                    np.stack(xs).astype(np.float32), tp, spec)


def build_sequences(data_root, runs=None, target_channels=(TRUE,),
                    input_channels=(OBSERVED, STRUCTURAL), include_static=False,
                    limit=None) -> SequenceView:
    trs, spec, inp, tgt, show_truth = _prepare(
        data_root, runs, target_channels, input_channels, include_static, limit)
    keys, eps, rns, hosts, tp, yp, yt, xs = [], [], [], [], [], [], [], []
    for tr in trs:
        hs = [h for h in sorted(tr.state.get("hosts", {}))
              if h in tr.next_state.get("hosts", {})]
        if not hs:
            continue
        keys.append(tr.key); eps.append(tr.episode_id)
        rns.append((tr.meta or {}).get("run_id", ""))
        tp.append((tr.meta or {}).get("text_path", "")); hosts.append(hs)
        yp.append(np.array([[spec.vocabs[n].index(tr.state["hosts"][h].get(n))
                             if tr.state["hosts"][h].get(n) in spec.vocabs[n] else 0
                             for n in spec.names] for h in hs], dtype=np.int64))
        yt.append(np.array([[spec.vocabs[n].index(tr.next_state["hosts"][h].get(n))
                             if tr.next_state["hosts"][h].get(n) in spec.vocabs[n] else 0
                             for n in spec.names] for h in hs], dtype=np.int64))
        xs.append(np.stack([_host_features(tr, h, inp, spec.vocabs, show_truth)
                            for h in hs]).astype(np.float32))
    return SequenceView(keys, eps, rns, hosts, yp, yt, xs, tp, spec)


def sequences_to_cells(view: SequenceView, preds: list[np.ndarray] | None = None):
    """Flatten the sequence view to the [N, F] contract eval/metrics.py takes.

    This is what keeps decoder and parallel-head arms scored by identical code --
    a metric difference would otherwise be indistinguishable from a model
    difference.
    """
    keys, hosts, yp, yt, pr = [], [], [], [], []
    for i, k in enumerate(view.keys):
        n = len(view.hosts[i])
        keys.extend([k] * n); hosts.extend(view.hosts[i])
        yp.append(view.y_prev[i]); yt.append(view.y_true[i])
        if preds is not None:
            pr.append(preds[i])
    out = (keys, hosts, np.concatenate(yp), np.concatenate(yt))
    return out + ((np.concatenate(pr),) if preds is not None else ())


# --------------------------------------------------------------------------- #
def split_indices(groups: list[str], seed: int = 1337,
                  fracs=(0.7, 0.15, 0.15)) -> dict[str, np.ndarray]:
    """Group-wise split. `groups` is per-example episode id (or run id for the
    cross-strategy generalization test)."""
    uniq = sorted(set(groups))
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)
    n = len(uniq)
    n_tr = max(1, int(round(fracs[0] * n)))
    n_va = max(1, int(round(fracs[1] * n))) if n - n_tr > 1 else 0
    sel = {"train": set(uniq[:n_tr]), "val": set(uniq[n_tr:n_tr + n_va]),
           "test": set(uniq[n_tr + n_va:])}
    arr = np.array(groups)
    return {k: np.where(np.isin(arr, list(v)))[0] for k, v in sel.items()}


def describe(view) -> str:
    is_seq = isinstance(view, SequenceView)
    yp = np.concatenate(view.y_prev) if is_seq else view.y_prev
    yt = np.concatenate(view.y_true) if is_seq else view.y_true
    ch = yt != yp
    lines = [
        f"{'sequences' if is_seq else 'cells':10s}: {len(view)}",
        f"episodes  : {len(set(view.episodes))}   runs: {len(set(view.runs))}",
        f"fields    : {view.spec.n_fields}  {view.spec.names}",
        f"cells     : {ch.size}  changed {int(ch.sum())} ({ch.mean():.3%})",
    ]
    if is_seq:
        n = [len(h) for h in view.hosts]
        lines.append(f"hosts/seq : min {min(n)} max {max(n)} mean {np.mean(n):.1f}")
    return "\n".join(lines)
