"""Metrics for a world model. RUNS ONLY IN .venvs/modeling.

One definition, imported by both trainers and the evaluator. Phase 0 computed
accuracy in two places and they disagreed, which is how a model-selection bug
survived an entire run.

THE THREE NUMBERS THAT MATTER, AND WHY
--------------------------------------
CHANGED-CELL ACCURACY
    ~99% of node-bits are identical between consecutive steps, so overall
    accuracy is ~99% for a model that has learned nothing except persistence.
    Restricting to cells that ACTUALLY CHANGED is the only honest measure, and it
    is what the Phase-0 gate reported (71.04% against a 14.41% bar).

COPY-PREVIOUS BASELINE
    Mandatory here, not optional. 39-52% of consecutive frames are byte-identical
    and the observation is unchanged at the moment of compromise, so "output the
    input" is a very strong baseline that will look excellent on any aggregate.
    A world model that cannot beat it has learned nothing.

COMPOUNDING ERROR (gate G3)
    Accuracy as a function of imagined rollout length, with NO observations after
    the first. This is the number that decides whether behaviour learning is
    viable: DreamerV3's actor trains on ~15-step imagined rollouts, and every
    measurement in Phase 0 was one-step. If accuracy collapses by step 3, a policy
    trained inside this model is optimising against a fantasy.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

__all__ = ["StateMetrics", "score_bits", "copy_previous_baseline",
           "compounding_error", "compounding_error_over_loader"]


@dataclass
class StateMetrics:
    changed_accuracy: float          # THE headline
    overall_accuracy: float
    unchanged_accuracy: float
    exact_match: float               # whole-state, all nodes all bits
    n_changed: int
    n_total: int
    per_bit_changed: dict[str, float] = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "changed_accuracy": self.changed_accuracy,
            "overall_accuracy": self.overall_accuracy,
            "unchanged_accuracy": self.unchanged_accuracy,
            "exact_match": self.exact_match,
            "n_changed": self.n_changed,
            "n_total": self.n_total,
            "per_bit_changed": self.per_bit_changed,
        }


BIT_NAMES = ("availability", "defender_asset", "activity", "history")


def score_bits(
    pred: torch.Tensor, target: torch.Tensor, prev: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> StateMetrics:
    """`pred`/`target`/`prev` are `[..., N, n_bits]`; pred may be logits or probs.

    `mask` is `[...]` over the leading (batch/time) dims, marking real steps --
    padded steps from `collate_windows` must not be scored.
    """
    p = (pred > 0).float() if pred.min() < 0 or pred.max() > 1 else (pred > 0.5).float()
    t, pv = target.float(), prev.float()
    correct = (p == t)

    if mask is not None:
        keep = mask.bool().unsqueeze(-1).unsqueeze(-1).expand_as(t)
    else:
        keep = torch.ones_like(t, dtype=torch.bool)

    changed = (t != pv) & keep
    unchanged = (t == pv) & keep
    n_ch = int(changed.sum())

    per_bit = {}
    for b, name in enumerate(BIT_NAMES[: t.shape[-1]]):
        m = changed[..., b]
        per_bit[name] = float(correct[..., b][m].float().mean()) if int(m.sum()) else float("nan")

    # whole-state exact match: every node and bit right at a step
    flat_ok = (correct | ~keep).flatten(start_dim=-2).all(dim=-1)
    em_mask = mask.bool() if mask is not None else torch.ones_like(flat_ok, dtype=torch.bool)

    return StateMetrics(
        changed_accuracy=float(correct[changed].float().mean()) if n_ch else float("nan"),
        overall_accuracy=float(correct[keep].float().mean()),
        unchanged_accuracy=float(correct[unchanged].float().mean()) if int(unchanged.sum()) else float("nan"),
        exact_match=float(flat_ok[em_mask].float().mean()) if int(em_mask.sum()) else float("nan"),
        n_changed=n_ch,
        n_total=int(keep.sum()),
        per_bit_changed=per_bit,
    )


def copy_previous_baseline(
    target: torch.Tensor, prev: torch.Tensor, mask: torch.Tensor | None = None
) -> StateMetrics:
    """The bar. Predicts `prev` verbatim, so it scores EXACTLY 0 on changed cells
    and near-100% overall -- which is precisely why the aggregate is useless."""
    return score_bits(prev, target, prev, mask)


@torch.no_grad()
def compounding_error(
    model,
    batch: dict[str, torch.Tensor],
    horizons: tuple[int, ...] = (1, 2, 3, 5, 10),
    warmup: int = 4,
) -> dict[int, StateMetrics]:
    """Gate G3: observe `warmup` steps, then imagine with NO further observations.

    The action sequence is taken from the data (so the comparison is against what
    actually happened) but the OBSERVATIONS are withheld -- the model must carry
    the state forward through its prior alone. Anything less is teacher forcing
    wearing a disguise.
    """
    model.eval()
    actions = batch["action"]
    B, T, _ = actions.shape
    max_h = max(horizons)
    if warmup + max_h > T:
        raise ValueError(
            f"need warmup+{max_h} <= T, got warmup={warmup} horizon={max_h} T={T}. "
            f"Use longer windows or shorter horizons."
        )

    obs_warm = {
        m: v[:, :warmup] for m, v in batch.items()
        if m in getattr(model, "input_keys", {"vector"})
    }
    post, _ = model.observe(obs_warm, actions[:, :warmup])
    last = post[torch.arange(B) * warmup + (warmup - 1)]

    out: dict[int, StateMetrics] = {}
    state = last
    preds = []
    for h in range(max_h):
        state = model.rssm.img_step(state, actions[:, warmup + h])
        preds.append(model.decode(state, n_nodes=batch["bits"].shape[2]).bits)
    # A short episode padded up to the window length has no real data at these
    # indices; scoring padding as an imagined prediction would report accuracy on
    # rows that never happened.
    valid = batch.get("valid")
    for h in horizons:
        idx = warmup + h - 1
        out[h] = score_bits(
            preds[h - 1],
            batch["bits"][:, idx],
            batch["bits_prev"][:, idx],
            mask=None if valid is None else valid[:, idx],
        )
    return out


@torch.no_grad()
def compounding_error_over_loader(
    model,
    loader,
    device,
    horizons: tuple[int, ...] = (1, 2, 3, 5, 10),
    warmup: int = 4,
) -> dict[int, StateMetrics]:
    """G3 over the WHOLE validation set, not one batch.

    Running this on a single batch was wrong and produced a non-curve
    (0.667 / 0.000 / 0.760 / 1.000 / 0.632) off ~19 changed cells -- sampling
    noise dressed as a gate result. Two things make the sample small: only one
    batch was used, and after masking, the ~5-step DFS episodes contribute no
    valid rows at the longer horizons. This fixes the first; `n_changed` is
    reported per horizon so the second stays visible rather than implied.

    Batches too short for `warmup + max(horizons)` are SKIPPED, and the number
    skipped is returned under key -1 so a silently tiny sample cannot be mistaken
    for a measurement.
    """
    model.eval()
    max_h = max(horizons)
    acc: dict[int, list] = {h: [] for h in horizons}
    skipped = used = 0

    for batch in loader:
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        actions = batch["action"]
        B, T, _ = actions.shape
        if warmup + max_h > T:
            skipped += 1
            continue
        used += 1
        obs_warm = {m: v[:, :warmup] for m, v in batch.items()
                    if m in getattr(model, "input_keys", {"vector"})}
        post, _ = model.observe(obs_warm, actions[:, :warmup])
        state = post[torch.arange(B, device=actions.device) * warmup + (warmup - 1)]
        n_nodes = batch["bits"].shape[2]
        preds = []
        for h in range(max_h):
            state = model.rssm.img_step(state, actions[:, warmup + h])
            preds.append(model.decode(state, n_nodes=n_nodes).bits)
        valid = batch.get("valid")
        for h in horizons:
            idx = warmup + h - 1
            acc[h].append((
                preds[h - 1].cpu(),
                batch["bits"][:, idx].cpu(),
                batch["bits_prev"][:, idx].cpu(),
                None if valid is None else valid[:, idx].cpu(),
            ))

    out: dict[int, StateMetrics] = {}
    for h, parts in acc.items():
        if not parts:
            continue
        P = torch.cat([p for p, _, _, _ in parts])
        T_ = torch.cat([t for _, t, _, _ in parts])
        V = torch.cat([v for _, _, v, _ in parts])
        M = None if parts[0][3] is None else torch.cat([m for _, _, _, m in parts])
        out[h] = score_bits(P, T_, V, mask=M)
    out[-1] = StateMetrics(  # bookkeeping row: how much data this rested on
        changed_accuracy=float("nan"), overall_accuracy=float("nan"),
        unchanged_accuracy=float("nan"), exact_match=float("nan"),
        n_changed=used, n_total=skipped,
    )
    return out
