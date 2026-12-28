"""World-model gradient step with PERSISTENT optimiser state.

MIRRORS `training/wm_trainer.py::fit`, which cannot be called in a loop:

  * it builds `AdamW` AND `OneCycleLR(total_steps=epochs*len(loader))` inside
    itself (`wm_trainer.py:99-103`), so every call restarts warmup->anneal and
    throws away Adam's moments;
  * it resets `TrainState()` (`:104`), so epoch 0 of every call overwrites the
    checkpoint regardless of whether the model got better.

Both are correct for a fixed-length run and wrong for an open-ended one. The
OBJECTIVE is not mirrored -- this calls `WorldModel.loss(batch)`, the same
function the offline trainer calls. If the two ever disagree on a loss term,
that is a bug.
"""

from __future__ import annotations

import logging

import torch

log = logging.getLogger(__name__)

__all__ = ["WorldModelStepper"]


class WorldModelStepper:
    """Owns (model, optimiser) across an unbounded number of steps."""

    def __init__(self, model, *, lr: float = 3e-4, weight_decay: float = 1e-4,
                 grad_clip: float = 1.0, device: str = "cpu",
                 warmup_steps: int = 1000) -> None:
        self.model = model.to(device)
        self.device = device
        self.grad_clip = grad_clip
        self.base_lr = lr
        # Constant LR after a linear warmup. OneCycle needs a known total step
        # count, which an open-ended loop does not have; a flat schedule is the
        # honest choice rather than inventing a horizon.
        self.warmup_steps = max(1, warmup_steps)
        self.opt = torch.optim.AdamW(model.parameters(), lr=lr,
                                     weight_decay=weight_decay)
        self.steps = 0

    def _set_lr(self) -> float:
        lr = self.base_lr * min(1.0, (self.steps + 1) / self.warmup_steps)
        for g in self.opt.param_groups:
            g["lr"] = lr
        return lr

    def step(self, batch: dict) -> dict:
        """One gradient step. Returns the same log keys `WorldModel.loss` emits."""
        self.model.train()
        batch = {k: v.to(self.device) if torch.is_tensor(v) else v
                 for k, v in batch.items()}
        lr = self._set_lr()
        loss, logs = self.model.loss(batch)
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
        self.opt.step()
        self.steps += 1
        return {**logs, "lr": lr, "grad_norm": float(gn)}

    # -- checkpointing ------------------------------------------------------ #
    def state_dict(self) -> dict:
        """Unlike the offline checkpoint (`wm_trainer.py:161-164`, model only),
        this carries the optimiser -- resuming a loop without Adam's moments
        restarts the effective learning rate."""
        return {"model": self.model.state_dict(),
                "opt": self.opt.state_dict(), "steps": self.steps}

    def load_state_dict(self, d: dict) -> None:
        self.model.load_state_dict(d["model"])
        if "opt" in d:
            self.opt.load_state_dict(d["opt"])
        self.steps = int(d.get("steps", 0))
