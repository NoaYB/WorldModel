"""Actor-critic gradient step on imagined rollouts, with PERSISTENT state.

MIRRORS `training/ac_trainer.py::fit_actor_critic`, which cannot be reused here:

  * it constructs Actor and Critic internally (`:85-87`), so every call starts
    behaviour learning from scratch;
  * it calls `requires_grad_(False)` on EVERY world-model parameter (`:80-82`).
    That is right when behaviour learning is a separate process, and FATAL in a
    concurrent one -- the same model object must keep training. This module
    wraps imagination in `torch.no_grad()` per rollout instead, so no gradient
    reaches the world model while its parameters stay trainable for `wm_step`.

The OBJECTIVE is shared: this calls `models.actorcritic.actor_critic_loss`, the
same REINFORCE-with-EMA-baseline the offline trainer uses.

THE G3 GATE STILL APPLIES. `ac_trainer` refuses to train a policy inside a model
whose imagination has collapsed (`:66-78`). That refusal is not inherited by
this module, so it is re-implemented here as a per-iteration check -- in a
concurrent loop imagination quality MOVES, and a gate measured once at the start
would be meaningless.
"""

from __future__ import annotations

import logging
import math

import torch

from models.actorcritic import Actor, Critic, ReturnNorm, actor_critic_loss

log = logging.getLogger(__name__)

__all__ = ["BehaviourStepper", "G3NotMetError"]


class G3NotMetError(RuntimeError):
    """Imagination is not accurate enough for behaviour learning to mean anything."""


class BehaviourStepper:
    """Owns (actor, critic, optimisers) across an unbounded number of steps."""

    def __init__(self, model, n_actions: int, cfg, *, lr: float | None = None,
                 device: str = "cpu", grad_clip: float | None = None,
                 g3_threshold: float = 0.20, total_steps: int | None = None) -> None:
        self.model = model
        self.cfg = cfg
        self.device = device
        # PREFER THE CONFIG. These were hardcoded here and in `ac_trainer`, and
        # neither `train.lr` nor `train.grad_clip` ever reached them -- those
        # only ever configured the WORLD MODEL. An explicit argument still wins,
        # so existing callers are unaffected, but the defaults now come from
        # `ActorCriticConfig` where they can be set per experiment.
        self.grad_clip = grad_clip if grad_clip is not None else getattr(
            cfg, "grad_clip", 100.0)
        lr = lr if lr is not None else getattr(cfg, "lr", 3e-5)
        self.g3_threshold = g3_threshold
        latent = model.cfg.rssm.feat_dim
        self.actor = Actor(latent, n_actions, cfg).to(device)
        self.critic = Critic(latent, cfg).to(device)
        # Persistent return scale, only when the arm asks for it. Held on this
        # object rather than rebuilt per call: the whole point is that the
        # statistics survive across gradient steps.
        self.retnorm = (
            ReturnNorm(getattr(cfg, "retnorm_rate", 0.01),
                       getattr(cfg, "retnorm_limit", 1.0)).to(device)
            if getattr(cfg, "return_norm", "batch_std") == "percentile_ema"
            else None)
        self.opt_a = torch.optim.AdamW(self.actor.parameters(), lr=lr)
        self.opt_c = torch.optim.AdamW(self.critic.parameters(), lr=lr)
        self.steps = 0
        # LR SCHEDULE. Default (warmup 0, const) reproduces the historical
        # constant lr exactly: `_lr()` then returns base_lr at every step and
        # the param_group is set to the value it already holds.
        self.base_lr = float(lr)
        self.lr_warmup = int(getattr(cfg, "lr_warmup", 0))
        self.lr_schedule = str(getattr(cfg, "lr_schedule", "const"))
        anneal = int(getattr(cfg, "lr_anneal", 0))
        self.lr_anneal = anneal if anneal > 0 else (int(total_steps) if total_steps else 0)
        if self.lr_schedule not in ("const", "linear", "cosine"):
            raise ValueError(f"unknown lr_schedule {self.lr_schedule!r}")
        if self.lr_schedule != "const" and self.lr_anneal <= 0:
            raise ValueError("lr_schedule needs lr_anneal > 0 or a known total_steps")

    def _lr(self) -> float:
        """DreamerV3 `_make_opt` (agent.py:342-379): linear warmup 0 -> lr, then
        const, or linear / cosine decay to 0.1x lr over (anneal - warmup)."""
        t, lr = self.steps, self.base_lr
        if self.lr_warmup > 0 and t < self.lr_warmup:
            return lr * (t + 1) / self.lr_warmup
        if self.lr_schedule == "const":
            return lr
        span = max(self.lr_anneal - self.lr_warmup, 1)
        frac = min(max((t - self.lr_warmup) / span, 0.0), 1.0)
        if self.lr_schedule == "linear":
            return lr * (1.0 - 0.9 * frac)
        return 0.1 * lr + 0.9 * lr * 0.5 * (1.0 + math.cos(math.pi * frac))

    def check_g3(self, g3_changed_accuracy: float | None) -> None:
        """Call before stepping. Same contract as ac_trainer.py:66-78, but meant
        to be re-checked as imagination quality drifts during the loop."""
        if g3_changed_accuracy is None:
            raise G3NotMetError(
                "refusing to train a policy without a measured G3 result")
        if not (g3_changed_accuracy > self.g3_threshold):
            raise G3NotMetError(
                f"G3 not met: imagined changed-accuracy "
                f"{g3_changed_accuracy:.4f} <= {self.g3_threshold:.4f}. A policy "
                f"trained in this model would be optimising against a fantasy."
            )

    def step(self, batch: dict) -> dict:
        """One actor and one critic update, from states imagined by the model."""
        batch = {k: v.to(self.device) if torch.is_tensor(v) else v
                 for k, v in batch.items()}
        B, T = batch["action"].shape[:2]

        # Start states from REAL data. no_grad, not requires_grad_(False): the
        # world model must stay trainable for the concurrent wm_step.
        with torch.no_grad():
            post, _ = self.model.observe(batch, batch["action"])
            # Last VALID step, never index T-1: windows are ragged (the DFS runs
            # self-terminate at ~5 steps and pad to seq_len), and imagining from
            # a padded all-zero state trains the actor on states the environment
            # cannot produce. `post` is flattened [B*T].
            valid = batch.get("valid")
            last = (torch.full((B,), T - 1, device=self.device, dtype=torch.long)
                    if valid is None
                    else valid.long().sum(1).clamp(min=1) - 1)
            start = post[torch.arange(B, device=self.device) * T + last]

        feats, acts = [], []
        state = start
        for _ in range(self.cfg.horizon):
            f = state.feat
            a = self.actor.act(f)
            feats.append(f)
            acts.append(a)
            with torch.no_grad():
                state = self.model.rssm.img_step(state, a)
        feat = torch.stack(feats, 1)
        action = torch.stack(acts, 1)

        with torch.no_grad():
            flat = feat.reshape(B * self.cfg.horizon, -1)
            # `scalar` is the historical RewardHead path; `events`/`hybrid`
            # compose the reward from event probabilities (OSC reward arms).
            reward, ev_logs = self.model.imagined_reward(
                flat, getattr(self.cfg, "imagined_reward", "scalar"))
            reward = reward.view(B, self.cfg.horizon)
            cont = (self.model.cont_head(flat).view(B, self.cfg.horizon)
                    if self.model.cont_head is not None
                    else torch.ones(B, self.cfg.horizon, device=self.device))

        out = actor_critic_loss(self.actor, self.critic, feat, action,
                                reward, cont, self.cfg, retnorm=self.retnorm)
        out.logs.update(ev_logs)
        lr = self._lr()
        for opt in (self.opt_a, self.opt_c):
            for g in opt.param_groups:
                g["lr"] = lr
        out.logs["lr"] = lr
        self.opt_a.zero_grad(set_to_none=True)
        out.actor.backward(retain_graph=True)
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.grad_clip)
        self.opt_a.step()

        self.opt_c.zero_grad(set_to_none=True)
        out.critic.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), self.grad_clip)
        self.opt_c.step()
        self.critic.update_target()
        self.steps += 1
        return out.logs

    @torch.no_grad()
    def act(self, feat: torch.Tensor, mask: list[bool] | None = None) -> int:
        """Greedy vocabulary index, masked to the legal set. Used for collection."""
        probs = self.actor(feat).probs[0]
        if mask is None:
            return int(probs.argmax())
        legal = [(float(probs[j]), j) for j in range(probs.shape[0]) if mask[j]]
        if not legal:
            raise RuntimeError("no legal action in the mask")
        return max(legal)[1]

    def state_dict(self) -> dict:
        return {"actor": self.actor.state_dict(), "critic": self.critic.state_dict(),
                "opt_a": self.opt_a.state_dict(), "opt_c": self.opt_c.state_dict(),
                "steps": self.steps}

    def load_state_dict(self, d: dict) -> None:
        self.actor.load_state_dict(d["actor"])
        self.critic.load_state_dict(d["critic"])
        if "opt_a" in d:
            self.opt_a.load_state_dict(d["opt_a"])
            self.opt_c.load_state_dict(d["opt_c"])
        self.steps = int(d.get("steps", 0))
