"""Recurrent State-Space Model (DreamerV3, 2301.04104v2 §2).

    h_t = f(h_{t-1}, z_{t-1}, a_{t-1})        recurrent, action-conditioned
    z_t ~ q(z_t | h_t, x_t)                   posterior -- uses the observation
    z^_t ~ p(z^_t | h_t)                      prior     -- does NOT

The prior is what makes this a world model rather than a predictor: it rolls the
state forward with no observation at all, which is what `imagine()` does and what
behaviour learning trains on. Phase 0 had no prior, no recurrence, and different
variables on its input and output, so it could not be iterated even in principle.

`State` is OPAQUE. Nothing outside this module reads `.deter` or `.stoch`; callers
use `.feat`. That is what lets the latent representation change -- categorical to
Gaussian, different sizes -- without touching the heads, the trainers or the
actor-critic.

Two DreamerV3 details that matter more than they look:

  UNIMIX. Categorical latents are mixed with 1% uniform. Without it a
  posterior can collapse to a one-hot with effectively zero probability under
  the prior, the KL explodes, and training dies. Cheap insurance.

  FREE BITS. KL below `free_nats` (1 nat) is not penalised, so the model is not
  pushed to make the posterior degenerate early in training. With 52% of our
  transitions carrying no observable change, the pressure toward a degenerate
  posterior is unusually strong here.

Coefficients follow the paper (beta_dyn=0.5, beta_rep=0.1). The approved plan
wrote beta_dyn=1.0; both are exposed as config, and the paper value is the
default because this is a reimplementation of it.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["State", "RSSM", "RSSMConfig"]


@dataclass
class RSSMConfig:
    deter_dim: int = 512
    n_groups: int = 32          # categorical latent: 32 groups x 32 classes
    n_classes: int = 32
    hidden: int = 512
    unimix: float = 0.01
    free_nats: float = 1.0
    beta_dyn: float = 0.5
    beta_rep: float = 0.1
    # --- dynamics core (EMERALD arm; see models/tssm.py) ---
    # "gru"  : this file -- one GRUCell, DreamerV3.
    # "tssm" : causal temporal transformer over (z_{t-1}, a_{t-1}) tokens.
    # The remaining three are read by the tssm core only.
    dynamics: str = "gru"
    n_head: int = 8
    n_layers: int = 4
    context: int = 64
    # --- K-token latent (EMERALD's spatial latent; worldmodel.latent_tokens) ---
    # The fusion pool emits K query tokens; each gets its own n_groups
    # categoricals from a SHARED posterior MLP. The latent is then a
    # [n_tokens * n_groups, n_classes] categorical and every consumer of
    # "groups" (KL, entropy, feat, heads) is unchanged. 1 = today's single vector.
    n_tokens: int = 1

    @property
    def total_groups(self) -> int:
        return self.n_tokens * self.n_groups

    @property
    def stoch_dim(self) -> int:
        return self.total_groups * self.n_classes

    @property
    def feat_dim(self) -> int:
        return self.deter_dim + self.stoch_dim


@dataclass
class State:
    """Opaque latent state. Read `.feat`; do not reach for the fields."""

    deter: torch.Tensor            # [B, deter_dim]
    stoch: torch.Tensor            # [B, n_groups, n_classes] straight-through one-hot
    logits: torch.Tensor           # [B, n_groups, n_classes]

    @property
    def feat(self) -> torch.Tensor:
        """[B, deter_dim + stoch_dim] -- the only thing heads and actors see."""
        return torch.cat([self.deter, self.stoch.flatten(1)], dim=-1)

    def detach(self) -> "State":
        return State(self.deter.detach(), self.stoch.detach(), self.logits.detach())

    def __getitem__(self, idx) -> "State":
        return State(self.deter[idx], self.stoch[idx], self.logits[idx])


def _unimix(logits: torch.Tensor, mix: float) -> torch.Tensor:
    if mix <= 0.0:
        return logits
    probs = F.softmax(logits, dim=-1)
    probs = (1.0 - mix) * probs + mix / logits.shape[-1]
    return torch.log(probs + 1e-12)


def _sample(logits: torch.Tensor, sample: bool = True) -> torch.Tensor:
    """Straight-through categorical: hard one-hot forward, soft gradient back."""
    probs = F.softmax(logits, dim=-1)
    if sample:
        idx = torch.distributions.Categorical(logits=logits).sample()
        onehot = F.one_hot(idx, logits.shape[-1]).float()
    else:
        onehot = F.one_hot(logits.argmax(-1), logits.shape[-1]).float()
    return onehot + probs - probs.detach()


class RSSM(nn.Module):
    def __init__(self, cfg: RSSMConfig, action_dim: int, embed_dim: int) -> None:
        super().__init__()
        self.cfg = cfg
        self.action_dim = action_dim
        # h_{t-1}, z_{t-1}, a_{t-1} -> GRU input
        self.pre = nn.Sequential(
            nn.Linear(cfg.stoch_dim + action_dim, cfg.hidden), nn.LayerNorm(cfg.hidden), nn.SiLU()
        )
        self.gru = nn.GRUCell(cfg.hidden, cfg.deter_dim)
        # prior: h -> logits           (no observation -- this is imagination)
        self.prior_net = nn.Sequential(
            nn.Linear(cfg.deter_dim, cfg.hidden), nn.LayerNorm(cfg.hidden), nn.SiLU(),
            nn.Linear(cfg.hidden, cfg.stoch_dim),
        )
        # posterior: h, embed -> logits. `embed_dim` is the WHOLE fused embed
        # (K tokens x dim); the net reads one token at a time and is shared.
        if embed_dim % cfg.n_tokens:
            raise ValueError(f"embed_dim {embed_dim} not divisible by n_tokens {cfg.n_tokens}")
        self.token_dim = embed_dim // cfg.n_tokens
        self.post_net = nn.Sequential(
            nn.Linear(cfg.deter_dim + self.token_dim, cfg.hidden), nn.LayerNorm(cfg.hidden), nn.SiLU(),
            nn.Linear(cfg.hidden, cfg.n_groups * cfg.n_classes),
        )

    # ------------------------------------------------------------------ #
    def initial(self, batch: int, device: torch.device | str = "cpu") -> State:
        c = self.cfg
        zeros_l = torch.zeros(batch, c.total_groups, c.n_classes, device=device)
        return State(
            deter=torch.zeros(batch, c.deter_dim, device=device),
            stoch=zeros_l.clone(),
            logits=zeros_l,
        )

    def _logits(self, net: nn.Module, x: torch.Tensor) -> torch.Tensor:
        """net output -> [N, total_groups, n_classes] unimixed logits. `x` may
        carry a token axis ([N, K, in]); the view folds it into the groups."""
        c = self.cfg
        return _unimix(net(x).view(-1, c.total_groups, c.n_classes), c.unimix)

    def _tokens(self, embed: torch.Tensor) -> torch.Tensor:
        """[B, K*dim] fused embed -> [B, K, dim] tokens for the shared posterior."""
        return embed.view(embed.shape[0], self.cfg.n_tokens, self.token_dim)

    def img_step(self, state: State, action: torch.Tensor, sample: bool = True) -> State:
        """One step of the PRIOR: no observation involved. This is imagination."""
        x = torch.cat([state.stoch.flatten(1), action], dim=-1)
        deter = self.gru(self.pre(x), state.deter)
        logits = self._logits(self.prior_net, deter)
        return State(deter=deter, stoch=_sample(logits, sample), logits=logits)

    def obs_step(
        self, state: State, action: torch.Tensor, embed: torch.Tensor, sample: bool = True
    ) -> tuple[State, State]:
        """One step of the POSTERIOR. Returns (posterior, prior) -- the prior is
        kept because the dynamics loss trains it to match the posterior."""
        prior = self.img_step(state, action, sample)
        e = self._tokens(embed)                                        # [B, K, dim]
        d = prior.deter.unsqueeze(1).expand(-1, e.shape[1], -1)        # [B, K, deter]
        logits = self._logits(self.post_net, torch.cat([d, e], dim=-1))
        post = State(deter=prior.deter, stoch=_sample(logits, sample), logits=logits)
        return post, prior

    # ------------------------------------------------------------------ #
    def observe(
        self, embeds: torch.Tensor, actions: torch.Tensor, state: State | None = None
    ) -> tuple[State, State]:
        """Roll the posterior over a sequence.

        embeds  [B, T, E]; actions [B, T, A]  (action[t] is a_{t-1}, the action
        that LED to observation t -- the caller is responsible for that shift).
        Returns posterior and prior states batched as [B*T, ...].
        """
        B, T, _ = embeds.shape
        state = state or self.initial(B, embeds.device)
        posts, priors = [], []
        for t in range(T):
            state, prior = self.obs_step(state, actions[:, t], embeds[:, t])
            posts.append(state)
            priors.append(prior)
        return _stack(posts), _stack(priors)

    def imagine(
        self,
        state: State,
        policy: Callable[[torch.Tensor], torch.Tensor],
        horizon: int,
    ) -> tuple[State, torch.Tensor]:
        """Roll the PRIOR forward `horizon` steps with no observations.

        `policy` maps `feat -> action`. Returns states stacked as [B*H, ...] and
        the actions taken, [B, H, A]. This is what behaviour learning trains on,
        and what the compounding-error curve measures -- gate G3.
        """
        states, actions = [], []
        for _ in range(horizon):
            action = policy(state.feat)
            state = self.img_step(state, action)
            states.append(state)
            actions.append(action)
        return _stack(states), torch.stack(actions, dim=1)

    # ------------------------------------------------------------------ #
    def kl_loss(self, post: State, prior: State,
                valid: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """DreamerV3 balanced KL with free bits.

        Two terms with different stop-gradients: `dyn` pulls the PRIOR toward the
        posterior (teaching the dynamics to predict), `rep` pulls the POSTERIOR
        toward the prior (keeping the representation predictable). Weighting them
        unequally is what stops the representation from simply fleeing the
        dynamics model.
        """
        dyn = _kl(post.logits.detach(), prior.logits)
        rep = _kl(post.logits, prior.logits.detach())
        free = self.cfg.free_nats
        dyn = torch.clamp(dyn, min=free)
        rep = torch.clamp(rep, min=free)
        if valid is not None:                    # padded steps are not data
            m = valid.to(dyn.dtype)
            dyn = (dyn * m).sum() / (m.sum() + 1e-8)
            rep = (rep * m).sum() / (m.sum() + 1e-8)
        else:
            dyn, rep = dyn.mean(), rep.mean()
        return self.cfg.beta_dyn * dyn + self.cfg.beta_rep * rep, dyn.detach()

    @torch.no_grad()
    def kl_stats(self, post: State, prior: State,
                 valid: torch.Tensor | None = None) -> dict[str, float]:
        """DIAGNOSTICS ONLY -- the loss above is untouched.

        `kl_loss` clamps per step at `free_nats` BEFORE averaging, so the logged
        `kl` can never fall below `beta_dyn + beta_rep` nats and `kl_dyn` never
        below 1.0. Once the floor binds, those numbers say nothing about whether
        the posterior has collapsed onto the prior. This reports the raw values:

            kl_raw          unclamped mean KL(post || prior), nats, summed over groups
            kl_below_free   fraction of steps whose raw KL is under the floor
            post_entropy    posterior entropy, nats, summed over groups
            prior_entropy   prior entropy, same units

        Reading it: max entropy is n_groups * ln(n_classes) = 110.9 for 32x32.
        kl_raw ~ 0 with BOTH entropies near the max is collapse to the unimix
        uniform prior -- imagination is then noise. kl_raw ~ 0 with both
        entropies low means the prior genuinely predicts the posterior, which is
        what a near-deterministic environment should look like.
        """
        raw = _kl(post.logits, prior.logits)
        m = valid.to(raw.dtype) if valid is not None else torch.ones_like(raw)

        def mean(x: torch.Tensor) -> float:
            return float((x * m).sum() / (m.sum() + 1e-8))

        return {
            "kl_raw": mean(raw),
            "kl_below_free": mean((raw < self.cfg.free_nats).to(raw.dtype)),
            "post_entropy": mean(_entropy(post.logits)),
            "prior_entropy": mean(_entropy(prior.logits)),
        }


def _entropy(logits: torch.Tensor) -> torch.Tensor:
    """[N, G, C] -> [N], nats, summed over groups."""
    return -(F.softmax(logits, -1) * F.log_softmax(logits, -1)).sum(-1).sum(-1)


def _kl(p_logits: torch.Tensor, q_logits: torch.Tensor) -> torch.Tensor:
    p = F.softmax(p_logits, dim=-1)
    return (p * (F.log_softmax(p_logits, -1) - F.log_softmax(q_logits, -1))).sum(-1).sum(-1)


def _stack(states: list[State]) -> State:
    """[T] of [B,...] -> one State batched [B*T, ...], batch-major flattened.

    Stacks along dim=1 to [B, T, ...] and reshapes to [B*T, ...], so timesteps
    for each batch item are contiguous (batch-major, not time-major).
    Field-generic so a State subclass carrying extra tensors (the TSSM's
    context window) stacks the same way. For `State` itself this is exactly
    the old three-field code.
    """
    cls = type(states[0])
    out = {}
    for f in fields(cls):
        v = torch.stack([getattr(s, f.name) for s in states], dim=1)
        B, T = v.shape[:2]
        out[f.name] = v.reshape(B * T, *v.shape[2:])
    return cls(**out)
