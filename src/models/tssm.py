"""Transformer State-Space Model -- the EMERALD / TransDreamer dynamics core.

Same interface as `rssm.RSSM`, one substitution: the GRU that carries `h` is
replaced by a causal transformer over the token history

    x_t = pre(z_{t-1}, a_{t-1})            exactly the GRU's input today
    h_t = Transformer(x_1 .. x_t)          masked self-attention, RoPE
    z^_t ~ p(z^_t | h_t)                   prior      (unchanged MLP)
    z_t  ~ q(z_t | e_t)                    posterior  (observation ONLY)

The posterior no longer sees `h`. That is EMERALD's eq. (1) (and STORM's, and
IRIS's), and it is what lets `observe()` run as ONE parallel pass over the
window instead of a Python loop over T: every z_t comes straight from its
embedding, so the token sequence is known up front. History still reaches the
heads and the actor through `h_t` inside `feat = [h_t, z_t]`.

STATE CARRIES ITS OWN CONTEXT. Every consumer indexes states on the batch axis
(`start = post[arange(B)*T + last]`) and then calls `img_step` from there, so a
module-level KV cache cannot follow. `TState` therefore holds a left-aligned
window of the last `context` tokens plus a per-row length; a step writes the
new token at index `ctx_len` (rolling left when full) and re-runs the stack
over the window. Padding sits AFTER every real token, so the causal mask alone
is correct -- no key-padding mask, no all-masked query rows. Recompute costs
`context` x `n_layers` per step, which at 64 x 4 is nothing.

Nothing about the KL, unimix, free bits or the heads changes; those are
inherited from `RSSM` verbatim.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.blocks import Block, RoPE
from models.rssm import RSSM, RSSMConfig, State, _sample, _stack

__all__ = ["TState", "TSSM", "build_dynamics"]


@dataclass
class TState(State):
    """`State` plus the token window the transformer needs to continue."""

    ctx: torch.Tensor = None       # [B, context, hidden]  left-aligned tokens
    ctx_len: torch.Tensor = None   # [B] long              how many are real

    def detach(self) -> "TState":
        return TState(self.deter.detach(), self.stoch.detach(), self.logits.detach(),
                      self.ctx.detach(), self.ctx_len)

    def __getitem__(self, idx) -> "TState":
        return TState(self.deter[idx], self.stoch[idx], self.logits[idx],
                      self.ctx[idx], self.ctx_len[idx])


class TSSM(RSSM):
    def __init__(self, cfg: RSSMConfig, action_dim: int, embed_dim: int) -> None:
        super().__init__(cfg, action_dim, embed_dim)
        del self.gru
        if cfg.deter_dim % cfg.n_head:
            raise ValueError(f"deter_dim {cfg.deter_dim} not divisible by n_head {cfg.n_head}")
        # Posterior reads the embedding alone (EMERALD): rebuild without `deter`.
        # One token in, that token's n_groups categoricals out; shared over K.
        self.post_net = nn.Sequential(
            nn.Linear(self.token_dim, cfg.hidden), nn.LayerNorm(cfg.hidden), nn.SiLU(),
            nn.Linear(cfg.hidden, cfg.n_groups * cfg.n_classes),
        )
        self.inp = (nn.Linear(cfg.hidden, cfg.deter_dim)
                    if cfg.hidden != cfg.deter_dim else nn.Identity())
        rope = RoPE(10000.0, cfg.deter_dim // cfg.n_head, cfg.context)
        self.blocks = nn.ModuleList(
            Block(cfg.deter_dim, cfg.n_head, rope=rope, causal=True)
            for _ in range(cfg.n_layers)
        )
        self.norm = nn.RMSNorm(cfg.deter_dim)

    # ------------------------------------------------------------------ #
    def initial(self, batch: int, device: torch.device | str = "cpu") -> TState:
        c = self.cfg
        zeros_l = torch.zeros(batch, c.total_groups, c.n_classes, device=device)
        return TState(
            deter=torch.zeros(batch, c.deter_dim, device=device),
            stoch=zeros_l.clone(),
            logits=zeros_l,
            ctx=torch.zeros(batch, c.context, c.hidden, device=device),
            ctx_len=torch.zeros(batch, dtype=torch.long, device=device),
        )

    def _run(self, ctx: torch.Tensor) -> torch.Tensor:
        """[B, L, hidden] tokens -> [B, L, deter] causal hidden states."""
        x = self.inp(ctx)
        for blk in self.blocks:
            x = blk(x)
        return self.norm(x)

    def _token(self, stoch: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        return self.pre(torch.cat([stoch.flatten(1), action], dim=-1))

    def img_step(self, state: TState, action: torch.Tensor, sample: bool = True) -> TState:
        """One step of the PRIOR: append a token, re-read the window."""
        x = self._token(state.stoch, action)
        B, L = state.ctx.shape[:2]
        n = state.ctx_len
        full = n >= L
        ctx = torch.where(full[:, None, None], torch.roll(state.ctx, -1, dims=1), state.ctx)
        idx = torch.where(full, torch.full_like(n, L - 1), n)
        ar = torch.arange(B, device=x.device)
        ctx = ctx.index_put((ar, idx), x)                 # out-of-place
        deter = self._run(ctx)[ar, idx]
        logits = self._logits(self.prior_net, deter)
        return TState(deter=deter, stoch=_sample(logits, sample), logits=logits,
                      ctx=ctx, ctx_len=(n + 1).clamp(max=L))

    def obs_step(
        self, state: TState, action: torch.Tensor, embed: torch.Tensor, sample: bool = True
    ) -> tuple[TState, TState]:
        prior = self.img_step(state, action, sample)
        logits = self._logits(self.post_net, self._tokens(embed))
        post = TState(deter=prior.deter, stoch=_sample(logits, sample), logits=logits,
                      ctx=prior.ctx, ctx_len=prior.ctx_len)
        return post, prior

    # ------------------------------------------------------------------ #
    def observe(
        self, embeds: torch.Tensor, actions: torch.Tensor, state: TState | None = None
    ) -> tuple[TState, TState]:
        """Posterior over a window in ONE parallel pass (no loop over T).

        Same contract as `RSSM.observe`: embeds [B, T, E], actions [B, T, A]
        with action[t] = a_{t-1}; returns (post, prior) flattened [B*T, ...].
        The per-step context is the whole padded window for every t -- the
        readout at t never attends past t, so the tail is invisible -- with
        `ctx_len = t + 1`, which is exactly what `img_step` needs to continue.
        """
        c = self.cfg
        B, T, _ = embeds.shape
        L = c.context
        if T > L:
            raise ValueError(f"seq_len {T} exceeds tssm context {L}")
        if state is not None and bool((state.ctx_len != 0).any()):
            raise NotImplementedError("TSSM.observe continues only from initial()")
        G, C = c.total_groups, c.n_classes

        tok = self._tokens(embeds.reshape(B * T, -1))                       # [B*T, K, dim]
        post_logits = self._logits(self.post_net, tok).view(B, T, G, C)
        z_post = _sample(post_logits)
        z_prev = torch.cat([torch.zeros_like(z_post[:, :1]), z_post[:, :-1]], dim=1)
        x = self.pre(torch.cat([z_prev.flatten(2), actions], dim=-1))     # [B, T, hidden]
        xp = F.pad(x, (0, 0, 0, L - T))                                     # [B, L, hidden]
        h = self._run(xp)[:, :T]                                            # [B, T, deter]
        prior_logits = self._logits(self.prior_net, h.reshape(B * T, -1)).view(B, T, G, C)
        z_prior = _sample(prior_logits)

        ctx = xp.unsqueeze(1).expand(B, T, L, c.hidden).reshape(B * T, L, c.hidden)
        ctx_len = torch.arange(1, T + 1, device=embeds.device).expand(B, T).reshape(B * T)
        flat_h = h.reshape(B * T, -1)
        post = TState(flat_h, z_post.reshape(B * T, G, C), post_logits.reshape(B * T, G, C),
                      ctx, ctx_len)
        prior = TState(flat_h, z_prior.reshape(B * T, G, C), prior_logits.reshape(B * T, G, C),
                       ctx, ctx_len)
        return post, prior


def build_dynamics(cfg: RSSMConfig, action_dim: int, embed_dim: int) -> RSSM:
    """`cfg.dynamics` -> the core. "gru" is the untouched DreamerV3 RSSM."""
    if cfg.dynamics == "gru":
        return RSSM(cfg, action_dim=action_dim, embed_dim=embed_dim)
    if cfg.dynamics == "tssm":
        return TSSM(cfg, action_dim=action_dim, embed_dim=embed_dim)
    raise ValueError(f"unknown worldmodel.dynamics {cfg.dynamics!r} (gru | tssm)")
