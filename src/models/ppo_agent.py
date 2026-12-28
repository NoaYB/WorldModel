"""GNN-PPO agent: the `graph` arm's encoder + fusion, a policy head and a value head.

RUNS ONLY IN .venvs/modeling. This is the baseline that isolates the world model:
it consumes exactly the observation the graph world-model arm consumes (the
`[N, 5]` IR node array over the fixed host graph), through exactly the same
`GraphNodeEncoder` + `CrossModalFusion` modules with the same hyperparameters,
and produces the same pooled embedding `e_t` that the RSSM posterior would read.
What is missing is everything after `e_t`: no RSSM, no replay, no imagination,
no reconstruction heads. The actor and value MLPs are the world-model arm's
`_mlp` (Linear-LayerNorm-SiLU x depth) on `e_t` directly.

Legality: the env returns a mask in vocab space; masked logits are set to -inf
both when sampling and inside the PPO loss, so log-probabilities and entropy are
taken over legal actions only -- the same information `BehaviourStepper.act`
uses for the world-model arms.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.distributions import Categorical

from models.actorcritic import _mlp
from models.obs_encoders import CrossModalFusion, GraphNodeEncoder


class GNNPPOAgent(nn.Module):
    def __init__(self, *, n_fields: int, dim: int, edge_index: torch.Tensor,
                 gnn_layers: int, gnn_heads: int, gnn_conv: str,
                 fusion_depth: int, n_head: int, n_actions: int,
                 hidden: int = 512, depth: int = 2) -> None:
        super().__init__()
        self.encoder = GraphNodeEncoder(n_fields, dim, edge_index, layers=gnn_layers,
                                        heads=gnn_heads, conv=gnn_conv)
        self.fusion = CrossModalFusion(dim, n_streams=1, depth=fusion_depth,
                                       n_head=n_head, n_queries=1)
        self.actor = _mlp(dim, hidden, n_actions, depth)
        self.value = _mlp(dim, hidden, 1, depth)
        self.n_actions = n_actions

    def features(self, vector: torch.Tensor) -> torch.Tensor:
        """`[B, N, F]` node array -> `[B, dim]` pooled embedding (the RSSM's `e_t`)."""
        return self.fusion([self.encoder(vector)])

    @staticmethod
    def masked_logits(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """`mask` is bool `[B, A]`, True = legal. Illegal -> -inf."""
        return logits.masked_fill(~mask, float("-inf"))

    def dist(self, feat: torch.Tensor, mask: torch.Tensor) -> Categorical:
        return Categorical(logits=self.masked_logits(self.actor(feat), mask))

    def evaluate(self, vector: torch.Tensor, mask: torch.Tensor,
                 action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(log_prob, entropy, value) for stored (obs, mask, action) -- the PPO update path."""
        feat = self.features(vector)
        d = self.dist(feat, mask)
        return d.log_prob(action), d.entropy(), self.value(feat).squeeze(-1)

    @torch.no_grad()
    def act(self, vector: torch.Tensor, mask: torch.Tensor) -> tuple[int, float, float]:
        """Sample one legal action for collection. Returns (index, log_prob, value)."""
        feat = self.features(vector)
        d = self.dist(feat, mask)
        a = d.sample()
        return int(a.item()), float(d.log_prob(a).item()), float(self.value(feat).squeeze(-1).item())


def gae(rewards: torch.Tensor, values: torch.Tensor, dones: torch.Tensor,
        gamma: float, lam: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Generalised advantage estimation over a flat rollout of consecutive steps.

    `dones[t]` = 1 if step t ended its episode; the bootstrap value after a terminal
    step is 0 (every episode in this env ends by `done`), so episodes never bleed
    into each other. Returns (advantages, returns), both `[T]`.
    """
    T = rewards.shape[0]
    adv = torch.zeros(T, dtype=rewards.dtype)
    last = torch.zeros((), dtype=rewards.dtype)
    for t in reversed(range(T)):
        next_v = torch.zeros((), dtype=rewards.dtype) if (t == T - 1 or dones[t] > 0) else values[t + 1]
        nonterminal = 0.0 if dones[t] > 0 else 1.0
        delta = rewards[t] + gamma * next_v * nonterminal - values[t]
        last = delta + gamma * lam * nonterminal * last
        adv[t] = last
    return adv, adv + values
