"""GNN-PPO baseline: config resolves like ez_graph, masking is exact, GAE is right.

    PYTHONPATH=src .venvs/modeling/bin/python tests/test_gnnppo_inert.py
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

from config import schema
from models.ppo_agent import GNNPPOAgent, gae

REPO = Path(__file__).resolve().parents[1]


def _toy_edges(n: int = 6) -> torch.Tensor:
    return torch.tensor([[i for i in range(n - 1)], [i + 1 for i in range(n - 1)]], dtype=torch.long)


def test_gp_graph_config_resolves_like_ez_graph():
    gp, ez = schema.load("gp_graph"), schema.load("ez_graph")
    for k in ("modalities", "dim", "fusion_depth", "n_head", "gnn_layers", "gnn_heads", "gnn_conv", "n_fields"):
        assert getattr(gp.worldmodel, k) == getattr(ez.worldmodel, k), k
    assert tuple(gp.worldmodel.modalities) == ("graph",)
    p = gp.ppo
    assert (p.rollout_episodes, p.epochs, p.minibatches) == (4, 4, 4)
    assert (p.gamma, p.gae_lambda, p.clip, p.ent_coef, p.vf_coef, p.max_grad_norm) == \
        (0.995, 0.95, 0.3, 0.02, 0.5, 0.5)
    assert p.norm_adv and p.clip_vloss
    assert gp.run.name == "gp_graph"
    # the additive section must not disturb an existing arm
    assert ez.ppo.rollout_episodes == 4 and ez.actorcritic.lr_warmup == 1000


def test_masked_policy_never_samples_illegal():
    torch.manual_seed(0)
    n, A = 6, 7
    ag = GNNPPOAgent(n_fields=5, dim=16, edge_index=_toy_edges(n), gnn_layers=1, gnn_heads=2,
                     gnn_conv="gat", fusion_depth=1, n_head=2, n_actions=A, hidden=8, depth=1)
    obs = torch.rand(3, n, 5)
    mask = torch.zeros(3, A, dtype=torch.bool); mask[:, [0, 3]] = True
    d = ag.dist(ag.features(obs), mask)
    probs = d.probs
    assert torch.all(probs[:, [1, 2, 4, 5, 6]] == 0)
    assert torch.allclose(probs.sum(-1), torch.ones(3))
    for _ in range(50):
        a = d.sample()
        assert set(a.tolist()) <= {0, 3}
    # entropy over the two legal actions only
    assert torch.all(d.entropy() <= torch.log(torch.tensor(2.0)) + 1e-6)
    lp, ent, v = ag.evaluate(obs, mask, torch.tensor([0, 3, 0]))
    assert lp.shape == (3,) and ent.shape == (3,) and v.shape == (3,)
    assert torch.isfinite(lp).all()
    j, logp, val = ag.act(obs[:1], mask[:1])
    assert j in (0, 3) and isinstance(logp, float) and isinstance(val, float)


def test_gae_matches_hand_computation():
    r = torch.tensor([1.0, 0.0, 2.0, 1.0]); v = torch.tensor([0.5, 0.5, 0.5, 0.5])
    done = torch.tensor([0.0, 1.0, 0.0, 1.0]); g, lam = 0.9, 0.8
    adv, ret = gae(r, v, done, g, lam)
    # episode 2: t=3 terminal: delta = 1 - 0.5 = 0.5 ; t=2: delta = 2 + 0.9*0.5 - 0.5 = 1.95, adv = 1.95 + 0.72*0.5
    assert abs(adv[3].item() - 0.5) < 1e-6
    assert abs(adv[2].item() - (1.95 + g * lam * 0.5)) < 1e-6
    # episode 1: t=1 terminal: delta = -0.5 ; t=0: delta = 1 + 0.45 - 0.5 = 0.95, adv = 0.95 + 0.72*(-0.5)
    assert abs(adv[1].item() + 0.5) < 1e-6
    assert abs(adv[0].item() - (0.95 - g * lam * 0.5)) < 1e-6
    assert torch.allclose(ret, adv + v)


def test_real_graph_forward_at_n15():
    e = Path(__file__).resolve().parents[1] / "data/phase1/edges.json"
    if not e.exists():
        print("  (skipped: no edges.json)"); return
    ed = json.loads(e.read_text())["edges"]
    ei = torch.tensor([[a for a, _b, _w in ed], [b for _a, b, _w in ed]], dtype=torch.long)
    ag = GNNPPOAgent(n_fields=5, dim=512, edge_index=ei, gnn_layers=2, gnn_heads=4, gnn_conv="gat",
                     fusion_depth=2, n_head=8, n_actions=7)
    obs = torch.rand(2, 30, 5); mask = torch.ones(2, 7, dtype=torch.bool)
    lp, ent, v = ag.evaluate(obs, mask, torch.tensor([0, 6]))
    assert lp.shape == (2,) and torch.isfinite(v).all()
    assert ag.features(obs).shape == (2, 512)


def test_chunked_update_matches_full():
    """micro_steps chunking (gradient accumulation) must give the SAME update."""
    import copy
    import numpy as np
    from config.schema import PPOConfig
    from online.ppo_driver import ppo_update
    torch.manual_seed(1)
    n, A = 6, 7
    ag0 = GNNPPOAgent(n_fields=5, dim=16, edge_index=_toy_edges(n), gnn_layers=1, gnn_heads=2,
                      gnn_conv="gat", fusion_depth=1, n_head=2, n_actions=A, hidden=8, depth=1)
    eps = []
    g = np.random.default_rng(0)
    for T in (9, 11):
        m = g.random((T, A)) > 0.3; m[:, 0] = True
        d = np.zeros(T, np.float32); d[-1] = 1
        eps.append({"obs": g.random((T, n, 5)).astype(np.float32), "mask": m,
                    "action": np.zeros(T, np.int64), "logp": np.full(T, -1.5, np.float32),
                    "value": g.random(T).astype(np.float32), "reward": g.random(T).astype(np.float32) * 100,
                    "done": d})
    outs = []
    for micro in (0, 3):
        ag = copy.deepcopy(ag0)
        opt = torch.optim.AdamW(ag.parameters(), lr=1e-2, eps=1e-5)
        cfg = PPOConfig(micro_steps=micro, epochs=2, minibatches=2)
        logs = ppo_update(ag, opt, eps, cfg, "cpu", np.random.default_rng(7))
        outs.append((torch.cat([p.detach().flatten() for p in ag.parameters()]), logs))
    assert torch.allclose(outs[0][0], outs[1][0], atol=1e-5), "chunked update differs from full"
    for k in ("policy_loss", "value_loss", "entropy", "approx_kl"):
        assert abs(outs[0][1][k] - outs[1][1][k]) < 1e-4 * (1 + abs(outs[0][1][k])), k


if __name__ == "__main__":
    import sys
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn(); print(f"PASS {name}")
            except Exception as e:                          # noqa: BLE001
                fails += 1; print(f"FAIL {name}: {e!r}")
    sys.exit(1 if fails else 0)
