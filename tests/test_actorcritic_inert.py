"""The OSC flags are INERT when off, and do what they say when on.

    PYTHONPATH=src .venvs/modeling/bin/python tests/test_actorcritic_inert.py
    PYTHONPATH=src .venvs/modeling/bin/python -m pytest tests/test_actorcritic_inert.py

`old_loss` below is the historical `actor_critic_loss`, copied verbatim from
before the change. The default-path tests demand `torch.equal`, not allclose:
every existing result reproduces only if the numbers are bit-identical.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from models.actorcritic import (Actor, ActorCriticConfig, Critic, ReturnNorm,
                                actor_critic_loss, lambda_return)
from models.blocks import symlog
from models.heads import two_hot
from models.rssm import RSSM, RSSMConfig, State

LAT, NA, B, H = 16, 4, 3, 5


def cfg(**kw) -> ActorCriticConfig:
    return ActorCriticConfig(hidden=8, depth=1, horizon=H, n_bins=15, **kw)


def fixtures(seed=0):
    torch.manual_seed(seed)
    c = cfg()
    actor, critic = Actor(LAT, NA, c), Critic(LAT, c)
    # Move the target away from the online net, or slow == online and the
    # slow_target flag would be untestable.
    with torch.no_grad():
        for p in critic.target.parameters():
            p.add_(0.1 * torch.randn_like(p))
    feat = torch.randn(B, H, LAT)
    action = F.one_hot(torch.randint(0, NA, (B, H)), NA).float()
    reward = torch.randn(B, H) * 100
    cont = torch.rand(B, H)
    return actor, critic, feat, action, reward, cont


def old_loss(actor, critic, feat, action, reward, cont, c, retnorm=None):
    """VERBATIM pre-OSC implementation."""
    B_, H_, _ = feat.shape
    flat = feat.reshape(B_ * H_, -1)
    value = critic(flat, target=True).view(B_, H_)
    ret = lambda_return(reward, value, cont, c.gamma, c.lam)
    adv = (ret - value).detach()
    if c.return_norm == "percentile_ema":
        _, scale = retnorm(ret)
        adv = adv / scale
    elif c.return_norm == "batch_std":
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    dist = actor(flat)
    logp = dist.log_prob(action.argmax(-1).reshape(B_ * H_)).view(B_, H_)
    ent = dist.entropy().view(B_, H_)
    a_loss = -(logp * adv).mean() - c.entropy * ent.mean()
    logits = critic.net(flat)
    c_loss = -(two_hot(symlog(ret.reshape(B_ * H_).detach()), critic.bins)
               * F.log_softmax(logits, -1)).sum(-1).mean()
    return a_loss, c_loss


def test_default_path_bit_identical():
    actor, critic, feat, action, reward, cont = fixtures()
    c = cfg()
    assert (c.traj_weight, c.slowreg, c.slow_target) == (False, 0.0, True)
    a0, c0 = old_loss(actor, critic, feat, action, reward, cont, c)
    out = actor_critic_loss(actor, critic, feat, action, reward, cont, c)
    assert torch.equal(a0, out.actor), (a0, out.actor)
    assert torch.equal(c0, out.critic), (c0, out.critic)


def test_percentile_path_bit_identical():
    actor, critic, feat, action, reward, cont = fixtures()
    c = cfg(return_norm="percentile_ema")
    a0, c0 = old_loss(actor, critic, feat, action, reward, cont, c, ReturnNorm())
    out = actor_critic_loss(actor, critic, feat, action, reward, cont, c, ReturnNorm())
    assert torch.equal(a0, out.actor) and torch.equal(c0, out.critic)


def test_critic_loss_split_is_identical():
    _, critic, feat, _, reward, _ = fixtures()
    flat, ret = feat.reshape(B * H, -1), reward.reshape(B * H)
    assert torch.equal(critic.loss(flat, ret), critic.loss_elems(flat, ret).mean())


def test_weight_of_ones_matches_unweighted():
    actor, critic, feat, action, reward, _ = fixtures()
    ones = torch.ones(B, H)
    off = actor_critic_loss(actor, critic, feat, action, reward, ones, cfg(gamma=1.0))
    on = actor_critic_loss(actor, critic, feat, action, reward, ones,
                           cfg(gamma=1.0, traj_weight=True))
    assert torch.allclose(off.actor, on.actor, atol=1e-6)
    assert torch.allclose(off.critic, on.critic, atol=1e-6)
    assert abs(on.logs["weight"] - 1.0) < 1e-6


def test_weight_is_cumprod_gamma_cont():
    actor, critic, feat, action, reward, cont = fixtures()
    c = cfg(traj_weight=True)
    out = actor_critic_loss(actor, critic, feat, action, reward, cont, c)
    w = torch.cumprod(c.gamma * cont, 1) / c.gamma
    assert torch.equal(w[:, 0], cont[:, 0])                # w_0 = cont_0
    assert abs(out.logs["weight"] - w.mean().item()) < 1e-6
    # Weighted loss differs from unweighted when cont < 1 somewhere.
    off = actor_critic_loss(actor, critic, feat, action, reward, cont, cfg())
    assert not torch.equal(off.actor, out.actor)


def test_slowreg_adds_anchor_term():
    actor, critic, feat, action, reward, cont = fixtures()
    off = actor_critic_loss(actor, critic, feat, action, reward, cont, cfg())
    on = actor_critic_loss(actor, critic, feat, action, reward, cont, cfg(slowreg=1.0))
    assert torch.equal(off.actor, on.actor)                # actor untouched
    flat = feat.reshape(B * H, -1)
    slow = critic(flat, target=True)
    anchor = critic.ce_elems(critic.net(flat), slow).mean()
    assert torch.allclose(on.critic, off.critic + anchor, atol=1e-5)


def test_slow_target_false_bootstraps_from_online_critic():
    actor, critic, feat, action, reward, cont = fixtures()
    on = actor_critic_loss(actor, critic, feat, action, reward, cont,
                           cfg(slow_target=False))
    off = actor_critic_loss(actor, critic, feat, action, reward, cont, cfg())
    assert not torch.equal(on.actor, off.actor)
    flat = feat.reshape(B * H, -1)
    assert abs(on.logs["value"] - critic(flat).mean().item()) < 1e-4
    # The two backward passes the trainers do must not share a graph.
    on.actor.backward(retain_graph=True)
    assert all(p.grad is None for p in critic.net.parameters())
    on.critic.backward()


def test_kl_stats_leave_kl_loss_unchanged():
    torch.manual_seed(0)
    rc = RSSMConfig(deter_dim=8, n_groups=4, n_classes=4, hidden=8)
    rssm = RSSM(rc, action_dim=2, embed_dim=6)
    post = State(torch.zeros(7, 8), torch.zeros(7, 4, 4), torch.randn(7, 4, 4))
    prior = State(torch.zeros(7, 8), torch.zeros(7, 4, 4), torch.randn(7, 4, 4))
    valid = torch.tensor([1, 1, 1, 0, 1, 0, 1.0])
    k0, d0 = rssm.kl_loss(post, prior, valid)
    s = rssm.kl_stats(post, prior, valid)
    k1, d1 = rssm.kl_loss(post, prior, valid)
    assert torch.equal(k0, k1) and torch.equal(d0, d1)
    assert set(s) == {"kl_raw", "kl_below_free", "post_entropy", "prior_entropy"}
    assert all(v == v for v in s.values())                 # finite
    assert 0.0 <= s["kl_below_free"] <= 1.0
    assert s["post_entropy"] <= 4 * torch.log(torch.tensor(4.0)).item() + 1e-5


def test_lr_schedule_default_is_constant():
    from online.behaviour_step import BehaviourStepper
    import types
    steps = [0, 1, 500, 999, 1000, 5000, 31999]
    def lrs(**kw):
        c = cfg(**kw)
        st = BehaviourStepper.__new__(BehaviourStepper)
        st.base_lr = c.lr; st.lr_warmup = c.lr_warmup; st.lr_schedule = c.lr_schedule
        st.lr_anneal = c.lr_anneal if c.lr_anneal > 0 else 32000
        out = []
        for t in steps:
            st.steps = t; out.append(st._lr())
        return out
    assert all(v == 3e-5 for v in lrs())                       # historical path
    w = lrs(lr_warmup=1000)
    assert w[0] < w[2] < w[3] and all(v == 3e-5 for v in w[4:])
    d = lrs(lr_schedule="cosine")
    assert abs(d[0] - 3e-5) < 1e-12 and 3e-6 <= d[-1] < 3.1e-6


def test_reward_events_decode_exactly():
    from obs.adapters.cyberwheel import reward_events
    table = {-5000.0: (0, 1), -4900.0: (1, 1), -1.0: (0, 0), 0.0: (0, 0),
             99.0: (1, 0), 100.0: (1, 0)}
    for r, (touch, cap) in table.items():
        e = reward_events(r)
        assert (e["ev_touch"], e["ev_cap"]) == (touch, cap), (r, e)


def test_event_head_and_imagined_reward_modes():
    from models.heads import EventHead, RewardHead
    from models.worldmodel import WorldModel, WorldModelConfig
    from models.rssm import RSSMConfig
    torch.manual_seed(0)
    rc = RSSMConfig(deter_dim=8, n_groups=4, n_classes=4, hidden=8)
    mk = lambda **kw: WorldModel(WorldModelConfig(
        modalities=("vector",), dim=16, fusion_depth=1, n_head=2, rssm=rc, n_fields=5,
        recon={"state": 1.0, "reward": 1.0, "cont": 1.0,
               "events": kw.pop("events", 0.0)}, **kw), action_dim=3)
    f = torch.randn(6, rc.feat_dim)
    # default: no event head, scalar path == RewardHead output
    m0 = mk()
    assert m0.event_head is None
    r, logs = m0.imagined_reward(f, "scalar")
    assert torch.equal(r, m0.reward_head(f)) and logs == {}
    # events: r = p @ w, logs carry the probabilities
    m1 = mk(events=1.0)
    p = m1.event_head(f)
    r, logs = m1.imagined_reward(f, "events")
    assert torch.allclose(r, p @ torch.tensor([100.0, -5000.0]))
    assert set(logs) == {"p_touch", "p_cap"}
    # hybrid needs reward_residual; then r = events + scalar
    m2 = mk(events=1.0, reward_residual=True)
    r, _ = m2.imagined_reward(f, "hybrid")
    assert torch.allclose(r, m2.event_head(f) @ torch.tensor([100.0, -5000.0]) + m2.reward_head(f))
    try:
        m1.imagined_reward(f, "hybrid"); raise AssertionError("hybrid without residual")
    except ValueError:
        pass
    # EventHead BCE and balanced RewardHead both run; balance off is identical
    tgt = torch.tensor([[0., 1.], [1., 0.], [0., 0.], [0., 0.], [1., 1.], [0., 0.]])
    assert torch.isfinite(m1.event_head.loss(f, tgt))
    rew = torch.tensor([0., -5000., 0., 100., -1., 0.])
    h_off, h_on = RewardHead(rc.feat_dim, hidden=8, n_bins=15), RewardHead(rc.feat_dim, hidden=8, n_bins=15, reward_balance=True)
    h_on.load_state_dict(h_off.state_dict())
    plain = h_off.loss(f, rew)
    h_on.reward_balance = False
    assert torch.equal(h_on.loss(f, rew), plain)
    h_on.reward_balance = True
    assert torch.isfinite(h_on.loss(f, rew)) and not torch.equal(h_on.loss(f, rew), plain)


def test_episode_arrays_carry_events_and_optional_fill():
    import numpy as np
    from online.replay import _fill_optional, ALL_KEYS
    arr = {"action": np.zeros((5, 3), np.float32)}
    out = _fill_optional(arr)
    assert out["events"].shape == (5, 2) and out["n_decoys"].shape == (5,)
    assert "events" in ALL_KEYS and "n_decoys" in ALL_KEYS


def test_final_recipe_configs_resolve():
    from config import schema
    for n in ("ez_vector", "ez_graph", "ez_vecgraph", "ez_text", "ez_all"):
        c = schema.load(n)
        a, w = c.actorcritic, c.worldmodel
        assert a.return_norm == "percentile_ema", n
        assert w.reward_balance is True and w.reward_residual is False, n
        assert (a.lr_schedule, a.lr_anneal, a.lr_warmup) == ("cosine", 0, 1000), n
        assert a.imagined_reward == "scalar" and not a.traj_weight and a.slowreg == 0.0, n
        assert c.run.name == n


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
