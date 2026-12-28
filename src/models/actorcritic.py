"""Behaviour learning in imagination (DreamerV3 §4).

The actor and critic depend on `latent_dim` and NOTHING ELSE -- not on
`WorldModel`, not on `RSSM`, not on the observation layer. That is deliberate:
it means behaviour learning can be developed and tested against a stub dynamics
model before the real world model passes gate G3, and it means a change to the
latent representation cannot silently break the policy.

Training happens entirely on IMAGINED trajectories. The environment is never
stepped here, which is the payoff for building a world model instead of a
predictor -- and also the risk: a policy trained inside an inaccurate model
optimises against a fantasy. That is exactly why G3 (does imagination survive 10
steps?) gates this stage rather than running alongside it.

Blue's action space is DISCRETE and built from config at runtime
(`rl_blue_agent.py` -> `add_action` / `finalize`), so `n_actions` is passed in
rather than hard-coded. Its size is not readable from source and should be logged
before trusting anything here -- `deploy_decoy x (decoy_type x host)` could be
ten actions or several hundred, which changes what is learnable from our data.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.blocks import symlog
from models.heads import symexp, two_hot

__all__ = ["Actor", "Critic", "ActorCriticConfig", "lambda_return",
           "ActorCriticLoss", "ReturnNorm"]


@dataclass
class ActorCriticConfig:
    hidden: int = 512
    depth: int = 2
    horizon: int = 15               # imagination length
    gamma: float = 0.997
    lam: float = 0.95               # lambda-return mixing
    entropy: float = 3e-4
    critic_ema: float = 0.98        # slow target, stabilises the regression
    n_bins: int = 255
    # HOW THE ADVANTAGE IS SCALED. Defaults to `batch_std`, which is the code
    # this project has always run -- every existing result is on that path and
    # must stay reproducible.
    #
    #   batch_std       adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    #   percentile_ema  adv = (ret - value) / max(limit, EMA(p95) - EMA(p5))
    #   none            adv = ret - value, raw
    #
    # `percentile_ema` is DreamerV3's `retnorm`. The difference is not cosmetic:
    # `batch_std` recomputes its scale from ONE imagined batch, so the divisor
    # itself moves with the reward regime that batch happened to sample. With
    # rewards of +100 against a -5000 cliff, a batch containing no cap-violation
    # has a near-zero std and the 1e-8 floor is far too small to stop it
    # amplifying float noise into an O(1) pseudo-gradient; a batch containing
    # one violation has a huge std and squashes every other transition to zero.
    # The normaliser oscillates on its own, independent of the policy.
    #
    # DreamerV3 uses a PERSISTENT percentile range with a floor of 1.0
    # (`dreamerv3/dreamerv3/configs.yaml`: retnorm limit 1.0), and sets
    # `advnorm: none` -- it deliberately does NOT z-score the advantage.
    return_norm: str = "batch_std"
    retnorm_rate: float = 0.01      # EMA rate, DreamerV3 default
    retnorm_limit: float = 1.0      # floor on the scale; NEVER amplify past 1x
    # Actor/critic optimisation, previously hardcoded in two trainers and
    # unreachable from config -- `train.grad_clip` and `train.lr` only ever
    # reached the WORLD MODEL. A clip norm of 100.0 on a 512-wide 2-layer MLP is
    # effectively no clip at all, which is what let the spikes above through.
    lr: float = 3e-5
    grad_clip: float = 100.0
    # THE REST OF THE DreamerV3 PORT. All three default to the behaviour every
    # existing run had, so `-c e30_vector` / `e30n_vector` reproduce byte-for-
    # byte; each is switched on per experiment (e30w / e30s / e30f).
    #
    #   traj_weight  weight actor AND critic loss by cumprod(gamma * cont) --
    #                `dreamerv3/dreamerv3/agent.py:402,413,420`. Without it an
    #                imagined step past a predicted episode end carries the
    #                same gradient as a live one.
    #   slowreg      regularise the critic toward its own slow (EMA) copy:
    #                `value.loss(tar) + slowreg * value.loss(slowvalue.pred())`
    #                (`agent.py:420-422`). DreamerV3 default 1.0.
    #   slow_target  bootstrap the lambda-return from the slow critic (what this
    #                code has always done) or from the online critic (DreamerV3
    #                `slowtar: False`, its default when slowreg is on).
    traj_weight: bool = False
    slowreg: float = 0.0
    slow_target: bool = True
    # LEARNING-RATE SCHEDULE for the actor/critic optimisers. Historical path is
    # a constant lr from step 0 (no warmup, no decay). DreamerV3's optimiser
    # (`configs.yaml`: schedule const, warmup 1000, anneal 0) ramps linearly
    # from 0 over the first 1000 steps and then holds; `linear` / `cosine`
    # decay to 0.1x lr over `lr_anneal` steps (0 = the whole run, which the
    # online driver knows as iterations * train_ratio). Applied by
    # BehaviourStepper only; the offline ac_trainer is untouched.
    lr_warmup: int = 0
    lr_schedule: str = "const"      # const | linear | cosine
    lr_anneal: int = 0
    # WHICH REWARD IMAGINATION USES (see WorldModel.imagined_reward):
    #   scalar  RewardHead expected value       -- historical path
    #   events  sum_e w_e * P(event_e)          -- EventHead, env weights
    #   hybrid  events + RewardHead on the residual
    imagined_reward: str = "scalar"


def _mlp(i: int, h: int, o: int, depth: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    d = i
    for _ in range(depth):
        layers += [nn.Linear(d, h), nn.LayerNorm(h), nn.SiLU()]
        d = h
    layers.append(nn.Linear(d, o))
    return nn.Sequential(*layers)


class Actor(nn.Module):
    """`feat -> Categorical over defender actions`. Knows only `latent_dim`."""

    def __init__(self, latent_dim: int, n_actions: int, cfg: ActorCriticConfig) -> None:
        super().__init__()
        self.net = _mlp(latent_dim, cfg.hidden, n_actions, cfg.depth)
        self.n_actions = n_actions

    def forward(self, feat: torch.Tensor) -> torch.distributions.Categorical:
        return torch.distributions.Categorical(logits=self.net(feat))

    def act(self, feat: torch.Tensor, sample: bool = True) -> torch.Tensor:
        """One-hot action, straight-through so gradients reach the actor."""
        dist = self(feat)
        idx = dist.sample() if sample else dist.probs.argmax(-1)
        onehot = F.one_hot(idx, self.n_actions).float()
        return onehot + dist.probs - dist.probs.detach()


class Critic(nn.Module):
    """Symlog two-hot value head plus a slow EMA copy used as the target.

    The EMA target is what keeps the regression from chasing its own output; with
    imagined data (which the actor is simultaneously changing) that feedback loop
    is otherwise easy to destabilise.
    """

    def __init__(self, latent_dim: int, cfg: ActorCriticConfig,
                 lo: float = -20.0, hi: float = 20.0) -> None:
        super().__init__()
        self.net = _mlp(latent_dim, cfg.hidden, cfg.n_bins, cfg.depth)
        self.target = _mlp(latent_dim, cfg.hidden, cfg.n_bins, cfg.depth)
        self.target.load_state_dict(self.net.state_dict())
        for p in self.target.parameters():
            p.requires_grad_(False)
        self.register_buffer("bins", torch.linspace(lo, hi, cfg.n_bins))
        self.ema = cfg.critic_ema

    def forward(self, feat: torch.Tensor, target: bool = False) -> torch.Tensor:
        probs = F.softmax((self.target if target else self.net)(feat), dim=-1)
        return symexp((probs * self.bins).sum(-1))

    def ce_elems(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Two-hot CE per element. `logits` [N, n_bins], `target` [N] -> [N].

        Takes logits rather than features so the slowreg term can reuse one
        forward pass -- the reference scores `value.loss` twice on the same
        prediction (`agent.py:420-422`).
        """
        return -(two_hot(symlog(target.detach()), self.bins)
                 * F.log_softmax(logits, -1)).sum(-1)

    def loss_elems(self, feat: torch.Tensor, ret: torch.Tensor) -> torch.Tensor:
        return self.ce_elems(self.net(feat), ret)

    def loss(self, feat: torch.Tensor, ret: torch.Tensor) -> torch.Tensor:
        # Same ops in the same order as before the split, so the value is
        # bit-identical to the historical `.sum(-1).mean()`.
        return self.loss_elems(feat, ret).mean()

    @torch.no_grad()
    def update_target(self) -> None:
        for t, s in zip(self.target.parameters(), self.net.parameters()):
            t.mul_(self.ema).add_(s, alpha=1 - self.ema)


class ReturnNorm(nn.Module):
    """DreamerV3's `retnorm`: a PERSISTENT percentile range over returns.

    Ported from `dreamerv3/embodied/jax/utils.py` (`class Normalize`, impl
    'perc') and applied as in `dreamerv3/dreamerv3/agent.py`:

        roffset, rscale = retnorm(ret)
        adv = (ret - value) / rscale

    Three details that are load-bearing, all of them the reason a per-batch
    z-score is not equivalent:

    1. THE STATISTICS ARE PERSISTENT. Percentiles are computed per batch but
       folded into an EMA (rate 0.01), so the divisor changes slowly and is not
       hostage to whichever reward regime one imagined batch sampled.
    2. THE FLOOR IS 1.0, NOT 1e-8. `max(limit, hi - lo)` means the scale never
       AMPLIFIES. When returns are tiny -- every trajectory in the same regime --
       the divisor stays at 1.0 instead of collapsing toward zero and blowing
       float noise up into a gradient.
    3. THE OFFSET IS NOT SUBTRACTED from the advantage. Subtracting a constant
       from a policy-gradient advantage is a no-op in expectation but changes
       its variance; DreamerV3 returns the offset and then does not use it here.
       `lo` is kept for logging only.

    Buffers are registered non-persistent: this is optimiser-like state, and a
    checkpoint that restored a stale return scale into a differently-scaled run
    would silently mis-weight the actor.
    """

    def __init__(self, rate: float = 0.01, limit: float = 1.0,
                 perclo: float = 5.0, perchi: float = 95.0) -> None:
        super().__init__()
        self.rate, self.limit = float(rate), float(limit)
        self.perclo, self.perchi = float(perclo), float(perchi)
        self.register_buffer("lo", torch.zeros(()), persistent=False)
        self.register_buffer("hi", torch.zeros(()), persistent=False)
        self.register_buffer("step", torch.zeros(()), persistent=False)

    @torch.no_grad()
    def forward(self, ret: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """`ret` any shape -> (offset, scale), both scalars."""
        flat = ret.detach().flatten().float()
        lo = torch.quantile(flat, self.perclo / 100.0)
        hi = torch.quantile(flat, self.perchi / 100.0)
        self.lo.mul_(1 - self.rate).add_(self.rate * lo)
        self.hi.mul_(1 - self.rate).add_(self.rate * hi)
        self.step += 1
        # DEBIAS, as in the reference (`utils.py:60-62`). Without it the EMA
        # starts at zero and the first few hundred updates run with a scale far
        # below the true range -- exactly the amplification this class exists to
        # prevent, reintroduced at the point the actor is most fragile.
        corr = 1.0 / max(self.rate, 1.0 - (1.0 - self.rate) ** self.step.item())
        lo_c, hi_c = self.lo * corr, self.hi * corr
        return lo_c, torch.clamp(hi_c - lo_c, min=self.limit)


def lambda_return(
    reward: torch.Tensor, value: torch.Tensor, cont: torch.Tensor,
    gamma: float, lam: float,
) -> torch.Tensor:
    """TD(lambda) returns over an imagined trajectory. All args `[B, H]`.

    `cont` is the continue head's output, so an imagined episode that the model
    believes has ended stops accumulating reward -- without it the actor happily
    optimises past terminal states that cannot occur.
    """
    H = reward.shape[1]
    out = torch.zeros_like(reward)
    nxt = value[:, -1]
    for t in reversed(range(H)):
        nxt = reward[:, t] + gamma * cont[:, t] * (
            (1 - lam) * value[:, t] + lam * nxt
        )
        out[:, t] = nxt
    return out


@dataclass
class ActorCriticLoss:
    actor: torch.Tensor
    critic: torch.Tensor
    logs: dict


def actor_critic_loss(
    actor: Actor, critic: Critic, feat: torch.Tensor, action: torch.Tensor,
    reward: torch.Tensor, cont: torch.Tensor, cfg: ActorCriticConfig,
    retnorm: "ReturnNorm | None" = None,
) -> ActorCriticLoss:
    """REINFORCE with a learned baseline, on imagined rollouts.

    `feat` is `[B, H, latent]`; `action` `[B, H, n_actions]` one-hot;
    `reward`/`cont` `[B, H]`. Advantages use the EMA target so the baseline does
    not move with the critic being trained on the same batch.
    """
    B, H, _ = feat.shape
    flat = feat.reshape(B * H, -1)
    # The slow critic's prediction is needed either way: as the bootstrap value
    # (historical path, DreamerV3 `slowtar: True`) or as the slowreg anchor.
    slow = critic(flat, target=True).view(B, H)
    if getattr(cfg, "slow_target", True):
        value = slow                                   # UNCHANGED historical path
    else:
        # DreamerV3 default (`slowtar: False`, agent.py:400): bootstrap from the
        # ONLINE critic. Detached at the source so the actor's backward never
        # shares a graph with the critic's.
        value = critic(flat, target=False).view(B, H).detach()
    ret = lambda_return(reward, value, cont, cfg.gamma, cfg.lam)
    adv = (ret - value).detach()

    mode = getattr(cfg, "return_norm", "batch_std")
    # THE DIVISOR ACTUALLY APPLIED, captured before it is applied. Logging
    # `adv.std()` afterwards reports 1.0 for batch_std by construction, which
    # makes the one diagnostic that tests this whole hypothesis useless.
    scale = None
    raw_scale = float(adv.std().detach())
    if mode == "percentile_ema":
        if retnorm is None:
            raise ValueError(
                "return_norm='percentile_ema' needs a ReturnNorm instance -- "
                "the scale is PERSISTENT state and cannot be rebuilt per call")
        _, scale = retnorm(ret)
        # Divide only. No mean subtraction: DreamerV3 returns the offset and
        # deliberately does not apply it (`agent.py:408`), and no z-score
        # (`advnorm: none`), because that is the batch-local step being removed.
        adv = adv / scale
    elif mode == "batch_std":
        # UNCHANGED from every previous run. Reproducibility of the existing
        # results depends on this branch staying exactly as it was.
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    elif mode != "none":
        raise ValueError(f"unknown return_norm {mode!r}")

    dist = actor(flat)
    logp = dist.log_prob(action.argmax(-1).reshape(B * H)).view(B, H)
    ent = dist.entropy().view(B, H)

    # TRAJECTORY WEIGHT, `agent.py:402`: weight = cumprod(disc * con, 1) / disc.
    # DreamerV3 folds its discount into the con target (contdisc), so disc is 1
    # there; here gamma is explicit, hence cumprod(gamma * cont) / gamma. Index 0
    # is the real posterior start state on both sides, so w[:, 0] = cont[:, 0].
    # ALWAYS computed (no_grad, no RNG, untouched loss when off) so the off-arm
    # already logs how much mass the on-arm would remove.
    with torch.no_grad():
        w = torch.cumprod(cfg.gamma * cont, dim=1) / cfg.gamma
    use_w = bool(getattr(cfg, "traj_weight", False))
    slowreg = float(getattr(cfg, "slowreg", 0.0))

    if not use_w:
        # VERBATIM historical line. Reproducibility of every existing result
        # depends on this branch staying exactly as it was.
        a_loss = -(logp * adv).mean() - cfg.entropy * ent.mean()
    else:
        # `agent.py:413-414`: the entropy bonus sits INSIDE the weight.
        a_loss = (w * -(logp * adv + cfg.entropy * ent)).mean()

    ret_flat = ret.reshape(B * H)
    if not use_w and slowreg == 0.0:
        c_loss = critic.loss(flat, ret_flat)           # VERBATIM historical line
    else:
        logits = critic.net(flat)                      # one forward, scored twice
        c_el = critic.ce_elems(logits, ret_flat)
        if slowreg > 0.0:
            # `agent.py:421-422`: the slow critic's SCALAR prediction re-encoded
            # as a two-hot target, not a logit-to-logit KL.
            c_el = c_el + slowreg * critic.ce_elems(logits, slow.reshape(B * H))
        if use_w:
            c_el = w.reshape(B * H) * c_el             # same row-major order as `flat`
        c_loss = c_el.mean()
    logs = {
        "actor": a_loss.detach().item(), "critic": c_loss.detach().item(),
        "entropy": ent.detach().mean().item(), "return": ret.detach().mean().item(),
        "value": value.detach().mean().item(),
        # What the trajectory weight is doing, whether or not it is applied.
        "weight": w.mean().item(), "cont": cont.detach().mean().item(),
        # THE DIAGNOSTIC FOR THIS WHOLE CHANGE. The hypothesis is that the
        # divisor itself oscillates; log it so that is observable rather than
        # inferred. Under batch_std this is the per-batch std and is expected to
        # swing; under percentile_ema it should be nearly flat.
        "adv_scale": (scale.item() if scale is not None else raw_scale),
        "adv_absmean": float(adv.abs().mean().detach()),
    }
    return ActorCriticLoss(actor=a_loss, critic=c_loss, logs=logs)
