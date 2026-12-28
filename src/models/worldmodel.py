"""The world model: encoders -> fusion -> RSSM -> heads.

This is the ONLY object the rest of the system touches. `h` and `z` never leave
it as loose tensors -- they travel inside `rssm.State` -- so the latent design can
change without touching trainers, metrics or the actor-critic.

Public surface:
    initial(batch)                    fresh latent state
    encode(batch)                     observation dict -> fused embedding
    observe(batch, state)             posterior rollout over a sequence
    imagine(state, policy, horizon)   prior rollout, NO observations
    decode(state)                     bits / frame / reward / continue
    loss(batch)                       scalar + logged terms

WHAT MAKES THIS A WORLD MODEL AND PHASE 0 NOT
---------------------------------------------
Phase 0's predictor read `observed` and wrote `true` -- different variables, so
its output could not become its next input and it could not be rolled forward at
all. Here the heads predict THE SAME VARIABLES the encoders consume, and the RSSM
prior advances the state with no observation, so `imagine()` is well-defined.
That closure is the whole point; gate G3 measures whether it survives more than
one step.

LEAK POSTURE
------------
`encode()` receives only observation tensors. Reward and continuation are TARGETS
computed in `loss()`, never routed into an encoder, and every encoder's `forward`
signature is checked by `observability.assert_encoder_takes_obs_only`. The action
that conditions the RSSM is the defender's, enforced upstream in the adapter.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Mapping

import torch
import torch.nn as nn

from models.heads import build_head
from models.obs_encoders import CrossModalFusion, build_encoder
from models.rssm import RSSM, RSSMConfig, State
from models.tssm import build_dynamics
from obs.observability import assert_encoder_takes_obs_only

__all__ = ["WorldModel", "WorldModelConfig", "Decoded"]


def _recon_weights(cfg) -> dict[str, float]:
    """`recon` weights, honouring the deprecated `predict_*` booleans.

    Thirty runs and every `results/*/resolved_config.yaml` were written with
    `predict_frame/reward/continue`, and `-c base` still resolves them. Rather
    than rewrite that history, a False boolean ZEROES its channel; anything else
    leaves `recon` alone. So an old config keeps its old behaviour and a new one
    just sets weights.
    """
    w = {k: float(v) for k, v in (cfg.recon or {}).items()}
    for flag, name in (("predict_frame", "frame"), ("predict_reward", "reward"),
                       ("predict_continue", "cont")):
        if getattr(cfg, flag, None) is False:      # None means "unset", not "off"
            w[name] = 0.0
    return w


@dataclass
class WorldModelConfig:
    modalities: tuple[str, ...] = ("vector",)   # vector | text | frame_frozen | frame_conv
    dim: int = 256                              # token / embedding width
    fusion_depth: int = 2
    n_head: int = 8
    # K-token latent: the fusion pool emits K query tokens ([B, K*dim]) and the
    # core gives each its own categoricals (rssm.n_tokens must equal this).
    latent_tokens: int = 1
    rssm: RSSMConfig = field(default_factory=RSSMConfig)
    n_fields: int = 5                           # observable fields per node
    # The host graph for the `graph` arm: [2, E] long. DATA threaded through,
    # not a hyperparameter -- written by entrypoints/edges.py, passed in by
    # build_worldmodel. None for every non-graph arm.
    edge_index: object | None = None
    gnn_layers: int = 2
    gnn_heads: int = 4
    gnn_conv: str = "gat"
    n_bits: int = 4                             # predicted bits per node
    cached_dim: int = 384                       # MiniLM / DINOv2 width
    vlm_model: str = "Qwen/Qwen3-VL-4B-Instruct"
    vlm_dtype: str = "bfloat16"
    vlm_max_len: int = 512
    vlm_device_map: str = ""
    vlm_chunk: int = 32
    frame_hw: tuple[int, int] = (192, 256)
    frame_bottleneck: int = 0
    # RECONSTRUCTION CHANNELS: name -> loss weight. 0 or absent disables the head.
    #
    # This replaces the three `predict_*` booleans and the if-ladder they fed.
    # The weights are NOT cosmetic: the terms are on wildly different scales -- a
    # ~500-token cross-entropy against a masked BCE over 30x4 bits against an MSE
    # in [0,1] over 147k pixels -- and before this they were summed raw. Measure
    # them on a smoke run and set the weights so no term swamps the rest.
    recon: dict = field(default_factory=lambda: {
        "state": 1.0, "reward": 1.0, "cont": 1.0, "text": 0.0, "frame": 0.0})
    # Text head (see heads.TextHead). Separate from vlm_* because the ENCODER and
    # the HEAD can be sized differently even though they share frozen weights.
    text_prefix: int = 8
    text_max_len: int = 256
    text_samples: int = 0
    text_chunk: int = 16
    text_bottleneck: int = 0
    text_grad_checkpoint: bool = True
    change_weight: float = 5.0
    # REWARD EVENTS (OSC reward-head arms). `event_weights` is the simulator's
    # declaration of what each event is worth, in `data/sequences.EVENT_NAMES`
    # order; the EventHead is built when `recon["events"]` is non-zero.
    # `reward_balance` weights rare reward steps in the scalar head's loss;
    # `reward_residual` makes the scalar head regress r - sum_e w_e * event_e
    # (the smooth remainder) so events and regression split the work.
    event_weights: dict = field(default_factory=lambda: {"touch": 100.0, "cap": -5000.0})
    reward_balance: bool = False
    reward_residual: bool = False
    predict_frame: bool | None = None    # deprecated, see _recon_weights
    predict_reward: bool | None = None   # deprecated
    predict_continue: bool | None = None  # deprecated


@dataclass
class Decoded:
    bits: torch.Tensor                       # [B, N, n_bits] logits
    frame: torch.Tensor | None = None        # [B, 3, H, W]
    reward: torch.Tensor | None = None       # [B]
    cont: torch.Tensor | None = None         # [B]


class WorldModel(nn.Module):
    def __init__(self, cfg: WorldModelConfig, action_dim: int) -> None:
        super().__init__()
        self.cfg = cfg
        self.encoders = nn.ModuleDict()
        for m in cfg.modalities:
            enc = build_encoder(
                m, cfg.dim, n_fields=cfg.n_fields, in_dim=cfg.cached_dim,
                edge_index=cfg.edge_index, gnn_layers=cfg.gnn_layers,
                gnn_heads=cfg.gnn_heads, gnn_conv=cfg.gnn_conv,
                model_id=cfg.vlm_model, dtype=cfg.vlm_dtype, max_len=cfg.vlm_max_len,
                device_map=cfg.vlm_device_map or None, chunk=cfg.vlm_chunk,
            )
            assert_encoder_takes_obs_only(type(enc))     # L6: signature-level check
            self.encoders[m] = enc
        if cfg.rssm.n_tokens != cfg.latent_tokens:
            raise ValueError(f"latent_tokens {cfg.latent_tokens} != rssm.n_tokens {cfg.rssm.n_tokens}")
        self.fusion = CrossModalFusion(
            cfg.dim, n_streams=len(cfg.modalities), depth=cfg.fusion_depth,
            n_head=cfg.n_head, n_queries=cfg.latent_tokens,
        )
        self.rssm = build_dynamics(cfg.rssm, action_dim=action_dim,
                                   embed_dim=cfg.latent_tokens * cfg.dim)
        f = cfg.rssm.feat_dim

        # ONE construction loop for every reconstruction channel. Adding a
        # channel is an entry in `heads.HEADS` plus a weight in `recon` -- never
        # an edit here and never an edit to `loss`.
        self.recon_w = _recon_weights(cfg)
        def _head_kwargs(name: str) -> dict:
            kw = dict(
                n_bits=cfg.n_bits, out_hw=cfg.frame_hw,
                model_id=cfg.vlm_model, dtype=cfg.vlm_dtype,
                device_map=cfg.vlm_device_map or None,
                n_prefix=cfg.text_prefix, max_len=cfg.text_max_len,
                n_samples=cfg.text_samples, chunk=cfg.text_chunk,
                grad_checkpoint=cfg.text_grad_checkpoint,
            )
            # `bottleneck` is a parameter of BOTH FrameHead and TextHead, and
            # build_head filters by signature ONLY -- it cannot tell which head a
            # name was meant for. One shared entry therefore hands the text head
            # the frame's setting. Resolve per head instead of prefixing the key,
            # since a prefixed `text_bottleneck` matches no signature and would be
            # dropped in silence.
            kw["bottleneck"] = (cfg.frame_bottleneck if name == "frame"
                                else cfg.text_bottleneck)
            kw["n_events"] = len(cfg.event_weights)
            kw["reward_balance"] = cfg.reward_balance
            return kw

        self.heads = nn.ModuleDict({
            name: build_head(name, f, **_head_kwargs(name))
            for name, w in self.recon_w.items() if w
        })
        if "state" not in self.heads:
            raise ValueError("recon['state'] must be non-zero: the state head is "
                             "what every metric and the actor's rollouts read.")
        # Event weights as a buffer, in EVENT_NAMES order, for the residual
        # target and the imagined-reward combiner.
        self.register_buffer(
            "event_w", torch.tensor([float(v) for v in cfg.event_weights.values()]),
            persistent=False)

    # Named attributes kept so existing call sites (behaviour_step, policy_server,
    # rollout_metrics, the eval entrypoints) keep working unchanged.
    @property
    def state_head(self):
        return self.heads["state"]

    @property
    def frame_head(self):
        return self.heads["frame"] if "frame" in self.heads else None

    @property
    def reward_head(self):
        return self.heads["reward"] if "reward" in self.heads else None

    @property
    def cont_head(self):
        return self.heads["cont"] if "cont" in self.heads else None

    @property
    def text_head(self):
        return self.heads["text"] if "text" in self.heads else None

    @property
    def event_head(self):
        return self.heads["events"] if "events" in self.heads else None

    def imagined_reward(self, feat: torch.Tensor, mode: str = "scalar"
                        ) -> tuple[torch.Tensor, dict[str, float]]:
        """The reward the actor optimises on imagined states `feat` [N, feat_dim].

            scalar  the RewardHead's expected value (historical path)
            events  sum_e w_e * P(event_e)            -- EventHead only
            hybrid  events + RewardHead on the residual (needs reward_residual)

        Returns `(reward [N], logs)`; logs carry the mean imagined event
        probabilities so a run shows whether the cliff exists in imagination.
        """
        N = feat.shape[0]
        logs: dict[str, float] = {}
        if mode == "scalar":
            r = (self.reward_head(feat) if self.reward_head is not None
                 else torch.zeros(N, device=feat.device))
            return r, logs
        if self.event_head is None:
            raise ValueError(f"imagined_reward={mode!r} needs recon['events'] > 0")
        p = self.event_head(feat)                               # [N, E]
        r = p @ self.event_w.to(p.dtype)
        for j, name in enumerate(self.cfg.event_weights):
            logs[f"p_{name}"] = float(p[:, j].detach().mean())
        if mode == "events":
            return r, logs
        if mode == "hybrid":
            if not self.cfg.reward_residual or self.reward_head is None:
                raise ValueError("imagined_reward='hybrid' needs reward_residual=true "
                                 "and recon['reward'] > 0")
            return r + self.reward_head(feat), logs
        raise ValueError(f"unknown imagined_reward mode {mode!r}")

    # ------------------------------------------------------------------ #
    def initial(self, batch: int, device: torch.device | str = "cpu") -> State:
        return self.rssm.initial(batch, device)

    @property
    def input_keys(self) -> set[str]:
        """Batch keys `encode` may read -- NOT the same set as `cfg.modalities`.

        The graph arm aliases `graph` -> `vector` (see `encode`), so a caller that
        filters a batch strictly by `modalities` hands `encode` an empty dict and
        gets a KeyError after training has already finished. Every call site that
        slices a batch down to observations should use this.
        """
        keep = set(self.cfg.modalities)
        if "graph" in keep:
            keep.add("vector")
        return keep

    def encode(self, obs: Mapping[str, torch.Tensor]) -> torch.Tensor:
        """`{modality: tensor}` -> `[B, latent_tokens * dim]` (`[B, dim]` by default).

        Takes observations only. There is no parameter for reward or for the
        attacker's action, so plan leaks L6/L7 have nowhere to enter.
        """
        # `graph` consumes the SAME [N, F] node array as `vector` -- the two
        # differ only in whether message passing runs over the host graph. So it
        # reads `obs["vector"]` unless a caller supplies a distinct `obs["graph"]`.
        # Without this, the fusion arm would need the dataset to duplicate the
        # array under a second key, on disk, for no reason.
        src = {m: (obs[m] if m in obs else
                   obs["vector"] if m == "graph" and "vector" in obs else None)
               for m in self.cfg.modalities}
        missing = [m for m, v in src.items() if v is None]
        if missing:
            raise KeyError(f"missing modality input(s) {missing}")
        streams = [self.encoders[m](src[m]) for m in self.cfg.modalities]
        return self.fusion(streams)

    def observe(
        self,
        obs_seq: Mapping[str, torch.Tensor],
        actions: torch.Tensor,
        state: State | None = None,
    ) -> tuple[State, State]:
        """Posterior rollout. `obs_seq` values are `[B, T, ...]`; actions `[B, T, A]`.

        Encoding is done per timestep by folding T into the batch, so encoders
        never need to know about time.
        """
        B, T = actions.shape[:2]
        # `vector` is kept whenever the graph arm is on even if it is not itself
        # a declared modality: `encode` aliases graph -> vector, and filtering
        # strictly by `modalities` would drop the array the graph encoder reads.
        flat = {m: _fold(v) for m, v in obs_seq.items() if m in self.input_keys}
        embed = self.encode(flat).view(B, T, -1)
        return self.rssm.observe(embed, actions, state)

    def imagine(
        self, state: State, policy: Callable[[torch.Tensor], torch.Tensor], horizon: int
    ) -> tuple[State, torch.Tensor]:
        """Prior rollout with no observations at all. Gate G3 measures this."""
        return self.rssm.imagine(state, policy, horizon)

    def decode(self, state: State, n_nodes: int) -> Decoded:
        f = state.feat
        return Decoded(
            bits=self.state_head(f, n_nodes),
            frame=self.frame_head(f) if self.frame_head is not None else None,
            reward=self.reward_head(f) if self.reward_head is not None else None,
            cont=self.cont_head(f) if self.cont_head is not None else None,
        )

    # ------------------------------------------------------------------ #
    def loss(self, batch: Mapping[str, torch.Tensor]) -> tuple[torch.Tensor, dict]:
        """The loss lives WITH the model; trainers own only loops.

        Phase 0 computed accuracy in the trainer and again in the evaluator, and
        the two disagreed -- which is how the loss-vs-metric selection bug hid for
        a full run. One definition, one place.

        Expects: obs modalities [B,T,...], `action` [B,T,A], `bits` [B,T,N,n_bits],
        optionally `bits_prev`, `frame`, `reward`, `cont`.
        """
        actions = batch["action"]
        B, T = actions.shape[:2]
        post, prior = self.observe(batch, actions)
        feat = post.feat                                   # [B*T, feat_dim]

        # Padded steps are NOT data. Windows are ragged because the DFS runs
        # self-terminate at ~5 steps, so a mixed batch is largely padding; without
        # this mask the model is taught that all-zero states are real.
        valid = _fold(batch["valid"]) if "valid" in batch else None
        logs: dict[str, float] = {}

        # ONE loop over every enabled channel. A head declares which batch key it
        # reconstructs (`target_key`) and which extra keys its loss wants
        # (`aux_keys`); missing keys are skipped, so an arm whose loader does not
        # supply frames simply does not train the frame head -- rather than
        # crashing, and rather than silently pretending it did.
        total = None
        for name, head in self.heads.items():
            w = self.recon_w.get(name, 0.0)
            tgt_key = head.target_key
            if not w or tgt_key not in batch:
                if w and name != "state":
                    logs[f"{name}_missing"] = 1.0
                continue
            ctx = {k: _fold(batch[k]) for k in head.aux_keys if k in batch}
            if name == "state":
                ctx["change_weight"] = self.cfg.change_weight
            tgt = _fold(batch[tgt_key])
            if name == "reward" and self.cfg.reward_residual and "events" in batch:
                # HYBRID: the scalar head regresses what the events leave over.
                tgt = tgt - _fold(batch["events"]).to(tgt.dtype) @ self.event_w.to(tgt.dtype)
            l = head.loss(feat, tgt, valid=valid, **ctx)
            total = l * w if total is None else total + l * w
            # Log the RAW loss, not the weighted one: a head that is wired but not
            # learning shows a flat curve here, which is exactly how the frame
            # head stayed dead for thirty runs.
            logs[name] = l.detach().item()
        if total is None:
            raise RuntimeError(
                f"no reconstruction target present in the batch. Enabled heads "
                f"{sorted(self.heads)} want keys "
                f"{sorted(h.target_key for h in self.heads.values())}; batch has "
                f"{sorted(batch)}.")

        kl, dyn = self.rssm.kl_loss(post, prior, valid=valid)
        total = total + kl
        logs["kl"] = kl.detach().item()
        logs["kl_dyn"] = dyn.item()
        # Unclamped KL and entropies. Logging only: no gradient, no RNG, so the
        # loss and the random stream are exactly what they were.
        logs.update(self.rssm.kl_stats(post, prior, valid=valid))
        logs["total"] = total.detach().item()
        return total, logs


def _fold(x: torch.Tensor) -> torch.Tensor:
    """[B, T, ...] -> [B*T, ...]. Keeps encoders and heads time-agnostic."""
    return x.reshape(x.shape[0] * x.shape[1], *x.shape[2:])
