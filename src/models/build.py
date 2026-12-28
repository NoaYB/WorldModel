"""Model factory: config -> model. RUNS ONLY IN .venvs/modeling.

One assembly for every arm:

    encoder(representation) -> context tokens -> StateDecoder -> per-field logits

Only the encoder differs between text / numeric / vlm, so any measured difference
between arms is attributable to the REPRESENTATION rather than to architecture.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from models.decoders import StateDecoder
from models.encoders import build_encoder


class StateSeqModel(nn.Module):
    """Encoder + autoregressive state decoder."""

    def __init__(self, arch: str, encoder: nn.Module, decoder: StateDecoder):
        super().__init__()
        self.arch = arch
        self.encoder = encoder
        self.decoder = decoder

    def _encode(self, batch: dict):
        if self.arch == "text":
            return self.encoder(batch["input_ids"])
        # numeric / vlm: per-host vectors, masked by host_mask
        return self.encoder(batch["context"], host_mask=batch.get("host_mask"))

    def forward(self, batch: dict, scheduled_sampling: float = 0.0):
        ctx, ctx_pad = self._encode(batch)
        return self.decoder(ctx, batch["y_prev"], batch["y_true"],
                            host_mask=batch.get("host_mask"),
                            context_mask=ctx_pad,
                            scheduled_sampling=scheduled_sampling)

    @torch.no_grad()
    def generate(self, batch: dict) -> torch.Tensor:
        """Free-running decode. THIS is what evaluation must call -- forward()
        is teacher-forced and would leak true previous field values."""
        ctx, ctx_pad = self._encode(batch)
        return self.decoder.generate(ctx, batch["y_prev"],
                                     host_mask=batch.get("host_mask"),
                                     context_mask=ctx_pad)


def build_model(cfg, n_classes: list[int], *, vocab_size: int | None = None,
                in_dim: int | None = None, max_hosts: int = 64) -> StateSeqModel:
    m = cfg.model
    enc = build_encoder(m.arch, vocab_size=vocab_size, in_dim=in_dim,
                        dim=m.dim, depth=m.depth, n_head=m.n_head,
                        n_kv_head=m.n_kv_head, max_len=m.max_len)
    dec = StateDecoder(n_classes, dim=m.dim, depth=m.decoder_depth,
                       n_head=m.n_head, n_kv_head=m.n_kv_head,
                       max_hosts=max_hosts, context_dim=enc.dim)
    return StateSeqModel(m.arch, enc, dec)


def count_params(m: nn.Module, trainable_only: bool = True) -> int:
    return sum(p.numel() for p in m.parameters()
               if p.requires_grad or not trainable_only)


# --------------------------------------------------------------------------- #
# Phase 1: the world model. THE SINGLE CONSTRUCTION PATH.
# --------------------------------------------------------------------------- #
def load_edge_index(data_dir, modalities):
    """`[2, E]` for the graph arm, else None.

    Written once by `entrypoints/edges.py`; every call site that builds a world
    model reads it through here so they cannot disagree about which graph the
    model was trained on. Absent file + graph arm is a hard error, not a silent
    fallback to a bag of nodes -- that failure would look like "the GNN did not
    help" rather than "the GNN never ran".
    """
    if "graph" not in tuple(modalities):
        return None
    import json
    from pathlib import Path as _P
    import torch as _t
    f = _P(data_dir) / "phase1" / "edges.json"
    if not f.exists():
        raise FileNotFoundError(
            f"{f} missing -- the graph arm needs it. Run "
            f"`bash scripts/modality.sh edges` (cyberwheel venv, seconds).")
    e = json.loads(f.read_text())["edges"]
    return _t.tensor([[a for a, _b, _w in e], [b for _a, b, _w in e]], dtype=_t.long)


def build_worldmodel(cfg, action_dim: int, edge_index=None):
    """`config.Config` -> `WorldModel`.

    Config is flat scalars (it must stay torch-free so the cyberwheel venv can
    import it); this is the ONLY place that translates it into model dataclasses.
    Nothing inside `models/` branches on an arch string -- config decides.
    """
    from models.rssm import RSSMConfig
    from models.worldmodel import WorldModel, WorldModelConfig

    w = cfg.worldmodel
    wm_cfg = WorldModelConfig(
        modalities=tuple(w.modalities),
        dim=w.dim,
        fusion_depth=w.fusion_depth,
        n_head=w.n_head,
        latent_tokens=getattr(w, "latent_tokens", 1),
        rssm=RSSMConfig(
            deter_dim=w.deter_dim, n_groups=w.n_groups, n_classes=w.n_classes,
            hidden=w.rssm_hidden, unimix=w.unimix, free_nats=w.free_nats,
            beta_dyn=w.beta_dyn, beta_rep=w.beta_rep,
            dynamics=getattr(w, "dynamics", "gru"), n_head=w.n_head,
            n_layers=getattr(w, "tssm_layers", 4),
            context=getattr(w, "tssm_context", 64),
            n_tokens=getattr(w, "latent_tokens", 1),
        ),
        n_fields=w.n_fields,
        edge_index=edge_index,
        gnn_layers=w.gnn_layers, gnn_heads=w.gnn_heads, gnn_conv=w.gnn_conv,
        n_bits=w.n_bits,
        cached_dim=w.cached_dim,
        vlm_model=cfg.vlm.model,
        vlm_dtype=cfg.vlm.dtype,
        vlm_max_len=cfg.vlm.max_len,
        vlm_device_map=cfg.vlm.device_map,
        vlm_chunk=cfg.vlm.chunk,
        frame_hw=(w.frame_h, w.frame_w),
        frame_bottleneck=w.frame_bottleneck,
        recon=dict(w.recon),
        text_prefix=w.text_prefix,
        text_max_len=w.text_max_len,
        text_samples=w.text_samples,
        text_chunk=w.text_chunk,
        text_bottleneck=w.text_bottleneck,
        text_grad_checkpoint=w.text_grad_checkpoint,
        predict_frame=w.predict_frame,
        predict_reward=w.predict_reward,
        predict_continue=w.predict_continue,
        change_weight=w.change_weight,
        event_weights=dict(getattr(w, "event_weights", None)
                           or {"touch": 100.0, "cap": -5000.0}),
        reward_balance=getattr(w, "reward_balance", False),
        reward_residual=getattr(w, "reward_residual", False),
    )
    return WorldModel(wm_cfg, action_dim=action_dim)


def build_actor_critic_config(cfg):
    """`config.Config` -> `models.actorcritic.ActorCriticConfig`."""
    from models.actorcritic import ActorCriticConfig
    a = cfg.actorcritic
    # EVERY field is forwarded, via getattr with the dataclass default. The old
    # version listed seven keys explicitly, which is why `n_bins` was silently
    # unconfigurable -- a new schema key would be added, set in a yaml, and
    # then quietly dropped here with no error.
    return ActorCriticConfig(
        hidden=a.hidden, depth=a.depth, horizon=a.horizon, gamma=a.gamma,
        lam=a.lam, entropy=a.entropy, critic_ema=a.critic_ema,
        return_norm=getattr(a, "return_norm", "batch_std"),
        retnorm_rate=getattr(a, "retnorm_rate", 0.01),
        retnorm_limit=getattr(a, "retnorm_limit", 1.0),
        lr=getattr(a, "lr", 3e-5),
        grad_clip=getattr(a, "grad_clip", 100.0),
        traj_weight=getattr(a, "traj_weight", False),
        slowreg=getattr(a, "slowreg", 0.0),
        slow_target=getattr(a, "slow_target", True),
        lr_warmup=getattr(a, "lr_warmup", 0),
        lr_schedule=getattr(a, "lr_schedule", "const"),
        lr_anneal=getattr(a, "lr_anneal", 0),
        imagined_reward=getattr(a, "imagined_reward", "scalar"),
    )
