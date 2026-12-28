"""Prediction heads. Each reads `State.feat` and nothing else.

Four readouts on the shared latent: the observation as per-node bits, the
observation as a frame, reward, and episode continuation. All four are optional
and selected by config -- `build_worldmodel` decides, model code never branches
on an arch string.

The two observation heads predict THE SAME THING in two representations. Scoring
happens on the state head (directly comparable to Phase 0's changed-field
accuracy) while the frame head keeps the image premise alive and provides the
transfer path to video-world-model architectures. Because `render/graph.py` is
exactly invertible, the two are consistent by construction: decoding a predicted
frame yields predicted bits.

WHY THE STATE HEAD IS NODE-QUERIED RATHER THAN A FLAT `Linear(feat, N*4)`
------------------------------------------------------------------------
A flat head pins the output to one node count, so a model trained on the 15-host
network could not even be evaluated on the 25-host one, let alone CAGE 4. Here
each node gets a learned identity embedding, and the head is applied per node --
so N is a runtime property, not an architecture constant. It is also the
symmetric counterpart of `NodeTokenEncoder`: identity in, identity out.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.blocks import symlog

__all__ = ["ReconHead", "StateHead", "FrameHead", "RewardHead", "ContinueHead",
           "EventHead", "TextHead", "HEADS", "build_head", "symexp", "two_hot"]


def symexp(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * (torch.exp(torch.abs(x)) - 1.0)


def _masked_mean(loss: torch.Tensor, valid: torch.Tensor | None) -> torch.Tensor:
    """Mean over REAL steps only.

    `valid` is [B*T]; padded steps must not contribute, or a 5-step episode
    padded to 16 teaches the model that 11 all-zero states are real.
    """
    if valid is None:
        return loss.mean()
    m = valid.view(-1, *([1] * (loss.dim() - 1))).to(loss.dtype)
    return (loss * m).sum() / (m.expand_as(loss).sum() + 1e-8)


def _mlp(i: int, h: int, o: int, depth: int = 2) -> nn.Sequential:
    layers: list[nn.Module] = []
    d = i
    for _ in range(depth):
        layers += [nn.Linear(d, h), nn.LayerNorm(h), nn.SiLU()]
        d = h
    layers.append(nn.Linear(d, o))
    return nn.Sequential(*layers)


class ReconHead(nn.Module):
    """What every reconstruction head must declare, so `WorldModel` can loop.

    Before this existed, `WorldModel.loss` was an if-ladder with a hard-coded
    argument list per head, and adding a channel meant editing the model. The two
    class attributes below are the whole contract:

        target_key  the batch key this head reconstructs
        aux_keys    extra batch keys its loss wants (e.g. the previous frame,
                    for change-weighting) -- passed through as keyword args and
                    silently skipped when the loader does not provide them

    `loss` must accept `**_` so a head can ignore context another head needs.
    """

    target_key: str = ""
    aux_keys: tuple[str, ...] = ()

    def loss(self, feat: torch.Tensor, target: torch.Tensor, *,
             valid: torch.Tensor | None = None, **ctx: object) -> torch.Tensor:
        raise NotImplementedError


class StateHead(ReconHead):
    """`feat -> [B, N, n_bits]` logits, one prediction per node.

    `n_bits` defaults to 4: (availability, defender_asset, activity, history) --
    the same order `render/graph.decode` returns, so predicted bits and decoded
    frames are directly comparable.
    """

    target_key = "bits"
    aux_keys = ("bits_prev",)

    def __init__(self, feat_dim: int, n_bits: int = 4, hidden: int = 512,
                 max_nodes: int = 512) -> None:
        super().__init__()
        self.n_bits = n_bits
        self.node_id = nn.Embedding(max_nodes, 64)
        self.net = _mlp(feat_dim + 64, hidden, n_bits)
        self.max_nodes = max_nodes

    def forward(self, feat: torch.Tensor, n_nodes: int) -> torch.Tensor:
        B = feat.shape[0]
        idx = torch.arange(min(n_nodes, self.max_nodes), device=feat.device)
        ident = self.node_id(idx)
        if n_nodes > self.max_nodes:
            ident = torch.cat([ident, ident.new_zeros(n_nodes - self.max_nodes, 64)], 0)
        f = feat.unsqueeze(1).expand(B, n_nodes, -1)
        return self.net(torch.cat([f, ident.unsqueeze(0).expand(B, -1, -1)], dim=-1))

    def loss(self, feat: torch.Tensor, target: torch.Tensor, *,
             valid: torch.Tensor | None = None, change_weight: float = 1.0,
             bits_prev: torch.Tensor | None = None,
             prev: torch.Tensor | None = None, **_: object) -> torch.Tensor:
        """Binary CE per node-bit.

        `change_weight` upweights cells whose target differs from the CURRENT
        value. Only ~1% of cells change per step, so unweighted BCE is minimised
        by predicting persistence -- which scores exactly 0 on the metric that
        decides the gate. Train-time only; evaluation is unweighted.

        `prev` is the pre-registry spelling of `bits_prev`; both are accepted so
        older call sites keep working.
        """
        prev = bits_prev if bits_prev is not None else prev
        logits = self(feat, target.shape[1])
        loss = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
        if prev is not None and change_weight != 1.0:
            w = torch.where(target != prev, change_weight, 1.0)
            loss = loss * w
        return _masked_mean(loss, valid)


class FrameHead(ReconHead):
    """`feat -> [B, 3, H, W]` in [0,1]. Transposed-conv decoder.

    TWO THINGS THIS HEAD GETS WRONG IF YOU LEAVE IT ALONE, both measured:

    1. PARAMETER COUNT. The naive `Linear(feat_dim, c0*h0*w0)` makes this head
       38.2M weights at feat_dim=1536 -- against a 10.0M whole model. Enabling it
       would be a 4.8x capacity change, and any "the frame head helped" result
       would be confounded with "the model got five times bigger". `bottleneck`
       inserts a narrow projection first. Measured, at (192,256):

           bottleneck=0 (old)  38,201,059      512  13,822,179
           256                  7,137,251      128   3,794,787
           64                   2,123,555

       128 is the default: ~38% of the current whole-model size rather than 382%.
       Whatever you pick, report it -- `worldmodel.json` records the count.

    2. THE LOSS IS DEGENERATE UNWEIGHTED. The canvas is ~97.5% constant
       BACKGROUND -- nodes occupy ~1,215 of 49,152 pixels -- and 39-52% of
       consecutive frames are byte-identical. Plain MSE is minimised by emitting
       the mean canvas. `change_weight` upweights pixels that differ from the
       PREVIOUS frame, exactly as `StateHead` does for bits; without it this head
       trains to a constant and looks like it is learning.

    The old docstring claimed `eval/rollout_metrics.py` scores changed frames.
    It does not and never did. `render/graph.decode` is exactly invertible, so
    the honest scorer is to decode a predicted frame back to bits and reuse
    `score_bits` -- a diagnostic, not a reported result.
    """

    target_key = "frame"
    aux_keys = ("frame_prev",)

    def __init__(self, feat_dim: int, out_hw: tuple[int, int] = (192, 256),
                 width: int = 32, out_ch: int = 3, bottleneck: int = 0) -> None:
        super().__init__()
        self.out_hw = out_hw
        c = width
        h0, w0 = out_hw[0] // 16, out_hw[1] // 16
        self.h0, self.w0, self.c0 = h0, w0, 4 * c
        n_out = self.c0 * h0 * w0
        self.fc = (nn.Linear(feat_dim, n_out) if bottleneck <= 0 else
                   nn.Sequential(nn.Linear(feat_dim, bottleneck), nn.SiLU(),
                                 nn.Linear(bottleneck, n_out)))
        self.net = nn.Sequential(
            nn.ConvTranspose2d(4 * c, 4 * c, 4, 2, 1), nn.SiLU(),
            nn.ConvTranspose2d(4 * c, 2 * c, 4, 2, 1), nn.SiLU(),
            nn.ConvTranspose2d(2 * c, c, 4, 2, 1), nn.SiLU(),
            nn.ConvTranspose2d(c, out_ch, 4, 2, 1),
        )

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        x = self.fc(feat).view(-1, self.c0, self.h0, self.w0)
        return torch.sigmoid(self.net(x))

    @staticmethod
    def _unit(x: torch.Tensor) -> torch.Tensor:
        x = x.float()
        return x / 255.0 if x.max() > 1.5 else x

    def loss(self, feat: torch.Tensor, target: torch.Tensor, *,
             valid: torch.Tensor | None = None, change_weight: float = 1.0,
             frame_prev: torch.Tensor | None = None,
             **_: object) -> torch.Tensor:
        pred = self(feat)
        tgt = self._unit(target)
        loss = F.mse_loss(pred, tgt, reduction="none")
        if frame_prev is not None and change_weight != 1.0:
            # Per-pixel, not per-frame: a frame that changed in one disc must not
            # upweight the 97.5% of it that is still background.
            changed = (self._unit(frame_prev) - tgt).abs() > 1e-6
            loss = loss * torch.where(changed, change_weight, 1.0)
        return _masked_mean(loss, valid)


class RewardHead(ReconHead):
    """Symlog two-hot regression (DreamerV3 §3).

    Cyberwheel's blue reward mixes a small recurring decoy cost with occasional
    large penalties. Plain MSE on such a distribution is dominated by the rare
    large values; symlog compresses the scale and the two-hot discretisation
    turns it into a classification problem with well-behaved gradients.
    """

    target_key = "reward"

    def __init__(self, feat_dim: int, hidden: int = 512, n_bins: int = 255,
                 lo: float = -20.0, hi: float = 20.0,
                 reward_balance: bool = False) -> None:
        super().__init__()
        self.net = _mlp(feat_dim, hidden, n_bins)
        self.register_buffer("bins", torch.linspace(lo, hi, n_bins))
        # BALANCED REGRESSION (OSC arm G). The -5000 cap penalty is ~1% of
        # steps, so under a plain mean the head can ignore it entirely -- and
        # measured, it does: imagined return never goes negative (osc_cliff.py).
        # With balance on, the rare steps (|r| >= 50: a touch or a cap hit) and
        # the common ones each carry half the batch's loss mass, per batch, with
        # no tuned number beyond "is this step a spike".
        self.reward_balance = bool(reward_balance)

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        """Expected value, in the ORIGINAL scale."""
        probs = F.softmax(self.net(feat), dim=-1)
        return symexp((probs * self.bins).sum(-1))

    def loss(self, feat: torch.Tensor, target: torch.Tensor, *,
             valid: torch.Tensor | None = None, **_: object) -> torch.Tensor:
        logits = self.net(feat)
        ce = -(two_hot(symlog(target), self.bins) * F.log_softmax(logits, -1)).sum(-1)
        if self.reward_balance:
            m = valid.to(ce.dtype) if valid is not None else torch.ones_like(ce)
            rare = (target.abs() >= 50.0).to(ce.dtype)
            n_r, n_c = (rare * m).sum(), ((1.0 - rare) * m).sum()
            if n_r > 0 and n_c > 0:
                w = rare * (m.sum() / (2 * n_r)) + (1.0 - rare) * (m.sum() / (2 * n_c))
                ce = ce * w
        return _masked_mean(ce, valid)


def two_hot(x: torch.Tensor, bins: torch.Tensor) -> torch.Tensor:
    """Distribute each scalar across its two neighbouring bins."""
    x = x.clamp(bins[0], bins[-1]).unsqueeze(-1)
    below = (bins <= x).sum(-1).clamp(0, len(bins) - 2)
    above = below + 1
    lo, hi = bins[below], bins[above]
    w = ((x.squeeze(-1) - lo) / (hi - lo + 1e-8)).clamp(0, 1)
    out = torch.zeros(*x.shape[:-1], len(bins), device=x.device, dtype=x.dtype)
    out.scatter_(-1, below.unsqueeze(-1), (1 - w).unsqueeze(-1))
    out.scatter_add_(-1, above.unsqueeze(-1), w.unsqueeze(-1))
    return out


class ContinueHead(ReconHead):
    """`feat -> P(episode continues)`. Needed so imagined rollouts terminate."""

    target_key = "cont"

    def __init__(self, feat_dim: int, hidden: int = 512) -> None:
        super().__init__()
        self.net = _mlp(feat_dim, hidden, 1)

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.net(feat).squeeze(-1))

    def loss(self, feat: torch.Tensor, target: torch.Tensor, *,
             valid: torch.Tensor | None = None, **_: object) -> torch.Tensor:
        return _masked_mean(F.binary_cross_entropy_with_logits(
            self.net(feat).squeeze(-1), target.float(), reduction="none"), valid)


class EventHead(ReconHead):
    """`feat -> P(reward event_e)` for each declared event. BCE, like `cont`.

    THE REWARD AS EVENTS (OSC arms E/H). Cyberwheel's reward is a sum of rare
    events with fixed magnitudes (+100 decoy touch, -5000 cap violation). A
    scalar regression head sees a 1% outlier tail and averages it away; a
    classifier sees a 1%-positive binary problem, which is routine. The model
    predicts WHETHER each event fires; the environment's own weights
    (`worldmodel.event_weights`) say what it is worth, and imagination composes
    `r = sum_e w_e * p_e` (WorldModel.imagined_reward).

    The event VOCABULARY is declared per simulator in its adapter (the same
    pattern as the observation schema); this head is generic over it.
    """

    target_key = "events"

    def __init__(self, feat_dim: int, n_events: int = 2, hidden: int = 512) -> None:
        super().__init__()
        self.n_events = n_events
        self.net = _mlp(feat_dim, hidden, n_events)

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.net(feat))                # [B, n_events]

    def loss(self, feat: torch.Tensor, target: torch.Tensor, *,
             valid: torch.Tensor | None = None, **_: object) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(
            self.net(feat), target.float(), reduction="none")  # [B, n_events]
        return _masked_mean(bce, valid)


class TextHead(ReconHead):
    """`feat -> the telemetry sentence for this step`, scored by a frozen SLM.

    THE ARRANGEMENT
        feat[1536] -> Linear -> prefix[k, D]          k soft-prompt vectors
        SLM(prefix (+) embed(ids)) --frozen--> logits[k+L, V]
        loss = cross-entropy on the real tokens, prefix positions excluded

    The SLM is frozen and SHARED with `VLMEncoder` through `load_frozen_vlm`'s
    cache, so enabling this head does not put a second copy of the backbone on
    the card. Only `to_prefix` trains.

    FROZEN IS NOT FREE. The prefix sits at the INPUT, so gradients must traverse
    every layer to reach it. Compute is close to a full training step; what is
    saved is optimiser state, not FLOPs. Two knobs bound the cost, and the
    defaults assume you want them:

    `max_len`   truncates the sentence. The rendered telemetry is ~511 tokens at
                the median because it enumerates every host every step, most of
                them saying "no alerts this episode".
    `n_samples` scores only this many timesteps per batch instead of all of
                them, chosen at random. IT IS NOT A HORIZON -- every head here
                reconstructs the CURRENT step from the CURRENT latent, one step,
                never a rollout. Multi-step lives in G3 and in the actor's
                imagination, not in any reconstruction loss. The latent is shared across
                the window, so every scored step supervises the same encoder;
                scoring 2 of 16 costs an eighth and changes what is measured
                only by adding sampling noise.

    THE MEMORY WALL IS THE LOGITS, NOT THE WEIGHTS. `[B*T, L, V]` at Qwen2.5's
    V=151,936 is 79 GB for a full 512-sequence window at L=512. That is why
    `n_samples` defaults to 2 and `chunk` exists -- with both, the tensor is a few
    GB, and without them no card holds it.

    WHAT THIS LOSS CANNOT TELL YOU ON ITS OWN. Consecutive descriptions differ by
    at most a clause or two (bit-change rate 1.19%), so per-token CE is largely
    minimised by reproducing the template. That is the same hazard `StateHead`
    answers with `change_weight`; here the honest read is the loss on the
    "Changes since the previous step" clause, not the mean over all tokens.
    """

    target_key = "vlm"

    def __init__(self, feat_dim: int, model_id: str, dtype: str = "bfloat16",
                 device_map: str | None = None, n_prefix: int = 8,
                 max_len: int = 256, n_samples: int = 0, chunk: int = 16,
                 bottleneck: int = 0, grad_checkpoint: bool = True) -> None:
        super().__init__()
        from models.vlm_encoder import load_frozen_vlm

        tok, model, dim = load_frozen_vlm(model_id, dtype, device_map, full=True)
        self.tokenizer = tok
        # Same discipline as VLMEncoder: frozen weights live OUTSIDE the module
        # tree so they never enter the optimizer or a checkpoint.
        object.__setattr__(self, "_lm", model)
        # GRADIENT CHECKPOINTING IS NOT OPTIONAL HERE, it is what makes the head
        # fit at all. The soft prefix is at the INPUT, so the graph through all
        # 36 layers must stay alive to carry gradient back to it -- roughly
        # 47 GB of saved tensors for 64 sequences of 512 tokens. Checkpointing
        # stores layer boundaries only and recomputes the rest during backward,
        # trading ~30% more compute for ~an order of magnitude less memory.
        #
        # `use_reentrant=False` is required: the reentrant implementation needs
        # an input with requires_grad, and every parameter here is frozen.
        self._grad_ckpt = bool(grad_checkpoint)
        if grad_checkpoint:
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False})
        self.lm_dim, self.n_prefix = dim, n_prefix
        self.max_len, self.n_samples, self.chunk = max_len, n_samples, chunk
        self.sharded = bool(device_map)
        # A bare Linear(1536, n_prefix*2048) is 25.2M weights -- it would grow a
        # 10.0M world model to 35.2M and confound the arm comparison worse than
        # the frame head does. Same fix as FrameHead: project through a narrow
        # layer first. At bottleneck=256 this is 4.6M.
        n_out = n_prefix * dim
        self.to_prefix = (nn.Linear(feat_dim, n_out) if bottleneck <= 0 else
                          nn.Sequential(nn.Linear(feat_dim, bottleneck), nn.SiLU(),
                                        nn.Linear(bottleneck, n_out)))

    @property
    def lm_device(self) -> torch.device:
        return next(self._lm.parameters()).device

    @property
    def prefix_out(self) -> nn.Linear:
        """The layer that actually emits the prefix -- what to check for gradient."""
        return self.to_prefix if isinstance(self.to_prefix, nn.Linear) else self.to_prefix[-1]

    def _sync_device(self, device: torch.device) -> None:
        if not self.sharded and self.lm_device != device:
            self._lm.to(device)

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        """`[B, n_prefix, lm_dim]` -- the soft prompt this latent decodes to."""
        return self.to_prefix(feat).view(feat.shape[0], self.n_prefix, self.lm_dim)

    def loss(self, feat: torch.Tensor, target: torch.Tensor, *,
             valid: torch.Tensor | None = None, **_: object) -> torch.Tensor:
        """`target` is `[B*T, 2, L]` -- ids and mask, as `collate_windows` stacks them."""
        ids, mask = target[:, 0].long(), target[:, 1].long()
        if self.max_len and ids.shape[1] > self.max_len:
            ids, mask = ids[:, :self.max_len], mask[:, :self.max_len]

        # Score a SUBSET of steps. Padded steps are never eligible -- they carry
        # the empty string and would train the head to emit padding.
        n = ids.shape[0]
        elig = (valid.reshape(-1) > 0) if valid is not None else torch.ones(
            n, dtype=torch.bool, device=ids.device)
        elig &= mask.sum(1) > 0
        idx = elig.nonzero(as_tuple=False).flatten()
        if idx.numel() == 0:
            return feat.sum() * 0.0                      # keeps the graph intact
        if self.n_samples and idx.numel() > self.n_samples:
            idx = idx[torch.randperm(idx.numel(), device=idx.device)[: self.n_samples]]

        ids, mask, feat = ids[idx], mask[idx], feat[idx]
        self._sync_device(ids.device)

        # Trim all-padding columns: attention is quadratic in the length passed.
        keep = int(mask.sum(0).nonzero().max().item()) + 1
        ids, mask = ids[:, :keep], mask[:, :keep]

        emb = self._lm.get_input_embeddings()

        # THE LM MUST BE IN TRAIN MODE OR CHECKPOINTING IS SILENTLY A NO-OP.
        # transformers gates it on `self.training` (modeling_layers.py:80), and
        # `load_frozen_vlm` calls .eval() -- so calling
        # gradient_checkpointing_enable() on an eval-mode model changes nothing
        # and the memory saving never happens. Measured: 58.20 GiB eval+ckpt vs
        # 58.25 GiB eval, i.e. no effect at all.
        #
        # Train mode is numerically identical here: this checkpoint has
        # attention_dropout 0.0 and no other stochastic layer, and every weight
        # is frozen so no running statistic can move. Asserted, not assumed.
        was_training = self._lm.training
        if self._grad_ckpt:
            drop = getattr(getattr(self._lm, "config", None), "attention_dropout", 0.0)
            if drop:
                raise RuntimeError(
                    f"attention_dropout={drop} != 0: train mode would perturb the "
                    f"text loss. Set text_grad_checkpoint: false, or pick a "
                    f"checkpoint without dropout.")
            self._lm.train()
        losses = []
        for s in range(0, ids.shape[0], self.chunk):
            i, m = ids[s: s + self.chunk], mask[s: s + self.chunk]
            # Follow the EMBEDDING's device, not the batch's. Under
            # device_map="auto" accelerate splits the body across cards and the
            # input embedding need not land on cuda:0, so casting dtype alone
            # (as this did) can put `pre` and `emb(i)` on different devices and
            # fail the cat. Cheap no-op when unsharded.
            pre = self(feat[s: s + self.chunk]).to(device=emb.weight.device,
                                                   dtype=emb.weight.dtype)
            i_e = i.to(emb.weight.device)
            inp = torch.cat([pre, emb(i_e)], dim=1)
            att = torch.cat([torch.ones(i.shape[0], self.n_prefix,
                                        dtype=m.dtype, device=inp.device),
                             m.to(inp.device)], dim=1)
            # NOT under no_grad: the prefix is at the input, so the graph through
            # the frozen body is what carries gradient back to `to_prefix`.
            logits = self._lm(inputs_embeds=inp, attention_mask=att,
                              use_cache=False).logits
            # Position k+j-1 predicts token j. Slice rather than shifting labels
            # so the prefix positions simply never appear as targets.
            pred = logits[:, self.n_prefix - 1: -1].float()
            # Targets follow the LOGITS' device: with device_map the last shard
            # emits them, and accelerate only guarantees the return trip when
            # io_same_device is set. Explicit is free and cannot mismatch.
            i_t, m_t = i.to(pred.device), m.to(pred.device)
            ce = F.cross_entropy(pred.reshape(-1, pred.shape[-1]), i_t.reshape(-1),
                                 reduction="none").view(i_t.shape)
            losses.append((ce * m_t).sum() / (m_t.sum() + 1e-8))
        if not was_training:
            self._lm.eval()
        return torch.stack(losses).mean()


# --------------------------------------------------------------------------- #
# The registry. Adding a reconstruction channel means adding an entry HERE and a
# weight in `worldmodel.recon` -- never an edit to `WorldModel.loss`.
# --------------------------------------------------------------------------- #
HEADS: dict[str, type[ReconHead]] = {
    "state": StateHead,
    "frame": FrameHead,
    "reward": RewardHead,
    "cont": ContinueHead,
    "text": TextHead,
    "events": EventHead,
}


def build_head(name: str, feat_dim: int, **kw: object) -> ReconHead:
    """`name -> head`, with only the kwargs that head actually accepts.

    Callers pass one flat bag of options for every head; filtering here keeps
    `WorldModel.__init__` from growing a branch per head, which is the shape the
    registry exists to remove.
    """
    import inspect

    if name not in HEADS:
        raise KeyError(f"unknown reconstruction head {name!r}; "
                       f"known: {sorted(HEADS)}")
    cls = HEADS[name]
    ok = set(inspect.signature(cls.__init__).parameters) - {"self", "feat_dim"}
    return cls(feat_dim, **{k: v for k, v in kw.items() if k in ok})
