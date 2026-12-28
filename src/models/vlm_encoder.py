"""Live frozen VLM encoder. RUNS ONLY IN .venvs/modeling. USES THE GPU.

This is the Motus arrangement, run the way Motus runs it
(`Motus/models/motus.py`):

    vlm_output = self.vlm_model.model.language_model(**vlm_kwargs)
    last_layer_features = vlm_output.hidden_states[-1]     # [B, seq, D]  ALL tokens
    adapted = self.und_expert.vlm_adapter(last_layer_features)

WHY THIS IS NOT CACHED
----------------------
An earlier design cached the VLM offline. To make that fit on disk it pooled each
host's telemetry line down to ONE vector per node -- and the full sequence is
~500 tokens x 2560 dims x ~92k transitions ~= 235 GB, so the pooling was not
incidental, it was forced by the cache.

That pooling is the same error already made twice in this project: mean-pooling
node features destroyed the one-hot pointer, and pooling a host's line destroys
whatever intra-line structure the VLM built. Motus passes the WHOLE last-layer
token sequence into the understanding expert; so do we.

The VLM is frozen and runs under `no_grad`, so it costs a forward pass and no
activation memory for backprop. The adapter downstream is the only trainable
part -- exactly Motus's split.

COST
----
One VLM forward per timestep, so a [B, T] window is B*T sequences. Frozen +
bf16 + no_grad keeps this affordable on an 80GB card, but it is the dominant
cost of this arm, and `max_len` is the knob that controls it.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from models.obs_encoders import ObsEncoder

__all__ = ["VLMEncoder", "load_frozen_vlm"]

# One frozen backbone per (model_id, dtype, device_map), shared by every consumer.
#
# The text ARM and the text HEAD want the same weights: the encoder reads
# last_hidden_state, the head needs the same body plus its lm_head to score
# tokens. Loading twice would put two copies of a 3B model on the card for no
# reason -- ~12 GB instead of ~6 GB -- and silently halve the batch size that
# fits. Keyed on the load arguments, so a genuinely different model still loads.
_FROZEN: dict[tuple, tuple] = {}


def load_frozen_vlm(model_id: str, dtype: str = "bfloat16",
                    device_map: str | None = None, *, full: bool = False):
    """Load a VLM and freeze it. Returns (tokenizer, language_model, hidden_dim).

    With `full=True`, returns (tokenizer, FULL model, hidden_dim) instead -- the
    wrapper that still owns `lm_head`, which a reconstruction head needs to get
    vocabulary logits. The body and the full model are the SAME weights either
    way; only which handle you get back differs.

    `device_map="auto"` shards the model across visible GPUs via accelerate. With
    8 A100s that removes the weight-memory question entirely; it does NOT remove
    the activation-memory question, which is what `chunk` in `VLMEncoder` is for.
    """
    key = (model_id, dtype, device_map)
    if key in _FROZEN:
        tok, model, lm, dim = _FROZEN[key]
        return (tok, model, dim) if full else (tok, lm, dim)

    import transformers
    from transformers import AutoConfig, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id)
    td = getattr(torch, dtype)
    kw = {"dtype": td}
    if device_map:
        kw["device_map"] = device_map
    # Order matters. A text-only SLM (Qwen2.5-3B-Instruct) loads under
    # AutoModelForCausalLM; the VL classes "partially match" its config, emit a
    # scary architecture warning, and then fail -- so trying them first buries the
    # real cause. AutoModelForCausalLM handles both cases for the text tower.
    order = ("AutoModelForCausalLM", "Qwen3VLForConditionalGeneration",
             "Qwen2_5_VLForConditionalGeneration")
    if "-VL-" in model_id or "-vl-" in model_id:
        order = order[1:] + order[:1]
    model, errs = None, []
    for cls_name in order:
        try:
            model = getattr(transformers, cls_name).from_pretrained(model_id, **kw)
            break
        except Exception as e:                                 # noqa: BLE001
            errs.append(f"{cls_name}: {type(e).__name__}: {str(e)[:200]}")
    if model is None:
        # Never swallow these. The first time this fired, the message said only
        # "could not load", and the actual cause was a cache entry holding a
        # tokenizer and config with NO weights -- invisible from the old error.
        raise RuntimeError(
            f"could not load {model_id}. Tried:\n  " + "\n  ".join(errs))

    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    # The text tower, whichever wrapper this checkpoint uses.
    lm = model
    for path in (("model", "language_model"), ("language_model",), ("model",)):
        obj = model
        try:
            for a in path:
                obj = getattr(obj, a)
            if callable(obj):
                lm = obj
                break
        except AttributeError:
            continue

    cfg = AutoConfig.from_pretrained(model_id)
    dim = None
    for attr in ("text_config", "llm_config"):
        sub = getattr(cfg, attr, None)
        if sub is not None and hasattr(sub, "hidden_size"):
            dim = int(sub.hidden_size)
            break
    dim = dim or int(getattr(cfg, "hidden_size"))

    _FROZEN[key] = (tok, model, lm, dim)
    return (tok, model, dim) if full else (tok, lm, dim)


class VLMEncoder(ObsEncoder):
    """`input_ids/attention_mask -> [B, L, out_dim]`. Frozen VLM + trainable adapter.

    `forward` takes ONE argument like every other encoder, so
    `observability.assert_encoder_takes_obs_only` still holds: reward and the
    attacker's action have nowhere to enter. The tokenized text arrives as a
    single stacked tensor `[B, 2, L]` (ids, mask) to keep that signature.

    The adapter mirrors Motus's `mlp3x_silu`.
    """

    def __init__(self, model_id: str, out_dim: int, dtype: str = "bfloat16",
                 max_len: int = 512, device_map: str | None = None,
                 chunk: int = 32) -> None:
        super().__init__()
        self.out_dim = out_dim
        self.max_len = max_len
        # A [B, T] window becomes B*T sequences in ONE call -- at batch_size 32 and
        # seq_len 16 that is 512 sequences, which OOMs an 80GB card regardless of
        # how the weights are placed. `chunk` bounds the VLM's ACTIVATION memory
        # independently of the training batch size, so the two can be tuned for
        # different reasons: batch_size for optimisation, chunk for memory.
        self.chunk = chunk
        self.sharded = bool(device_map)
        tok, lm, dim = load_frozen_vlm(model_id, dtype, device_map)
        self.tokenizer = tok
        # Held in a plain attribute, NOT registered as a submodule: it is frozen,
        # must never appear in the optimizer, and must never land in a checkpoint.
        object.__setattr__(self, "_vlm", lm)
        self.vlm_dim = dim
        self.adapter = nn.Sequential(          # mlp3x_silu, as in Motus
            nn.Linear(dim, out_dim), nn.SiLU(),
            nn.Linear(out_dim, out_dim), nn.SiLU(),
            nn.Linear(out_dim, out_dim),
        )
        self.norm = nn.LayerNorm(out_dim)

    @property
    def vlm_device(self) -> torch.device:
        return next(self._vlm.parameters()).device

    def _sync_device(self, device: torch.device) -> None:
        """Move the frozen VLM to wherever the batch is.

        `_vlm` is held outside the module tree on purpose (frozen, must not enter
        the optimizer or a checkpoint), which means `nn.Module.to()` will NOT
        move it: `to()` recurses through `_apply()` over `children()`, so an
        override of `to()` on this class is never even called when the parent
        WorldModel is moved. Hence a lazy check here -- one cheap device compare
        per forward, and correct no matter how the parent was placed.

        Deliberately device-only: the VLM keeps its bfloat16 weights, so a stray
        `.float()` on the parent cannot silently double its memory.

        A sharded model (`device_map`) is left alone -- accelerate's hooks route
        activations between devices, and calling `.to()` on it would undo that.
        """
        if self.sharded:
            return
        if self.vlm_device != device:
            self._vlm.to(device)

    def tokenize(self, texts: list[str]) -> torch.Tensor:
        """`[B, 2, L]` — ids and mask stacked, so `forward` stays single-argument."""
        enc = self.tokenizer(texts, return_tensors="pt", padding=True,
                             truncation=True, max_length=self.max_len)
        return torch.stack([enc["input_ids"], enc["attention_mask"]], dim=1)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        ids, mask = obs[:, 0].long(), obs[:, 1].long()
        self._sync_device(ids.device)

        # Trim columns that are padding for EVERY row. The tokenizer pads to the
        # batch max, but `max_len` may be far above the real text length (~300
        # tokens here vs a 2048 default), and attention cost is quadratic in the
        # length actually passed.
        keep = int(mask.sum(0).nonzero().max().item()) + 1 if mask.any() else 1
        ids, mask = ids[:, :keep], mask[:, :keep]

        outs = []
        with torch.no_grad():                  # frozen: no graph through the VLM
            for s in range(0, ids.shape[0], self.chunk):
                # NO output_hidden_states. That flag materialises EVERY layer's
                # activations -- for a 36-layer 4B model that is ~36x the memory
                # of the one tensor we want, and it was the real cause of the
                # OOM (not the chunk size). `last_hidden_state` is the final
                # layer, which is exactly what Motus's adapter consumes.
                o = self._vlm(input_ids=ids[s: s + self.chunk],
                              attention_mask=mask[s: s + self.chunk])
                h_chunk = getattr(o, "last_hidden_state", None)
                if h_chunk is None:                     # older/wrapped variants
                    h_chunk = o.hidden_states[-1]
                # Project HERE, inside the loop: the adapter shrinks 2560 -> 256,
                # so accumulating projected chunks holds 10x less than raw ones.
                outs.append(self.adapter(h_chunk.to(self.norm.weight.device).float()
                                         * mask[s: s + self.chunk].unsqueeze(-1).float()))
        h = torch.cat(outs, dim=0) if len(outs) > 1 else outs[0]
        return self.norm(h)
