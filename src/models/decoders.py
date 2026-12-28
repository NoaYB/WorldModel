"""Autoregressive state decoder. RUNS ONLY IN .venvs/modeling.

Motus's ACTION DECODER, applied to cyber state: an expert that decodes a sequence
while cross-attending to the frozen understanding expert's tokens. Where the
Phase-0 model had nine independent heads over one pooled vector, this emits the
WHOLE next state as one sequence, so fields (and hosts) can condition on each
other.

SEQUENCE LAYOUT — row-major over (host, field):

    k = h * F + f        L = n_hosts * F      (F = 9; L = 135..252 in practice)

PER-POSITION INPUT EMBEDDING — the part that matters most:

    emb[k] = value_embed[ prev_token_value ]      teacher forcing / own sample
           + current_embed[ y_prev[k] ]           <- the CURRENT value of THIS cell
           + host_embed[h] + field_embed[f]

Feeding the current value at each position means the decoder starts from PERSIST
and only has to learn the DELTA. Persist is already 98.84% correct overall, so
this is a large free prior, and "no change" becomes the default the model departs
from rather than something it must relearn from scratch.

WHY THE MASK FIX WAS A PREREQUISITE: this decoder needs causal AND padding masks
simultaneously (sequences are ragged over hosts). The previous blocks.py silently
dropped causality whenever padding was present -- it would have trained happily
while attending to future field values, producing an excellent and meaningless
score.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from models.blocks import CrossBlock, init_weights

IGNORE = -100


class StateDecoder(nn.Module):
    """Decodes [B, H, F] next-state class indices, cross-attending to context."""

    def __init__(self, n_classes: list[int], dim: int = 256, depth: int = 4,
                 n_head: int = 8, n_kv_head: int = 2, ff_dim: int | None = None,
                 max_hosts: int = 64, context_dim: int | None = None):
        super().__init__()
        self.n_fields = len(n_classes)
        self.n_classes = n_classes
        self.dim = dim
        C = max(n_classes)

        # Separate tables for the emitted value and the current value: they carry
        # different meanings (what I just predicted vs what is true now) and
        # tying them would conflate the two.
        self.value_embed = nn.Embedding(C + 1, dim)      # +1 = BOS / no-prev
        self.current_embed = nn.Embedding(C + 1, dim)
        self.field_embed = nn.Embedding(self.n_fields, dim)
        self.host_embed = nn.Embedding(max_hosts, dim)
        self.bos = C                                     # index of the BOS token

        self.ctx_proj = (nn.Linear(context_dim, dim)
                         if context_dim and context_dim != dim else nn.Identity())

        self.blocks = nn.ModuleList([
            CrossBlock(dim, n_head, n_kv_head, ff_dim, causal_self=True)
            for _ in range(depth)])
        self.norm = nn.RMSNorm(dim)

        # One head per field; zero-init so training starts uniform (DreamerV3).
        self.heads = nn.ModuleList([nn.Linear(dim, c) for c in n_classes])
        for h in self.heads:
            nn.init.zeros_(h.weight); nn.init.zeros_(h.bias)

        self.apply(init_weights)
        for h in self.heads:                             # re-zero after init_weights
            nn.init.zeros_(h.weight); nn.init.zeros_(h.bias)

    # ---------------------------------------------------------------- utils --
    def _positions(self, H: int, device):
        h_idx = torch.arange(H, device=device).repeat_interleave(self.n_fields)
        f_idx = torch.arange(self.n_fields, device=device).repeat(H)
        return h_idx, f_idx                              # each (L,)

    def _embed(self, prev_tokens, y_prev_flat, h_idx, f_idx):
        return (self.value_embed(prev_tokens)
                + self.current_embed(y_prev_flat)
                + self.field_embed(f_idx)[None]
                + self.host_embed(h_idx)[None])

    def _logits(self, hidden, f_idx) -> list[torch.Tensor]:
        """-> list of F tensors, each [B, H, C_f].

        Deliberately NOT one padded [B, L, max_classes] tensor. Fields have
        different class counts (2 for booleans, 4 for killchain_step), so a
        stacked tensor needs padding, and padding logits with -inf is a real NaN
        hazard: -inf minus -inf is nan, and the gradient through an all--inf row
        is undefined. Per-field tensors also match what the loss and the metrics
        already consume.
        """
        out = []
        for f, head in enumerate(self.heads):
            sel = (f_idx == f).nonzero(as_tuple=True)[0]      # (H,) positions
            out.append(head(hidden[:, sel]))                  # [B, H, C_f]
        return out

    # -------------------------------------------------------------- forward --
    def forward(self, context, y_prev, y_true=None, host_mask=None,
                context_mask=None, scheduled_sampling: float = 0.0):
        """Teacher-forced training pass.

        context : [B, T, Dc]  encoder tokens (per-host, or text tokens)
        y_prev  : [B, H, F]   CURRENT state (persist prior)
        y_true  : [B, H, F]   next state; required for teacher forcing
        returns : [B, L, C] logits, and the (h_idx, f_idx) layout
        """
        B, H, F = y_prev.shape
        device = y_prev.device
        L = H * F
        h_idx, f_idx = self._positions(H, device)

        ctx = self.ctx_proj(context)

        yp = y_prev.reshape(B, L).clamp(min=0)           # IGNORE(-100) -> 0
        if y_true is None:
            raise ValueError("forward() is teacher-forced; use generate() for "
                             "free-running decoding")
        yt = y_true.reshape(B, L).clamp(min=0)

        # Shift right: position k sees the TRUE value at k-1, BOS at k=0.
        prev = torch.full((B, L), self.bos, dtype=torch.long, device=device)
        prev[:, 1:] = yt[:, :-1]

        if scheduled_sampling > 0.0 and self.training:
            # Mix in the model's own predictions to reduce exposure bias. Uses a
            # detached first pass, so this costs one extra forward.
            with torch.no_grad():
                per_field = self._run(ctx, prev, yp, h_idx, f_idx, context_mask)
                sampled = torch.zeros(B, L, dtype=torch.long, device=device)
                for f, lg in enumerate(per_field):
                    sampled[:, (f_idx == f).nonzero(as_tuple=True)[0]] = lg.argmax(-1)
            flip = torch.rand(B, L, device=device) < scheduled_sampling
            flip[:, 0] = False
            prev = torch.where(flip, torch.roll(sampled, 1, dims=1), prev)

        logits = self._run(ctx, prev, yp, h_idx, f_idx, context_mask)
        return logits, h_idx, f_idx

    def _run(self, ctx, prev_tokens, y_prev_flat, h_idx, f_idx, context_mask):
        x = self._embed(prev_tokens, y_prev_flat, h_idx, f_idx)
        for blk in self.blocks:
            x = blk(x, ctx, key_padding_mask=context_mask)
        return self._logits(self.norm(x), f_idx)

    # ------------------------------------------------------------- generate --
    @torch.no_grad()
    def generate(self, context, y_prev, host_mask=None, context_mask=None):
        """FREE-RUNNING greedy decode -> [B, H, F] predicted class indices.

        Evaluation MUST use this, never forward(). Teacher forcing at eval time
        would feed true previous field values and inflate the score -- the model
        would be scored on a task nobody can perform at inference.

        Decodes field-by-field but ALL HOSTS IN PARALLEL: hosts are independent
        given the context and the fields preceding them within their own host, so
        this needs F steps, not H*F.
        """
        B, H, F = y_prev.shape
        device = y_prev.device
        L = H * F
        h_idx, f_idx = self._positions(H, device)
        ctx = self.ctx_proj(context)
        yp = y_prev.reshape(B, L).clamp(min=0)

        prev = torch.full((B, L), self.bos, dtype=torch.long, device=device)
        out = torch.zeros(B, H, F, dtype=torch.long, device=device)

        for f in range(F):
            logits = self._run(ctx, prev, yp, h_idx, f_idx, context_mask)
            pred = logits[f].argmax(-1)                            # [B, H]
            out[:, :, f] = pred
            if f + 1 < F:
                nxt = (f_idx == f + 1).nonzero(as_tuple=True)[0]
                prev[:, nxt] = pred
        return out


def build_decoder(n_classes: list[int], context_dim: int, dim: int = 256,
                  depth: int = 4, n_head: int = 8, n_kv_head: int = 2,
                  max_hosts: int = 64) -> StateDecoder:
    return StateDecoder(n_classes, dim=dim, depth=depth, n_head=n_head,
                        n_kv_head=n_kv_head, max_hosts=max_hosts,
                        context_dim=context_dim)
