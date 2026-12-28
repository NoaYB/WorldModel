"""Reusable transformer components. RUNS ONLY IN .venvs/modeling.

(Canonical location; src/model/blocks.py is the legacy path.)

Hand-rolled rather than nn.TransformerEncoder so every part is ours to modify --
Phase 1 needs to graft an RSSM recurrence and cross-modal attention onto these,
which is impractical through torch's fused encoder.

ADAPTED FOR AN ENCODER, NOT AN LM. Three differences from a standard GPT stack,
each of which matters here:

  1. `causal` DEFAULTS TO FALSE. We encode a complete telemetry description to
     predict the next state; it is not autoregressive generation. Causal masking
     would stop a host's line from attending to hosts listed after it, which is
     precisely the relational reasoning the task needs. `causal=True` is kept for
     the Phase-1 rollout decoder.

  2. PADDING MASK SUPPORT. Telemetry documents vary in length and are padded;
     without a key mask the model attends to pad tokens. Only KEYS are masked --
     masking queries too can produce an all-masked row, which makes
     scaled_dot_product_attention return NaN.

  3. CROSS-ATTENTION. Prediction is per-host, so a learned host query attends
     over the token sequence instead of mean-pooling the document. This is also
     the shape Motus uses: a downstream expert attends to the understanding
     expert's tokens.

GQA and KV-cache are carried through even though the encoder path does not use
them, because the Phase-1 imagination rollout will.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class RoPE(nn.Module):
    """Rotary position embedding (interleaved even/odd convention).

    Computed in float32 regardless of input dtype -- the angles lose meaningful
    precision in bf16, and the cost is negligible.
    """

    def __init__(self, theta: float, head_dim: int, max_context_len: int):
        super().__init__()
        assert head_dim % 2 == 0, "head_dim must be even for RoPE"
        half = head_dim // 2
        half_ids = torch.arange(0, half, dtype=torch.float32)
        inv_freq = 1.0 / (theta ** ((2.0 * half_ids) / head_dim))
        pos = torch.arange(max_context_len, dtype=torch.float32)
        angles = pos[:, None] * inv_freq[None, :]
        self.register_buffer("cos_cache", torch.cos(angles), persistent=False)
        self.register_buffer("sin_cache", torch.sin(angles), persistent=False)

    def forward(self, x: torch.Tensor, offset: int = 0) -> torch.Tensor:
        b, h, t, d = x.shape
        dtype = x.dtype
        x = x.float()

        max_len = self.cos_cache.size(0)
        if offset + t > max_len:
            offset = max(0, max_len - t)
        cos = self.cos_cache[offset:offset + t]
        sin = self.sin_cache[offset:offset + t]

        x_even, x_odd = x[..., 0::2], x[..., 1::2]
        rot_even = x_even * cos - x_odd * sin
        rot_odd = x_even * sin + x_odd * cos
        out = torch.stack([rot_even, rot_odd], dim=-1).reshape(b, h, t, d)
        return out.to(dtype)


def build_attn_mask(key_padding_mask: torch.Tensor | None,
                    n_query: int, n_key: int, causal: bool,
                    device, offset: int = 0) -> torch.Tensor | None:
    """Combine the padding mask and the causal mask into ONE attn_mask.

    SDPA accepts `attn_mask` OR `is_causal`, never both. An earlier version
    therefore did `causal = self.causal and attn_mask is None`, which SILENTLY
    DISABLED CAUSALITY whenever padding was present -- fine for a bidirectional
    encoder, catastrophic for a decoder, which needs both simultaneously and
    would have leaked future tokens with no error.

    Returns a bool mask, True = ATTEND, shaped (B, 1, Lq, Lk) or (1, 1, Lq, Lk).

    `offset` is the number of cached keys preceding the queries, so incremental
    KV-cache decoding stays correctly causal.
    """
    mask = None
    if causal:
        q_pos = torch.arange(n_query, device=device) + offset
        k_pos = torch.arange(n_key, device=device)
        mask = (k_pos[None, :] <= q_pos[:, None])[None, None]   # (1,1,Lq,Lk)

    if key_padding_mask is not None:
        keep = ~key_padding_mask.bool()                          # (B, Lk)
        keep = keep[:, None, None, :]                            # (B,1,1,Lk)
        mask = keep if mask is None else (mask & keep)

    return mask


class MultiHeadAttention(nn.Module):
    """Self- or cross-attention with grouped-query KV and optional KV cache."""

    def __init__(self, embed_dim: int, n_head: int, n_kv_head: int,
                 head_dim: int | None = None, rope: RoPE | None = None,
                 causal: bool = False):
        super().__init__()
        head_dim = head_dim or embed_dim // n_head
        assert n_head % n_kv_head == 0, "n_head must be divisible by n_kv_head"
        self.n_head, self.n_kv_head, self.head_dim = n_head, n_kv_head, head_dim
        self.causal = causal
        E, H, KV, D = embed_dim, n_head, n_kv_head, head_dim

        self.W_q = nn.Linear(E, H * D, bias=False)
        self.W_k = nn.Linear(E, KV * D, bias=False)
        self.W_v = nn.Linear(E, KV * D, bias=False)
        self.W_o = nn.Linear(H * D, E, bias=False)
        self.rope = rope

        self.k_cache = self.v_cache = None
        self.cache_offset = 0

    def forward(self, x: torch.Tensor, kv: torch.Tensor | None = None,
                key_padding_mask: torch.Tensor | None = None,
                use_cache: bool = False) -> torch.Tensor:
        """x: (B, Lq, E) queries. kv: (B, Lk, E) keys/values; None = self-attn."""
        src = x if kv is None else kv
        B, Lq, _ = x.shape
        Lk = src.shape[1]
        H, KV, D = self.n_head, self.n_kv_head, self.head_dim

        Q = self.W_q(x).view(B, Lq, H, D).transpose(1, 2)
        K = self.W_k(src).view(B, Lk, KV, D).transpose(1, 2)
        V = self.W_v(src).view(B, Lk, KV, D).transpose(1, 2)

        # RoPE is positional, so it applies to self-attention only. Applying it
        # to a cross-attention query (a learned host vector with no position)
        # would inject a meaningless position.
        if self.rope is not None and kv is None:
            off = self.cache_offset if use_cache else 0
            Q, K = self.rope(Q, off), self.rope(K, off)

        is_first = self.k_cache is None
        if use_cache and kv is None:
            if is_first:
                self.k_cache, self.v_cache = K, V
            else:
                self.k_cache = torch.cat([self.k_cache, K], dim=2)
                self.v_cache = torch.cat([self.v_cache, V], dim=2)
            self.cache_offset += Lk
            max_len = self.rope.cos_cache.size(0) if self.rope else 4096
            if self.k_cache.size(2) > max_len:
                self.k_cache = self.k_cache[:, :, -max_len:]
                self.v_cache = self.v_cache[:, :, -max_len:]
                self.cache_offset = max_len
            K, V = self.k_cache, self.v_cache
            Lk = K.size(2)

        # Causal applies to self-attention only; cross-attention queries (learned
        # state tokens) have no ordering relative to the context.
        want_causal = self.causal and kv is None
        # With a KV cache, the queries sit at positions [offset, offset+Lq).
        offset = (self.cache_offset - Lq) if (use_cache and kv is None) else 0
        attn_mask = build_attn_mask(key_padding_mask, Lq, K.size(2), want_causal,
                                    x.device, offset=max(0, offset))

        hidden = F.scaled_dot_product_attention(
            Q, K, V, attn_mask=attn_mask, enable_gqa=(H != KV))
        hidden = hidden.transpose(1, 2).contiguous().view(B, Lq, H * D)
        return self.W_o(hidden)

    def clear_cache(self) -> None:
        self.k_cache = self.v_cache = None
        self.cache_offset = 0


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden_dim: int | None = None):
        super().__init__()
        hidden_dim = hidden_dim or int(dim * 8 / 3)
        self.W = nn.Linear(dim, hidden_dim, bias=False)
        self.V = nn.Linear(dim, hidden_dim, bias=False)
        self.O = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x):
        return self.O(F.silu(self.W(x)) * self.V(x))


class Block(nn.Module):
    """Pre-norm self-attention + SwiGLU, residual throughout."""

    def __init__(self, embed_dim: int, n_head: int, n_kv_head: int | None = None,
                 ff_dim: int | None = None, rope: RoPE | None = None,
                 causal: bool = False):
        super().__init__()
        n_kv_head = n_kv_head or n_head
        self.norm1 = nn.RMSNorm(embed_dim)
        self.attn = MultiHeadAttention(embed_dim, n_head, n_kv_head,
                                       rope=rope, causal=causal)
        self.norm2 = nn.RMSNorm(embed_dim)
        self.mlp = SwiGLU(embed_dim, ff_dim)

    def forward(self, x, key_padding_mask=None, use_cache=False):
        x = x + self.attn(self.norm1(x), key_padding_mask=key_padding_mask,
                          use_cache=use_cache)
        return x + self.mlp(self.norm2(x))

    def clear_cache(self):
        self.attn.clear_cache()


class CrossBlock(nn.Module):
    """Query tokens self-attend, then cross-attend to a context sequence.

    This is the per-host readout: a learned host query pulls the parts of the
    telemetry document that concern that host, instead of mean-pooling the whole
    document and hoping a name prefix survives the average.
    """

    def __init__(self, embed_dim: int, n_head: int, n_kv_head: int | None = None,
                 ff_dim: int | None = None, causal_self: bool = False):
        super().__init__()
        n_kv_head = n_kv_head or n_head
        self.norm_q = nn.RMSNorm(embed_dim)
        # causal_self=True makes this a DECODER block: the query stream is
        # autoregressive while cross-attention to the context stays full.
        self.self_attn = MultiHeadAttention(embed_dim, n_head, n_kv_head,
                                            causal=causal_self)
        self.norm_x = nn.RMSNorm(embed_dim)
        self.norm_c = nn.RMSNorm(embed_dim)
        self.cross_attn = MultiHeadAttention(embed_dim, n_head, n_kv_head)
        self.norm_f = nn.RMSNorm(embed_dim)
        self.mlp = SwiGLU(embed_dim, ff_dim)

    def forward(self, q, context, key_padding_mask=None):
        q = q + self.self_attn(self.norm_q(q))
        q = q + self.cross_attn(self.norm_x(q), kv=self.norm_c(context),
                                key_padding_mask=key_padding_mask)
        return q + self.mlp(self.norm_f(q))


def init_weights(module: nn.Module) -> None:
    if isinstance(module, nn.Linear):
        nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Embedding):
        nn.init.normal_(module.weight, mean=0.0, std=0.02)


def symlog(x: torch.Tensor) -> torch.Tensor:
    """sign(x) * ln(|x| + 1) -- DreamerV3. Removes scale sensitivity from
    unbounded counts without hand-tuned normalization."""
    return torch.sign(x) * torch.log1p(x.abs())
