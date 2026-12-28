"""Context encoders. RUNS ONLY IN .venvs/modeling.

Each encoder turns one representation into CONTEXT TOKENS `[B, T, D]` plus an
optional key-padding mask. The decoder cross-attends to whatever comes out, so
the three arms differ only here -- which is what makes the comparison between
them attributable to the representation rather than to the architecture.

    text     token sequence from our rendered telemetry (T = tokens)
    vlm      one cached frozen Qwen3-VL vector PER HOST      (T = n_hosts)
    numeric  one structured feature vector PER HOST          (T = n_hosts)

The per-host context for vlm/numeric matters: the decoder emits one state row per
host, so giving it one token per host means each row can attend to its own
evidence. The Phase-0 model collapsed those to a single pooled vector, which is
part of why its text arm trailed the VLM arm on `on_host` (58.0% vs 89.4%).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from models.blocks import Block, RoPE, init_weights, symlog


class TokenTextEncoder(nn.Module):
    """From-scratch bidirectional transformer over rendered telemetry tokens."""

    def __init__(self, vocab_size: int, dim: int = 256, depth: int = 4,
                 n_head: int = 8, n_kv_head: int = 2, ff_dim: int | None = None,
                 max_len: int = 512, theta: float = 10000.0):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, dim, padding_idx=0)
        rope = RoPE(theta, dim // n_head, max_len)
        # causal=False: encoding a complete document, not generating. A host's
        # line must be able to attend to hosts listed after it.
        self.blocks = nn.ModuleList([
            Block(dim, n_head, n_kv_head, ff_dim, rope=rope, causal=False)
            for _ in range(depth)])
        self.norm = nn.RMSNorm(dim)
        self.dim = dim
        self.apply(init_weights)

    def forward(self, ids: torch.Tensor):
        pad = ids.eq(0)
        h = self.embed(ids)
        for blk in self.blocks:
            h = blk(h, key_padding_mask=pad)
        return self.norm(h), pad


class HostVectorEncoder(nn.Module):
    """Per-host vectors -> per-host context tokens.

    Used by both the numeric arm (structured features) and the vlm arm (cached
    Qwen3-VL hidden states). `apply_symlog` only for raw numeric counts --
    squashing VLM hidden states would destroy information they already encode at
    a sensible scale.
    """

    def __init__(self, in_dim: int, dim: int = 256, depth: int = 2,
                 n_head: int = 8, n_kv_head: int = 2, ff_dim: int | None = None,
                 apply_symlog: bool = False):
        super().__init__()
        self.apply_symlog = apply_symlog
        self.proj = nn.Linear(in_dim, dim)
        # Self-attention ACROSS HOSTS: lets a host's representation depend on the
        # rest of the network, which is where relational signal (an alert on a
        # neighbour) lives.
        self.blocks = nn.ModuleList([
            Block(dim, n_head, n_kv_head, ff_dim, causal=False)
            for _ in range(depth)])
        self.norm = nn.RMSNorm(dim)
        self.dim = dim
        self.apply(init_weights)

    def forward(self, x: torch.Tensor, host_mask: torch.Tensor | None = None):
        """x: [B, H, in_dim]; host_mask: [B, H] True = real host."""
        pad = None if host_mask is None else ~host_mask
        if self.apply_symlog:
            x = symlog(x)
        h = self.proj(x)
        for blk in self.blocks:
            h = blk(h, key_padding_mask=pad)
        return self.norm(h), pad


def build_encoder(arch: str, *, vocab_size: int | None = None,
                  in_dim: int | None = None, dim: int = 256, depth: int = 4,
                  n_head: int = 8, n_kv_head: int = 2, max_len: int = 512):
    if arch == "text":
        if not vocab_size:
            raise ValueError("text encoder needs vocab_size")
        return TokenTextEncoder(vocab_size, dim=dim, depth=depth, n_head=n_head,
                                n_kv_head=n_kv_head, max_len=max_len)
    if arch in ("numeric", "vlm"):
        if not in_dim:
            raise ValueError(f"{arch} encoder needs in_dim")
        return HostVectorEncoder(in_dim, dim=dim, depth=max(1, depth // 2),
                                 n_head=n_head, n_kv_head=n_kv_head,
                                 apply_symlog=(arch == "numeric"))
    raise ValueError(f"unknown arch {arch!r}")
