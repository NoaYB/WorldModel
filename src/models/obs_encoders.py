"""Observation encoders. Token sequences in, cross-attention fusion, one interface.

Every encoder maps ONE timestep's observation to a TOKEN SEQUENCE `[B, L, D]`.
Nothing here knows which simulator produced the observation, and `forward` takes
`obs` and nothing else, which is what makes plan leaks L6/L7 unrepresentable
rather than merely forbidden (`observability.assert_encoder_takes_obs_only`
checks the signature, so an extra kwarg cannot smuggle one in).

WHY TOKENS AND NOT ONE POOLED VECTOR
------------------------------------
An earlier version pooled per-node features with mean+max. That is wrong here,
and badly so: blue's attacker-derived observation is a ONE-HOT POINTER -- at most
one node is ever lit (measured: ACTIVITY nodes per step min 0, max 1) -- so mean
pooling reports "roughly 1/30 of something is alerting" and max pooling reports
"something is alerting", and BOTH discard which node it is. The identity of the
lit node is the entire signal. Pooling destroys the observation before the
dynamics model ever sees it.

So: one token per node, carrying a learned node-identity embedding. Reduction to
a vector, where the RSSM needs one, happens by ATTENTION POOLING with a learned
query -- which can select the lit node -- never by averaging.

FUSION
------
Modalities stay as separate streams and are fused by cross-attention
(`CrossModalFusion`), so a text token can attend to the frame patch it describes
and vice versa. Fusing by concatenating two pooled vectors would reintroduce
exactly the problem above at the modality level.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.blocks import Block, CrossBlock

__all__ = [
    "ObsEncoder",
    "NodeTokenEncoder",
    "CachedTokenEncoder",
    "ConvPatchEncoder",
    "AttentionPool",
    "CrossModalFusion",
    "build_encoder",
    "TEXT_BACKBONE",
    "FRAME_BACKBONE",
]

TEXT_BACKBONE = "sentence-transformers/all-MiniLM-L6-v2"   # 22.7M, 384-d
FRAME_BACKBONE = "facebook/dinov2-small"                    # 22M,   384-d


class ObsEncoder(nn.Module, ABC):
    """`forward(obs) -> [B, L, D]` tokens. Single argument, on purpose."""

    out_dim: int

    @abstractmethod
    def forward(self, obs: torch.Tensor) -> torch.Tensor: ...


# --------------------------------------------------------------------------- #
class NodeTokenEncoder(ObsEncoder):
    """`[B, N, F]` observable values -> `[B, N, D]`, ONE TOKEN PER NODE.

    Each token is the node's field vector plus a learned identity embedding, so
    "host4 is alerting" and "server2 is alerting" are different tokens rather
    than the same pooled statistic.

    `max_nodes` bounds the identity table; networks larger than it fall back to
    a zero identity for the overflow, which degrades gracefully rather than
    crashing when CAGE 4 arrives with a different node count.
    """

    def __init__(self, n_fields: int, out_dim: int, max_nodes: int = 512) -> None:
        super().__init__()
        self.out_dim = out_dim
        self.proj = nn.Sequential(
            nn.Linear(n_fields, out_dim), nn.SiLU(), nn.Linear(out_dim, out_dim)
        )
        self.node_id = nn.Embedding(max_nodes, out_dim)
        self.norm = nn.LayerNorm(out_dim)
        self.max_nodes = max_nodes

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        B, N, _ = obs.shape
        idx = torch.arange(min(N, self.max_nodes), device=obs.device)
        ident = self.node_id(idx)
        if N > self.max_nodes:
            ident = torch.cat(
                [ident, ident.new_zeros(N - self.max_nodes, self.out_dim)], 0
            )
        return self.norm(self.proj(obs) + ident.unsqueeze(0).expand(B, -1, -1))


class GraphNodeEncoder(ObsEncoder):
    """`[B, N, F]` -> `[B, N, D]` by MESSAGE PASSING over the host graph.

    THE POINT, stated as the thing NodeTokenEncoder cannot do. The reward the
    actor optimises is "red's action targeted a decoy". That is a RELATION: the
    decoy has to be somewhere red is going. `NodeTokenEncoder` sees each host in
    isolation -- `is_decoy` on one token, `alert_now` on another -- and no
    per-node projection can join them, so the head can only learn a base rate.
    Measured: recall on the +100 event falls 0.562 -> 0.160 out of distribution,
    and it is worst on Exfiltration, which is inherently a PATH phenomenon
    (data moving host to host) where ServerDowntime is a per-host event red
    performs in place.

    The graph is not new information -- `build_topology`
    (obs/adapters/cyberwheel.py:106-145) has always built it, same-zone hosts
    mutually adjacent plus the explicit interface bridges. It was simply dropped
    before the encoder. `entrypoints/edges.py` writes it out; this consumes it.

    `edge_index` is a fixed `[2, E]` buffer, not an input: the topology is
    constant across an episode and across the dataset. It is registered as a
    buffer so it moves with `.to(device)` and is saved in the checkpoint, which
    makes a checkpoint self-describing about the graph it was trained on.

    The node-identity embedding is KEPT alongside message passing. Identity says
    WHICH host this is; message passing says WHAT IS AROUND IT. Dropping identity
    would lose the ability to distinguish two structurally identical hosts.
    """

    def __init__(self, n_fields: int, out_dim: int, edge_index,
                 max_nodes: int = 512, layers: int = 2, heads: int = 4,
                 conv: str = "gat") -> None:
        super().__init__()
        import torch as _t
        from torch_geometric.nn import GATConv, SAGEConv

        self.out_dim = out_dim
        self.max_nodes = max_nodes
        ei = _t.as_tensor(edge_index, dtype=_t.long)
        if ei.dim() != 2 or ei.shape[0] != 2:
            raise ValueError(f"edge_index must be [2, E], got {tuple(ei.shape)}")
        if ei.numel() == 0:
            raise ValueError(
                "edge_index is EMPTY -- a graph encoder over no edges is a "
                "bag-of-nodes encoder with extra steps. Run "
                "`bash scripts/modality.sh edges` first.")
        # Symmetrise here rather than on disk, so edges.json records exactly what
        # build_topology produced and this class owns the undirected convention.
        self.register_buffer("edge_index", _t.cat([ei, ei.flip(0)], dim=1))

        self.proj = nn.Sequential(
            nn.Linear(n_fields, out_dim), nn.SiLU(), nn.Linear(out_dim, out_dim)
        )
        self.node_id = nn.Embedding(max_nodes, out_dim)
        Conv = {"gat": GATConv, "sage": SAGEConv}[conv]
        self.convs = nn.ModuleList([
            (Conv(out_dim, out_dim // heads, heads=heads) if conv == "gat"
             else Conv(out_dim, out_dim))
            for _ in range(layers)
        ])
        self.lns = nn.ModuleList([nn.LayerNorm(out_dim) for _ in range(layers)])
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        B, N, _ = obs.shape
        idx = torch.arange(min(N, self.max_nodes), device=obs.device)
        ident = self.node_id(idx)
        if N > self.max_nodes:
            ident = torch.cat(
                [ident, ident.new_zeros(N - self.max_nodes, self.out_dim)], 0)
        x = self.proj(obs) + ident.unsqueeze(0)                  # [B, N, D]

        # PyG wants one big disconnected graph, not a batch dimension: flatten to
        # [B*N, D] and offset each sample's edges by b*N so no message ever
        # crosses between samples in the batch.
        e = self.edge_index
        if int(e.max()) >= N:
            raise ValueError(
                f"edge_index references node {int(e.max())} but the observation "
                f"has {N} nodes -- edges.json was built for a different network")
        off = (torch.arange(B, device=obs.device) * N).repeat_interleave(e.shape[1])
        big = e.repeat(1, B) + off.unsqueeze(0)
        h = x.reshape(B * N, self.out_dim)
        for conv, ln in zip(self.convs, self.lns):
            h = ln(h + F.silu(conv(h, big)))                     # residual
        return self.norm(h.view(B, N, self.out_dim))


class CachedTokenEncoder(ObsEncoder):
    """Projection over PRECOMPUTED frozen-backbone TOKEN embeddings.

    Used for the text arm (MiniLM per-token states) and the frozen-frame arm
    (DINOv2 patch tokens). The backbone ran offline, so training touches only a
    LayerNorm + MLP and the frozen weights cannot accidentally be fine-tuned.

    Caching PER TOKEN rather than per sequence is deliberate: a pooled sentence
    embedding would collapse the host list back into one vector.
    """

    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.out_dim = out_dim
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim), nn.Linear(in_dim, out_dim), nn.SiLU(),
            nn.Linear(out_dim, out_dim), nn.LayerNorm(out_dim),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        if obs.dim() == 2:                      # [B, D] -> a single token
            obs = obs.unsqueeze(1)
        return self.net(obs)


class ConvPatchEncoder(ObsEncoder):
    """`uint8 [B, 3, H, W]` -> `[B, P, D]` patch tokens. THE FROM-SCRATCH CONTROL.

    Our frames are synthetic low-entropy diagrams -- a few coloured discs on
    black -- which is far outside DINOv2's natural-image distribution, and the
    signal is one bright node among thirty. A frozen photographic backbone may
    pool exactly that away. If this small CNN beats it, the pretrained prior is
    unhelpful here and the report should say so rather than assume otherwise.

    Spatial positions are kept as tokens (never globally pooled), so *where* the
    bright disc sits survives into the fusion stage.
    """

    def __init__(self, out_dim: int, width: int = 32, in_ch: int = 3,
                 max_patches: int = 1024) -> None:
        super().__init__()
        self.out_dim = out_dim
        c = width
        self.body = nn.Sequential(
            nn.Conv2d(in_ch, c, 4, 2, 1), nn.SiLU(),
            nn.Conv2d(c, 2 * c, 4, 2, 1), nn.SiLU(),
            nn.Conv2d(2 * c, 4 * c, 4, 2, 1), nn.SiLU(),
            nn.Conv2d(4 * c, out_dim, 4, 2, 1),
        )
        self.pos = nn.Embedding(max_patches, out_dim)
        self.norm = nn.LayerNorm(out_dim)
        self.max_patches = max_patches

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        x = obs.float()
        if x.max() > 1.5:                       # accept uint8 or pre-scaled
            x = x / 255.0
        h = self.body(x)                                    # [B, D, h', w']
        h = h.flatten(2).transpose(1, 2)                    # [B, P, D]
        p = torch.arange(min(h.shape[1], self.max_patches), device=h.device)
        pos = self.pos(p)
        if h.shape[1] > self.max_patches:
            pos = torch.cat([pos, pos.new_zeros(h.shape[1] - self.max_patches, self.out_dim)], 0)
        return self.norm(h + pos.unsqueeze(0))


# --------------------------------------------------------------------------- #
class AttentionPool(nn.Module):
    """`[B, L, D]` -> `[B, D]` by a learned query. NEVER mean/max.

    The RSSM wants a vector. Attention can put all its mass on the single lit
    node; an average cannot. This is the only place a sequence becomes a vector.
    """

    def __init__(self, dim: int, n_head: int = 8, n_queries: int = 1) -> None:
        super().__init__()
        self.q = nn.Parameter(torch.randn(1, n_queries, dim) * 0.02)
        self.attn = CrossBlock(dim, n_head=n_head)
        self.n_queries = n_queries

    def forward(self, tokens: torch.Tensor,
                key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        B = tokens.shape[0]
        q = self.q.expand(B, -1, -1)
        out = self.attn(q, tokens, key_padding_mask=key_padding_mask)
        return out.flatten(1) if self.n_queries > 1 else out.squeeze(1)


class CrossModalFusion(nn.Module):
    """Fuse modality streams with self- then cross-attention, then pool.

    Each stream refines itself, then queries the concatenation of the OTHER
    streams, so a text token can attend to the frame region it describes. Motus
    fuses its experts by joint attention for the same reason: concatenating
    per-modality summaries throws away the correspondence between them.

    With a single modality this degenerates to self-attention + pooling, which is
    exactly what the vector-only arm should do.
    """

    def __init__(self, dim: int, n_streams: int, depth: int = 2, n_head: int = 8,
                 n_queries: int = 1) -> None:
        super().__init__()
        self.stream_id = nn.Embedding(max(n_streams, 1), dim)
        self.self_blocks = nn.ModuleList(
            [nn.ModuleList([Block(dim, n_head=n_head) for _ in range(depth)])
             for _ in range(n_streams)]
        )
        # Only allocated for genuine multi-modal fusion. With one stream there
        # is nothing to cross-attend TO, and unused parameters never receive a
        # gradient -- which shows up as a confusing "N/M params have grads" and
        # wastes optimiser state.
        self.cross_blocks = nn.ModuleList(
            [CrossBlock(dim, n_head=n_head) for _ in range(n_streams)]
        ) if n_streams > 1 else nn.ModuleList()
        # n_queries > 1 is the K-token latent (worldmodel.latent_tokens): K
        # learned queries, output [B, K*dim], each token later gets its own
        # categoricals. 1 keeps the single vector every earlier run used.
        self.pool = AttentionPool(dim, n_head=n_head, n_queries=n_queries)
        self.n_streams = n_streams

    def forward(self, streams: list[torch.Tensor]) -> torch.Tensor:
        if len(streams) != self.n_streams:
            raise ValueError(f"expected {self.n_streams} streams, got {len(streams)}")
        tagged = [
            s + self.stream_id.weight[i].view(1, 1, -1) for i, s in enumerate(streams)
        ]
        refined = []
        for i, s in enumerate(tagged):
            for blk in self.self_blocks[i]:
                s = blk(s)
            refined.append(s)
        if self.n_streams == 1:
            return self.pool(refined[0])
        fused = []
        for i, s in enumerate(refined):
            context = torch.cat([r for j, r in enumerate(refined) if j != i], dim=1)
            fused.append(self.cross_blocks[i](s, context))
        return self.pool(torch.cat(fused, dim=1))


# --------------------------------------------------------------------------- #
def build_encoder(kind: str, out_dim: int, **kw) -> ObsEncoder:
    """The ONLY construction path -- config decides the arm, not model code."""
    if kind == "vector":
        return NodeTokenEncoder(n_fields=kw["n_fields"], out_dim=out_dim)
    if kind == "graph":
        # Same [N, F] input as `vector`; the difference is message passing over
        # the host graph. edge_index comes from entrypoints/edges.py and is
        # threaded through build.py -- it is DATA, not a hyperparameter.
        ei = kw.get("edge_index")
        if ei is None:
            raise ValueError(
                "the graph arm needs edge_index; run "
                "`bash scripts/modality.sh edges` and pass it through build_worldmodel")
        return GraphNodeEncoder(n_fields=kw["n_fields"], out_dim=out_dim,
                                edge_index=ei, layers=kw.get("gnn_layers", 2),
                                heads=kw.get("gnn_heads", 4),
                                conv=kw.get("gnn_conv", "gat"))
    if kind == "vlm":
        # LIVE, not cached. Caching forced pooling each host line to one vector,
        # which throws away the token structure Motus's und_expert consumes.
        from models.vlm_encoder import VLMEncoder
        return VLMEncoder(model_id=kw["model_id"], out_dim=out_dim,
                          dtype=kw.get("dtype", "bfloat16"),
                          max_len=kw.get("max_len", 512),
                          device_map=kw.get("device_map"),
                          chunk=kw.get("chunk", 32))
    if kind in ("text", "frame_frozen"):
        return CachedTokenEncoder(in_dim=kw.get("in_dim", 384), out_dim=out_dim)
    if kind == "frame_conv":
        return ConvPatchEncoder(out_dim=out_dim, in_ch=kw.get("in_ch", 3))
    if kind == "graph":
        # Message passing over the simulator's REAL topology. Lazily imported,
        # like the `vlm` branch above, so nothing here is loaded unless a config
        # asks for it -- this branch is inert for every existing arm.
        from models.graph_encoder import GraphObsEncoder
        return GraphObsEncoder(n_fields=kw["n_fields"], out_dim=out_dim)
    raise ValueError(
        f"unknown encoder {kind!r}; expected vector | graph | text | vlm | "
        f"frame_frozen | frame_conv"
    )
