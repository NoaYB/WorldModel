"""IR -> `uint8 [H, W, 3]`. The image modality.

RASTERISED WITH NUMPY, NOT MATPLOTLIB. Three reasons, all of which bit us before:

  * NO ANTIALIASING. Matplotlib blends edge pixels, so a node's colour is only
    approximately recoverable and `decode(render(s)) == s` fails. Here every
    pixel is written from a fixed palette, so the frame is EXACTLY invertible --
    that is what lets "predict the next frame" mean "predict the next
    observation", and what makes closure and rollout well-defined.
  * FIXED CANVAS. Phase-0 frames used `bbox_inches="tight"` and came out at four
    different pixel heights. Here H and W are arguments and nothing can change
    them, so a 15-host and a 46-host network produce identically shaped tensors
    and the model's input shape never depends on topology.
  * SPEED. ~100k frames through matplotlib is hours; this is array writes.

STATE IS ENCODED IN COLOUR, SHAPE IS REDUNDANT.
    Four observable bits per node -- AVAILABILITY, DEFENDER_ASSET, ACTIVITY,
    HISTORY -- index a 16-entry palette. Decoding samples the pixel at the node's
    centre and looks the colour up. Shape (circle for a host, square for a
    defender asset) duplicates one bit for human legibility only; the decoder
    never needs it, because a single pixel cannot report a shape.

LAYOUT IS A PURE FUNCTION OF `Topology`.
    It depends on the node list and zones -- both fixed before the episode starts
    -- and on nothing in the observation. Decoys already live in reserved slots
    assigned causally by the adapter, so there is no per-episode layout state
    here at all, and therefore no way to leak the future through geometry (L8/L9).

THIS FUNCTION TAKES NO TEXT ARGUMENT (L4). Captions rasterise the attacker's
action into model input. Visualization code labels axes AFTER rendering.
"""

from __future__ import annotations

from typing import Mapping

import numpy as np

from obs.ir import Observation, Role, Topology

__all__ = [
    "render",
    "decode",
    "layout",
    "PALETTE",
    "BACKGROUND",
    "DEFAULT_CANVAS",
]

DEFAULT_CANVAS = (192, 256)          # (H, W); fixed, never data-dependent
BACKGROUND = np.array([10, 10, 18], np.uint8)
EDGE_INTRA = np.array([38, 38, 52], np.uint8)
EDGE_BRIDGE = np.array([92, 70, 128], np.uint8)

# (availability, defender_asset, activity, history) -> colour.
# Chosen to be pairwise distinct AND perceptually sensible: greys for quiet,
# amber for previously-alerted, bright yellow for alerting now, blue-ish for
# defender assets. Distinctness is what makes decoding exact.
_STATES = [
    ((1, 0, 0, 0), (58, 58, 72)),      # host, quiet
    ((1, 0, 0, 1), (168, 106, 46)),    # host, alerted earlier
    ((1, 0, 1, 0), (255, 210, 30)),    # host, alerting now
    ((1, 0, 1, 1), (255, 138, 24)),    # host, alerting now + history
    ((1, 1, 0, 0), (62, 96, 148)),     # decoy, quiet
    ((1, 1, 0, 1), (120, 132, 190)),   # decoy, alerted earlier
    ((1, 1, 1, 0), (120, 230, 236)),   # decoy, alerting now  <- red hit a decoy
    ((1, 1, 1, 1), (86, 196, 208)),    # decoy, alerting now + history
]
PALETTE: dict[tuple[int, int, int, int], np.ndarray] = {
    k: np.array(v, np.uint8) for k, v in _STATES
}
_LOOKUP = {tuple(int(c) for c in v): k for k, v in PALETTE.items()}

_RADIUS = 5


# --------------------------------------------------------------------------- #
def layout(
    topology: Topology, canvas: tuple[int, int] = DEFAULT_CANVAS
) -> dict[str, tuple[int, int]]:
    """Node -> integer pixel centre. Deterministic, observation-independent.

    Zones become horizontal bands; nodes fill each band left to right, wrapping
    onto extra rows if a zone is wide. Every node gets a distinct cell, so no two
    nodes ever share a centre pixel (which would break decoding).
    """
    H, W = canvas
    zones = topology.zone_order or tuple(sorted(set(topology.zones.values())))
    by_zone: dict[str, list[str]] = {z: [] for z in zones}
    for n in topology.nodes:
        by_zone[topology.zones[n]].append(n)

    band_h = H // max(1, len(zones))
    pos: dict[str, tuple[int, int]] = {}
    for bi, z in enumerate(zones):
        members = by_zone[z]
        if not members:
            continue
        per_row = max(1, min(len(members), (W - 2 * _RADIUS) // (2 * _RADIUS + 4)))
        rows = int(np.ceil(len(members) / per_row))
        row_h = max(2 * _RADIUS + 2, band_h // max(1, rows))
        for k, node in enumerate(members):
            r, c = divmod(k, per_row)
            cx = int((c + 0.5) * (W / per_row))
            cy = int(bi * band_h + (r + 0.5) * row_h)
            pos[node] = (min(max(cx, _RADIUS), W - _RADIUS - 1),
                         min(max(cy, _RADIUS), H - _RADIUS - 1))
    return pos


def _line(img: np.ndarray, a: tuple[int, int], b: tuple[int, int], colour: np.ndarray) -> None:
    """Integer Bresenham-ish line. Edges are drawn UNDER nodes and never touch a
    node centre, so they cannot corrupt the decodable pixel."""
    (x0, y0), (x1, y1) = a, b
    n = max(abs(x1 - x0), abs(y1 - y0))
    if n == 0:
        return
    xs = np.linspace(x0, x1, n + 1).astype(int)
    ys = np.linspace(y0, y1, n + 1).astype(int)
    img[ys, xs] = colour


def _disc(img: np.ndarray, c: tuple[int, int], r: int, colour: np.ndarray, square: bool) -> None:
    cx, cy = c
    H, W, _ = img.shape
    y0, y1 = max(0, cy - r), min(H, cy + r + 1)
    x0, x1 = max(0, cx - r), min(W, cx + r + 1)
    if square:
        img[y0:y1, x0:x1] = colour
        return
    yy, xx = np.ogrid[y0:y1, x0:x1]
    img[y0:y1, x0:x1][(yy - cy) ** 2 + (xx - cx) ** 2 <= r * r] = colour


def render(
    obs: Observation,
    canvas: tuple[int, int] = DEFAULT_CANVAS,
    *,
    positions: Mapping[str, tuple[int, int]] | None = None,
    draw_edges: bool = True,
) -> np.ndarray:
    """One observation -> `uint8 [H, W, 3]`.

    Deliberately has no `title`/`text`/`label` parameter: a caption would put
    the attacker's action into the model's input pixels.
    """
    H, W = canvas
    img = np.empty((H, W, 3), np.uint8)
    img[:] = BACKGROUND
    topo = obs.topology
    pos = dict(positions) if positions is not None else layout(topo, canvas)

    if draw_edges:
        for i, j, _w in topo.edges:
            a, b = topo.nodes[i], topo.nodes[j]
            if a not in pos or b not in pos:
                continue
            same = topo.zones[a] == topo.zones[b]
            _line(img, pos[a], pos[b], EDGE_INTRA if same else EDGE_BRIDGE)

    avail = obs.by_role(Role.AVAILABILITY)
    asset = obs.by_role(Role.DEFENDER_ASSET)
    act = obs.by_role(Role.ACTIVITY)
    hist = obs.by_role(Role.HISTORY)

    for i, node in enumerate(topo.nodes):
        if avail[i] <= 0 or node not in pos:
            continue                       # absent nodes are simply not drawn
        key = (1, int(asset[i] > 0), int(act[i] > 0), int(hist[i] > 0))
        _disc(img, pos[node], _RADIUS, PALETTE[key], square=bool(asset[i] > 0))
    return img


def decode(
    frame: np.ndarray,
    topology: Topology,
    canvas: tuple[int, int] | None = None,
    *,
    positions: Mapping[str, tuple[int, int]] | None = None,
) -> np.ndarray:
    """Inverse of `render`: `[H,W,3]` -> `[n_nodes, 4]` bits.

    Columns are (availability, defender_asset, activity, history) -- the same
    order as the palette key. This is what gate G1 checks, and what makes a
    predicted frame scoreable as a predicted observation.
    """
    canvas = canvas or (frame.shape[0], frame.shape[1])
    pos = dict(positions) if positions is not None else layout(topology, canvas)
    out = np.zeros((topology.n_nodes, 4), np.float32)
    for i, node in enumerate(topology.nodes):
        if node not in pos:
            continue
        cx, cy = pos[node]
        key = _LOOKUP.get(tuple(int(c) for c in frame[cy, cx]))
        if key is not None:                # background/edge -> node absent
            out[i] = key
    return out


def observable_bits(obs: Observation) -> np.ndarray:
    """The same `[n_nodes, 4]` bits, straight from the IR -- the decode target."""
    return np.stack(
        [
            obs.by_role(Role.AVAILABILITY) > 0,
            obs.by_role(Role.DEFENDER_ASSET) > 0,
            obs.by_role(Role.ACTIVITY) > 0,
            obs.by_role(Role.HISTORY) > 0,
        ],
        axis=1,
    ).astype(np.float32)
