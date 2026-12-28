"""Red-visible node input for the GNN-PPO comparison arm."""
from __future__ import annotations

import numpy as np
import torch

from red_world_model.data import RedFrame


def red_graph(frame: RedFrame) -> torch.Tensor:
    """Return one node per native host slot with seven values and known bits."""
    if (frame.values.shape != frame.known.shape or frame.values.ndim != 1
            or (frame.values.size - 1) % 7):
        raise ValueError('invalid native Red observation')
    slots = (frame.values.size - 1) // 7
    values = np.where(frame.known[:-1], frame.values[:-1], 0).reshape(slots, 7)
    known = frame.known[:-1].reshape(slots, 7)
    quadrant = np.full((slots, 1), frame.values[-1] if frame.known[-1] else 0,
                       dtype=np.float32)
    nodes = np.concatenate((values, known.astype(np.float32), quadrant), axis=1)
    return torch.from_numpy(nodes.copy())


def slot_edges(slots: int) -> torch.Tensor:
    """Fixed ring over observation slots, independent of simulator topology."""
    if slots < 2:
        raise ValueError('at least two slots required')
    source = torch.arange(slots)
    return torch.stack((source, (source + 1) % slots))
