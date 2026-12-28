"""Reconstruct CyberWheel's native Red mask from Red-visible host fields."""
from __future__ import annotations

import numpy as np
import torch

from red_world_model.data import RedFrame


def native_mask_from_frame(frame: RedFrame) -> np.ndarray:
    """Exact for the 15-host RedDiscreteActionSpace with six actions per host.

    Observation host slots and action host slots are appended in the same
    discovery order. The `on_host` bit supplies the two local actions.
    """
    if (frame.values.shape != frame.known.shape or
            (frame.values.size - 1) % 7 or len(frame.legal) < 7):
        raise ValueError('incompatible Red frame')
    hosts = (frame.values.size - 1) // 7
    if 6 * hosts > len(frame.legal) - 1:
        raise ValueError('action vocabulary cannot represent host slots')
    known = frame.known[:-1].reshape(hosts, 7)
    values = frame.values[:-1].reshape(hosts, 7)
    present = known[:, 3]
    current = present & (values[:, 4] > .5)
    result = np.zeros_like(frame.legal, dtype=np.bool_)
    blocks = np.concatenate((np.broadcast_to(present[:, None], (hosts, 4)),
                             np.broadcast_to(current[:, None], (hosts, 2))), axis=1)
    result[:6 * hosts] = blocks.reshape(-1)
    result[-1] = True
    return result


def semantic_mask_from_frame(frame: RedFrame) -> np.ndarray:
    """Remove actions that CyberWheel's Red validate_action would reject."""
    hosts = (frame.values.size - 1) // 7
    if 6 * hosts > len(frame.legal) - 1:
        raise ValueError('incompatible Red action vocabulary')
    values = frame.values[:-1].reshape(hosts, 7)
    known = frame.known[:-1].reshape(hosts, 7)
    present = known[:, 3]
    swept, scanned, discovered, on_host, escalated, impacted = (
        values[:, i] > .5 for i in range(1, 7))
    allowed = np.stack((~swept,
                        swept & ~scanned,
                        swept & scanned & ~discovered,
                        swept & scanned & discovered & ~on_host,
                        swept & scanned & discovered & on_host & ~escalated,
                        swept & scanned & discovered & on_host & escalated & ~impacted),
                       axis=-1)
    result = frame.legal.copy()
    result[:6 * hosts] &= (allowed & present[:, None]).reshape(-1)
    if not result.any():
        raise ValueError('semantic mask has no legal Red action')
    return result


def semantic_mask_torch(values: torch.Tensor, known: torch.Tensor,
                        native: torch.Tensor) -> torch.Tensor:
    """Batched semantic mask; leading dimensions of all inputs must match."""
    if values.shape != known.shape or values.shape[:-1] != native.shape[:-1]:
        raise ValueError('incompatible Red mask tensors')
    if (values.shape[-1] - 1) % 7:
        raise ValueError('invalid Red observation dimension')
    hosts = (values.shape[-1] - 1) // 7
    if 6 * hosts > native.shape[-1] - 1:
        raise ValueError('incompatible Red action dimension')
    host_values = values[..., :-1].reshape(*values.shape[:-1], hosts, 7)
    host_known = known[..., :-1].reshape(*known.shape[:-1], hosts, 7)
    present = host_known[..., 3].bool()
    swept, scanned, discovered, on_host, escalated, impacted = (
        host_values[..., i] > .5 for i in range(1, 7))
    allowed = torch.stack((~swept,
                           swept & ~scanned,
                           swept & scanned & ~discovered,
                           swept & scanned & discovered & ~on_host,
                           swept & scanned & discovered & on_host & ~escalated,
                           swept & scanned & discovered & on_host & escalated & ~impacted),
                          dim=-1)
    result = native.bool().clone()
    result[..., :6 * hosts] &= (allowed & present.unsqueeze(-1)).reshape(
        *native.shape[:-1], 6 * hosts)
    return result
