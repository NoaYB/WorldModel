"""`torch.utils.data` layer for BPTT windows. RUNS ONLY IN .venvs/modeling.

Kept separate from `data/encoding.py` and `data/sequences.py`, which are
deliberately torch-free so the cyberwheel venv and the numpy-only baselines can
import them (CLAUDE.md boundary). This module is the only one that imports torch.

Windows are materialised as arrays ONCE per episode and sliced per item, rather
than re-adapting the episode on every `__getitem__` -- adapting is the expensive
part and the arrays are small (a 50-step, 30-node episode is well under a MB).
"""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from data.sequences import Window, episode_arrays
from obs.ir import Episode

__all__ = ["WindowDataset", "collate_windows"]

_KEYS = ("vector", "bits", "bits_prev", "action", "reward", "cont",
         "events", "n_decoys")


class WindowDataset(Dataset):
    """One item = one contiguous window of one episode.

    Optional `frames` supplies `[T, H, W, 3]` uint8 per episode for the image
    arm; omitted, the dataset is vector-only and never touches pixels.
    """

    def __init__(
        self,
        episodes: Mapping[str, Episode],
        windows: Sequence[Window],
        action_vocab: Sequence[str],
        frames: Mapping[str, np.ndarray] | None = None,
    ) -> None:
        self.windows = list(windows)
        self.frames = frames or {}
        self.arrays = {
            ep_id: episode_arrays(ep, action_vocab) for ep_id, ep in episodes.items()
        }
        self.action_vocab = tuple(action_vocab)
        missing = [w.episode_id for w in self.windows if w.episode_id not in self.arrays]
        if missing:
            raise KeyError(f"windows reference unknown episodes: {sorted(set(missing))[:5]}")

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        w = self.windows[i]
        a = self.arrays[w.episode_id]
        item = {k: torch.from_numpy(np.ascontiguousarray(a[k][w.start:w.end])) for k in _KEYS}
        f = self.frames.get(w.episode_id)
        if f is not None:
            # [T, H, W, 3] -> [T, 3, H, W]; kept uint8 until the encoder scales it
            item["frame"] = torch.from_numpy(
                np.ascontiguousarray(f[w.start:w.end])
            ).permute(0, 3, 1, 2)
        return item


def collate_windows(items: list[dict], tokenizer=None) -> dict[str, torch.Tensor]:
    """Pad ragged windows to the batch's longest.

    Short episodes are real -- the DFS runs terminate at ~5 steps when the target
    pool empties -- and they are disproportionately rich in changed transitions,
    so they are padded rather than dropped. `cont` is zero on padded steps, which
    is what stops the actor from accruing imagined reward past the end of an
    episode that never got there.
    """
    T = max(x["action"].shape[0] for x in items)
    out: dict[str, torch.Tensor] = {}

    # The VLM arm carries raw text. Tokenize the whole [B, T] block in ONE call
    # so every sequence shares a length, then fold it to [B, T, 2, L] (ids+mask).
    # Padded steps get an empty string; `valid` masks them downstream.
    texts = None
    if "vlm_text" in items[0]:
        texts = []
        for x in items:
            tt = list(x.pop("vlm_text"))
            texts.append(tt + [""] * (T - len(tt)))
    # EXPLICIT validity mask. Without it, padded steps are indistinguishable
    # from real ones and get trained and scored as truth -- and with the DFS
    # runs terminating at ~5 steps, most windows in a mixed batch are mostly
    # padding. `cont` cannot serve as this mask: it is legitimately 0 on the
    # final REAL step of an episode.
    out["valid"] = torch.stack([
        torch.cat([torch.ones(x["action"].shape[0]),
                   torch.zeros(T - x["action"].shape[0])]) for x in items
    ])
    if texts is not None and tokenizer is not None:
        flat = [t for row in texts for t in row]
        enc = tokenizer(flat, return_tensors="pt", padding=True,
                        truncation=True, max_length=getattr(tokenizer, "_wm_max_len", 512))
        ids = enc["input_ids"].view(len(texts), T, -1)
        msk = enc["attention_mask"].view(len(texts), T, -1)
        out["vlm"] = torch.stack([ids, msk], dim=2)          # [B, T, 2, L]

    for k in items[0]:
        if k == "vlm_text":
            continue
        vals = []
        for x in items:
            v = x[k]
            if v.shape[0] < T:
                pad = torch.zeros(T - v.shape[0], *v.shape[1:], dtype=v.dtype)
                v = torch.cat([v, pad], dim=0)
            vals.append(v)
        out[k] = torch.stack(vals)
    return out
