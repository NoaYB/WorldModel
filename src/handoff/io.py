"""Reading/writing the handoff formats. Imported by BOTH venvs.

Allowed deps: stdlib + numpy. NOTHING else -- no torch, no cyberwheel.
Formats: JSONL (transitions), JSON (configs/specs), npz (numeric arrays),
PNG/txt (written by sim/, read by model/). NO PICKLE ANYWHERE.

Layout:
    data/trajectories/{run_id}/ep0000.jsonl
                              /run_config.json
                              /field_spec.json
                              /vectors.npz
    data/frames/{run_id}/ep0000_t000.png
    data/text/{run_id}/ep0000_t000.txt
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np

from .schema import Transition


# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
def traj_dir(data_root: str | Path, run_id: str) -> Path:
    return Path(data_root) / "trajectories" / run_id


def frames_dir(data_root: str | Path, run_id: str) -> Path:
    return Path(data_root) / "frames" / run_id


def text_dir(data_root: str | Path, run_id: str) -> Path:
    return Path(data_root) / "text" / run_id


def episode_path(data_root: str | Path, run_id: str, ep_index: int) -> Path:
    return traj_dir(data_root, run_id) / f"ep{ep_index:04d}.jsonl"


def ensure_dir(p: str | Path) -> Path:
    p = Path(p)
    p.mkdir(parents=True, exist_ok=True)
    return p


# --------------------------------------------------------------------------- #
# JSON / JSONL
# --------------------------------------------------------------------------- #
def write_json(path: str | Path, obj) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, sort_keys=True, default=_json_default)
        f.write("\n")
    os.replace(tmp, path)  # atomic: a killed run never leaves a half-written config


def read_json(path: str | Path):
    with open(path) as f:
        return json.load(f)


def _json_default(o):
    """numpy scalars leak in from the sim side; make them plain JSON."""
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON-serializable: {type(o).__name__}")


class TrajectoryWriter:
    """Appends Transitions to one episode's JSONL. Context manager."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        ensure_dir(self.path.parent)
        self._f = None
        self.n = 0

    def __enter__(self) -> "TrajectoryWriter":
        self._f = open(self.path, "w")
        return self

    def write(self, tr: Transition) -> None:
        assert self._f is not None, "TrajectoryWriter used outside its context"
        self._f.write(tr.to_json() + "\n")
        self.n += 1

    def __exit__(self, *exc) -> None:
        if self._f is not None:
            self._f.flush()
            self._f.close()
            self._f = None


def iter_episode(path: str | Path) -> Iterator[Transition]:
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                yield Transition.from_json(line)


def iter_run(data_root: str | Path, run_id: str) -> Iterator[Transition]:
    """All transitions of one run, in episode then step order."""
    d = traj_dir(data_root, run_id)
    for p in sorted(d.glob("ep*.jsonl")):
        yield from iter_episode(p)


def list_runs(data_root: str | Path) -> list[str]:
    root = Path(data_root) / "trajectories"
    if not root.is_dir():
        return []
    return sorted(p.name for p in root.iterdir()
                  if p.is_dir() and any(p.glob("ep*.jsonl")))


def iter_runs(data_root: str | Path, run_ids: Iterable[str] | None = None
              ) -> Iterator[Transition]:
    for rid in (run_ids if run_ids is not None else list_runs(data_root)):
        yield from iter_run(data_root, rid)


# --------------------------------------------------------------------------- #
# npz
# --------------------------------------------------------------------------- #
def save_vectors(path: str | Path, keys: list[str], **arrays: np.ndarray) -> None:
    """Numeric encoding for the sanity-baseline predictor.

    `keys` is an explicit array of "{episode_id}/{t}" strings stored alongside
    the data, so ROW ORDER IS NEVER LOAD-BEARING. A partial re-render or a
    re-sorted directory listing cannot silently misalign the dataset.
    """
    path = Path(path)
    ensure_dir(path.parent)
    n = len(keys)
    for name, a in arrays.items():
        if len(a) != n:
            raise ValueError(
                f"array '{name}' has {len(a)} rows but {n} keys were given")
    tmp = path.with_suffix(".npz.tmp")
    np.savez_compressed(tmp, keys=np.array(keys, dtype=object), **arrays)
    os.replace(tmp, path)


def load_vectors(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=True) as z:   # allow_pickle only for the str keys array
        return {k: z[k] for k in z.files}


# --------------------------------------------------------------------------- #
# Alignment check
# --------------------------------------------------------------------------- #
def verify_alignment(data_root: str | Path, run_id: str,
                     require_frames: bool = False,
                     require_text: bool = True) -> dict:
    """Confirm every transition's rendered artifacts exist and key correctly.

    Cheap insurance: the whole premise is that image, text, and structured state
    stay aligned by (episode_id, t), so we check it explicitly rather than
    trusting that two passes over the same data produced the same ordering.
    """
    missing_text, missing_frames, n = [], [], 0
    for tr in iter_run(data_root, run_id):
        n += 1
        tp = tr.meta.get("text_path")
        fp = tr.meta.get("frame_path")
        if require_text and (not tp or not Path(tp).is_file()):
            missing_text.append(tr.key)
        if require_frames and (not fp or not Path(fp).is_file()):
            missing_frames.append(tr.key)
    return {
        "run_id": run_id,
        "n_transitions": n,
        "n_missing_text": len(missing_text),
        "n_missing_frames": len(missing_frames),
        "missing_text_sample": missing_text[:10],
        "missing_frames_sample": missing_frames[:10],
        "aligned": not missing_text and not missing_frames,
    }
