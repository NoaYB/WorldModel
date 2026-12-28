"""Attacker-visible vector encoding and episode-aligned Red replay (no Torch)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np
from sim.paired_roles import RoleView


@dataclass(frozen=True)
class RedFrame:
    values: np.ndarray
    known: np.ndarray
    legal: np.ndarray
    semantic_actions: bool = False

    @property
    def features(self):
        return np.concatenate((self.values, self.known.astype(np.float32)))

    @property
    def policy_legal(self):
        if not self.semantic_actions:
            return self.legal
        from red_world_model.legal import semantic_mask_from_frame
        return semantic_mask_from_frame(self)


def encode_red(view: RoleView, *, semantic_actions: bool = False) -> RedFrame:
    raw = np.asarray(view.observation)
    if raw.ndim != 1 or (raw.size - 1) % 7 or not np.isfinite(raw).all():
        raise ValueError('invalid native Red vector')
    hosts = raw[:-1].reshape(-1, 7)
    present = (hosts != -1).any(axis=1)
    if ((hosts[present] < 0).any() or
            not np.isin(hosts[present, 1:], (0, 1)).all()):
        raise ValueError('invalid Red host fields')
    if raw[-1] not in (-1, 1, 2, 3, 4):
        raise ValueError('invalid Red quadrant')
    known = np.zeros(raw.size, dtype=np.bool_)
    host_known = np.repeat(present[:, None], 7, axis=1)
    host_known[:, 0] &= hosts[:, 3] == 1  # type is unknown until discovered
    known[:-1] = host_known.reshape(-1)
    known[-1] = raw[-1] != -1
    values = np.where(known, raw, 0).astype(np.float32)
    legal = np.asarray(view.legal_action_mask, dtype=np.bool_).copy()
    if legal.ndim != 1 or not legal.any():
        raise ValueError('empty Red legal mask')
    for array in (values, known, legal):
        array.setflags(write=False)
    return RedFrame(values, known, legal, semantic_actions)


@dataclass(frozen=True)
class RedTransition:
    before: RedFrame
    action: int
    reward: float
    after: RedFrame
    terminated: bool
    truncated: bool

    def __post_init__(self):
        if not 0 <= self.action < len(self.before.legal) or not self.before.legal[self.action]:
            raise ValueError('illegal recorded Red action')
        if not np.isfinite(self.reward):
            raise ValueError('non-finite Red reward')
        if self.before.values.shape != self.after.values.shape or self.before.legal.shape != self.after.legal.shape:
            raise ValueError('Red schema changed during transition')


def episode_arrays(transitions: list[RedTransition]) -> dict[str, np.ndarray]:
    if not transitions:
        raise ValueError('empty Red episode')
    for prev, nxt in zip(transitions, transitions[1:]):
        if prev.terminated or prev.truncated:
            raise ValueError('transition crosses episode boundary')
        for name in ('values', 'known', 'legal'):
            if not np.array_equal(getattr(prev.after, name), getattr(nxt.before, name)):
                raise ValueError('misaligned Red transitions')
    frames = [transitions[0].before] + [t.after for t in transitions]
    size, actions = len(frames), len(frames[0].legal)
    previous_action = np.zeros((size, actions), np.float32)
    for i, transition in enumerate(transitions, 1):
        previous_action[i, transition.action] = 1
    terminated = np.array([False] + [t.terminated for t in transitions], np.bool_)
    truncated = np.array([False] + [t.truncated for t in transitions], np.bool_)
    return {
        'values': np.stack([f.values for f in frames]),
        'known': np.stack([f.known for f in frames]),
        'mask': np.stack([f.legal for f in frames]),
        'action': previous_action,
        'reward': np.array([0.] + [t.reward for t in transitions], np.float32),
        'reward_valid': np.array([False] + [True] * len(transitions)),
        'terminated': terminated, 'truncated': truncated,
        'cont': (~terminated).astype(np.float32),
        'valid': np.ones(size, np.bool_),
    }


class RedReplay:
    """Whole-episode samples retain reset context and never cross episodes."""
    def __init__(self, capacity: int = 32):
        if capacity < 1:
            raise ValueError('positive capacity required')
        self.capacity = capacity
        self.episodes: list[dict[str, np.ndarray]] = []

    def add(self, transitions: list[RedTransition]):
        self.episodes.append(episode_arrays(transitions))
        self.episodes = self.episodes[-self.capacity:]

    def sample(self, rng: np.random.Generator, batch_size: int = 2, *, indices=None):
        if not self.episodes or batch_size < 1:
            raise ValueError('nonempty replay and positive batch required')
        if indices is None:
            indices = rng.integers(len(self.episodes), size=batch_size)
        if len(indices) != batch_size or any(int(i) < 0 or int(i) >= len(self.episodes) for i in indices):
            raise ValueError('invalid replay indices')
        chosen = [self.episodes[int(i)] for i in indices]
        length = max(len(e['valid']) for e in chosen)
        return {key: np.stack([np.pad(e[key], [(0, length - len(e[key]))] +
                        [(0, 0)] * (e[key].ndim - 1)) for e in chosen])
                for key in chosen[0]}

    def save(self, path: Path):
        with Path(path).open('xb') as stream:  # never overwrite an existing run
            np.savez_compressed(stream, count=np.array(len(self.episodes)),
                **{f'{i}__{k}': v for i, e in enumerate(self.episodes) for k, v in e.items()})

    @classmethod
    def load(cls, path: Path):
        replay = cls()
        with np.load(path, allow_pickle=False) as saved:
            count = int(saved['count'])
            replay.capacity = max(count, replay.capacity)
            replay.episodes = [{k.split('__', 1)[1]: saved[k].copy()
                                for k in saved.files if k.startswith(f'{i}__')}
                               for i in range(count)]
        return replay
