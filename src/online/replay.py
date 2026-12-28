"""Growing replay buffer. RUNS ONLY IN .venvs/modeling.

MIRRORS `entrypoints/render_frames.py`, which cannot sit in a loop: it re-adapts
every episode under `trajectories/` on each call (1.5 GB of JSONL, 5,795
episodes) and rewrites `arrays.npz` wholesale -- npz has no append mode, and
`--runs new_run` overwrites the file with only that run.

This keeps episode arrays in memory, appends in O(1), and samples BPTT windows
the way `data/window_dataset.collate_windows` already expects, so the batch a
`WorldModel.loss` sees here is indistinguishable from the offline one.

THE VOCABULARY IS FROZEN -- this is the part that silently corrupts a run.
    `data/sequences.build_action_vocab` returns `tuple(sorted(keys))` over the
    union of whatever it is handed. Append an episode containing an action id
    never seen before and EVERY INDEX SHIFTS, invalidating the world model's
    action embedding and the actor's output head -- with no error, just quietly
    wrong training. So the vocab is read once from meta.json and `append`
    RAISES on an unseen key rather than extending it.

TWO POOLS, NOT ONE FIFO QUEUE -- this replaced a bug, not a preference.
    The buffer used to be a single list evicted front-first once it passed
    `capacity`. Two things made that meaningless:

      1. `from_npz` wrote straight into the dicts and BYPASSED the eviction
         path, so `capacity` was not applied while seeding at all.
      2. The first online append therefore pushed the length from ~5,795 to
         5,796 and the `while` loop dropped 5,796 - capacity episodes IN ONE GO,
         front-first. Insertion order for seeded episodes is `meta["episodes"]`,
         which `render_frames.py:129` writes as `sorted(...)` -- so eviction was
         ALPHABETICAL. Every DFS, BFS, exfil and brute-force episode was deleted
         at iteration 0 and the buffer kept the tail of `p1_sd_perfect_random`.

    A `--capacity 500` result produced that way says nothing about capacity. So
    `capacity` now bounds ONLY the online pool, the seeded pool is never evicted,
    and every batch is a fixed MIX of the two (`mix` = the online fraction).
    That is the DreamerV3-ish behaviour the flag was reaching for: recent
    on-policy data is over-represented relative to its share of the buffer,
    without the pretraining distribution being deleted.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import torch

from data.sequences import Window, action_key, episode_arrays
from data.window_dataset import collate_windows

log = logging.getLogger(__name__)

__all__ = ["ReplayBuffer"]

# The arrays a batch carries. `taken_action` is deliberately excluded: it is the
# unshifted a_t, useful for scoring what blue did, never a model input.
KEYS = ("vector", "bits", "bits_prev", "action", "reward", "cont")
# OPTIONAL per-step arrays: name -> trailing shape. Filled with zeros when an
# episode lacks them, so the frozen `phase1/arrays.npz` (written before they
# existed) still seeds a buffer without a re-render, and an old JSONL episode
# still appends. Zero is the correct "no event / no decoy" value.
OPTIONAL: dict[str, tuple[int, ...]] = {"events": (2,), "n_decoys": ()}
ALL_KEYS = KEYS + tuple(OPTIONAL)


def _fill_optional(arrays: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    T = len(arrays["action"])
    out = dict(arrays)
    for k, shape in OPTIONAL.items():
        if k not in out:
            out[k] = np.zeros((T, *shape), np.float32)
    return out


class ReplayBuffer:
    """`{episode_id: {key: array}}` over two pools, with append and sampling."""

    def __init__(self, vocab: Sequence[str], capacity: int | None = None,
                 mix: float = 0.5) -> None:
        self.vocab = list(vocab)
        self.capacity = capacity          # bounds the ONLINE pool only
        if not 0.0 <= mix <= 1.0:
            raise ValueError(f"mix must be in [0, 1], got {mix}")
        self.mix = mix                    # online share of each batch
        self.arrays: dict[str, dict[str, np.ndarray]] = {}
        # SEMANTIC CHANNELS, stored beside the arrays rather than inside KEYS.
        #
        # KEYS is the numeric contract and every entry must exist for every
        # episode; text and frames are optional and arm-dependent, so forcing
        # them into KEYS would break the vector-only arms. Without these two
        # dicts the online loop trains `TextHead` and `FrameHead` on nothing --
        # `WorldModel.loss` skips a head whose `target_key` is absent, so the
        # text/frame arms would silently collapse into the state-only arm and
        # RQ2 would be unanswerable. That is exactly what happened for every
        # `adapt` run before this experiment.
        self.texts: dict[str, list[str]] = {}
        self.frames: dict[str, np.ndarray] = {}
        # Set by the driver from the model's own tokenizer, so online batches
        # are tokenized identically to offline ones.
        self.tokenizer = None
        self._seed_order: list[str] = []      # pretraining data, never evicted
        self._online_order: list[str] = []    # collected here, FIFO by AGE
        self.n_appended = 0                   # episodes added ONLINE
        self._wcache: dict[tuple[int, str], list[Window]] = {}

    # -- construction ------------------------------------------------------ #
    @classmethod
    def from_npz(cls, data_dir: Path, capacity: int | None = None,
                 mix: float = 0.5,
                 episodes: Iterable[str] | None = None) -> "ReplayBuffer":
        """Seed from the offline dataset the world model was fit on.

        `episodes` restricts the seed pool to a whitelist. THIS IS LOAD-BEARING
        for the zero-shot sweep: by default meta.json lists every episode on
        disk, so seeding a run whose world model never saw BFSServerDowntime
        would put BFSServerDowntime straight into the buffer and quietly turn a
        zero-shot experiment into a seen-data one. The driver passes the same
        family/budget filter the world model was trained under.
        """
        d = Path(data_dir) / "phase1"
        meta = json.loads((d / "meta.json").read_text())
        buf = cls(meta["action_vocab"], capacity=capacity, mix=mix)
        keep = None if episodes is None else set(episodes)
        z = np.load(d / "arrays.npz")
        skipped = 0
        for e in meta["episodes"]:
            if keep is not None and e not in keep:
                skipped += 1
                continue
            buf.arrays[e] = _fill_optional(
                {k: z[f"{e}|{k}"] for k in ALL_KEYS if f"{e}|{k}" in z})
            buf._seed_order.append(e)
        buf._wcache.clear()
        log.info("seeded %d episodes, %d transitions, %d actions%s",
                 len(buf), buf.n_transitions, len(buf.vocab),
                 f" ({skipped} filtered out)" if skipped else "")
        if keep is not None:
            missing = keep - set(buf._seed_order)
            if missing:
                log.warning("%d requested episodes are not in meta.json, e.g. %s",
                            len(missing), sorted(missing)[:3])
        return buf

    # -- growth ------------------------------------------------------------ #
    def append_episode(self, episode_id: str, ep) -> None:
        """Add one adapted `obs.ir.Episode`, encoded with the FROZEN vocab."""
        unseen = {action_key(o.action) for o in ep.observations if o.action.name}
        unseen -= set(self.vocab)
        if unseen:
            raise ValueError(
                f"episode {episode_id!r} contains action keys absent from the "
                f"frozen vocabulary: {sorted(unseen)}. Extending the vocabulary "
                f"would reindex every action and invalidate the model's action "
                f"embedding and the actor head -- retrain from scratch instead."
            )
        self.append_arrays(episode_id, episode_arrays(ep, self.vocab))

    def append_arrays(self, episode_id: str, arrays: dict[str, np.ndarray],
                      texts: list[str] | None = None,
                      frames: np.ndarray | None = None) -> None:
        if episode_id in self.arrays:
            raise KeyError(f"duplicate episode id {episode_id!r}")
        filled = _fill_optional(arrays)
        self.arrays[episode_id] = {k: filled[k] for k in ALL_KEYS}
        n = len(arrays["action"])
        if texts is not None:
            if len(texts) != n:
                raise ValueError(
                    f"{episode_id}: {len(texts)} texts for {n} steps -- the "
                    f"text channel must be keyed to the same timesteps as the "
                    f"arrays or the head reconstructs the wrong step")
            self.texts[episode_id] = list(texts)
        if frames is not None:
            if len(frames) != n:
                raise ValueError(
                    f"{episode_id}: {len(frames)} frames for {n} steps")
            self.frames[episode_id] = np.asarray(frames)
        self._online_order.append(episode_id)
        self.n_appended += 1
        # Eviction touches the ONLINE pool only, oldest first. The seeded pool is
        # the pretraining distribution and deleting it is what made the previous
        # capacity runs uninterpretable.
        if self.capacity is not None:
            while len(self._online_order) > self.capacity:
                gone = self._online_order.pop(0)
                self.arrays.pop(gone, None)
                # Evict the side channels with the arrays. Leaving them would
                # leak frames (147 KB/step) for the life of the process.
                self.texts.pop(gone, None)
                self.frames.pop(gone, None)
        self._wcache.clear()

    # -- sampling ---------------------------------------------------------- #
    def _windows(self, seq_len: int, order: list[str]) -> list[Window]:
        out: list[Window] = []
        for e in order:
            T = len(self.arrays[e]["action"])
            if T <= seq_len:
                out.append(Window(e, 0, T))
            else:
                out += [Window(e, s, s + seq_len)
                        for s in range(0, T - seq_len + 1, seq_len)]
        return out

    def windows(self, seq_len: int, pool: str = "all") -> list[Window]:
        """Tile every episode in `pool` ('all' | 'seed' | 'online').

        Same rule as entrypoints/worldmodel.py: short episodes become one ragged
        window rather than being dropped -- the DFS runs end at ~5 steps and are
        disproportionately rich in changed cells.
        """
        key = (seq_len, pool)
        if key not in self._wcache:
            order = {"seed": self._seed_order, "online": self._online_order,
                     "all": self._seed_order + self._online_order}[pool]
            self._wcache[key] = self._windows(seq_len, order)
        return self._wcache[key]

    def sample(self, batch_size: int, seq_len: int,
               rng: np.random.Generator | None = None) -> dict[str, torch.Tensor]:
        """One collated batch, ready for `WorldModel.loss`.

        A FIXED FRACTION comes from each pool rather than uniformly from their
        union. Sampling uniformly would make on-policy data vanish -- one new
        episode against 5,795 seeded ones is 0.017% of the buffer, so the loop
        would collect and learn nothing from what it collected.
        """
        rng = rng or np.random.default_rng()
        seed_pool = self.windows(seq_len, "seed")
        online_pool = self.windows(seq_len, "online")
        if not seed_pool and not online_pool:
            raise RuntimeError("replay buffer is empty")

        n_online = int(round(batch_size * self.mix)) if online_pool else 0
        n_seed = batch_size - n_online
        if not seed_pool:                       # nothing pretrained: all online
            n_online, n_seed = batch_size, 0
        elif online_pool and n_online == 0:     # mix rounded away a live pool
            n_online, n_seed = 1, batch_size - 1

        items = []
        for pool, n in ((seed_pool, n_seed), (online_pool, n_online)):
            if not pool or n <= 0:
                continue
            for i in rng.integers(0, len(pool), size=min(n, batch_size)):
                w = pool[int(i)]
                a = self.arrays[w.episode_id]
                item = {k: torch.from_numpy(
                    np.ascontiguousarray(a[k][w.start:w.end])) for k in ALL_KEYS}
                # Slice the semantic channels the SAME way `ArrayWindowDataset`
                # does, so an online batch and an offline batch are
                # indistinguishable to `WorldModel.loss`.
                txt = self.texts.get(w.episode_id)
                if txt is not None:
                    item["vlm_text"] = txt[w.start:w.end]
                f = self.frames.get(w.episode_id)
                if f is not None:
                    item["frame"] = torch.from_numpy(
                        np.ascontiguousarray(f[w.start:w.end])
                    ).permute(0, 3, 1, 2)
                    # The genuine predecessor, clamped at the episode start --
                    # FrameHead's change-weighting needs it, and without it the
                    # frame loss is minimised by emitting the mean canvas
                    # (~97.5% of every frame is constant background).
                    prev = f[max(w.start - 1, 0): max(w.end - 1, w.start)]
                    if len(prev) < (w.end - w.start):
                        prev = np.concatenate([f[w.start: w.start + 1], prev])
                    item["frame_prev"] = torch.from_numpy(
                        np.ascontiguousarray(prev)).permute(0, 3, 1, 2)
                items.append(item)
        return collate_windows(items, tokenizer=self.tokenizer)

    # -- introspection ----------------------------------------------------- #
    def __len__(self) -> int:
        return len(self._seed_order) + len(self._online_order)

    @property
    def _order(self) -> list[str]:
        """Every episode, seeded first. Read-only view kept for callers that
        just want the id list; appending to it would not register an episode."""
        return self._seed_order + self._online_order

    @property
    def n_seeded(self) -> int:
        return len(self._seed_order)

    @property
    def n_online(self) -> int:
        return len(self._online_order)

    @property
    def n_transitions(self) -> int:
        return sum(len(a["action"]) for a in self.arrays.values())

    def runs(self) -> dict[str, int]:
        """run_id -> episode count, for asserting what is actually in here."""
        out: dict[str, int] = {}
        for e in self._order:
            out[e.split("/")[0]] = out.get(e.split("/")[0], 0) + 1
        return out

    def snapshot(self, path: Path) -> None:
        """Periodic crash-recovery dump. Disk is NOT the transport here."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path, **{f"{e}|{k}": v for e, a in self.arrays.items()
                     for k, v in a.items()})
        path.with_suffix(".json").write_text(json.dumps(
            {"action_vocab": self.vocab, "seeded": self._seed_order,
             "online": self._online_order, "n_appended": self.n_appended},
            indent=2))
