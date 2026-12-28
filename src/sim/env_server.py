"""Cyberwheel environment server. RUNS ONLY IN .venvs/cyberwheel.

The MIRROR of `eval/policy_server.py`, pointing the other way.

    policy_server:  env drives  ->  asks the model for an action
    env_server:     model drives ->  asks the env to step

Both exist because the two stacks cannot share a process (cyberwheel pins torch
2.2.1; `models/blocks.py` needs nn.RMSNorm from 2.4). Which side drives depends
on which side owns the loop. In G5 the environment owns it, so `policy_eval`
spawns `policy_server`. In the DreamerV3-style concurrent loop the MODELLING side
owns the buffer, the optimisers and the GPU, so it drives and spawns this.

PROTOCOL -- one JSON object per line
    -> {"cmd":"hello"}                <- {"vocab":[...], "n_nodes":N, "env":{...}}
    -> {"cmd":"reset","seed":N}       <- {"vector":null, "mask":[...]}
    -> {"cmd":"step","action":j}      <- {"vector":[[..]], "reward":r,
                                          "done":b, "mask":[...], "info":{...}}
    -> {"cmd":"episode"}              <- {"arrays":{key:[...]}, "n":T}
    -> {"cmd":"bye"}                  (exits 0)

`episode` returns the COMPLETED episode already encoded by
`data.sequences.episode_arrays` -- run here, on this side, because the adapter
and the encoder live here and running them here is what guarantees the arrays
are byte-identical to what the offline pipeline produced. The driver appends
them straight into the replay buffer; it never re-derives bits from `vector`.

`action` is a VOCAB INDEX, not an env action id. This side owns the mapping and
the legal mask because only it can see `env.blue_action_mask`; the driver only
ever speaks in vocabulary terms. `vector` is the adapter's [N, 5] observable
field values -- the same array `data/sequences.episode_arrays` produces as the
"vector" modality, so the driver feeds the model exactly what training saw.

`reset` returns `vector: null` deliberately: at t=0 no transition has completed,
so the adapter has nothing to adapt, and the model should act from its initial
RSSM state -- which is what training saw too (action[0] is all-zero there).

OBSERVATION ALIGNMENT -- READ THIS BEFORE CHANGING `_current_vector`
    Training pairs vector[t] = s_t with action[t] = a_{t-1} (the shift in
    data/sequences.episode_arrays). So at env step t the model must be given
    s_t, the state the environment is in RIGHT NOW.

    The adapter reads `tr.state`, and a prefix of t completed transitions only
    covers s_0 .. s_{t-1} -- it does not contain s_t. s_t is available, but as
    `transitions[t-1].next_state`.

    `eval/policy_eval.py:WorldModelPolicy.observe` adapts the bare prefix and
    takes `observations[-1].values`, which is s_{t-1}: a ONE-STEP-STALE
    observation relative to what training paired. Since Cyberwheel's `alert_now`
    is already red's position lagged one step, that compounds to two steps on the
    most informative channel.

    This module appends a synthetic trailing Transition carrying the CURRENT
    state so the last adapted observation is s_t. The synthetic one is never
    stored -- it exists only to give the adapter a row to emit -- and the
    `_SlotBinder` still sees the full causal history, which is what keeps decoy
    slot assignment identical to training.

STDOUT IS PROTOCOL-ONLY. Logs go to stderr; one stray print deadlocks the driver.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import tempfile
from pathlib import Path

from handoff.schema import SCHEMA_VERSION, Transition
from obs.adapters.cyberwheel import CyberwheelAdapter
from sim.blue_policies import _legal, action_semantics
from sim.env_factory import RunConfig, build_env, env_summary
from sim.rollout import _action_record, _perfect_alert, load_sweep
from sim import state as state_mod

log = logging.getLogger("env_server")
REPO = Path(__file__).resolve().parents[2]


class EnvSession:
    """One Cyberwheel env plus the per-episode adapter state."""

    def __init__(self, cfg: RunConfig, vocab: list[str]) -> None:
        self.cfg = cfg
        self.vocab = list(vocab)
        self.env, self.network = build_env(cfg)
        self.adapter = CyberwheelAdapter(network_config=cfg.network_config,
                                         slots_per_zone=cfg.adapter_slots())
        self.summary = env_summary(self.env, self.network)
        self.n_nodes = self.adapter.topology.n_nodes
        self._episode = -1
        self._prefix: list[Transition] = []
        self._s_t: dict | None = None
        self._to_env: dict[int, int] = {}

    # -- vocab <-> env action ids ----------------------------------------- #
    def _build_action_map(self) -> None:
        """`<verb>#<id>` -> env action id, verified against the LIVE mask.

        Lifted from `policy_eval.WorldModelPolicy.reset`. The id layout is
        assigned in YAML declaration order, so a vocabulary trained on a
        different subnet count would silently map onto the wrong actions.
        """
        self._to_env = {}
        for j, key in enumerate(self.vocab):
            _verb, _, raw = key.partition("#")
            if raw.isdigit():
                self._to_env[j] = int(raw)
        legal = set(_legal(self.env.blue_action_mask))
        unknown = set(self._to_env.values()) - legal
        if unknown:
            raise RuntimeError(
                f"vocab maps to env action ids {sorted(unknown)} that are not "
                f"legal here (legal={sorted(legal)}); the vocabulary was built "
                f"on a network with a different subnet count"
            )
        sem = action_semantics(self.env)
        bad = [self.vocab[j] for j, i in self._to_env.items()
               if sem.get(i) and sem[i] != self.vocab[j].partition("#")[0]]
        if bad:
            raise RuntimeError(f"vocab verbs disagree with the live env: {bad}")

    # -- protocol --------------------------------------------------------- #
    def hello(self) -> dict:
        return {"vocab": self.vocab, "n_nodes": self.n_nodes,
                "env": {"run_id": self.cfg.run_id, "seed": self.cfg.seed,
                        "num_steps": self.cfg.num_steps,
                        "max_decoys": self.cfg.max_decoys,
                        "slots_per_zone": self.cfg.adapter_slots(),
                        "n_nodes": self.n_nodes, **self.summary}}

    def reset(self, seed: int | None = None) -> dict:
        self._episode += 1
        ep_seed = self.cfg.seed + self._episode if seed is None else int(seed)
        obs, _ = self.env.reset(seed=ep_seed)
        self._build_action_map()
        self._prefix = []
        self._s_t = state_mod.extract(self.env, obs["blue"])
        self._t = 0
        # No completed transition yet -> nothing for the adapter to emit. The
        # driver must feed vector=None and act from the RSSM's initial state.
        return {"vector": None, "mask": self._mask(), "seed": ep_seed}

    def _mask(self) -> list[bool]:
        """Legality in VOCAB space, not env space -- the driver never sees ids."""
        legal = set(_legal(self.env.blue_action_mask))
        return [self._to_env.get(j) in legal for j in range(len(self.vocab))]

    def _current_obs(self) -> tuple[list[list[float]], str | None]:
        """The adapter's [N, 5] for the state the env is in RIGHT NOW, and --
        when the arm asks for it -- the NL rendering of that same observation.

        See OBSERVATION ALIGNMENT in the module docstring: the synthetic
        trailing transition is what makes this s_t rather than s_{t-1}.

        THE TEXT MUST BE PER-STEP, not only at episode end. A vlm-modality arm
        encodes {vector, vlm} at every step during collection; feeding it vector
        alone would have the actor act on a latent built without the channel it
        was trained with -- and `WorldModel.encode` raises on the missing key
        rather than letting that pass silently.
        """
        synthetic = Transition(
            episode_id=f"online/ep{self._episode:04d}", t=self._t,
            state=self._s_t, action={"blue": {}, "red": {}},
            next_state=self._s_t, alerts=[], meta={},
        )
        ep = self.adapter.adapt(self._prefix + [synthetic])
        vec = ep.observations[-1].values.tolist()
        txt = None
        if getattr(self, "emit_text", False):
            from obs.render.text import render as render_text
            obs = ep.observations
            txt = render_text(obs[-1], obs[-2] if len(obs) > 1 else None)
        return vec, txt

    def _current_vector(self) -> list[list[float]]:
        return self._current_obs()[0]

    def episode_arrays(self) -> dict:
        return _episode_arrays_impl(self)

    def step(self, action_index: int) -> dict:
        j = int(action_index)
        if j not in self._to_env:
            return {"error": f"vocab index {j} has no env action"}
        a = self._to_env[j]
        mask = self.env.blue_action_mask
        if not mask[a]:
            return {"error": f"action {self.vocab[j]!r} (env id {a}) is illegal now"}

        try:
            obs, _r, done, _trunc, info = self.env.step({"blue": a})
        except (IndexError, KeyError) as e:
            # Red exhausted its target pool -- a terminal condition, not a bug.
            # rollout.py:145-164 documents it; the return so far is real.
            return {"vector": None, "reward": 0.0, "done": True,
                    "mask": self._mask(),
                    "info": {"exhausted": True, "reason": type(e).__name__}}

        s_next = state_mod.extract(self.env, obs["blue"])
        s_t, s_next = state_mod.align(self._s_t, s_next)
        self._prefix.append(Transition(
            episode_id=f"online/ep{self._episode:04d}", t=self._t,
            state=s_t, action=_action_record(info, a), next_state=s_next,
            alerts=_perfect_alert(self.env, s_next),
            meta={"blue_reward": float(info.get("blue_reward", 0.0)),
                  "schema_version": SCHEMA_VERSION},
        ))
        self._s_t = s_next
        self._t += 1

        deploy_failed = (str(info.get("blue_action", "")) == "deploy_decoy"
                         and not info.get("blue_action_success", True))
        vec, txt = self._current_obs()
        return {
            "vector": vec,
            **({"text": txt} if txt is not None else {}),
            "reward": float(info.get("blue_reward", 0.0)),
            "done": bool(done),
            "mask": self._mask(),
            "info": {"decoy_limit_exceeded": deploy_failed,
                     "n_decoys": float((s_next.get("globals") or {})
                                       .get("num_decoys_deployed", 0))},
        }


def _episode_arrays_impl(session) -> dict:
    """The completed episode, encoded exactly as the offline pipeline encodes it.

    `data.sequences` is torch-free on purpose (its docstring says so), which is
    what lets the ENCODER run on this side of the boundary rather than the
    driver re-deriving bits from `vector` and drifting from training.

    TEXT AND FRAMES ARE RENDERED HERE, not on the driver side, for one reason:
    this is where the IR `Episode` exists. The text renderer needs the alert
    `event.src` and the action name, neither of which survives into the [N, 5]
    vector the driver receives -- rebuilding an `Observation` over there would
    mean re-deriving them and drifting from what the offline corpus contains.
    Rendering from the same `Episode` the encoder saw makes online and offline
    text byte-identical for the same state.
    """
    from data.sequences import episode_arrays

    if not session._prefix:
        return {"arrays": None, "n": 0}
    ep = session.adapter.adapt(session._prefix)
    arr = episode_arrays(ep, session.vocab)
    out = {"arrays": {k: v.tolist() for k, v in arr.items()},
           "n": int(len(session._prefix))}

    if getattr(session, "emit_text", False):
        from obs.render.text import render as render_text
        # `brief=True` by default -- the grouped rendering, 2.49x fewer tokens
        # than the per-host listing and the same information.
        out["texts"] = [
            render_text(o, ep.observations[t - 1] if t else None)
            for t, o in enumerate(ep.observations)
        ]

    if getattr(session, "emit_frames", False):
        import numpy as _np
        from obs.render.graph import (DEFAULT_CANVAS, decode, layout,
                                      observable_bits, render)

        pos = layout(ep.topology, DEFAULT_CANVAS)
        fr = _np.stack([render(o, DEFAULT_CANVAS, positions=pos)
                        for o in ep.observations])
        # G1 precondition, checked here exactly as `render_frames.py` checks it
        # offline: a frame that does not round-trip cannot be scored as a
        # predicted observation, and a silent mismatch would train FrameHead
        # toward a target that means nothing.
        for t, o in enumerate(ep.observations):
            if not _np.array_equal(decode(fr[t], ep.topology, positions=pos),
                                   observable_bits(o)):
                raise AssertionError(f"frame {t} does not round-trip exactly")
        # NOT over the JSONL pipe: 50 x 192 x 256 x 3 is 7.4 MB per episode, and
        # as JSON integers it would be ~20 MB of text per iteration. npz on disk
        # is the sanctioned cross-boundary format (CLAUDE.md), so the path
        # travels and the bytes do not.
        path = session.frames_dir / f"ep{session._episode:05d}.npz"
        _np.savez_compressed(path, frames=fr)
        out["frames_path"] = str(path)

    return out


def serve(session_factory, stdin=None, stdout=None) -> int:
    """Read requests until EOF or `bye`. Errors are RETURNED, never raised past
    the loop: a traceback on stdout corrupts the stream, and dying silently
    hangs the driver on its next readline."""
    stdin = stdin or sys.stdin
    out = stdout or sys.stdout
    session = None

    def reply(obj) -> None:
        out.write(json.dumps(obj) + "\n")
        out.flush()

    for line in stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            cmd = req.get("cmd")
            if cmd == "bye":
                log.info("bye")
                return 0
            if session is None:
                session = session_factory()
            if cmd == "hello":
                reply(session.hello())
            elif cmd == "reset":
                reply(session.reset(req.get("seed")))
            elif cmd == "step":
                reply(session.step(req["action"]))
            elif cmd == "episode":
                reply(session.episode_arrays())
            else:
                reply({"error": f"unknown cmd {cmd!r}"})
        except Exception as e:                       # noqa: BLE001
            log.exception("request failed")
            reply({"error": f"{type(e).__name__}: {e}"})
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Cyberwheel env server (online loop)")
    p.add_argument("--stage", default="env_server")
    p.add_argument("--sweep", type=Path,
                   default=REPO / "src/configs/runs/phase0.yaml")
    p.add_argument("--run-id", default=None,
                   help="sweep entry; default: the *sd_perfect_random arm")
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--vocab", default=None,
                   help="JSON list, or a meta.json path to read action_vocab from")
    # The semantic channels, off by default so the vector-only arms pay nothing.
    # Without these the online replay carries no text/frame target and the
    # text/frame heads train on nothing -- see _episode_arrays_impl.
    p.add_argument("--emit-text", action="store_true",
                   help="render NL telemetry per step into the episode payload")
    p.add_argument("--emit-frames", action="store_true",
                   help="render semantic frames per step to an npz beside the "
                        "run and return its path (never over the pipe)")
    p.add_argument("--frames-dir", type=Path, default=None,
                   help="where --emit-frames writes; default a temp dir")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, stream=sys.stderr,
                        format="%(asctime)s [env_server] %(message)s")

    configs = {c.run_id: c for c in load_sweep(args.sweep)}
    run_id = args.run_id
    if run_id is None:
        match = [k for k in sorted(configs) if k.endswith("sd_perfect_random")]
        if not match:
            p.error(f"no *sd_perfect_random arm in {args.sweep}; pass --run-id")
        run_id = match[0]
    if run_id not in configs:
        p.error(f"unknown run-id {run_id!r}; have {sorted(configs)}")
    cfg = configs[run_id]
    if args.steps is not None:
        cfg.num_steps = args.steps
    if args.seed is not None:
        cfg.seed = args.seed

    # The vocabulary is FROZEN, never discovered here. `build_action_vocab`
    # re-sorts the union of whatever episodes it is given, so recomputing it
    # online would reindex the action space and silently invalidate the world
    # model's action embedding and the actor's output head.
    raw = args.vocab
    if raw is None:
        p.error("--vocab is required (a JSON list or a path to meta.json)")
    if raw.strip().startswith("["):
        vocab = json.loads(raw)
    else:
        vocab = json.loads(Path(raw).read_text())["action_vocab"]

    frames_dir = args.frames_dir
    if args.emit_frames:
        frames_dir = Path(frames_dir or tempfile.mkdtemp(prefix="cw_frames_"))
        frames_dir.mkdir(parents=True, exist_ok=True)

    def _factory():
        sess = EnvSession(cfg, vocab)
        sess.emit_text = bool(args.emit_text)
        sess.emit_frames = bool(args.emit_frames)
        sess.frames_dir = frames_dir
        return sess

    log.info("env %s seed=%d steps=%d | %d actions | text=%s frames=%s",
             cfg.run_id, cfg.seed, cfg.num_steps, len(vocab),
             args.emit_text, args.emit_frames)
    return serve(_factory)


if __name__ == "__main__":
    raise SystemExit(main())
