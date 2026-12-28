"""World-model policy inference server. RUNS ONLY IN .venvs/modeling.

Speaks line-delimited JSON on stdin/stdout. `eval/policy_eval.py` spawns this as
a child from the cyberwheel venv and asks it for action probabilities; the
environment stays entirely on that side and the model stays entirely on this one.

WHY THIS PROCESS EXISTS
    CLAUDE.md: "NO SINGLE PYTHON PROCESS EVER LOADS TWO COMPONENT STACKS."
    G5 was first built with the world model imported directly into the cyberwheel
    process, on the argument that torch is already a cyberwheel dependency so the
    rule was satisfied in spirit. It is not, and the failure was immediate:
    models/blocks.py uses `nn.RMSNorm`, which landed in torch 2.4, while
    cyberwheel pins torch 2.2.1 (requirements.txt, alongside the matching
    nvidia-*-cu12 12.1 and triton 2.2.0 pins). The result was

        AttributeError: module 'torch.nn' has no attribute 'RMSNorm'

    The PINNED VERSIONS are the incompatibility the rule exists to prevent, and
    no amount of "the intent is fine" survives contact with them.

    CLAUDE.md also deferred a server, but on a premise that no longer holds:
    "the gate is OFFLINE ... a server is only for later in-the-loop planning."
    G5 is in-the-loop -- the policy's action changes the next observation -- so
    the offline file handoff cannot express it. A pipe is the minimum viable
    boundary: still newline-delimited JSON, still no shared objects, still no
    pickle, still no cross-component imports.

    Loading the checkpoint here is also strictly more correct: it is read by the
    same torch that wrote it.

PROTOCOL -- one JSON object per line, request and response
    -> {"cmd":"hello"}                          <- {"vocab":[...],"feat_dim":N}
    -> {"cmd":"reset","seed":N}                 <- {"ok":true}
    -> {"cmd":"act","vector":[[..]],            <- {"probs":[...]}
        "prev_action":j|null}
    -> {"cmd":"bye"}                            (exits 0)

    `prev_action` is sent by the CLIENT rather than remembered here, because the
    client does not necessarily play the actor's argmax: it masks to the legal
    action set first. The RSSM has to be conditioned on what was actually played.
    That is the same a_{t-1} convention data/sequences.episode_arrays encodes.

STDOUT IS PROTOCOL-ONLY. Every log line goes to stderr. A single stray print on
stdout desynchronises the client and deadlocks the run.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import torch

from config import schema

log = logging.getLogger("policy_server")


class Session:
    """One world model + actor, plus the RSSM posterior state across a episode."""

    def __init__(self, cfg, wm_ckpt: Path, ac_ckpt: Path, data_dir: Path,
                 device: str = "cpu") -> None:
        from models.actorcritic import Actor
        from models.build import (build_actor_critic_config, build_worldmodel,
                          load_edge_index)

        meta = json.loads((Path(data_dir) / "phase1" / "meta.json").read_text())
        self.vocab = list(meta["action_vocab"])
        self.device = device

        self.wm = build_worldmodel(
            cfg, action_dim=len(self.vocab),
            edge_index=load_edge_index(cfg.paths.data_dir,
                                       cfg.worldmodel.modalities)).to(device)
        self.wm.load_state_dict(torch.load(wm_ckpt, map_location=device)["model"])
        self.wm.eval()

        self.actor = Actor(self.wm.cfg.rssm.feat_dim, len(self.vocab),
                           build_actor_critic_config(cfg)).to(device)
        self.actor.load_state_dict(torch.load(ac_ckpt, map_location=device)["actor"])
        self.actor.eval()

        self.feat_dim = int(self.wm.cfg.rssm.feat_dim)
        log.info("loaded %s + %s | %d actions %s", wm_ckpt.name, ac_ckpt.name,
                 len(self.vocab), self.vocab)
        self.reset()

    def reset(self, seed: int | None = None) -> None:
        """New episode. `seed` makes the run REPRODUCIBLE, which it otherwise is
        not: RSSM.obs_step samples the posterior stoch by default
        (rssm.py:146-154, sample=True), so the acting policy is stochastic even
        though the actor takes an argmax. Unseeded, the same checkpoint on the
        same seeds scored 590, 757 and 790 on three runs of three episodes."""
        if seed is not None:
            torch.manual_seed(int(seed))
        self.state = self.wm.initial(1, self.device)
        self.a_prev = torch.zeros(1, len(self.vocab), device=self.device)

    @torch.no_grad()
    def act(self, vector, prev_action) -> list[float]:
        """Posterior update on the real observation, then actor probabilities.

        `vector` is [N, 5] observable field values -- the same array the trainer
        consumed as the "vector" modality. None means "no observation yet": at
        t=0 no transition has completed, so the actor reads the RSSM's initial
        state, which is exactly what training saw (action[0] is all-zero there).
        """
        if prev_action is not None:
            self.a_prev = torch.zeros(1, len(self.vocab), device=self.device)
            self.a_prev[0, int(prev_action)] = 1.0
        if vector is not None:
            vec = torch.as_tensor(np.asarray(vector, dtype=np.float32),
                                  device=self.device).unsqueeze(0)   # [1, N, 5]
            embed = self.wm.encode({"vector": vec})
            post, _ = self.wm.rssm.obs_step(self.state, self.a_prev, embed)
            self.state = post
        return self.actor(self.state.feat).probs[0].tolist()


def serve(session_factory, stdin=None, stdout=None) -> int:
    """Read requests until EOF or `bye`. Errors are RETURNED, never raised past
    the loop: a traceback on stdout would corrupt the stream, and dying silently
    would hang the client on its next readline."""
    stdin = stdin or sys.stdin
    out = stdout or sys.stdout
    session = None

    def reply(obj) -> None:
        out.write(json.dumps(obj) + "\n")
        out.flush()                       # the client blocks until this lands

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
                reply({"vocab": session.vocab, "feat_dim": session.feat_dim})
            elif cmd == "reset":
                session.reset(req.get("seed"))
                reply({"ok": True})
            elif cmd == "act":
                reply({"probs": session.act(req.get("vector"),
                                            req.get("prev_action"))})
            else:
                reply({"error": f"unknown cmd {cmd!r}"})
        except Exception as e:                       # noqa: BLE001
            log.exception("request failed")
            reply({"error": f"{type(e).__name__}: {e}"})
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="World-model policy server (G5)")
    p.add_argument("--stage", default="policy_server")
    p.add_argument("--wm-ckpt", type=Path)
    p.add_argument("--ac-ckpt", type=Path)
    p.add_argument("--data-dir", default=None)
    p.add_argument("--device", default="cpu")
    schema.add_cli(p)
    args = p.parse_args(argv)
    # stderr, never stdout -- see the module docstring.
    logging.basicConfig(level=logging.INFO, stream=sys.stderr,
                        format="%(asctime)s [policy_server] %(message)s")

    cfg = schema.from_cli(args)
    ck = Path(cfg.paths.ckpt_dir) / "phase1"
    wm_ckpt = args.wm_ckpt or ck / f"{cfg.run.name}.pt"
    ac_ckpt = args.ac_ckpt or ck / f"{cfg.run.name}_actorcritic.pt"
    data_dir = Path(args.data_dir or cfg.paths.data_dir)

    # Built lazily on the first request so that a missing checkpoint is reported
    # as a protocol {"error": ...} the client can print, rather than a startup
    # crash it can only observe as EOF.
    return serve(lambda: Session(cfg, wm_ckpt, ac_ckpt, data_dir, args.device))


if __name__ == "__main__":
    raise SystemExit(main())
