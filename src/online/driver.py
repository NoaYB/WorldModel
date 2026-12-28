"""The concurrent loop. RUNS ONLY IN .venvs/modeling.

    collect one episode with the current actor
      -> append to the replay buffer
      -> train_ratio x (world-model step, behaviour step)
      -> periodically re-measure G3 and score the policy

This is the only genuinely new logic in `src/online/`; everything else mirrors an
offline counterpart. See README.md in this directory for the mirror table and the
two silent-corruption traps.

The ENVIRONMENT lives in a child process (`sim/env_server.py`, cyberwheel venv)
because the stacks cannot share an interpreter. This side drives, because this
side owns the buffer, the optimisers and the GPU.

`train_ratio` is DreamerV3's replay ratio: gradient steps per collected episode.
`train_ratio=0` collects without training, which is the check that the loop
reproduces the offline evaluation.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from data.sequences import load_families, split_episodes
from eval.rollout_metrics import compounding_error_over_loader
from models.build import (build_actor_critic_config, build_worldmodel,
                          load_edge_index)
from online.behaviour_step import BehaviourStepper, G3NotMetError
from online.replay import ALL_KEYS, ReplayBuffer
from online.wm_step import WorldModelStepper

log = logging.getLogger("dreamer")
REPO = Path(__file__).resolve().parents[2]


class EnvClient:
    """The cyberwheel-side env, behind a JSONL pipe."""

    def __init__(self, python: Path, vocab: list[str], run_id: str | None,
                 sweep: Path | None, steps: int | None, seed: int | None,
                 *, emit_text: bool = False, emit_frames: bool = False) -> None:
        cmd = [str(python), "-u", "-m", "entrypoints.env_server",
               "--vocab", json.dumps(vocab)]
        # Ask the env for the semantic channels only when a head consumes them.
        # Rendering costs the cyberwheel process real time per episode, and the
        # vector-only arms have nothing to do with it.
        if emit_text:
            cmd += ["--emit-text"]
        if emit_frames:
            cmd += ["--emit-frames"]
        if run_id:
            cmd += ["--run-id", run_id]
        if sweep:
            cmd += ["--sweep", str(sweep)]
        if steps is not None:
            cmd += ["--steps", str(steps)]
        if seed is not None:
            cmd += ["--seed", str(seed)]
        # stderr is INHERITED, not piped: the child's log goes to our terminal.
        # Piping it without a reader thread deadlocks once it fills the buffer.
        self.proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
            bufsize=1, env=dict(os.environ, PYTHONPATH="src"))
        self.hello = self.rpc({"cmd": "hello"})
        log.info("env: %s  n_nodes=%s  vocab=%d", self.hello["env"],
                 self.hello.get("n_nodes"), len(self.hello["vocab"]))

    def rpc(self, req: dict) -> dict:
        self.proc.stdin.write(json.dumps(req) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError(
                f"env_server exited (code {self.proc.poll()}) handling "
                f"{req.get('cmd')!r}; its traceback is above on stderr")
        r = json.loads(line)
        if "error" in r:
            raise RuntimeError(f"env_server: {r['error']}")
        return r

    def close(self) -> None:
        if self.proc is None:
            return
        try:
            self.proc.stdin.write(json.dumps({"cmd": "bye"}) + "\n")
            self.proc.stdin.flush()
            self.proc.wait(timeout=10)
        except Exception:                                   # noqa: BLE001
            self.proc.kill()
        finally:
            self.proc = None


def collect_episode(env: EnvClient, model, bh: BehaviourStepper, device: str,
                    seed: int | None = None, *, random_action: bool = False,
                    rng: np.random.Generator | None = None
                    ) -> tuple[dict, float, dict]:
    """One episode driven by the CURRENT actor, over the real environment.

    Mirrors the online inference path in `eval/policy_server.Session.act`:
    encode -> obs_step -> actor, feeding a_{t-1} as the RSSM contract requires.
    Unlike `policy_eval`, the vector the env returns is s_t rather than s_{t-1}
    -- see OBSERVATION ALIGNMENT in sim/env_server.py.
    """
    n_actions = len(bh.actor.net[-1].bias) if hasattr(bh.actor, "net") else None
    rng = rng if rng is not None else np.random.default_rng()
    r = env.rpc({"cmd": "reset", **({"seed": seed} if seed is not None else {})})
    state = model.initial(1, device)
    a_prev = torch.zeros(1, len(env.hello["vocab"]), device=device)
    vector, mask, text = r["vector"], r["mask"], r.get("text")
    total, info = 0.0, {"decoy_limit_exceeded": 0, "steps": 0}
    # Encode with EVERY modality the model declares, not just `vector`.
    # `WorldModel.encode` raises on a missing key, which is what caught this:
    # a vlm arm was acting on a latent built without the text channel it was
    # trained with.
    want = getattr(model, "input_keys", {"vector"})
    tok = getattr(model, "_online_tokenizer", None)

    while True:
        with torch.no_grad():
            if vector is not None:
                vec = torch.as_tensor(np.asarray(vector, dtype=np.float32),
                                      device=device).unsqueeze(0)
                obs = {"vector": vec}
                if "vlm" in want and tok is not None:
                    enc = tok([text or ""], return_tensors="pt", padding=True,
                              truncation=True,
                              max_length=getattr(tok, "_wm_max_len", 256))
                    obs["vlm"] = torch.stack(
                        [enc["input_ids"], enc["attention_mask"]], dim=1
                    ).to(device)
                post, _ = model.rssm.obs_step(state, a_prev,
                                              model.encode(obs))
                state = post
            if random_action:
                # DreamerV3 prefill: uniform over LEGAL actions. Sampling over
                # the whole vocab would mostly emit illegal ids, which the env
                # rejects -- the episode would stall rather than explore.
                legal = [i for i, ok in enumerate(mask) if ok]
                j = int(rng.choice(legal)) if legal else 0
            else:
                j = bh.act(state.feat, mask)
        a_prev = torch.zeros_like(a_prev)
        a_prev[0, j] = 1.0

        r = env.rpc({"cmd": "step", "action": j})
        total += float(r["reward"])
        info["steps"] += 1
        info["decoy_limit_exceeded"] += int(r["info"].get("decoy_limit_exceeded", False))
        vector, mask, text = r["vector"], r["mask"], r.get("text")
        if r["done"] or vector is None:
            break

    arr = env.rpc({"cmd": "episode"})
    return arr, total, info


def measure_g3(model, buf: ReplayBuffer, cfg, device: str,
               n_batches: int = 8) -> float | None:
    """Re-measure imagination quality on current buffer data.

    In a concurrent loop G3 MOVES: the policy drags the data distribution, and a
    gate measured once at the start says nothing later. Same estimator the
    offline path uses (`eval.rollout_metrics.compounding_error_over_loader`).
    """
    from torch.utils.data import DataLoader

    seq = cfg.worldmodel.seq_len
    horizons = tuple(h for h in (1, 2, 3, 5, 10) if 4 + h <= seq)
    if not horizons:
        return None
    rng = np.random.default_rng(0)
    batches = [buf.sample(cfg.train.batch_size, seq, rng) for _ in range(n_batches)]
    ce = compounding_error_over_loader(model.to(device), batches, device,
                                       horizons=horizons, warmup=4)
    ce.pop(-1, None)
    if not ce:
        return None
    return float(ce[max(ce)].changed_accuracy)


def seed_episodes(cfg) -> list[str] | None:
    """The episodes this run is allowed to seed its buffer with, or None (all).

    THE ZERO-SHOT INVARIANT. `ReplayBuffer.from_npz` reads meta.json, which lists
    every episode on disk. Seed it unfiltered for a run whose world model was
    trained with an attacker held out, and that attacker is in the buffer from
    iteration 0 -- the adaptation curve would then start from a model that had
    already been shown its target, and the number would be meaningless.

    So the buffer is filtered with the SAME call the trainer used. Anything the
    split labels 'test' or 'ignore' is excluded by construction.
    """
    if cfg.data.split_by != "family":
        return None
    d = Path(cfg.paths.data_dir) / "phase1" / "meta.json"
    eids = json.loads(d.read_text())["episodes"]
    fam = None
    if (cfg.data.heldout_families or cfg.data.train_families
            or cfg.data.train_episode_budget):
        fam = load_families(cfg.paths.data_dir,
                            sorted({e.split("/")[0] for e in eids}))
    split = split_episodes(eids, tuple(cfg.data.split_fracs), by="family",
                           seed=cfg.compute.seed, families=fam,
                           heldout=cfg.data.heldout_families,
                           train_families=cfg.data.train_families,
                           budget=cfg.data.train_episode_budget,
                           exclude_runs=cfg.data.exclude_runs)
    return [e for e in eids if split[e] in ("train", "val")]


def _control_return(cfg, run_id: str, given: float | None) -> float | None:
    """The `deploy_then_stop` return for this attacker, the adaptation yardstick.

    Explicit `--control-return` wins; otherwise read it from the frozen G5 pass
    for the same attacker, which is the number the zero-shot half already
    measured. Absent both, the loop still runs and simply reports no crossing.
    """
    if given is not None:
        return given
    # The g5 stage names its output by FAMILY (g5_BFSServerDowntime.json), not by
    # sweep run_id, so globbing and matching on the recorded env.run_id is what
    # actually finds it. Matching on the filename found nothing and silently
    # reported "NEVER" for every crossing.
    d_res = Path(cfg.paths.results_dir) / cfg.run.name
    for p in sorted(d_res.glob("g5*.json")):
        d = json.loads(p.read_text())
        if d.get("env", {}).get("run_id") != run_id:
            continue
        c = d.get("control_return")
        if c is None:
            c = ((d.get("policies") or {}).get("deploy_then_stop", {})
                 .get("return", {}).get("mean"))
        if c is not None:
            log.info("control (deploy_then_stop) on %s = %.1f, from %s",
                     run_id, c, p.name)
            return float(c)
    log.warning("no deploy_then_stop return for %s -- run `wm.sh g5` first if "
                "you want episodes-to-control reported", run_id)
    return None


# ONE definition of "adapted", shared with the table that reports it. Kept in
# eval/sweep_table.py because that module is torch-free; importing the other way
# would drag the whole model stack into a JSON summariser.
from eval.sweep_table import crossing_iteration as _crossing        # noqa: E402


def _at_crossing(history: list[dict], control: float | None, key: str):
    """Value of `key` at the iteration the trailing mean first beat the control."""
    i = _crossing(history, control)
    if i is None:
        return None
    row = next((h for h in history if h["iteration"] == i), None)
    return None if row is None else row.get(key)


def _steps_to_control(history: list[dict], control: float | None):
    """Environment steps consumed up to the crossing. THE sample-efficiency
    number: compare it against `total_timesteps` in the PPO parity config."""
    i = _crossing(history, control)
    if i is None:
        return None
    return int(sum(h.get("env_steps", 0) for h in history if h["iteration"] <= i))


def run(cfg, args) -> int:
    """The loop."""
    device = cfg.compute.device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg.compute.seed)
    np.random.seed(cfg.compute.seed)

    # An EMPTY whitelist seeds nothing: `from_npz` skips every episode not in
    # `keep`, and `sample` already has the "nothing pretrained: all online"
    # branch (replay.py). So pure-online needs no new buffer code -- only the
    # decision to pass an empty set.
    keep = set() if args.no_seed else seed_episodes(cfg)
    buf = ReplayBuffer.from_npz(cfg.paths.data_dir, capacity=args.capacity,
                                mix=args.replay_mix, episodes=keep)
    log.info("seed pool: %d episodes over runs %s", buf.n_seeded, buf.runs())
    if args.no_seed:
        # THE INTEGRITY CHECK for the whole experiment. If this ever trips, the
        # run silently had offline data and its steps-to-cross is not comparable
        # with PPO-from-scratch. Assert rather than log: a wrong number here is
        # worse than a crash.
        if buf.n_seeded:
            raise RuntimeError(
                f"--no-seed but {buf.n_seeded} episodes were seeded -- the "
                f"online-from-scratch claim would be false")
        log.info("PURE ONLINE: empty buffer, %s world model",
                 "random init" if not args.resume_offline else
                 "WARM-STARTED (did you mean --from-scratch?)")
    fam_of = (load_families(cfg.paths.data_dir, sorted(buf.runs()))
              if cfg.data.heldout_families else {})
    model = build_worldmodel(
        cfg, action_dim=len(buf.vocab),
        edge_index=load_edge_index(cfg.paths.data_dir, cfg.worldmodel.modalities)
    ).to(device)

    ck_dir = Path(cfg.paths.ckpt_dir) / "phase1"
    resume = ck_dir / f"{cfg.run.name}.pt"
    if args.resume_offline and resume.exists():
        model.load_state_dict(torch.load(resume, map_location=device)["model"])
        log.info("warm-started the world model from %s", resume.name)

    wm = WorldModelStepper(model, lr=cfg.train.lr,
                           weight_decay=cfg.train.weight_decay,
                           grad_clip=cfg.train.grad_clip, device=device)
    bh = BehaviourStepper(model, len(buf.vocab), build_actor_critic_config(cfg),
                          device=device,
                          # The horizon an lr decay spans: one actor step per
                          # train-ratio step per online episode.
                          total_steps=args.iterations * args.train_ratio)
    # Warm-start the ACTOR too, not just the world model. Without this the loop
    # collects its first episodes with randomly-initialised weights, which under
    # this reward means spamming deploys straight into the -5000 cap -- it
    # poisons the buffer with data no sane policy would ever generate.
    ac_resume = ck_dir / f"{cfg.run.name}_actorcritic.pt"
    if args.resume_offline and ac_resume.exists():
        bh.load_state_dict(torch.load(ac_resume, map_location=device))
        log.info("warm-started the actor/critic from %s", ac_resume.name)
    elif args.resume_offline:
        log.warning("no %s -- collecting with an UNTRAINED actor", ac_resume.name)

    # WHICH SEMANTIC CHANNELS THIS ARM NEEDS, derived from the model that was
    # actually built -- not from the config text. A head exists iff its recon
    # weight is non-zero, so asking the model is the one source that cannot
    # disagree with what `WorldModel.loss` will look for.
    want_text = (getattr(model, "text_head", None) is not None
                 or "vlm" in getattr(model, "input_keys", set()))
    want_frames = getattr(model, "frame_head", None) is not None
    if want_text:
        # Same tokenizer the model's own encoder/head uses, so an online batch
        # tokenizes identically to an offline one.
        tok = None
        if getattr(model, "text_head", None) is not None:
            tok = model.text_head.tokenizer
        elif "vlm" in getattr(model, "encoders", {}):
            tok = model.encoders["vlm"].tokenizer
        if tok is not None:
            tok._wm_max_len = cfg.worldmodel.text_max_len
        buf.tokenizer = tok
        # Stashed on the model so `collect_episode` can tokenize the per-step
        # text without threading another argument through every call site.
        object.__setattr__(model, "_online_tokenizer", tok)
    log.info("semantic channels: text=%s frames=%s", want_text, want_frames)

    env = EnvClient(Path(args.cyberwheel_python), buf.vocab, args.run_id,
                    args.sweep, args.steps, args.seed,
                    emit_text=want_text, emit_frames=want_frames)
    res_dir = Path(cfg.paths.results_dir) / cfg.run.name
    res_dir.mkdir(parents=True, exist_ok=True)
    history: list[dict] = []
    env_run = env.hello["env"]["run_id"]
    # Keyed by BOTH the experiment and the attacker: the sweep runs many
    # experiments against the same attacker and many attackers against the same
    # experiment, and either collision silently overwrites a curve.
    out_name = f"dreamer_{cfg.run.name}_{env_run}.json"
    control = _control_return(cfg, env_run, args.control_return)
    # The zero-shot invariant, asserted rather than trusted (see seed_episodes).
    held_runs = {r for r in buf.runs()
                 if fam_of.get(r) in set(cfg.data.heldout_families)} if (
        cfg.data.heldout_families) else set()
    if held_runs:
        raise RuntimeError(
            f"replay buffer contains held-out-family runs {sorted(held_runs)} -- "
            f"the adaptation run would start from a model shown its own target")
    rng = np.random.default_rng(cfg.compute.seed)
    _wm_checked = [False]          # one-shot guard, see the loop below

    # WALL-CLOCK IS THE HEADLINE, so it is measured rather than inferred.
    # "minutes, not days" is the claim this arm makes against PPO's 3.2M-timestep
    # budget, and until now the only evidence for it was the mtime of the output
    # file. Split collect from train: they scale differently (collection is
    # env-bound and serial, training is GPU-bound), and a reader needs to know
    # which one a speedup came from.
    t0 = time.time()
    try:
        # PREFILL IS PART OF THE CURVE, not a free warm-up. DreamerV3 fills the
        # buffer with random-policy episodes before the first gradient step;
        # those are real environment interactions, so they get history rows and
        # their steps are summed by `_steps_to_control` like any other. Charging
        # them to the x-axis is what keeps the PPO comparison honest.
        for it in range(args.prefill + args.iterations):
            prefill = it < args.prefill
            t_it = time.time()
            arr, ret, info = collect_episode(env, model, bh, device,
                                             random_action=prefill, rng=rng)
            t_collect = time.time() - t_it
            if arr["arrays"]:
                frames = None
                if arr.get("frames_path"):
                    # npz on disk, not JSON over the pipe -- see
                    # env_server._episode_arrays_impl. Unlinked immediately: at
                    # ~1 MB compressed per episode, 1000 episodes would leave a
                    # GB of temp files behind per run.
                    fp = Path(arr["frames_path"])
                    with np.load(fp) as z:
                        frames = z["frames"]
                    fp.unlink(missing_ok=True)
                buf.append_arrays(
                    f"online/it{it:05d}",
                    {k: np.asarray(v, dtype=np.float32) for k, v in
                     arr["arrays"].items() if k in ALL_KEYS},
                    texts=arr.get("texts"), frames=frames)
            # The frozen-vocab invariant, asserted every iteration rather than
            # trusted: a silent reindex is the failure this loop is most exposed
            # to (see README).
            assert buf.vocab == env.hello["vocab"], "action vocabulary drifted"

            wm_logs, bh_logs = {}, {}
            for _ in range(0 if prefill else args.train_ratio):
                wm_logs = wm.step(buf.sample(cfg.train.batch_size,
                                             cfg.worldmodel.seq_len, rng))
                if args.behaviour:
                    bh_logs = bh.step(buf.sample(cfg.train.batch_size,
                                                 cfg.worldmodel.seq_len, rng))

            # FAIL FAST ON A DEAD CHANNEL. `WorldModel.loss` skips a head whose
            # target is missing and only sets `<name>_missing`, so a text/frame
            # arm with a broken pipe trains as the state-only arm and looks
            # perfectly healthy for 1000 episodes. Check once, on the first real
            # gradient step, then never again.
            if wm_logs and not _wm_checked[0]:
                _wm_checked[0] = True
                dead = sorted(k[:-len("_missing")] for k in wm_logs
                              if k.endswith("_missing"))
                if dead:
                    raise RuntimeError(
                        f"head(s) {dead} have no target in the online batch: "
                        f"this arm would silently train as state-only. Check "
                        f"--emit-text/--emit-frames reached the env server.")
            row = {"iteration": it, "return": ret, "episodes": len(buf),
                   "prefill": prefill,
                   "elapsed_s": round(time.time() - t0, 2),
                   "collect_s": round(t_collect, 3),
                   "train_s": round(time.time() - t_it - t_collect, 3),
                   # Peak allocation so far -- the memory-vs-N number for the
                   # scalability table. Monotone over the run by construction.
                   "gpu_mem_mb": (round(torch.cuda.max_memory_allocated() / 2**20, 1)
                                  if str(device).startswith("cuda") else None),
                   "env_steps": info["steps"],
                   "transitions": buf.n_transitions, "collected": buf.n_appended,
                   "steps": info["steps"],
                   "decoy_limit_exceeded": info["decoy_limit_exceeded"],
                   **{f"wm_{k}": v for k, v in wm_logs.items()},
                   **{f"ac_{k}": v for k, v in bh_logs.items()}}

            if args.eval_every and (it + 1) % args.eval_every == 0:
                g3 = measure_g3(model, buf, cfg, device)
                row["g3"] = g3
                try:
                    bh.check_g3(g3)
                    row["g3_gate"] = "pass"
                except G3NotMetError as e:
                    row["g3_gate"] = "FAIL"
                    log.error("G3 gate failed at iteration %d: %s", it, e)
                ck = ck_dir / f"{cfg.run.name}_online_it{it:05d}.pt"
                # Write to a temp path and rename, so a full disk leaves the
                # PREVIOUS good checkpoint intact instead of a truncated file.
                tmp = ck.with_suffix(".pt.tmp")
                try:
                    torch.save({"world_model": wm.state_dict(),
                                "behaviour": bh.state_dict(), "iteration": it},
                               tmp)
                    tmp.replace(ck)
                except OSError as e:
                    tmp.unlink(missing_ok=True)
                    # A failed checkpoint must not kill a run that is otherwise
                    # fine -- the history JSON is the actual result, and it is
                    # written separately every iteration.
                    log.error("checkpoint failed (%s); continuing", e)
                if args.keep_last:
                    old_ck = sorted(ck_dir.glob(f"{cfg.run.name}_online_it*.pt"))
                    for stale in old_ck[:-args.keep_last]:
                        stale.unlink(missing_ok=True)

            history.append(row)
            log.info("it %4d  return %9.1f  buffer %5d eps  %s%s",
                     it, ret, len(buf),
                     f"wm {wm_logs.get('total', float('nan')):.3f}  " if wm_logs else "",
                     f"g3 {row['g3']:.4f}" if "g3" in row and row["g3"] else "")

            (res_dir / out_name).write_text(json.dumps(
                {"config": {"train_ratio": args.train_ratio,
                            "iterations": args.iterations,
                            "behaviour": args.behaviour,
                            "capacity": args.capacity,
                            "replay_mix": args.replay_mix,
                            "run_id": env_run,
                            "experiment": cfg.run.name,
                            "train_families": list(cfg.data.train_families or []),
                            "heldout_families": list(cfg.data.heldout_families),
                            "n_seeded": buf.n_seeded,
                            # Network facts, so a table never has to reach
                            # to disk to say what size this run was.
                            "n_nodes": env.hello.get("n_nodes"),
                            "n_actions": len(buf.vocab),
                            "env_summary": env.hello.get("env")},
                 # The adaptation curve's y-axis: how many collected episodes it
                 # took to beat the strategy-agnostic control on THIS attacker.
                 "control_return": control,
                 "episodes_to_control": _crossing(history, control),
                 # Time and environment interaction to reach a competent
                 # defender on an attacker never trained on -- the comparison
                 # against PPO's 3.2M-timestep budget.
                 "seconds_to_control": _at_crossing(history, control, "elapsed_s"),
                 "env_steps_to_control": _steps_to_control(history, control),
                 "total_seconds": history[-1].get("elapsed_s"),
                 "history": history}, indent=2, default=str))
    finally:
        env.close()

    cross = _crossing(history, control)
    if control is not None and cross is not None:
        log.info("CROSSED the control (%.1f) at episode %d: %.1fs, %d env steps",
                 control, cross, _at_crossing(history, control, "elapsed_s") or -1,
                 _steps_to_control(history, control) or -1)
    elif control is not None:
        log.info("never crossed the control (%.1f) in %d episodes",
                 control, len(history))
    log.info("total wall-clock: %.1fs for %d iterations",
             history[-1].get("elapsed_s", 0) if history else 0, len(history))
    log.info("-> %s", res_dir / out_name)
    return 0
