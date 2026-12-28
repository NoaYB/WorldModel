"""Gate G5 -- policy performance in the REAL environment.

RUNS ONLY IN .venvs/cyberwheel.

Everything upstream of this file is the world model grading itself. `ac` reports
an imagined return computed by `model.reward_head` over states the frozen model
dreamed (`training/ac_trainer.py:121`); the environment is never stepped, so a
rising number there is equally consistent with a good policy and with an actor
that learned to exploit the reward head. G5 is the only measurement in the
project that steps Cyberwheel with a learned policy and reads the true reward.

WHY NOT `python -m cyberwheel evaluate`
    Cyberwheel's own evaluator writes a single per-STEP csv to
    data/action_logs/{graph_name}.csv and never computes an episode return
    (runners/rl_evaluator.py:148-184). `self.episode_rewards` is allocated at
    :106 and never appended to; the printing and visualisation logic lives
    inside a dead triple-quoted block at :187-260. Its environment also differs
    from the one our trajectories came from -- different detector wiring, no
    `evaluation=True` info dict. Two policies scored in two different harnesses
    are not comparable, so every policy here runs through OUR `build_env` on the
    same RunConfig and the same seed sequence.

THE BOUNDARY IS RESPECTED, NOT WAIVED
    This process loads the cyberwheel stack ONLY. The world model runs in
    .venvs/modeling as a child process (eval/policy_server.py), spoken to in one
    JSON line per step.

    An earlier version of this file imported the world model directly, arguing
    that torch was already a cyberwheel dependency so CLAUDE.md's
    one-stack-per-process rule was satisfied in spirit. It was not: cyberwheel
    pins torch 2.2.1 and models/blocks.py uses nn.RMSNorm, which arrived in torch
    2.4, so the import raised AttributeError. The PINNED VERSIONS are the
    conflict the rule exists to prevent, which is the whole reason it is phrased
    as an absolute.

    CLAUDE.md deferred a server because "the gate is OFFLINE ... a server is only
    for later in-the-loop planning". G5 is in-the-loop -- each action changes the
    next observation -- so the offline file handoff cannot express it. A pipe is
    the minimum: still newline-delimited JSON, still no shared objects, no
    pickle, no cross-component imports.

    PPOPolicy does import torch, and that is fine: Cyberwheel's RLPolicy IS the
    cyberwheel stack. One stack, no conflict.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import statistics
import subprocess
import sys
from pathlib import Path

import numpy as np

from config import schema
from handoff.schema import SCHEMA_VERSION, Transition
from obs.adapters.cyberwheel import CyberwheelAdapter
from sim import blue_policies, state as state_mod
from sim.blue_policies import BluePolicy, _legal
from sim.env_factory import RunConfig, build_env, env_summary
from sim.rollout import _action_record, _perfect_alert, load_sweep

log = logging.getLogger(__name__)
REPO = Path(__file__).resolve().parents[2]


# --------------------------------------------------------------------------- #
# Closed-loop policies
# --------------------------------------------------------------------------- #
class PPOPolicy(BluePolicy):
    """Cyberwheel's own PPO blue agent -- the G5 comparator named in README.md.

    Loads the checkpoint `rl_handler.py:214-229` writes and runs Cyberwheel's
    `RLPolicy` (utils/rl_policy.py:14) on the raw 201-d blue observation. We do
    not reimplement PPO; this is the stock agent, scored in our harness.

    `get_action_and_value` always SAMPLES from the Categorical
    (rl_policy.py:61-63) -- there is no greedy path and `.eval()` changes
    nothing, since the net has no dropout or batchnorm. PPO's return is
    therefore stochastic even at a fixed seed, which is why the report is a
    distribution rather than a number.
    """

    name = "ppo"

    def __init__(self, ckpt: Path, device: str = "cpu") -> None:
        self.ckpt, self.device = Path(ckpt), device
        self._policy = None
        self._obs = None

    def reset(self, env, rng: random.Random) -> None:
        super().reset(env, rng)
        import torch
        from cyberwheel.utils.rl_policy import RLPolicy

        if self._policy is None:
            n_obs = int(env.observation_space["blue"].shape[0])
            n_act = int(env.action_space["blue"].n)
            # ACTION FIRST. The signature is
            # `RLPolicy(action_space_shape=0, obs_space_shape=0)`
            # (rl_policy.py:20) -- both default to 0, so passing them the wrong
            # way round builds a net silently and only fails later, at
            # load_state_dict, with a shape mismatch.
            self._policy = RLPolicy(n_act, n_obs).to(self.device)
            state = torch.load(self.ckpt, map_location=self.device)
            self._policy.load_state_dict(
                state["model_state_dict"] if "model_state_dict" in state else state
            )
            self._policy.eval()
            log.info("PPO policy loaded from %s (obs=%d, act=%d)", self.ckpt, n_obs, n_act)
        self._obs = None

    def observe(self, env, obs, info, step) -> None:
        self._obs = obs["blue"]

    def act(self, step: int, mask, rng: random.Random) -> int:
        import torch

        with torch.no_grad():
            o = torch.as_tensor(np.asarray(self._obs), dtype=torch.float32,
                                device=self.device).unsqueeze(0)
            m = torch.as_tensor(np.asarray(mask), dtype=torch.bool,
                                device=self.device).unsqueeze(0)
            a, *_ = self._policy.get_action_and_value(o, action_mask=m)
        a = int(a.item())
        # The mask is applied inside the policy, but a checkpoint trained on a
        # different network has a different legal set. Fail loudly rather than
        # crash inside RLBlueAgent.act with a None action (rl_blue_agent.py:175).
        if not mask[a]:
            raise RuntimeError(
                f"PPO checkpoint emitted illegal action {a}; it was probably "
                f"trained on a network with a different subnet count"
            )
        return a


class WorldModelPolicy(BluePolicy):
    """Our actor, driven by the world model's posterior over the REAL stream.

    This is the policy G5 is actually about. It never imagines while acting: at
    every step the true observation updates the RSSM posterior and the actor
    reads `post.feat`. Imagination is what it was TRAINED in.

    THE MODEL DOES NOT LIVE IN THIS PROCESS. It runs in .venvs/modeling behind
    eval/policy_server.py, spawned as a child and spoken to in one JSON line per
    step. See that module for why -- briefly: cyberwheel pins torch 2.2.1 and our
    blocks use `nn.RMSNorm`, which is torch >= 2.4, so importing the model here
    raises AttributeError. That is precisely the pinned-dependency conflict
    CLAUDE.md's one-stack-per-process rule exists to prevent.

    What stays on THIS side is everything environmental: the action mask, the
    `<verb>#<id>` vocab -> env action-id mapping, and the adapter replay. What
    crosses is a [N, 5] float array and a probability vector.

    The adapter is replayed over the episode prefix each step rather than driven
    incrementally. `_SlotBinder` (adapters/cyberwheel.py:151-179) is stateful --
    decoys bind to anonymous slots causally -- so replaying from the start is
    what guarantees byte-identical encoding to training. It is O(T^2) over a
    50-step episode of 30 nodes, which is free, and the alternative is a second
    encoding path that can silently drift from the one the model was fit on.
    """

    name = "worldmodel"

    def __init__(self, wm_ckpt: Path, ac_ckpt: Path, data_dir: Path,
                 network_config: str, experiment_name: str,
                 modeling_python: Path, device: str = "cpu",
                 slots_per_zone: int | None = None) -> None:
        self.wm_ckpt, self.ac_ckpt = Path(wm_ckpt), Path(ac_ckpt)
        self.data_dir, self.device = Path(data_dir), device
        # The experiment NAME, not a composed Config: the child re-composes it
        # itself with `-c`. The arms differ in `worldmodel.modalities`, so the
        # child must build the architecture the checkpoint was trained with.
        self.experiment_name = experiment_name
        self.modeling_python = Path(modeling_python)
        # Slots follow the sweep (RunConfig.adapter_slots) so a larger network's
        # decoy budget has somewhere to land; None keeps the adapter default.
        self.adapter = (CyberwheelAdapter(network_config=network_config)
                        if slots_per_zone is None else
                        CyberwheelAdapter(network_config=network_config,
                                          slots_per_zone=slots_per_zone))
        self.proc = None
        self.vocab: list[str] = []

    # -- child process ----------------------------------------------------- #
    def _spawn(self) -> None:
        if not self.modeling_python.exists():
            raise RuntimeError(
                f"modeling interpreter not found: {self.modeling_python}. The "
                f"world model cannot run in the cyberwheel venv (torch pin), so "
                f"G5 needs the modeling venv present."
            )
        cmd = [
            str(self.modeling_python), "-u", "-m", "entrypoints.policy_server",
            "-c", self.experiment_name,
            "--wm-ckpt", str(self.wm_ckpt), "--ac-ckpt", str(self.ac_ckpt),
            "--data-dir", str(self.data_dir), "--device", self.device,
        ]
        env = dict(os.environ, PYTHONPATH="src")
        # stderr is INHERITED, not piped: the child's log and tracebacks go
        # straight to our terminal. Piping it without a reader thread is how
        # this deadlocks when the child logs more than a pipe buffer.
        self.proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            text=True, bufsize=1, env=env,
        )
        log.info("spawned policy server: %s", " ".join(cmd[:6]))
        hello = self._rpc({"cmd": "hello"})
        self.vocab = list(hello["vocab"])
        log.info("world-model policy: %d actions %s", len(self.vocab), self.vocab)

    def _rpc(self, req: dict) -> dict:
        p = self.proc
        p.stdin.write(json.dumps(req) + "\n")
        p.stdin.flush()
        line = p.stdout.readline()
        if not line:                      # EOF: the child died
            raise RuntimeError(
                f"policy server exited (code {p.poll()}) while handling "
                f"{req.get('cmd')!r}; its traceback is above on stderr"
            )
        resp = json.loads(line)
        if "error" in resp:
            raise RuntimeError(f"policy server: {resp['error']}")
        return resp

    def close(self) -> None:
        if self.proc is None:
            return
        try:
            self.proc.stdin.write(json.dumps({"cmd": "bye"}) + "\n")
            self.proc.stdin.flush()
            self.proc.wait(timeout=10)
        except Exception:                                    # noqa: BLE001
            self.proc.kill()
        finally:
            self.proc = None

    # -- BluePolicy -------------------------------------------------------- #
    def reset(self, env, rng: random.Random, seed: int | None = None) -> None:
        super().reset(env, rng)
        if self.proc is None:
            self._spawn()
        # vocab key -> env action id, checked against the LIVE mask. The vocab is
        # `<verb>#<id>` (sequences.action_key) and that id layout is assigned in
        # YAML declaration order, so it is only valid on a network with the same
        # subnet count the model was trained on.
        self._to_env = {}
        for j, key in enumerate(self.vocab):
            _verb, _, raw = key.partition("#")
            if raw.isdigit():
                self._to_env[j] = int(raw)
        legal_now = set(_legal(env.blue_action_mask))
        unknown = set(self._to_env.values()) - legal_now
        if unknown:
            raise RuntimeError(
                f"vocab maps to env action ids {sorted(unknown)} that are not "
                f"legal here (legal={sorted(legal_now)}). The checkpoint was "
                f"trained on a network with a different subnet count."
            )
        # Seed the CHILD's torch RNG per episode. The posterior is sampled, so
        # without this G5 is not reproducible -- see policy_server.Session.reset.
        self._rpc({"cmd": "reset", "seed": seed})
        self._prefix: list[Transition] = []
        self._prev_action = None
        self._probs = None

    def record(self, tr: Transition) -> None:
        """Append the completed transition for step t. Called by the eval loop
        AFTER env.step, because a Transition needs the state it led to."""
        self._prefix.append(tr)

    def observe(self, env, obs, info, step) -> None:
        # Nothing to encode before the first completed transition: the adapter
        # needs a Transition, and none exists until a step has been taken. Step 0
        # therefore acts from the RSSM's initial state, exactly what training saw
        # at t=0 (action[0] is all-zero there too).
        vector = None
        if self._prefix:
            ep = self.adapter.adapt(self._prefix)
            vector = ep.observations[-1].values.tolist()     # [N, 5]
        self._probs = self._rpc({
            "cmd": "act", "vector": vector, "prev_action": self._prev_action,
        })["probs"]

    def act(self, step: int, mask, rng: random.Random) -> int:
        legal = _legal(mask)
        # Mask in VOCAB space, then map to the env id. Taking the best LEGAL
        # action rather than a global argmax matters because the vocab is
        # discovered from a multi-network sweep and need not be legal here.
        scores = [(self._probs[j], j) for j in range(len(self.vocab))
                  if self._to_env.get(j) in legal]
        if not scores:
            return legal[0]
        _, j = max(scores)
        # Report what was actually PLAYED, not what the actor preferred -- the
        # posterior must be conditioned on the action the environment saw.
        self._prev_action = j
        return self._to_env[j]


# --------------------------------------------------------------------------- #
def make_policy(spec: str, cfg: RunConfig, args) -> BluePolicy:
    """`spec` is a scripted policy name from sim.blue_policies, or `ppo`, or
    `worldmodel`."""
    if spec == "ppo":
        if not args.ppo_ckpt:
            raise SystemExit("--ppo-ckpt is required to evaluate the ppo policy")
        return PPOPolicy(args.ppo_ckpt, device=args.device)
    if spec == "worldmodel":
        if not (args.wm_ckpt and args.ac_ckpt):
            raise SystemExit("--wm-ckpt and --ac-ckpt are required for worldmodel")
        return WorldModelPolicy(args.wm_ckpt, args.ac_ckpt, Path(args.data_dir),
                                cfg.network_config, args.experiment_name,
                                args.modeling_python, device=args.device,
                                slots_per_zone=cfg.adapter_slots())
    pol = blue_policies.make(spec)
    if spec == "deploy_then_stop":
        # The control's decoy count follows the sweep, not the class default:
        # at max_decoys=5 it is the same 3, and a larger network's control
        # fills the same share of its budget instead of a fixed three decoys.
        pol.k = int(cfg.control_k)
    return pol


def evaluate_policy(spec: str, cfg: RunConfig, args) -> dict:
    """Run one policy for `cfg.num_episodes` episodes and return its true return.

    Seeding mirrors sim/rollout.py exactly -- `env.reset(seed=cfg.seed + ep)`
    and a private `random.Random` for blue -- so every policy faces the SAME
    attacker on the same episode index. Without that the comparison is between
    policies and luck.
    """
    env, network = build_env(cfg)
    policy = make_policy(spec, cfg, args)

    try:
        return _run_episodes(spec, cfg, env, network, policy)
    finally:
        # WorldModelPolicy owns a child process; an exception mid-episode must
        # not leave it orphaned holding a checkpoint in memory.
        getattr(policy, "close", lambda: None)()


def _n_impacted_real(state: dict) -> int:
    """Real (non-decoy) hosts red has impacted, from the final structured state.

    `state_mod.extract` already reads red's knowledge graph -- row["impacted"]
    comes straight from `env.red_agent.history.hosts[name].impacted`
    (state.py:101) -- so this needs no new access to the env.

    `state_mod.summarize`'s `n_impacted` is NOT used: it filters on `present` but
    not on `is_decoy`, and an impacted DECOY is blue winning, not damage. Counting
    it would invert the metric this is meant to provide.
    """
    return sum(1 for h in (state.get("hosts") or {}).values()
               if h.get("present") and h.get("impacted") and not h.get("is_decoy"))


def _run_episodes(spec, cfg, env, network, policy) -> dict:
    returns, lengths, exhausted = [], [], 0
    decoy_limit_hits, decoys_deployed = 0, []
    # DEFENSE, as distinct from decoy engagement. `reward_red_delay` pays +100
    # when red hits a DECOY and has no term at all for red compromising a real
    # host, so the benchmark return measures how much of red's time blue wasted,
    # not how much damage blue prevented. Counting impacted real hosts is the
    # supplementary number that says whether "defending" meant defending.
    hosts_impacted = []

    for ep in range(cfg.num_episodes):
        ep_seed = cfg.seed + ep
        rng = random.Random(ep_seed * 7919 + 13)
        obs, _ = env.reset(seed=ep_seed)
        # Scripted policies take (env, rng); WorldModelPolicy also seeds its
        # child so the sampled posterior is reproducible across runs.
        try:
            policy.reset(env, rng, seed=ep_seed)
        except TypeError:
            policy.reset(env, rng)

        s_t = state_mod.extract(env, obs["blue"])
        total, t = 0.0, 0
        for t in range(cfg.num_steps):
            policy.observe(env, obs, None, t)
            mask = env.blue_action_mask
            a = policy.act(t, mask, rng)
            if not mask[a]:
                raise RuntimeError(f"policy {spec} emitted illegal action {a}")
            try:
                obs, _reward, done, _trunc, info = env.step({"blue": a})
            except (IndexError, KeyError):
                # Red exhausted its target pool. Same terminal condition
                # rollout.py:145-164 documents; the episode's return so far is
                # real and is kept.
                exhausted += 1
                break

            total += float(info.get("blue_reward", 0.0))
            # A failed deploy is the -5000 cliff: DeployDecoyHost returns
            # `decoy_limit_exceeded` once the cap is passed
            # (DeployDecoyHost.py:53-55), and blue_reward_functions.py:13-14
            # charges -5000 for it. Counting them separates "this policy is
            # badly targeted" from "this policy walked off the cliff", which the
            # mean return alone cannot distinguish.
            if (str(info.get("blue_action", "")) == "deploy_decoy"
                    and not info.get("blue_action_success", True)):
                decoy_limit_hits += 1
            s_next = state_mod.extract(env, obs["blue"])
            s_t, s_next = state_mod.align(s_t, s_next)

            if isinstance(policy, WorldModelPolicy):
                policy.record(Transition(
                    episode_id=f"g5/{spec}/ep{ep:04d}", t=t,
                    state=s_t, action=_action_record(info, a), next_state=s_next,
                    alerts=_perfect_alert(env, s_next),
                    meta={"blue_reward": float(info.get("blue_reward", 0.0)),
                          "schema_version": SCHEMA_VERSION},
                ))
            s_t = s_next
            if done:
                break

        n_dec = float((s_t.get("globals") or {}).get("num_decoys_deployed", 0))
        decoys_deployed.append(n_dec)
        returns.append(total)
        lengths.append(t + 1)
        # Ground truth is red's own knowledge graph:
        # env.red_agent.history.hosts[h].impacted (red_agent_base.py:82-111).
        # Host.is_compromised is dead state -- only cyberwheel/legacy/ writes it.
        # Decoys are excluded: an impacted decoy is blue WINNING, and counting it
        # as damage would invert the metric.
        hosts_impacted.append(float(_n_impacted_real(s_t)))

    def stats(xs):
        return {
            "mean": float(statistics.fmean(xs)),
            "median": float(statistics.median(xs)),
            "std": float(statistics.pstdev(xs)) if len(xs) > 1 else 0.0,
            "min": float(min(xs)), "max": float(max(xs)),
        }

    out = {
        "policy": spec,
        "control_k": getattr(policy, "k", None),   # deploy_then_stop only
        "n_episodes": len(returns),
        "return": stats(returns),
        "episode_length": stats(lengths),
        "decoys_deployed": stats(decoys_deployed),
        "hosts_impacted": stats(hosts_impacted) if hosts_impacted else None,
        "decoy_limit_exceeded": decoy_limit_hits,
        "n_episodes_target_exhausted": exhausted,
        "env_summary": env_summary(env, network),
        "returns": returns,          # kept raw so a reader can re-test anything
    }
    log.info("%-12s return mean=%9.1f median=%9.1f std=%8.1f  "
             "hosts_impacted=%4.1f  (n=%d)",
             spec, out["return"]["mean"], out["return"]["median"],
             out["return"]["std"],
             (out["hosts_impacted"] or {}).get("mean", float("nan")),
             len(returns))
    return out


def _ac_sweep(cfg: RunConfig, args, exp) -> int:
    """Score every per-epoch actor in the REAL environment.

    Each epoch is a separate checkpoint written by ac_trainer, evaluated on the
    same seeds as every other policy, so the resulting curve is directly
    comparable to PPO's -- measured return, not imagined.
    """
    ck = Path(exp.paths.ckpt_dir) / "phase1"
    eps = sorted(ck.glob(f"{exp.run.name}_actorcritic_ep*.pt"))
    if not eps:
        log.error("no per-epoch actors in %s -- re-run `wm.sh ac` with the "
                  "current ac_trainer, which writes them", ck)
        return 2
    log.info("AC sweep: %d checkpoints x %d episodes", len(eps), cfg.num_episodes)

    curve = []
    for f in eps:
        args.ac_ckpt = f
        ep = int(f.stem.rsplit("ep", 1)[1])
        r = evaluate_policy("worldmodel", cfg, args)
        curve.append({"epoch": ep, "ckpt": f.name,
                      "mean": r["return"]["mean"], "median": r["return"]["median"],
                      "std": r["return"]["std"], "min": r["return"]["min"],
                      "decoys": r["decoys_deployed"]["mean"],
                      "limit_hits": r["decoy_limit_exceeded"],
                      "returns": r["returns"]})
        log.info("  epoch %2d  measured mean %9.1f", ep, curve[-1]["mean"])

    dest = (Path(args.out) if args.out
            else Path(exp.paths.results_dir) / exp.run.name / "ac_curve.json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(
        {"n_episodes": cfg.num_episodes, "env": cfg.run_id, "curve": curve},
        indent=2, default=str))
    log.info("-> %s", dest)
    return 0


def _ppo_sweep(cfg: RunConfig, args, exp) -> int:
    """Score every PPO checkpoint in the REAL environment -> PPO's learning curve.

    THE SAMPLE-EFFICIENCY BASELINE. Every ratio in the sweep so far is against
    `deploy_then_stop`; this is the first comparison against what a practitioner
    would actually run.

    `rl_handler.save_models` (:252-267) writes TWO files per save: a rolling
    `blue_agent.pt` and an immutable `blue_<global_step>.pt`. The step-tagged
    ones are what make a curve possible -- the x-axis is environment steps read
    straight off the filename, which is the same currency the Dreamer loop
    reports as `env_steps_to_control`.

    Scored on the SAME seeds as every other policy here (`ep_seed = cfg.seed + ep`),
    not with cyberwheel's in-training eval, which calls `env.reset()` with no seed
    at all (rl_trainer.py:106) and so shares no episodes with anything we report.
    """
    d = args.ppo_dir or (REPO / "cyberwheel/cyberwheel/data/models" / args.ppo_exp)
    cks = sorted(Path(d).glob("blue_*.pt"),
                 key=lambda f: int(f.stem.split("_")[1])
                 if f.stem.split("_")[1].isdigit() else -1)
    # `blue_agent.pt` is a duplicate of the last step-tagged save, not a distinct
    # point -- including it would put the same policy on the curve twice.
    cks = [f for f in cks if f.stem.split("_")[1].isdigit()]
    if not cks:
        log.error("no blue_<step>.pt checkpoints in %s", d)
        return 2
    log.info("PPO sweep: %d checkpoints x %d episodes from %s",
             len(cks), cfg.num_episodes, d)

    curve = []
    for f in cks:
        args.ppo_ckpt = f
        step = int(f.stem.split("_")[1])
        r = evaluate_policy("ppo", cfg, args)
        curve.append({"env_steps": step, "ckpt": f.name,
                      "mean": r["return"]["mean"], "median": r["return"]["median"],
                      "std": r["return"]["std"], "min": r["return"]["min"],
                      "decoys": r["decoys_deployed"]["mean"],
                      "limit_hits": r["decoy_limit_exceeded"],
                      "hosts_impacted": (r.get("hosts_impacted") or {}).get("mean"),
                      "returns": r["returns"]})
        log.info("  %9d env steps  measured mean %9.1f", step, curve[-1]["mean"])

    # The control on the same axis: a flat line, since it does not learn.
    ctl = evaluate_policy("deploy_then_stop", cfg, args)
    dest = (Path(args.out) if args.out
            else Path(exp.paths.results_dir) / exp.run.name / "ppo_curve.json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(
        {"n_episodes": cfg.num_episodes, "env": cfg.run_id,
         "experiment": args.ppo_exp, "control_return": ctl["return"]["mean"],
         "curve": curve}, indent=2, default=str))
    log.info("control (deploy_then_stop) = %.1f", ctl["return"]["mean"])
    log.info("-> %s", dest)
    return 0


# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Gate G5: policy return in the real env")
    p.add_argument("--stage", default="g5")          # accepted, ignored (wm.sh passes it)
    p.add_argument("--sweep", type=Path, default=None,
                   help="defaults to cfg.data.sweep")
    # Not a fixed id: `base` points data.sweep at phase0.yaml (`sd_perfect_random`)
    # while the p1_* experiments point at phase1.yaml (`p1_sd_perfect_random`).
    # The two arms are the same ENVIRONMENT -- same network, detector, red
    # strategy and reward functions -- differing only in seed and episode count,
    # so matching on the suffix picks the right one under either experiment.
    p.add_argument("--run-id", default=None,
                   help="sweep entry defining the eval env; default: the "
                        "*sd_perfect_random arm of the experiment's sweep")
    p.add_argument("--policies", nargs="+",
                   default=["inactive", "deploy_then_stop", "worldmodel"])
    p.add_argument("--episodes", type=int, default=30)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--device", default="cpu")
    p.add_argument("--wm-ckpt", type=Path)
    p.add_argument("--ac-ckpt", type=Path)
    p.add_argument("--ppo-ckpt", type=Path)
    p.add_argument("--data-dir", default=None, help="defaults to cfg.paths.data_dir")
    p.add_argument("--out", type=Path, default=None)
    # Evaluate EVERY per-epoch actor checkpoint, not just the final one, so the
    # world model gets a measured learning curve instead of a single point.
    p.add_argument("--ac-sweep", action="store_true")
    # Same idea for PPO: every `blue_<global_step>.pt` scored on identical seeds,
    # giving return-vs-environment-steps for the baseline. 25 already exist for
    # G5_PARITY, so the in-distribution curve costs no training.
    p.add_argument("--ppo-sweep", action="store_true")
    p.add_argument("--ppo-exp", default="G5_PARITY",
                   help="experiment name under cyberwheel/data/models/")
    p.add_argument("--ppo-dir", type=Path, default=None,
                   help="explicit checkpoint dir; overrides --ppo-exp")
    # The world model CANNOT be imported here: cyberwheel pins torch 2.2.1 and
    # models/blocks.py needs nn.RMSNorm (torch >= 2.4). It runs as a child in the
    # modeling venv -- see WorldModelPolicy and eval/policy_server.py.
    p.add_argument("--modeling-python", type=Path,
                   default=REPO / ".venvs/modeling/bin/python")
    # `-c <experiment>` plus Hydra key=value overrides, exactly as every other
    # entrypoint. This is not cosmetic: the world model must be REBUILT with the
    # config that trained it before its weights can be loaded, and the arms
    # differ in `worldmodel.modalities`. Defaulting to `base` regardless of the
    # checkpoint would silently construct a vector model for the VLM arm.
    schema.add_cli(p)
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    exp = schema.from_cli(args)
    args.experiment_name = args.config       # the child re-composes it with -c
    ck = Path(exp.paths.ckpt_dir) / "phase1"
    args.wm_ckpt = args.wm_ckpt or ck / f"{exp.run.name}.pt"
    args.ac_ckpt = args.ac_ckpt or ck / f"{exp.run.name}_actorcritic.pt"
    args.data_dir = args.data_dir or exp.paths.data_dir
    args.sweep = args.sweep or (REPO / exp.data.sweep)
    log.info("experiment %s  wm=%s  ac=%s", exp.run.name, args.wm_ckpt.name,
             args.ac_ckpt.name)

    configs = {c.run_id: c for c in load_sweep(args.sweep)}
    run_id = args.run_id
    if run_id is None:
        match = [k for k in sorted(configs) if k.endswith("sd_perfect_random")]
        if not match:
            p.error(f"no *sd_perfect_random arm in {args.sweep}; pass --run-id "
                    f"explicitly. have {sorted(configs)}")
        run_id = match[0]
    if run_id not in configs:
        p.error(f"unknown run-id {run_id!r}; have {sorted(configs)}")
    cfg = configs[run_id]
    cfg.num_episodes = args.episodes
    if args.steps is not None:
        cfg.num_steps = args.steps
    if args.seed is not None:
        cfg.seed = args.seed

    log.info("G5 env: %s  seed=%d  episodes=%d  steps=%d",
             cfg.run_id, cfg.seed, cfg.num_episodes, cfg.num_steps)

    if args.ac_sweep:
        return _ac_sweep(cfg, args, exp)
    if args.ppo_sweep:
        return _ppo_sweep(cfg, args, exp)

    results = {spec: evaluate_policy(spec, cfg, args) for spec in args.policies}

    # SANITY BEFORE VERDICT.
    #
    # The obvious check -- "a decoy-deploying policy must beat do-nothing" -- is
    # WRONG here, and measuring it is what showed why. `decoy_heavy` scores
    # about -86k: it deploys with p=0.75 every step against `max_decoys: 5`, so
    # once past the cap every further deploy returns `decoy_limit_exceeded` and
    # costs -5000 (DeployDecoyHost.py:53-55, blue_reward_functions.py:13-14).
    # Measured: 52 limit hits in 3x30 steps. It is a DATA-DIVERSITY policy from
    # the rollout sweep, never a competent defender, and it is kept here as a
    # cliff-behaviour reference rather than a bar.
    #
    # The real shape of this reward: doing nothing scores exactly 0, the upside
    # is +100 per decoy red touches, and the downside is a -5000 cliff. So
    # `inactive` is a genuinely strong baseline and beating it is the first
    # thing any learned policy has to do.
    #
    # What IS worth asserting is that the harness is reading reward at all --
    # an all-zero table is indistinguishable from `info["blue_reward"]` being
    # missing, which would silently make every policy look identical.
    nonzero = any(r["return"]["mean"] != 0.0 for r in results.values())
    floor = results.get("inactive", {}).get("return", {}).get("mean")
    reward_plumbed = nonzero or len(results) == 1
    if not reward_plumbed:
        log.error("SANITY FAILED: every policy returned exactly 0 -- "
                  "info['blue_reward'] is probably not being read")
    if floor is not None and floor != 0.0:
        log.warning("`inactive` returned %.1f, expected exactly 0 (it deploys "
                    "nothing, so no +100 and no penalty is reachable)", floor)

    wm = results.get("worldmodel", {}).get("return", {}).get("mean")
    ppo = results.get("ppo", {}).get("return", {}).get("mean")
    # THE zero-shot number. Cyberwheel has no absolute "solved" threshold the way
    # LunarLander has 200: the reward function, episode length, network and red
    # strategy are all config choices, so a raw return means nothing on its own.
    # `deploy_then_stop` is the per-config yardstick -- a strategy-AGNOSTIC
    # heuristic that fills the decoy budget and stops, so it costs the same on
    # every attacker. The ratio is what is comparable across families.
    control = results.get("deploy_then_stop", {}).get("return", {}).get("mean")
    ratio = (wm / control) if (wm is not None and control) else None
    if ratio is not None:
        log.info("RATIO TO CONTROL: %.3f  (worldmodel %.1f / deploy_then_stop %.1f)",
                 ratio, wm, control)
    elif wm is not None:
        log.warning("no `deploy_then_stop` in --policies -- there is no yardstick "
                    "for this config, so the raw return is not interpretable "
                    "across attacker families")
    # Beating PPO is the README's stated bar, but a policy that loses to doing
    # nothing is not a defender whatever it does relative to PPO, so both must
    # hold.
    verdict = None
    if wm is not None and ppo is not None:
        beats_ppo, beats_floor = wm >= ppo, (floor is None or wm >= floor)
        verdict = "PASS" if (beats_ppo and beats_floor) else "FAIL"

    out = {
        "gate": "G5",
        "env": cfg.to_dict(),
        "env_summary": next(iter(results.values()))["env_summary"] if results else None,
        "reward_plumbed": reward_plumbed,
        "do_nothing_floor": floor,
        "worldmodel_return": wm,
        "ppo_return": ppo,
        "control_return": control,
        "ratio_to_control": ratio,
        "verdict": verdict,
        "policies": results,
    }
    dest = (Path(args.out) if args.out
            else Path(exp.paths.results_dir) / exp.run.name / "g5.json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2, default=str))
    log.info("-> %s", dest)
    if ppo is None:
        log.warning("no PPO checkpoint evaluated -- G5 is INCOMPLETE, not passed. "
                    "Pass --policies ... ppo --ppo-ckpt <blue_agent.pt>.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
