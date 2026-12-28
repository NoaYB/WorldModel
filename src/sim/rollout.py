"""Task 4 — trajectory generation. RUNS ONLY IN .venvs/cyberwheel.

Drives CyberwheelRL directly (see env_factory.py for why not the stock runners)
and writes one Transition per step to data/trajectories/{run_id}/ep{NNNN}.jsonl.

Usage:
    python -m sim.rollout --sweep src/configs/runs/phase0.yaml --data-root data
    python -m sim.rollout --run-id quick --episodes 5 --steps 30
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import time
from dataclasses import fields as dc_fields
from pathlib import Path

import yaml

from handoff import io as hio
from handoff.schema import SCHEMA_VERSION, Transition, field_spec_document
from sim import blue_policies, state as state_mod
from sim.env_factory import RunConfig, build_env, env_summary

REPO = Path(__file__).resolve().parents[2]


def _cyberwheel_commit() -> str:
    try:
        return subprocess.run(
            ["git", "-C", str(REPO / "cyberwheel"), "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=10).stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def _perfect_alert(env, next_state: dict) -> list[dict]:
    """This step's alerts, both pre- and post-detector.

    The PERFECT alert (what red actually generated) comes off
    red_agent.history.red_action_history[-1].detector_alert. Whether blue SAW it
    is the alert_now bit in next_state -- alert_now is cleared and rewritten
    every step (blue_observation.py:43-44), so next_state's alert_now is exactly
    this step's detections.

    Recording both is what makes the detector's noise measurable rather than
    invisible, which matters because the detector configs are a diversity axis.
    """
    hist = getattr(env.red_agent, "history", None)
    raw = getattr(hist, "red_action_history", None) if hist else None
    if not raw:
        return []
    alert = getattr(raw[-1], "detector_alert", None)
    if alert is None:
        return []

    src = getattr(alert, "src_host", None)
    src_name = str(getattr(src, "name", "")) if src is not None else ""
    dst = [str(getattr(h, "name", "")) for h in (getattr(alert, "dst_hosts", None) or [])]
    techniques = [str(t) for t in (getattr(alert, "techniques", None) or [])]
    services = [str(getattr(s, "name", s)) for s in (getattr(alert, "services", None) or [])]

    detected = bool(next_state["hosts"].get(src_name, {}).get("alert_now", False))
    return [{
        "src_host": src_name,
        "dst_hosts": dst,
        "techniques": techniques,
        "services": services,
        "detected": detected,
    }]


def _action_record(info: dict, blue_id: int) -> dict:
    """Blue's action is what a real defender knows. Red's is NOT observable and
    is logged only so the '+red-action oracle' diagnostic (ARCHITECTURE.md 7,
    decision 3) can run without regenerating data."""
    return {
        "blue": {
            "id": int(blue_id),
            "name": str(info.get("blue_action", "")),
            "target": (None if info.get("blue_action_target") is None
                       else str(info.get("blue_action_target"))),
            "success": bool(info.get("blue_action_success", False)),
        },
        "red": {
            "name": str(info.get("red_action", "")),
            "src": str(info.get("red_action_src", "")),
            "dst": str(info.get("red_action_dst", "")),
            "success": bool(info.get("red_action_success", False)),
        },
    }


def generate_run(cfg: RunConfig, data_root: Path, verbose: bool = True) -> dict:
    """One run = one (network, red strategy, detector, blue policy) combination
    over `cfg.num_episodes` episodes."""
    t_start = time.time()
    env, network = build_env(cfg)
    summary = env_summary(env, network)
    policy = blue_policies.make(cfg.blue_policy)

    out_dir = hio.traj_dir(data_root, cfg.run_id)
    hio.ensure_dir(out_dir)
    frames = hio.frames_dir(data_root, cfg.run_id)
    texts = hio.text_dir(data_root, cfg.run_id)

    commit = _cyberwheel_commit()
    n_transitions = 0
    n_changed = 0
    n_exhausted = 0          # episodes ended early by red exhausting its targets
    all_states: list[dict] = []

    if verbose:
        print(f"[{cfg.run_id}] {summary['red_agent_class']}/{cfg.red_strategy} "
              f"detector={cfg.detector_config} blue={cfg.blue_policy} "
              f"hosts={summary['n_hosts']}")

    for ep in range(cfg.num_episodes):
        ep_seed = cfg.seed + ep
        # env.reset(seed=...) calls cyberwheel's set_seed, which reseeds the
        # GLOBAL random module -- that is what makes red reproducible. We keep a
        # private Random for blue so our policy stream is independent of it.
        rng = random.Random(ep_seed * 7919 + 13)

        obs, _ = env.reset(seed=ep_seed)
        policy.reset(env, rng)

        episode_id = f"{cfg.run_id}/ep{ep:04d}"
        s_t = state_mod.extract(env, obs["blue"])

        with hio.TrajectoryWriter(hio.episode_path(data_root, cfg.run_id, ep)) as w:
            for t in range(cfg.num_steps):
                mask = env.blue_action_mask
                a = policy.act(t, mask, rng)
                if not mask[a]:
                    raise RuntimeError(
                        f"policy {cfg.blue_policy} emitted illegal action {a}")

                try:
                    obs, reward, done, _trunc, info = env.step({"blue": a})
                except (IndexError, KeyError) as e:
                    # RED EXHAUSTED ITS TARGET POOL -- a terminal condition, not
                    # a bug in our code. Every red strategy selects via
                    # HybridSetList.get_random(), which is a bare
                    # random.choice(self.data_list) with NO empty guard
                    # (hybrid_set_list.py:45-52). So DFSImpact raises IndexError
                    # once unimpacted_hosts drains (dfs_impact.py:22), and
                    # ServerDowntime does the same when unimpacted_servers AND
                    # unknowns are both empty.
                    #
                    # Semantically the attacker has nothing left to attack, so we
                    # end the episode and keep every transition up to this point.
                    # Crashing the run instead would throw away good data and
                    # would silently bias the dataset AWAY from fully-compromised
                    # end states -- exactly the rare states the gate cares about.
                    n_exhausted += 1
                    if verbose and n_exhausted <= 3:
                        print(f"  [ep {ep} t={t}] red target pool exhausted "
                              f"({type(e).__name__}); ending episode early")
                    break
                s_next = state_mod.extract(env, obs["blue"])

                # Decoys appear/disappear mid-episode, so the two states can
                # disagree about which hosts exist. Align before diffing.
                s_t, s_next = state_mod.align(s_t, s_next)

                tr = Transition(
                    episode_id=episode_id,
                    t=t,
                    state=s_t,
                    action=_action_record(info, a),
                    next_state=s_next,
                    alerts=_perfect_alert(env, s_next),
                    meta={
                        "run_id": cfg.run_id,
                        "seed": ep_seed,
                        "red_agent_class": cfg.red_agent_class,
                        "red_strategy": cfg.red_strategy,
                        "blue_policy": cfg.blue_policy,
                        "detector_config": cfg.detector_config,
                        "network_config": cfg.network_config,
                        "network_name": network.name,
                        "blue_reward": float(info.get("blue_reward", 0.0)),
                        "red_reward": float(info.get("red_reward", 0.0)),
                        # Paths are DERIVED from (episode_id, t), so the render
                        # stage just writes to them -- no JSONL rewrite needed.
                        "frame_path": str(frames / f"ep{ep:04d}_t{t:03d}.png"),
                        "text_path": str(texts / f"ep{ep:04d}_t{t:03d}.txt"),
                        "cyberwheel_commit": commit,
                        "schema_version": SCHEMA_VERSION,
                    },
                )
                w.write(tr)
                n_transitions += 1
                if tr.is_changed():
                    n_changed += 1
                if len(all_states) < 4000:      # vocabulary sample, bounded
                    all_states.append(s_next)

                s_t = s_next
                if done:
                    break

        if verbose and (ep + 1) % max(1, cfg.num_episodes // 5) == 0:
            print(f"  ep {ep+1}/{cfg.num_episodes}  "
                  f"transitions={n_transitions} changed={n_changed}")

    # -- run-level artifacts -------------------------------------------------
    hio.write_json(out_dir / "run_config.json", {
        "run_config": cfg.to_dict(),
        "env_summary": summary,
        "cyberwheel_commit": commit,
        "schema_version": SCHEMA_VERSION,
        "python": sys.version.split()[0],
        "wall_seconds": round(time.time() - t_start, 1),
    })
    hio.write_json(out_dir / "field_spec.json",
                   field_spec_document(state_mod.host_vocabs(all_states)))

    rate = n_changed / n_transitions if n_transitions else 0.0
    if verbose:
        print(f"[{cfg.run_id}] done: {n_transitions} transitions, "
              f"{n_changed} changed ({rate:.1%}), "
              f"{n_exhausted}/{cfg.num_episodes} episodes ended on target "
              f"exhaustion, {time.time()-t_start:.1f}s")
    return {
        "run_id": cfg.run_id,
        "n_transitions": n_transitions,
        "n_changed": n_changed,
        "changed_rate": rate,
        "n_episodes_target_exhausted": n_exhausted,
        "env_summary": summary,
    }


def load_sweep(path: Path) -> list[RunConfig]:
    """A sweep YAML is {defaults: {...}, runs: [{...}, ...]}; each run entry
    overrides defaults. Unknown keys are rejected loudly rather than ignored."""
    with open(path) as f:
        doc = yaml.safe_load(f)
    valid = {f.name for f in dc_fields(RunConfig)}
    defaults = doc.get("defaults", {}) or {}
    out = []
    for entry in doc.get("runs", []) or []:
        merged = {**defaults, **entry}
        bad = set(merged) - valid
        if bad:
            raise ValueError(f"unknown RunConfig keys in sweep {path}: {sorted(bad)}")
        if "target_channels" in merged:
            merged["target_channels"] = tuple(merged["target_channels"])
        out.append(RunConfig(**merged))
    ids = [c.run_id for c in out]
    if len(set(ids)) != len(ids):
        raise ValueError(f"duplicate run_id in sweep: {ids}")
    return out


def main() -> int:
    p = argparse.ArgumentParser(description="Generate Cyberwheel trajectories.")
    p.add_argument("--sweep", type=Path, help="sweep YAML (src/configs/runs/*.yaml)")
    p.add_argument("--data-root", type=Path, default=REPO / "data")
    p.add_argument("--run-id", type=str, help="single-run mode: run id")
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--red-strategy", type=str, default="ServerDowntime")
    p.add_argument("--blue-policy", type=str, default="random_legal")
    p.add_argument("--detector", type=str, default="perfect_detector.yaml")
    p.add_argument("--network", type=str, default="15-host-network.yaml")
    args = p.parse_args()

    if args.sweep:
        configs = load_sweep(args.sweep)
    elif args.run_id:
        configs = [RunConfig(
            run_id=args.run_id, seed=args.seed,
            num_episodes=args.episodes, num_steps=args.steps,
            red_strategy=args.red_strategy, blue_policy=args.blue_policy,
            detector_config=args.detector, network_config=args.network)]
    else:
        p.error("need --sweep or --run-id")

    results = [generate_run(c, args.data_root) for c in configs]

    total = sum(r["n_transitions"] for r in results)
    changed = sum(r["n_changed"] for r in results)
    print(f"\nTOTAL: {total} transitions across {len(results)} run(s); "
          f"{changed} changed ({changed/total:.1%})" if total else "\nTOTAL: 0")

    if total and changed == 0:
        print("\nWARNING: zero changed transitions. Persist wins by definition "
              "and the gate cannot be evaluated. Check the red strategy/config.",
              file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
