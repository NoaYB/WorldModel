"""GNN-PPO online loop. RUNS ONLY IN .venvs/modeling.

The world-model arm's loop (`online/driver.py`) with the learner swapped:

    collect one episode with the current policy (sampled, legality-masked)
      -> every `ppo.rollout_episodes` episodes: GAE + clipped-surrogate PPO update
      -> one history row per episode, same JSON as the world-model runs

Same env child (`sim/env_server.py` over the JSONL pipe), same `[N, 5]` observation
and legality mask, same seeds, same episode budget and the same crossing metric
(trailing-10 training return vs the control). No replay, no random prefill, no
imagination: PPO is on-policy, so every one of its episodes is collected by the
policy being trained and every environment step is charged to the budget exactly
as the world-model arm's prefill + trained episodes are.

The output file keeps the `dreamer_<run.name>_<run_id>.json` name so
`eval/final_report.runs_for(prefix="gp")` and every table/figure read it unchanged.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import numpy as np
import torch

from eval.sweep_table import crossing_iteration
from models.build import load_edge_index
from models.ppo_agent import GNNPPOAgent, gae
from online.driver import EnvClient, _at_crossing, _control_return, _steps_to_control

log = logging.getLogger("gnnppo")
REPO = Path(__file__).resolve().parents[2]


def _vocab(data_dir: str | Path) -> list[str]:
    return json.loads((Path(data_dir) / "phase1" / "meta.json").read_text())["action_vocab"]


def collect_episode(env: EnvClient, agent: GNNPPOAgent, device: str) -> tuple[dict, float, dict]:
    """One episode with the CURRENT policy, sampling legal actions.

    Mirrors `driver.collect_episode` step for step (reset -> act on s_t -> step),
    minus the RSSM state. Returns the per-step storage for PPO plus the scalar
    return and the same `info` the world-model loop records.
    """
    r = env.rpc({"cmd": "reset"})
    vector, mask = r["vector"], r["mask"]
    total, info = 0.0, {"decoy_limit_exceeded": 0, "steps": 0}
    obs_l, mask_l, act_l, logp_l, val_l, rew_l = [], [], [], [], [], []
    n_actions = agent.n_actions
    while True:
        if vector is None:
            # The reset reply carries no observation (see env_server.reset): act
            # from an all-zero frame, exactly as the world-model arm acts from its
            # initial state before the first observation arrives.
            vec_np = np.zeros((env.hello["n_nodes"], 5), np.float32)
        else:
            vec_np = np.asarray(vector, dtype=np.float32)
        mask_np = np.asarray(mask, dtype=bool)
        if mask_np.shape[0] != n_actions:
            raise RuntimeError(f"mask has {mask_np.shape[0]} entries, agent has {n_actions} actions")
        if not mask_np.any():
            raise RuntimeError("no legal action in the mask")
        vec = torch.from_numpy(vec_np).unsqueeze(0).to(device)
        m = torch.from_numpy(mask_np).unsqueeze(0).to(device)
        j, logp, val = agent.act(vec, m)
        r = env.rpc({"cmd": "step", "action": j})
        rew = float(r["reward"])
        obs_l.append(vec_np); mask_l.append(mask_np); act_l.append(j)
        logp_l.append(logp); val_l.append(val); rew_l.append(rew)
        total += rew
        info["steps"] += 1
        info["decoy_limit_exceeded"] += int(r["info"].get("decoy_limit_exceeded", False))
        vector, mask = r["vector"], r["mask"]
        if r["done"] or vector is None:
            break
    dones = np.zeros(len(rew_l), np.float32); dones[-1] = 1.0
    ep = {"obs": np.stack(obs_l), "mask": np.stack(mask_l), "action": np.asarray(act_l, np.int64),
          "logp": np.asarray(logp_l, np.float32), "value": np.asarray(val_l, np.float32),
          "reward": np.asarray(rew_l, np.float32), "done": dones}
    return ep, total, info


def ppo_update(agent: GNNPPOAgent, opt: torch.optim.Optimizer, episodes: list[dict],
               cfg, device: str, rng: np.random.Generator) -> dict:
    """Clipped-surrogate PPO (CleanRL form) over the stored rollout."""
    cat = {k: np.concatenate([e[k] for e in episodes]) for k in episodes[0]}
    T = cat["reward"].shape[0]
    adv, ret = gae(torch.from_numpy(cat["reward"]), torch.from_numpy(cat["value"]),
                   torch.from_numpy(cat["done"]), cfg.gamma, cfg.gae_lambda)
    obs = torch.from_numpy(cat["obs"]).to(device)
    mask = torch.from_numpy(cat["mask"]).to(device)
    act = torch.from_numpy(cat["action"]).to(device)
    old_logp = torch.from_numpy(cat["logp"]).to(device)
    old_val = torch.from_numpy(cat["value"]).to(device)
    adv, ret = adv.to(device), ret.to(device)
    mb = max(T // cfg.minibatches, 1)
    logs = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "approx_kl": 0.0,
            "clipfrac": 0.0, "steps": T}
    n_mb = 0
    for _ in range(cfg.epochs):
        idx = rng.permutation(T)
        for s in range(0, T, mb):
            b_all = torch.from_numpy(idx[s:s + mb]).to(device)
            a_all = adv[b_all]
            if cfg.norm_adv and a_all.numel() > 1:
                a_all = (a_all - a_all.mean()) / (a_all.std() + 1e-8)
            # Gradient accumulation over chunks of <= micro_steps env steps: the
            # chunk losses weighted by chunk/minibatch size sum to the minibatch
            # mean loss exactly; only the peak activation memory shrinks (the GAT
            # over 331 nodes x 335 steps OOMs at N=100 without it).
            chunk = (cfg.micro_steps if cfg.micro_steps and cfg.micro_steps < b_all.numel()
                     else b_all.numel())
            opt.zero_grad(set_to_none=True)
            acc = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0,
                   "approx_kl": 0.0, "clipfrac": 0.0}
            for c0 in range(0, b_all.numel(), chunk):
                b, a = b_all[c0:c0 + chunk], a_all[c0:c0 + chunk]
                w = b.numel() / b_all.numel()
                logp, ent, val = agent.evaluate(obs[b], mask[b], act[b])
                ratio = torch.exp(logp - old_logp[b])
                pg = torch.max(-a * ratio, -a * torch.clamp(ratio, 1 - cfg.clip, 1 + cfg.clip)).mean()
                if cfg.clip_vloss:
                    v_clip = old_val[b] + torch.clamp(val - old_val[b], -cfg.clip, cfg.clip)
                    v_loss = 0.5 * torch.max((val - ret[b]) ** 2, (v_clip - ret[b]) ** 2).mean()
                else:
                    v_loss = 0.5 * ((val - ret[b]) ** 2).mean()
                ((pg - cfg.ent_coef * ent.mean() + cfg.vf_coef * v_loss) * w).backward()
                with torch.no_grad():
                    acc["policy_loss"] += float(pg) * w; acc["value_loss"] += float(v_loss) * w
                    acc["entropy"] += float(ent.mean()) * w
                    acc["approx_kl"] += float(((ratio - 1) - torch.log(ratio)).mean()) * w
                    acc["clipfrac"] += float(((ratio - 1).abs() > cfg.clip).float().mean()) * w
            torch.nn.utils.clip_grad_norm_(agent.parameters(), cfg.max_grad_norm)
            opt.step()
            for k, v in acc.items():
                logs[k] += v
            n_mb += 1
    for k in ("policy_loss", "value_loss", "entropy", "approx_kl", "clipfrac"):
        logs[k] /= max(n_mb, 1)
    return logs


def run(cfg, args) -> int:
    device = cfg.compute.device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg.compute.seed)
    np.random.seed(cfg.compute.seed)
    rng = np.random.default_rng(cfg.compute.seed)
    if "graph" not in tuple(cfg.worldmodel.modalities):
        raise RuntimeError("gnnppo needs the graph modality (use -c gp_graph)")

    vocab = _vocab(cfg.paths.data_dir)
    env = EnvClient(Path(args.cyberwheel_python), vocab, args.run_id, args.sweep,
                    args.steps, args.seed)
    if env.hello["vocab"] != vocab:
        env.close()
        raise RuntimeError("env vocab differs from meta.json vocab")
    w = cfg.worldmodel
    agent = GNNPPOAgent(n_fields=w.n_fields, dim=w.dim,
                        edge_index=load_edge_index(cfg.paths.data_dir, ["graph"]),
                        gnn_layers=w.gnn_layers, gnn_heads=w.gnn_heads, gnn_conv=w.gnn_conv,
                        fusion_depth=w.fusion_depth, n_head=w.n_head,
                        n_actions=len(vocab), hidden=cfg.ppo.hidden, depth=cfg.ppo.depth).to(device)
    opt = torch.optim.AdamW(agent.parameters(), lr=cfg.ppo.lr, eps=1e-5)
    n_params = sum(p.numel() for p in agent.parameters())
    log.info("GNN-PPO agent: %d params, %d actions, %d nodes, device %s",
             n_params, len(vocab), env.hello.get("n_nodes"), device)

    res_dir = Path(cfg.paths.results_dir) / cfg.run.name
    res_dir.mkdir(parents=True, exist_ok=True)
    env_run = env.hello["env"]["run_id"]
    out_name = f"dreamer_{cfg.run.name}_{env_run}.json"
    control = _control_return(cfg, env_run, args.control_return)
    ck_dir = Path(cfg.paths.ckpt_dir) / "phase1"
    ck_dir.mkdir(parents=True, exist_ok=True)

    history: list[dict] = []
    rollout: list[dict] = []
    t0 = time.time()
    ppo_logs: dict = {}
    try:
        for it in range(args.iterations):
            t_it = time.time()
            ep, ret, info = collect_episode(env, agent, device)
            t_collect = time.time() - t_it
            rollout.append(ep)
            assert env.hello["vocab"] == vocab, "action vocabulary drifted"
            if len(rollout) >= cfg.ppo.rollout_episodes:
                ppo_logs = ppo_update(agent, opt, rollout, cfg.ppo, device, rng)
                rollout = []
            row = {"iteration": it, "return": ret, "episodes": it + 1,
                   "prefill": False,
                   "elapsed_s": round(time.time() - t0, 2),
                   "collect_s": round(t_collect, 3),
                   "train_s": round(time.time() - t_it - t_collect, 3),
                   "gpu_mem_mb": (round(torch.cuda.max_memory_allocated() / 2**20, 1)
                                  if str(device).startswith("cuda") else None),
                   "env_steps": info["steps"],
                   "steps": info["steps"],
                   "decoy_limit_exceeded": info["decoy_limit_exceeded"],
                   **{f"ppo_{k}": v for k, v in ppo_logs.items()}}
            history.append(row)
            log.info("it %4d  return %9.1f  %s", it, ret,
                     f"pg {ppo_logs.get('policy_loss', float('nan')):.3f} "
                     f"kl {ppo_logs.get('approx_kl', float('nan')):.4f}" if ppo_logs else "")
            if cfg.ppo.ckpt_every and (it + 1) % cfg.ppo.ckpt_every == 0:
                ck = ck_dir / f"{cfg.run.name}_gnnppo_it{it:05d}.pt"
                tmp = ck.with_suffix(".pt.tmp")
                try:
                    torch.save({"agent": agent.state_dict(), "opt": opt.state_dict(),
                                "iteration": it}, tmp)
                    tmp.replace(ck)
                    for stale in sorted(ck_dir.glob(f"{cfg.run.name}_gnnppo_it*.pt"))[:-max(args.keep_last, 1)]:
                        if args.keep_last:
                            stale.unlink(missing_ok=True)
                except OSError as e:
                    tmp.unlink(missing_ok=True)
                    log.error("checkpoint failed (%s); continuing", e)
            (res_dir / out_name).write_text(json.dumps(
                {"config": {"learner": "gnnppo", "iterations": args.iterations,
                            "rollout_episodes": cfg.ppo.rollout_episodes,
                            "ppo": {k: getattr(cfg.ppo, k) for k in
                                    ("epochs", "minibatches", "lr", "gamma", "gae_lambda", "clip",
                                     "ent_coef", "vf_coef", "max_grad_norm", "norm_adv", "clip_vloss")},
                            "run_id": env_run, "experiment": cfg.run.name,
                            "n_seeded": 0, "n_params": n_params,
                            "n_nodes": env.hello.get("n_nodes"),
                            "n_actions": len(vocab),
                            "env_summary": env.hello.get("env")},
                 "control_return": control,
                 "episodes_to_control": crossing_iteration(history, control),
                 "seconds_to_control": _at_crossing(history, control, "elapsed_s"),
                 "env_steps_to_control": _steps_to_control(history, control),
                 "total_seconds": history[-1].get("elapsed_s"),
                 "history": history}, indent=2, default=str))
    finally:
        env.close()
    cross = crossing_iteration(history, control)
    if control is not None and cross is not None:
        log.info("CROSSED the control (%.1f) at episode %d, %d env steps",
                 control, cross, _steps_to_control(history, control) or -1)
    log.info("done: %d episodes in %.0fs -> %s", len(history), time.time() - t0, res_dir / out_name)
    return 0
