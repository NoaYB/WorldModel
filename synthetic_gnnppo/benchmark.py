"""CPU-only GNN-PPO integration benchmark for synthetic ring signal classification."""
import argparse
import hashlib
import json
import math
import platform
import resource
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch_geometric

from models.ppo_agent import GNNPPOAgent, gae

NODES = 15
FIELDS = 2
CLASSES = 2


@dataclass(frozen=True)
class Config:
    seed: int = 172
    rounds: int = 2
    episodes_per_round: int = 2
    horizon: int = 8
    epochs: int = 2
    minibatch: int = 8
    width: int = 16
    learning_rate: float = 3e-4
    gamma: float = .99
    gae_lambda: float = .95
    clip: float = .2
    value_weight: float = .5
    entropy_weight: float = .01
    gradient_limit: float = .5

    def __post_init__(self):
        for name in ("rounds", "episodes_per_round", "horizon", "epochs", "minibatch", "width"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.width % 4:
            raise ValueError("width must be divisible by four")


def ring_edges():
    nodes = torch.arange(NODES)
    return torch.stack((nodes, (nodes + 1) % NODES))


class SignalRing:
    """Classify whether two marked nodes are adjacent on a fixed ring."""

    def __init__(self, horizon, generator):
        self.horizon = horizon
        self.generator = generator
        self.remaining = 0

    def _sample(self):
        anchor = int(torch.randint(NODES, (), generator=self.generator))
        self.label = int(torch.randint(CLASSES, (), generator=self.generator))
        offset = 1 if self.label else int(torch.randint(2, NODES - 1, (), generator=self.generator))
        observation = torch.zeros(NODES, FIELDS)
        observation[anchor, 0] = 1
        observation[(anchor + offset) % NODES, 1] = 1
        return observation

    def reset(self):
        self.remaining = self.horizon
        return self._sample()

    def step(self, label):
        if not self.remaining or label not in range(CLASSES):
            raise ValueError("step requires an active episode and a valid class")
        self.remaining -= 1
        reward = float(label == self.label)
        done = self.remaining == 0
        return (None if done else self._sample()), reward, done


def make_agent(config):
    return GNNPPOAgent(
        n_fields=FIELDS, dim=config.width, edge_index=ring_edges(),
        gnn_layers=2, gnn_heads=2, gnn_conv="gat", fusion_depth=1,
        n_head=2, n_actions=CLASSES, hidden=config.width, depth=2,
    )


def collect(agent, environment, episodes):
    observations, masks, actions, log_probs, values, rewards, terminals = ([] for _ in range(7))
    mask = torch.ones(1, CLASSES, dtype=torch.bool)
    for _ in range(episodes):
        observation = environment.reset()
        done = False
        while not done:
            action, log_prob, value = agent.act(observation.unsqueeze(0), mask)
            observations.append(observation)
            masks.append(mask[0])
            actions.append(action)
            log_probs.append(log_prob)
            values.append(value)
            observation, reward, done = environment.step(action)
            rewards.append(reward)
            terminals.append(done)
    return {
        "observations": torch.stack(observations), "masks": torch.stack(masks),
        "actions": torch.tensor(actions), "log_probs": torch.tensor(log_probs),
        "values": torch.tensor(values), "rewards": torch.tensor(rewards),
        "terminals": torch.tensor(terminals),
    }


def update(agent, optimizer, batch, config, generator):
    advantages, returns = gae(batch["rewards"], batch["values"], batch["terminals"],
                              config.gamma, config.gae_lambda)
    advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
    losses = []
    for _ in range(config.epochs):
        for indices in torch.randperm(len(advantages), generator=generator).split(config.minibatch):
            log_prob, entropy, value = agent.evaluate(
                batch["observations"][indices], batch["masks"][indices], batch["actions"][indices],
            )
            ratio = (log_prob - batch["log_probs"][indices]).exp()
            clipped_ratio = ratio.clamp(1 - config.clip, 1 + config.clip)
            policy_loss = -torch.minimum(ratio * advantages[indices],
                                         clipped_ratio * advantages[indices]).mean()
            value_loss = .5 * (value - returns[indices]).square().mean()
            loss = policy_loss + config.value_weight * value_loss - config.entropy_weight * entropy.mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                agent.parameters(), config.gradient_limit, error_if_nonfinite=True,
            )
            optimizer.step()
            losses.append((float(policy_loss.detach()), float(value_loss.detach()),
                           float(entropy.detach().mean()), float(grad_norm)))
    return dict(zip(("policy_loss", "value_loss", "entropy", "gradient_norm"),
                    (sum(values) / len(values) for values in zip(*losses)))) | {
        "optimizer_steps": len(losses),
    }


def save_checkpoint(path, agent, optimizer, config):
    with path.open("xb") as stream:
        torch.save({"format_version": 1, "config": asdict(config), "model": agent.state_dict(),
                    "optimizer": optimizer.state_dict()}, stream)


def load_checkpoint(path):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload["format_version"] != 1:
        raise ValueError("unsupported checkpoint version")
    config = Config(**payload["config"])
    agent = make_agent(config)
    agent.load_state_dict(payload["model"])
    optimizer = torch.optim.Adam(agent.parameters(), lr=config.learning_rate)
    optimizer.load_state_dict(payload["optimizer"])
    return agent, optimizer, config


def state_digest(agent):
    digest = hashlib.sha256()
    for name, tensor in agent.state_dict().items():
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def run(config, checkpoint=None):
    start_wall, start_cpu = time.perf_counter(), time.process_time()
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(config.seed)
        agent = make_agent(config)
        initial_digest = state_digest(agent)
        optimizer = torch.optim.Adam(agent.parameters(), lr=config.learning_rate)
        environment = SignalRing(config.horizon, torch.Generator().manual_seed(config.seed + 1))
        shuffle = torch.Generator().manual_seed(config.seed + 2)
        history = []
        collection_seconds = update_seconds = 0.0
        for _ in range(config.rounds):
            start = time.perf_counter()
            batch = collect(agent, environment, config.episodes_per_round)
            collection_seconds += time.perf_counter() - start
            start = time.perf_counter()
            diagnostics = update(agent, optimizer, batch, config, shuffle)
            update_seconds += time.perf_counter() - start
            history.append({"steps": len(batch["rewards"]),
                            "collection_reward": float(batch["rewards"].sum()), **diagnostics})
        final_digest = state_digest(agent)
        if final_digest == initial_digest or not all(
            math.isfinite(row["gradient_norm"]) for row in history
        ):
            raise RuntimeError("benchmark did not produce a finite parameter update")
        if checkpoint is not None:
            save_checkpoint(checkpoint, agent, optimizer, config)
            restored, _, _ = load_checkpoint(checkpoint)
            if state_digest(restored) != final_digest:
                raise RuntimeError("checkpoint round trip changed model state")
    peak_rss_bytes = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform != "darwin":
        peak_rss_bytes *= 1024
    return {
        "scope": "synthetic_integration", "config": asdict(config), "history": history,
        "environment_steps": sum(row["steps"] for row in history),
        "optimizer_steps": sum(row["optimizer_steps"] for row in history),
        "parameter_count": sum(p.numel() for p in agent.parameters()),
        "initial_state_sha256": initial_digest, "final_state_sha256": final_digest,
        "checkpoint_bytes": checkpoint.stat().st_size if checkpoint is not None else None,
        "resources": {
            "device": "cpu", "threads": torch.get_num_threads(), "platform": platform.platform(),
            "python": platform.python_version(), "torch": str(torch.__version__),
            "torch_geometric": torch_geometric.__version__,
            "wall_seconds": time.perf_counter() - start_wall,
            "cpu_seconds": time.process_time() - start_cpu,
            "collection_seconds": collection_seconds, "update_seconds": update_seconds,
            "process_peak_rss_bytes": peak_rss_bytes,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=Config.seed)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(json.dumps(run(Config(seed=args.seed), args.checkpoint), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
