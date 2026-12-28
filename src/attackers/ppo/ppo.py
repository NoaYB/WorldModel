"""Vector Red PPO baseline using the same CyberWheel reward and Blue policy."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from models.actorcritic import _mlp
from red_world_model.client import SimulatorClient
from synthetic_gnnppo.benchmark import Config, update


class VectorPPOAgent(nn.Module):
    def __init__(self, observation_dim: int, action_dim: int):
        super().__init__()
        self.observation_dim = observation_dim
        self.action_dim = action_dim
        self.encoder = nn.Sequential(nn.Linear(observation_dim * 2, 64),
                                     nn.LayerNorm(64), nn.SiLU())
        self.actor = _mlp(64, 64, action_dim, 2)
        self.value = _mlp(64, 64, 1, 2)

    def evaluate(self, observation, mask, action):
        if observation.shape[-1] != self.observation_dim * 2 or mask.shape[-1] != self.action_dim:
            raise ValueError('PPO observation or mask shape mismatch')
        if not mask.bool().any(-1).all():
            raise ValueError('PPO requires at least one legal action')
        feature = self.encoder(observation.float())
        distribution = Categorical(logits=self.actor(feature).masked_fill(~mask.bool(), -torch.inf))
        return distribution.log_prob(action), distribution.entropy(), self.value(feature).squeeze(-1)

    @torch.no_grad()
    def act(self, observation, mask):
        feature = self.encoder(observation.float())
        distribution = Categorical(logits=self.actor(feature).masked_fill(~mask.bool(), -torch.inf))
        action = distribution.sample()
        return int(action.item()), float(distribution.log_prob(action).item()), float(self.value(feature).item())


def collect_episode(client, agent, seed):
    frame = client.reset(seed)
    fields = {name: [] for name in ('observations', 'masks', 'actions', 'log_probs',
                                    'values', 'rewards', 'terminals')}
    while True:
        observation = torch.as_tensor(frame.features.copy(), dtype=torch.float32)
        mask = torch.as_tensor(frame.policy_legal.copy(), dtype=torch.bool)
        action, log_prob, value = agent.act(observation.unsqueeze(0), mask.unsqueeze(0))
        transition = client.step(frame, action)
        for name, item in (('observations', observation), ('masks', mask), ('actions', action),
                           ('log_probs', log_prob), ('values', value),
                           ('rewards', transition.reward),
                           ('terminals', transition.terminated or transition.truncated)):
            fields[name].append(item)
        frame = transition.after
        if transition.terminated or transition.truncated:
            break
    batch = {name: torch.stack(items) if name in ('observations', 'masks')
             else torch.tensor(items, dtype=torch.bool if name == 'terminals'
                               else torch.long if name == 'actions' else torch.float32)
             for name, items in fields.items()}
    return batch, client.request('metrics')


def train(*, episodes: int, steps: int, seed: int, output: Path,
          prefill_episodes: int = 0, semantic_actions: bool = False):
    if episodes < 1 or not 0 <= prefill_episodes < episodes or not 4 <= steps <= 50:
        raise ValueError('positive episodes and 4–50 steps required')
    if output.exists():
        raise FileExistsError(output)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    cfg = Config(seed=seed, rounds=episodes, episodes_per_round=1,
                 horizon=steps, epochs=2, minibatch=16, width=16)
    with SimulatorClient(steps=steps, reward_mode='first_escalation',
                         semantic_actions=semantic_actions) as client:
        first = client.reset(seed)
        agent = VectorPPOAgent(len(first.values), len(first.legal))
        optimizer = torch.optim.Adam(agent.parameters(), lr=cfg.learning_rate)
        generator = torch.Generator().manual_seed(seed + 1)
        prefill_rng = np.random.default_rng(seed + 2)
        records = []
        for episode in range(prefill_episodes):
            transitions = client.collect(
                lambda frame: int(prefill_rng.choice(np.flatnonzero(frame.policy_legal))),
                seed=seed + episode)
            records.append({'episode': episode, 'phase': 'prefill',
                            'seed': seed + episode, 'steps': len(transitions),
                            'return': sum(t.reward for t in transitions),
                            **client.request('metrics'), 'ppo': None})
        for episode in range(prefill_episodes, episodes):
            batch, metrics = collect_episode(client, agent, seed + episode)
            losses = update(agent, optimizer, batch, cfg, generator)
            records.append({'episode': episode, 'phase': 'policy', 'seed': seed + episode,
                            'steps': len(batch['rewards']), 'return': float(batch['rewards'].sum()),
                            **metrics, 'ppo': losses})
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('xb') as stream:
        torch.save({'format_version': 1, 'kind': 'red_vector_ppo_pilot',
                    'observation_dim': agent.observation_dim, 'action_dim': agent.action_dim,
                    'prefill_episodes': prefill_episodes,
                    'semantic_actions': semantic_actions,
                    'config': cfg.__dict__, 'reward_mode': 'first_escalation',
                    'model': agent.state_dict(), 'optimizer': optimizer.state_dict(),
                    'records': records}, stream)
    return {'checkpoint': str(output), 'episodes': episodes,
            'environment_steps': sum(row['steps'] for row in records),
            'escalation_episodes': sum(row['escalation_observed'] for row in records)}


def load_agent(path: Path):
    payload = torch.load(path, map_location='cpu', weights_only=True)
    if payload.get('format_version') != 1 or payload.get('kind') != 'red_vector_ppo_pilot':
        raise ValueError('unsupported Red PPO checkpoint')
    agent = VectorPPOAgent(int(payload['observation_dim']), int(payload['action_dim']))
    agent.load_state_dict(payload['model'])
    agent.semantic_actions = bool(payload.get('semantic_actions', False))
    agent.eval()
    return agent


def evaluate(path: Path, *, episodes: int, steps: int, seed: int):
    if episodes < 1 or not 4 <= steps <= 50:
        raise ValueError('positive episodes and 4–50 steps required')
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    agent = load_agent(path)
    records = []
    with SimulatorClient(steps=steps, reward_mode='first_escalation',
                         semantic_actions=agent.semantic_actions) as client:
        for episode in range(episodes):
            batch, metrics = collect_episode(client, agent, seed + episode)
            records.append({'seed': seed + episode, 'steps': len(batch['rewards']),
                            'return': float(batch['rewards'].sum()), **metrics})
    return {'checkpoint': str(path), 'episodes': records,
            'escalation_episodes': sum(row['escalation_observed'] for row in records)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--episodes', type=int, default=2)
    parser.add_argument('--steps', type=int, default=12)
    parser.add_argument('--seed', type=int, default=172)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--evaluate', action='store_true')
    parser.add_argument('--prefill-episodes', type=int, default=0)
    parser.add_argument('--semantic-actions', action='store_true')
    args = parser.parse_args()
    result = (evaluate(args.output, episodes=args.episodes, steps=args.steps, seed=args.seed)
              if args.evaluate else train(episodes=args.episodes, steps=args.steps,
                                          seed=args.seed, output=args.output,
                                          prefill_episodes=args.prefill_episodes,
                                          semantic_actions=args.semantic_actions))
    print(json.dumps(result))


if __name__ == '__main__':
    main()
