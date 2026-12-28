"""Bounded Red GNN-PPO training pilot in the 15-host CyberWheel simulation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from models.ppo_agent import GNNPPOAgent
from red_world_model.client import SimulatorClient
from attackers.gnn_ppo.graph_input import slot_edges, red_graph
from synthetic_gnnppo.benchmark import Config, update


def make_agent(action_dim: int, slots: int) -> GNNPPOAgent:
    return GNNPPOAgent(n_fields=15, dim=16, edge_index=slot_edges(slots),
                       gnn_layers=2, gnn_heads=2, gnn_conv='gat',
                       fusion_depth=1, n_head=2, n_actions=action_dim,
                       hidden=32, depth=2)


def collect_episode(client: SimulatorClient, agent: GNNPPOAgent, seed: int):
    frame = client.reset(seed)
    observations, masks, actions, log_probs, values, rewards, terminals = ([] for _ in range(7))
    while True:
        observation = red_graph(frame)
        mask = torch.as_tensor(frame.policy_legal.copy(), dtype=torch.bool)
        action, log_prob, value = agent.act(observation.unsqueeze(0), mask.unsqueeze(0))
        transition = client.step(frame, action)
        observations.append(observation)
        masks.append(mask)
        actions.append(action)
        log_probs.append(log_prob)
        values.append(value)
        rewards.append(transition.reward)
        done = transition.terminated or transition.truncated
        terminals.append(done)
        frame = transition.after
        if done:
            break
    batch = {
        'observations': torch.stack(observations),
        'masks': torch.stack(masks),
        'actions': torch.tensor(actions),
        'log_probs': torch.tensor(log_probs),
        'values': torch.tensor(values),
        'rewards': torch.tensor(rewards, dtype=torch.float32),
        'terminals': torch.tensor(terminals, dtype=torch.bool),
    }
    return batch, client.request('metrics')


def train(*, episodes: int, steps: int, seed: int, output: Path,
          prefill_episodes: int = 0, semantic_actions: bool = False):
    if episodes < 1 or not 0 <= prefill_episodes < episodes or not 4 <= steps <= 50:
        raise ValueError('pilot requires positive episodes and 4–50 steps')
    if output.exists():
        raise FileExistsError(output)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    cfg = Config(seed=seed, rounds=episodes, episodes_per_round=1,
                 horizon=steps, epochs=2, minibatch=16, width=16)
    with SimulatorClient(steps=steps, reward_mode='first_escalation',
                         semantic_actions=semantic_actions) as client:
        first_frame = client.reset(seed)
        action_dim = len(first_frame.legal)
        slots = red_graph(first_frame).shape[0]
        agent = make_agent(action_dim, slots)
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
        torch.save({'format_version': 1, 'kind': 'red_gnn_ppo_pilot',
                    'action_dim': action_dim, 'slots': slots, 'config': cfg.__dict__,
                    'prefill_episodes': prefill_episodes,
                    'semantic_actions': semantic_actions,
                    'reward_mode': 'first_escalation',
                    'model': agent.state_dict(), 'optimizer': optimizer.state_dict(),
                    'records': records}, stream)
    return {'checkpoint': str(output), 'episodes': episodes,
            'environment_steps': sum(row['steps'] for row in records),
            'escalation_episodes': sum(row['escalation_observed'] for row in records)}


def load_agent(path: Path) -> GNNPPOAgent:
    payload = torch.load(path, map_location='cpu', weights_only=True)
    if payload.get('format_version') != 1 or payload.get('kind') != 'red_gnn_ppo_pilot':
        raise ValueError('unsupported Red GNN-PPO checkpoint')
    agent = make_agent(int(payload['action_dim']), int(payload['slots']))
    agent.load_state_dict(payload['model'])
    agent.semantic_actions = bool(payload.get('semantic_actions', False))
    agent.eval()
    return agent


def evaluate(path: Path, *, episodes: int, steps: int, seed: int):
    if episodes < 1 or not 4 <= steps <= 50:
        raise ValueError('evaluation requires positive episodes and 4–50 steps')
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    agent = load_agent(path)
    records = []
    with SimulatorClient(steps=steps, reward_mode='first_escalation',
                         semantic_actions=agent.semantic_actions) as client:
        for episode in range(episodes):
            frame = client.reset(seed + episode)
            total_reward = 0.0
            count = 0
            while True:
                observation = red_graph(frame)
                mask = torch.as_tensor(frame.policy_legal.copy(), dtype=torch.bool)
                if observation.shape[0] != int(agent.encoder.edge_index.max()) + 1:
                    raise ValueError('checkpoint host-slot count differs from evaluation')
                action, _, _ = agent.act(observation.unsqueeze(0), mask.unsqueeze(0))
                transition = client.step(frame, action)
                total_reward += transition.reward
                count += 1
                frame = transition.after
                if transition.terminated or transition.truncated:
                    break
            records.append({'seed': seed + episode, 'steps': count,
                            'return': total_reward, **client.request('metrics')})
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
    if args.evaluate:
        result = evaluate(args.output, episodes=args.episodes, steps=args.steps, seed=args.seed)
    else:
        result = train(episodes=args.episodes, steps=args.steps,
                       seed=args.seed, output=args.output,
                       prefill_episodes=args.prefill_episodes,
                       semantic_actions=args.semantic_actions)
    print(json.dumps(result))


if __name__ == '__main__':
    main()
