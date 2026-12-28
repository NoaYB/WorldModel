"""Evaluate a saved Red World Model policy in fresh CyberWheel episodes."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import torch

from red_world_model.client import SimulatorClient
from attackers.world_model.learner import RedLearner


def evaluate(checkpoint: Path, *, episodes: int, steps: int, seed: int,
             policy_mode: str = 'actor'):
    if episodes < 1 or not 4 <= steps <= 50:
        raise ValueError('evaluation requires positive episodes and 4–50 steps')
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    learner = RedLearner.load(checkpoint)
    records = []
    with SimulatorClient(steps=steps, reward_mode=learner.reward_mode,
                         semantic_actions=learner.semantic_actions) as client:
        for episode in range(episodes):
            learner.reset_policy()
            action_counts = Counter()
            def choose(frame):
                action = learner.act(frame, policy_mode=policy_mode)
                action_counts['nothing' if action == len(frame.legal) - 1
                              else str(action % 6)] += 1
                return action
            transitions = client.collect(choose, seed=seed + episode)
            records.append({'seed': seed + episode, 'steps': len(transitions),
                            'return': sum(t.reward for t in transitions),
                            'action_kind_counts': dict(action_counts),
                            **client.request('metrics')})
    return {'checkpoint': str(checkpoint), 'reward_mode': learner.reward_mode,
            'policy_mode': policy_mode,
            'episodes': records,
            'escalation_episodes': sum(row['escalation_observed'] for row in records)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--episodes', type=int, default=1)
    parser.add_argument('--steps', type=int, default=12)
    parser.add_argument('--seed', type=int, default=781)
    parser.add_argument('--policy-mode', choices=('actor', 'event_planner'), default='actor')
    args = parser.parse_args()
    print(json.dumps(evaluate(args.checkpoint, episodes=args.episodes,
                              steps=args.steps, seed=args.seed,
                              policy_mode=args.policy_mode)))


if __name__ == '__main__':
    main()
