"""Experimental Red world-model policy training pilot in CyberWheel."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from red_world_model.client import SimulatorClient
from red_world_model.data import RedReplay, episode_arrays
from attackers.world_model.learner import RedLearner
from attackers.world_model.model import RedModelConfig, tensor_batch


def train(*, prefill_episodes: int, policy_episodes: int, steps: int,
          seed: int, output: Path, wm_updates_per_episode: int = 10,
          success_trajectory_updates: bool = False,
          actor_updates_per_episode: int = 1,
          action_event_model: bool = False,
          imagination_horizon: int = 1,
          model_size: str = 'compact', device: str = 'cpu',
          discovery_threshold: float = .5, movement_threshold: float = .95,
          multistep_transition_weight: float = 0.0,
          multistep_transition_horizon: int = 5,
          use_swept_discovery: bool = False,
          swept_discovery_min_probability: float = 0.0,
          real_policy_updates: bool = False,
          real_policy_baseline: float = .1,
          semantic_actions: bool = False):
    if min(prefill_episodes, policy_episodes, wm_updates_per_episode,
           actor_updates_per_episode) < 1 or not 4 <= steps <= 50:
        raise ValueError('positive episode counts and 4–50 steps required')
    if output.exists():
        raise FileExistsError(output)
    if model_size not in ('compact', 'paper'):
        raise ValueError('model_size must be compact or paper')
    if device != 'cpu' and not (device.startswith('cuda') and torch.cuda.is_available()):
        raise ValueError('requested training device is unavailable')
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    replay = RedReplay(capacity=max(32, prefill_episodes + policy_episodes))
    records = []
    with SimulatorClient(steps=steps, reward_mode='first_escalation',
                         semantic_actions=semantic_actions) as client:
        for episode in range(prefill_episodes):
            transitions = client.collect(
                lambda frame: int(rng.choice(np.flatnonzero(frame.policy_legal))),
                seed=seed + episode)
            replay.add(transitions)
            records.append({'phase': 'prefill', 'seed': seed + episode,
                            'steps': len(transitions), 'return': sum(t.reward for t in transitions),
                            **client.request('metrics')})
        first = replay.episodes[0]
        scale = ({'embed_dim': 512, 'deter_dim': 1024, 'groups': 32,
                  'classes': 32, 'hidden': 512} if model_size == 'paper' else {})
        learner = RedLearner(RedModelConfig(first['values'].shape[-1],
                                             first['mask'].shape[-1],
                                             prior_prediction_weight=1.0,
                                             escalation_reward=True,
                                             action_event_model=action_event_model,
                                             imagination_horizon=imagination_horizon,
                                             discovery_threshold=discovery_threshold,
                                             movement_threshold=movement_threshold,
                                             multistep_transition_weight=multistep_transition_weight,
                                             multistep_transition_horizon=multistep_transition_horizon,
                                             use_swept_discovery=use_swept_discovery,
                                             swept_discovery_min_probability=swept_discovery_min_probability,
                                             **scale), device=device)
        learner.scope = ('experimental-policy-training-with-success-trajectories'
                         if success_trajectory_updates else 'experimental-policy-training')
        learner.reward_mode = 'first_escalation'
        learner.semantic_actions = semantic_actions
        updates = []
        for episode in range(policy_episodes):
            wm_logs = []
            for _ in range(wm_updates_per_episode):
                positive = [i for i, item in enumerate(replay.episodes)
                            if np.any(item['reward'][item['reward_valid'] > 0] > 0)]
                negative = [i for i in range(len(replay.episodes)) if i not in positive]
                sample_indices = [int(rng.choice(positive))] if positive else []
                second_pool = negative if sample_indices and negative else range(len(replay.episodes))
                sample_indices += [int(rng.choice(second_pool))
                                   for _ in range(2 - len(sample_indices))]
                batch = {key: value.to(device) for key, value in
                         tensor_batch(replay.sample(rng, 2, indices=sample_indices)).items()}
                wm = learner.wm.step(batch)
                wm_logs.append({'loss': wm['loss'], 'replay_indices': sample_indices,
                                'positive_reward_examples': int((batch['reward'] > 0).sum())})
            actor_logs = []
            for _ in range(actor_updates_per_episode):
                actor_logs.append(learner.update_actor_critic(batch, experimental_policy=True))
            real = (learner.update_success_trajectories(batch)
                    if success_trajectory_updates else None)
            updates.append({'wm': wm, 'wm_batch_history': wm_logs,
                            'actor_critic': actor_logs[-1],
                            'actor_critic_history': actor_logs,
                            'success_trajectory': real})
            learner.reset_policy()
            episode_seed = seed + prefill_episodes + episode
            transitions = client.collect(learner.act, seed=episode_seed)
            real_policy = None
            if real_policy_updates:
                real_batch = {key: torch.as_tensor(value[None]).to(device)
                              for key, value in episode_arrays(transitions).items()}
                real_policy = learner.update_real_policy(
                    real_batch, baseline_value=real_policy_baseline)
            updates[-1]['real_policy'] = real_policy
            replay.add(transitions)
            records.append({'phase': 'policy', 'seed': episode_seed,
                            'steps': len(transitions), 'return': sum(t.reward for t in transitions),
                            **client.request('metrics')})
    output.parent.mkdir(parents=True, exist_ok=True)
    learner.save(output)
    return {'checkpoint': str(output), 'scope': learner.scope,
            'reward_mode': 'first_escalation',
            'model_size': model_size, 'device': device,
            'imagination_horizon': imagination_horizon,
            'discovery_threshold': discovery_threshold,
            'movement_threshold': movement_threshold,
            'multistep_transition_weight': multistep_transition_weight,
            'multistep_transition_horizon': multistep_transition_horizon,
            'use_swept_discovery': use_swept_discovery,
            'swept_discovery_min_probability': swept_discovery_min_probability,
            'real_policy_updates_enabled': real_policy_updates,
            'semantic_actions': semantic_actions,
            'real_policy_baseline': (real_policy_baseline
                                     if real_policy_updates else None),
            'environment_steps': sum(row['steps'] for row in records),
            'wm_updates': learner.wm.steps, 'actor_critic_updates': learner.ac_steps,
            'success_trajectory_updates': learner.real_steps,
            'escalation_episodes': sum(row['escalation_observed'] for row in records),
            'episodes': records, 'updates': updates}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prefill-episodes', type=int, default=2)
    parser.add_argument('--policy-episodes', type=int, default=2)
    parser.add_argument('--steps', type=int, default=12)
    parser.add_argument('--seed', type=int, default=1729)
    parser.add_argument('--wm-updates-per-episode', type=int, default=10)
    parser.add_argument('--actor-updates-per-episode', type=int, default=1)
    parser.add_argument('--success-trajectory-updates', action='store_true')
    parser.add_argument('--action-event-model', action='store_true')
    parser.add_argument('--imagination-horizon', type=int, default=1)
    parser.add_argument('--model-size', choices=('compact', 'paper'), default='compact')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--discovery-threshold', type=float, default=.5)
    parser.add_argument('--movement-threshold', type=float, default=.95)
    parser.add_argument('--multistep-transition-weight', type=float, default=0.0)
    parser.add_argument('--multistep-transition-horizon', type=int, default=5)
    parser.add_argument('--use-swept-discovery', action='store_true')
    parser.add_argument('--swept-discovery-min-probability', type=float, default=0.0)
    parser.add_argument('--real-policy-updates', action='store_true')
    parser.add_argument('--real-policy-baseline', type=float, default=.1)
    parser.add_argument('--semantic-actions', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = train(prefill_episodes=args.prefill_episodes,
                   policy_episodes=args.policy_episodes, steps=args.steps,
                   seed=args.seed, output=args.output,
                   wm_updates_per_episode=args.wm_updates_per_episode,
                   actor_updates_per_episode=args.actor_updates_per_episode,
                   action_event_model=args.action_event_model,
                   success_trajectory_updates=args.success_trajectory_updates,
                   imagination_horizon=args.imagination_horizon,
                   model_size=args.model_size, device=args.device,
                   discovery_threshold=args.discovery_threshold,
                   movement_threshold=args.movement_threshold,
                   multistep_transition_weight=args.multistep_transition_weight,
                   multistep_transition_horizon=args.multistep_transition_horizon,
                   use_swept_discovery=args.use_swept_discovery,
                   swept_discovery_min_probability=args.swept_discovery_min_probability,
                   real_policy_updates=args.real_policy_updates,
                   real_policy_baseline=args.real_policy_baseline,
                   semantic_actions=args.semantic_actions)
    print(json.dumps(result, allow_nan=False))


if __name__ == '__main__':
    main()
