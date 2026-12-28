"""Multi-seed development runner for matched Red training interactions."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from attackers.world_model.evaluate import evaluate as evaluate_wm
from attackers.gnn_ppo.gnn_ppo import evaluate as evaluate_gnn, train as train_gnn
from attackers.ppo.ppo import evaluate as evaluate_ppo, train as train_ppo
from attackers.world_model.train_policy import train as train_wm


def run(output_dir: Path, *, training_seeds: list[int], evaluation_seed: int,
        evaluation_episodes: int, prefill_episodes: int, policy_episodes: int,
        steps: int, wm_updates_per_episode: int, include_ppo: bool = False,
        wm_imagination_horizon: int = 1, wm_model_size: str = 'compact',
        wm_device: str = 'cpu'):
    if not training_seeds or len(set(training_seeds)) != len(training_seeds):
        raise ValueError('training seeds must be unique')
    if min(evaluation_episodes, prefill_episodes, policy_episodes, wm_updates_per_episode) < 1:
        raise ValueError('episode and update counts must be positive')
    total_episodes = prefill_episodes + policy_episodes
    evaluation_seeds = set(range(evaluation_seed, evaluation_seed + evaluation_episodes))
    training_episode_seeds = {seed + offset for seed in training_seeds
                              for offset in range(total_episodes)}
    if training_episode_seeds & evaluation_seeds:
        raise ValueError('training and evaluation episode seeds overlap')
    if len(training_episode_seeds) != len(training_seeds) * total_episodes:
        raise ValueError('training runs share episode seeds')
    output_dir.mkdir(parents=True, exist_ok=False)
    report = {'scope': 'development_pilot_not_confirmatory',
              'training_seeds': training_seeds, 'evaluation_seed': evaluation_seed,
              'evaluation_episodes': evaluation_episodes, 'steps_per_episode': steps,
              'training_interactions_per_arm': total_episodes * steps,
              'world_model_prefill_episodes': prefill_episodes,
              'world_model_policy_episodes': policy_episodes,
              'world_model_imagination_horizon': wm_imagination_horizon,
              'world_model_size': wm_model_size,
              'world_model_device': wm_device,
              'gnn_ppo_training_episodes': total_episodes,
              'ppo_training_episodes': total_episodes if include_ppo else None,
              'runs': []}
    for seed in training_seeds:
        wm_path = output_dir / f'world_model_{seed}.pt'
        gnn_path = output_dir / f'gnn_ppo_{seed}.pt'
        ppo_path = output_dir / f'ppo_{seed}.pt'
        wm_train = train_wm(prefill_episodes=prefill_episodes,
                            policy_episodes=policy_episodes, steps=steps,
                            seed=seed, output=wm_path,
                            wm_updates_per_episode=wm_updates_per_episode,
                            imagination_horizon=wm_imagination_horizon,
                            model_size=wm_model_size, device=wm_device)
        gnn_train = train_gnn(episodes=total_episodes, steps=steps,
                              seed=seed, output=gnn_path)
        ppo_train = (train_ppo(episodes=total_episodes, steps=steps,
                               seed=seed, output=ppo_path) if include_ppo else None)
        expected = total_episodes * steps
        if wm_train['environment_steps'] != expected or gnn_train['environment_steps'] != expected:
            raise AssertionError('training interaction counts differ')
        if ppo_train is not None and ppo_train['environment_steps'] != expected:
            raise AssertionError('PPO training interaction count differs')
        wm_eval = evaluate_wm(wm_path, episodes=evaluation_episodes,
                              steps=steps, seed=evaluation_seed)
        gnn_eval = evaluate_gnn(gnn_path, episodes=evaluation_episodes,
                                steps=steps, seed=evaluation_seed)
        ppo_eval = (evaluate_ppo(ppo_path, episodes=evaluation_episodes,
                                 steps=steps, seed=evaluation_seed) if include_ppo else None)
        if ([row['seed'] for row in wm_eval['episodes']]
                != [row['seed'] for row in gnn_eval['episodes']]):
            raise AssertionError('evaluation seeds differ')
        if ppo_eval is not None and ([row['seed'] for row in wm_eval['episodes']]
                                     != [row['seed'] for row in ppo_eval['episodes']]):
            raise AssertionError('PPO evaluation seeds differ')
        result = {'training_seed': seed,
                               'world_model': {'checkpoint': str(wm_path),
                                               'training_escalations': wm_train['escalation_episodes'],
                                               'evaluation': wm_eval},
                               'gnn_ppo': {'checkpoint': str(gnn_path),
                                           'training_escalations': gnn_train['escalation_episodes'],
                                           'evaluation': gnn_eval}}
        if ppo_eval is not None:
            result['ppo'] = {'checkpoint': str(ppo_path),
                             'training_escalations': ppo_train['escalation_episodes'],
                             'evaluation': ppo_eval}
        report['runs'].append(result)
        with (output_dir / 'report.json').open('w') as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--training-seeds', type=int, nargs='+', required=True)
    parser.add_argument('--evaluation-seed', type=int, default=150001)
    parser.add_argument('--evaluation-episodes', type=int, default=20)
    parser.add_argument('--prefill-episodes', type=int, default=12)
    parser.add_argument('--policy-episodes', type=int, default=10)
    parser.add_argument('--steps', type=int, default=50)
    parser.add_argument('--wm-updates-per-episode', type=int, default=10)
    parser.add_argument('--include-ppo', action='store_true')
    parser.add_argument('--wm-imagination-horizon', type=int, default=1)
    parser.add_argument('--wm-model-size', choices=('compact', 'paper'), default='compact')
    parser.add_argument('--wm-device', default='cpu')
    args = parser.parse_args()
    report = run(args.output_dir, training_seeds=args.training_seeds,
                 evaluation_seed=args.evaluation_seed,
                 evaluation_episodes=args.evaluation_episodes,
                 prefill_episodes=args.prefill_episodes,
                 policy_episodes=args.policy_episodes, steps=args.steps,
                 wm_updates_per_episode=args.wm_updates_per_episode,
                 include_ppo=args.include_ppo,
                 wm_imagination_horizon=args.wm_imagination_horizon,
                 wm_model_size=args.wm_model_size, wm_device=args.wm_device)
    print(json.dumps({'run_dir': str(args.output_dir), 'completed_training_seeds':
                      len(report['runs'])}))


if __name__ == '__main__':
    main()
