"""Development learning curves for Red World Model, GNN-PPO and vector PPO."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from attackers.world_model.evaluate import evaluate as eval_wm
from attackers.gnn_ppo.gnn_ppo import evaluate as eval_gnn, train as train_gnn
from attackers.ppo.ppo import evaluate as eval_ppo, train as train_ppo
from attackers.world_model.train_policy import train as train_wm


def first_sustained_crossing(rows, *, threshold: float, consecutive: int = 2):
    """First checkpoint in a run of consecutive successes; None is censored."""
    if not 0 <= threshold <= 1 or consecutive < 1:
        raise ValueError('invalid crossing rule')
    for start in range(len(rows) - consecutive + 1):
        if all(row['escalation_rate'] >= threshold
               for row in rows[start:start + consecutive]):
            return rows[start]['environment_steps']
    return None


def run(output_dir: Path, *, training_seeds: list[int], evaluation_seed: int,
        evaluation_episodes: int, budgets: list[int], prefill_episodes: int,
        steps: int, wm_updates_per_episode: int, wm_model_size: str = 'compact',
        wm_device: str = 'cpu', wm_imagination_horizon: int = 15,
        threshold: float = .35, wm_actor_updates_per_episode: int = 1,
        wm_discovery_threshold: float = .5, wm_movement_threshold: float = .95,
        wm_multistep_transition_weight: float = 0.0,
        wm_multistep_transition_horizon: int = 5,
        wm_use_swept_discovery: bool = False,
        wm_swept_discovery_min_probability: float = 0.0,
        wm_success_trajectory_updates: bool = False,
        semantic_actions: bool = False):
    if (not training_seeds or len(set(training_seeds)) != len(training_seeds)
            or any(seed < 0 for seed in training_seeds)):
        raise ValueError('unique non-negative training seeds required')
    if (evaluation_episodes < 1 or prefill_episodes < 1 or wm_updates_per_episode < 1
            or wm_actor_updates_per_episode < 1 or not 4 <= steps <= 50):
        raise ValueError('invalid episode or training configuration')
    if (not budgets or budgets != sorted(set(budgets)) or
            any(budget % steps or budget // steps <= prefill_episodes for budget in budgets)):
        raise ValueError('budgets must be ascending episode multiples after prefill')
    max_episodes = budgets[-1] // steps
    training_seeds_used = {seed + i for seed in training_seeds for i in range(max_episodes)}
    if len(training_seeds_used) != len(training_seeds) * max_episodes:
        raise ValueError('training seeds overlap across runs')
    evaluation_seeds = set(range(evaluation_seed, evaluation_seed + evaluation_episodes))
    if training_seeds_used & evaluation_seeds:
        raise ValueError('training and evaluation episode seeds overlap')
    if not 0 <= threshold <= 1:
        raise ValueError('threshold must be a probability')
    output_dir.mkdir(parents=True, exist_ok=False)
    report = {'scope': 'development_learning_curve_not_confirmatory',
              'training_seeds': training_seeds, 'evaluation_seed': evaluation_seed,
              'evaluation_episodes_per_checkpoint': evaluation_episodes,
              'steps_per_episode': steps, 'budgets': budgets,
              'prefill_episodes': prefill_episodes,
              'threshold': threshold, 'consecutive_checkpoints': 2,
              'world_model_size': wm_model_size, 'world_model_device': wm_device,
              'world_model_imagination_horizon': wm_imagination_horizon,
              'world_model_multistep_transition_weight': wm_multistep_transition_weight,
              'world_model_multistep_transition_horizon': wm_multistep_transition_horizon,
              'world_model_use_swept_discovery': wm_use_swept_discovery,
              'world_model_swept_discovery_min_probability': wm_swept_discovery_min_probability,
              'world_model_success_trajectory_updates': wm_success_trajectory_updates,
              'world_model_actor_updates_per_episode': wm_actor_updates_per_episode,
              'world_model_discovery_threshold': wm_discovery_threshold,
              'world_model_movement_threshold': wm_movement_threshold,
              'semantic_actions': semantic_actions,
              'runs': []}
    for seed in training_seeds:
        run_rows = {'training_seed': seed, 'world_model': [], 'gnn_ppo': [], 'ppo': []}
        report['runs'].append(run_rows)
        for budget in budgets:
            episodes = budget // steps
            jobs = {
                'world_model': (train_wm, eval_wm, {'prefill_episodes': prefill_episodes,
                    'policy_episodes': episodes - prefill_episodes,
                    'wm_updates_per_episode': wm_updates_per_episode,
                    'actor_updates_per_episode': wm_actor_updates_per_episode,
                    'model_size': wm_model_size, 'device': wm_device,
                    'imagination_horizon': wm_imagination_horizon,
                    'discovery_threshold': wm_discovery_threshold,
                    'movement_threshold': wm_movement_threshold,
                    'multistep_transition_weight': wm_multistep_transition_weight,
                    'multistep_transition_horizon': wm_multistep_transition_horizon,
                    'use_swept_discovery': wm_use_swept_discovery,
                    'swept_discovery_min_probability': wm_swept_discovery_min_probability,
                    'success_trajectory_updates': wm_success_trajectory_updates,
                    'semantic_actions': semantic_actions}),
                'gnn_ppo': (train_gnn, eval_gnn, {'episodes': episodes,
                                                  'prefill_episodes': prefill_episodes,
                                                  'semantic_actions': semantic_actions}),
                'ppo': (train_ppo, eval_ppo, {'episodes': episodes,
                                              'prefill_episodes': prefill_episodes,
                                              'semantic_actions': semantic_actions}),
            }
            for arm, (trainer, evaluator, options) in jobs.items():
                checkpoint = output_dir / f'{arm}_{seed}_{budget}.pt'
                train_result = trainer(steps=steps, seed=seed, output=checkpoint, **options)
                if train_result['environment_steps'] != budget:
                    raise AssertionError('training interaction count differs from budget')
                evaluation = evaluator(checkpoint, episodes=evaluation_episodes,
                                       steps=steps, seed=evaluation_seed)
                if [row['seed'] for row in evaluation['episodes']] != sorted(evaluation_seeds):
                    raise AssertionError('evaluation seed mismatch')
                blue_selected = sum(row['blue_responses'] for row in evaluation['episodes'])
                blue_succeeded = sum(row['blue_deploy_successes']
                                     for row in evaluation['episodes'])
                if blue_succeeded > blue_selected:
                    raise AssertionError('Blue deployment successes exceed selections')
                run_rows[arm].append({'environment_steps': budget,
                                      'checkpoint': str(checkpoint),
                                      'training_escalations': train_result['escalation_episodes'],
                                      'evaluation_episodes': evaluation_episodes,
                                      'evaluation_escalations': evaluation['escalation_episodes'],
                                      'escalation_rate': (evaluation['escalation_episodes'] /
                                                          evaluation_episodes),
                                      'blue_deploy_selected': blue_selected,
                                      'blue_deploy_succeeded': blue_succeeded,
                                      'evaluation': evaluation})
            with (output_dir / 'report.json').open('w') as stream:
                json.dump(report, stream, indent=2, allow_nan=False)
        run_rows['first_sustained_crossing'] = {
            arm: first_sustained_crossing(run_rows[arm], threshold=threshold)
            for arm in ('world_model', 'gnn_ppo', 'ppo')}
        with (output_dir / 'report.json').open('w') as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--training-seeds', type=int, nargs='+', required=True)
    parser.add_argument('--evaluation-seed', type=int, required=True)
    parser.add_argument('--evaluation-episodes', type=int, default=100)
    parser.add_argument('--budgets', type=int, nargs='+', required=True)
    parser.add_argument('--prefill-episodes', type=int, default=12)
    parser.add_argument('--steps', type=int, default=50)
    parser.add_argument('--wm-updates-per-episode', type=int, default=10)
    parser.add_argument('--wm-actor-updates-per-episode', type=int, default=1)
    parser.add_argument('--wm-model-size', choices=('compact', 'paper'), default='compact')
    parser.add_argument('--wm-device', default='cpu')
    parser.add_argument('--wm-imagination-horizon', type=int, default=15)
    parser.add_argument('--wm-discovery-threshold', type=float, default=.5)
    parser.add_argument('--wm-movement-threshold', type=float, default=.95)
    parser.add_argument('--wm-multistep-transition-weight', type=float, default=0.0)
    parser.add_argument('--wm-multistep-transition-horizon', type=int, default=5)
    parser.add_argument('--wm-use-swept-discovery', action='store_true')
    parser.add_argument('--wm-swept-discovery-min-probability', type=float, default=0.0)
    parser.add_argument('--wm-success-trajectory-updates', action='store_true')
    parser.add_argument('--semantic-actions', action='store_true')
    parser.add_argument('--threshold', type=float, default=.35)
    args = parser.parse_args()
    result = run(args.output_dir, training_seeds=args.training_seeds,
                 evaluation_seed=args.evaluation_seed,
                 evaluation_episodes=args.evaluation_episodes,
                 budgets=args.budgets, prefill_episodes=args.prefill_episodes,
                 steps=args.steps, wm_updates_per_episode=args.wm_updates_per_episode,
                 wm_model_size=args.wm_model_size, wm_device=args.wm_device,
                 wm_imagination_horizon=args.wm_imagination_horizon,
                 wm_actor_updates_per_episode=args.wm_actor_updates_per_episode,
                 wm_discovery_threshold=args.wm_discovery_threshold,
                 wm_movement_threshold=args.wm_movement_threshold,
                 wm_multistep_transition_weight=args.wm_multistep_transition_weight,
                 wm_multistep_transition_horizon=args.wm_multistep_transition_horizon,
                 wm_use_swept_discovery=args.wm_use_swept_discovery,
                 wm_swept_discovery_min_probability=(
                     args.wm_swept_discovery_min_probability),
                 wm_success_trajectory_updates=args.wm_success_trajectory_updates,
                 semantic_actions=args.semantic_actions,
                 threshold=args.threshold)
    print(json.dumps({'run_dir': str(args.output_dir),
                      'completed_training_seeds': len(result['runs'])}))


if __name__ == '__main__':
    main()
