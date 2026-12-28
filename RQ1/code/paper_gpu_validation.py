"""Fixed GPU development run for the larger Red World Model configuration."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from attackers.world_model.evaluate import evaluate
from attackers.world_model.train_policy import train

TRAINING_SEEDS = (80101, 81101, 82101, 83101, 84101, 85101, 86101, 87101)
BUDGETS = (3000, 4000, 5000)
EVALUATION_SEED = 610001
EVALUATION_EPISODES = 200
STEPS = 50
PREFILL_EPISODES = 10


def run(output_dir: Path) -> dict:
    output_dir.mkdir(parents=True, exist_ok=False)
    report = {
        'scope': 'paper_size_development_validation_not_full_dreamerv3',
        'model_size': 'paper', 'device': 'cuda',
        'training_seeds': TRAINING_SEEDS, 'budgets': BUDGETS,
        'evaluation_seed': EVALUATION_SEED,
        'evaluation_episodes_per_checkpoint': EVALUATION_EPISODES,
        'steps_per_episode': STEPS, 'prefill_episodes': PREFILL_EPISODES,
        'wm_updates_per_episode': 10, 'actor_updates_per_episode': 10,
        'imagination_horizon': 15, 'use_swept_discovery': True,
        'swept_discovery_min_probability': .5,
        'success_trajectory_updates': True,
        'semantic_actions': False,
        'runs': [],
    }
    for seed in TRAINING_SEEDS:
        for budget in BUDGETS:
            checkpoint = output_dir / f'world_model_{seed}_{budget}.pt'
            training = train(
                prefill_episodes=PREFILL_EPISODES,
                policy_episodes=budget // STEPS - PREFILL_EPISODES,
                steps=STEPS, seed=seed, output=checkpoint,
                wm_updates_per_episode=10, actor_updates_per_episode=10,
                imagination_horizon=15, model_size='paper', device='cuda',
                use_swept_discovery=True,
                swept_discovery_min_probability=.5,
                success_trajectory_updates=True,
            )
            if training['environment_steps'] != budget:
                raise AssertionError('incorrect environment step count')
            evaluation = evaluate(checkpoint, episodes=EVALUATION_EPISODES,
                                  steps=STEPS, seed=EVALUATION_SEED)
            if [row['seed'] for row in evaluation['episodes']] != list(
                    range(EVALUATION_SEED, EVALUATION_SEED + EVALUATION_EPISODES)):
                raise AssertionError('incorrect evaluation seeds')
            selected = sum(row['blue_responses'] for row in evaluation['episodes'])
            succeeded = sum(row['blue_deploy_successes'] for row in evaluation['episodes'])
            if succeeded > selected:
                raise AssertionError('Blue deployment counts inconsistent')
            report['runs'].append({
                'training_seed': seed, 'environment_steps': budget,
                'checkpoint': str(checkpoint), 'training': training,
                'evaluation_episodes': EVALUATION_EPISODES,
                'evaluation_escalations': evaluation['escalation_episodes'],
                'escalation_rate': evaluation['escalation_episodes'] / EVALUATION_EPISODES,
                'blue_deploy_selected': selected,
                'blue_deploy_succeeded': succeeded,
                'evaluation': evaluation,
            })
            with (output_dir / 'report.json').open('w') as stream:
                json.dump(report, stream, indent=2, allow_nan=False)
            print(f'completed seed={seed} budget={budget} '
                  f'rate={report["runs"][-1]["escalation_rate"]:.3f}', flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    run(args.output_dir)


if __name__ == '__main__':
    main()
