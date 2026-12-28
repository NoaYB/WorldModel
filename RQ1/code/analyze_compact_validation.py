"""Audit and summarize a completed three-arm RQ1 compact validation run."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ARMS = ('world_model', 'gnn_ppo', 'ppo')


def paired_interval(values, *, draws=20000, seed=20261220):
    """Resample independent training seeds, keeping arm pairing intact."""
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or len(values) < 2 or not np.isfinite(values).all():
        raise ValueError('at least two finite paired training-seed differences required')
    rng = np.random.default_rng(seed)
    samples = rng.choice(values, size=(draws, len(values)), replace=True).mean(axis=1)
    return [float(x) for x in np.quantile(samples, [.025, .975])]


def summarize(report: dict) -> dict:
    seeds = report['training_seeds']
    budgets = report['budgets']
    expected_eval = list(range(report['evaluation_seed'],
                               report['evaluation_seed'] + report['evaluation_episodes_per_checkpoint']))
    if len(seeds) < 2 or len(set(seeds)) != len(seeds) or not budgets:
        raise ValueError('invalid registered seeds or budgets')
    if len(report['runs']) != len(seeds):
        raise ValueError('incomplete training-seed panel')
    by_arm = {arm: {budget: [] for budget in budgets} for arm in ARMS}
    crossings = {arm: [] for arm in ARMS}
    blue = {arm: {'selected': 0, 'succeeded': 0} for arm in ARMS}
    for run, seed in zip(report['runs'], seeds):
        if run['training_seed'] != seed:
            raise ValueError('training-seed order mismatch')
        for arm in ARMS:
            rows = run[arm]
            if [row['environment_steps'] for row in rows] != budgets:
                raise ValueError(f'incomplete {arm} budget panel for seed {seed}')
            for row in rows:
                episodes = row['evaluation']['episodes']
                if [item['seed'] for item in episodes] != expected_eval:
                    raise ValueError('evaluation-seed panel mismatch')
                successes = sum(bool(item['escalation_observed']) for item in episodes)
                if (successes != row['evaluation_escalations']
                        or row['evaluation_episodes'] != len(expected_eval)
                        or row['escalation_rate'] != successes / len(expected_eval)):
                    raise ValueError('inconsistent escalation summary')
                selected = sum(item['blue_responses'] for item in episodes)
                succeeded = sum(item['blue_deploy_successes'] for item in episodes)
                if (selected != row['blue_deploy_selected']
                        or succeeded != row['blue_deploy_succeeded']
                        or succeeded > selected):
                    raise ValueError('inconsistent Blue deployment audit')
                by_arm[arm][row['environment_steps']].append(row['escalation_rate'])
                blue[arm]['selected'] += selected
                blue[arm]['succeeded'] += succeeded
            crossings[arm].append(run['first_sustained_crossing'][arm])
    summary = {'scope': 'completed_compact_validation',
               'training_seeds': seeds, 'evaluation_seeds': [expected_eval[0], expected_eval[-1]],
               'budgets': budgets, 'threshold': report['threshold'],
               'consecutive_checkpoints': report['consecutive_checkpoints'],
               'arms': {}, 'paired_differences': {}}
    for arm in ARMS:
        summary['arms'][arm] = {
            'success_rates_by_budget': {str(budget): {
                'by_training_seed': by_arm[arm][budget],
                'mean': float(np.mean(by_arm[arm][budget]))}
                for budget in budgets},
            'first_sustained_crossing_by_training_seed': crossings[arm],
            'blue_deployments': blue[arm]}
    for control in ('gnn_ppo', 'ppo'):
        summary['paired_differences'][f'world_model_minus_{control}'] = {
            str(budget): {
                'by_training_seed': (np.asarray(by_arm['world_model'][budget])
                                     - np.asarray(by_arm[control][budget])).tolist(),
                'mean': float(np.mean(np.asarray(by_arm['world_model'][budget])
                                      - np.asarray(by_arm[control][budget]))),
                'bootstrap_95_interval': paired_interval(
                    np.asarray(by_arm['world_model'][budget])
                    - np.asarray(by_arm[control][budget]))}
            for budget in budgets}
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    result = summarize(json.loads(args.report.read_text()))
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False))
    print(json.dumps({'output': str(args.output), 'training_seeds': len(result['training_seeds'])}))


if __name__ == '__main__':
    main()
