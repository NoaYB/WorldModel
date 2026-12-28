"""Compare a complete paper-size World Model panel with the fixed PPO baselines."""
from __future__ import annotations

import argparse
import json
from copy import deepcopy
from pathlib import Path

from RQ1.code.analyze_compact_validation import summarize
from RQ1.code.rq1_learning_curve import first_sustained_crossing


def compare(paper: dict, compact: dict) -> dict:
    if len(paper['runs']) != len(paper['training_seeds']) * len(paper['budgets']):
        raise ValueError('paper panel is incomplete')
    for key in ('training_seeds', 'budgets', 'evaluation_seed',
                'evaluation_episodes_per_checkpoint', 'steps_per_episode',
                'prefill_episodes'):
        if paper[key] != compact[key]:
            raise ValueError(f'protocol mismatch: {key}')
    combined = deepcopy(compact)
    rows = {(r['training_seed'], r['environment_steps']): r for r in paper['runs']}
    if len(rows) != len(paper['runs']):
        raise ValueError('duplicate paper checkpoint')
    for run in combined['runs']:
        seed = run['training_seed']
        run['world_model'] = [rows[(seed, budget)] for budget in combined['budgets']]
        run['first_sustained_crossing']['world_model'] = first_sustained_crossing(
            run['world_model'], threshold=combined['threshold'])
    result = summarize(combined)
    result['scope'] = 'paper_size_development_comparison_not_full_dreamerv3'
    result['world_model_size'] = 'paper'
    result['baseline_source'] = 'completed_compact_validation'
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('paper_report', type=Path)
    parser.add_argument('compact_report', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    result = compare(json.loads(args.paper_report.read_text()),
                     json.loads(args.compact_report.read_text()))
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False))
    print(json.dumps({'output': str(args.output),
                      'training_seeds': len(result['training_seeds'])}))


if __name__ == '__main__':
    main()
