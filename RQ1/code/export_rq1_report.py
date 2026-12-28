"""Export a development pilot to the repository's RQ1 offline reporter."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import torch

from evaluation_methodology.rq1_report import compare

ROOT = Path(__file__).resolve().parents[2]
NETWORK = (ROOT.parent.parent / 'CyberWorld/CyberWorld-768Dnotzip/cyberwheel'
           '/cyberwheel/data/configs/network/15-host-network.yaml')


def digest(paths):
    value = hashlib.sha256()
    for path in sorted(Path(p) for p in paths):
        value.update(str(path).encode())
        value.update(path.read_bytes())
    return value.hexdigest()


def write_json(path, payload):
    with path.open('x') as stream:
        json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')


def checkpoint_config_digest(path: Path, arm: str, pilot: dict):
    saved = torch.load(path, map_location='cpu', weights_only=arm == 'gnn_ppo')
    if arm == 'world_model':
        config = {'model': saved['config'], 'actor_critic': saved['ac_config'],
                  'contract': saved['contract']}
    else:
        config = {'model': saved['config'], 'action_dim': saved['action_dim'],
                  'slots': saved['slots'], 'reward_mode': saved['reward_mode']}
    config['steps_per_episode'] = pilot['steps_per_episode']
    config['training_interactions'] = pilot['training_interactions_per_arm']
    encoded = json.dumps(config, sort_keys=True, separators=(',', ':')).encode()
    return hashlib.sha256(encoded).hexdigest()


def export(pilot_path: Path, output_dir: Path, *, practical_margin: float = 0.10,
           minimum_pairs: int = 8):
    pilot = json.loads(pilot_path.read_text())
    if not pilot['runs'] or pilot['scope'] != 'development_pilot_not_confirmatory':
        raise ValueError('expected a completed development pilot')
    if not 0 <= practical_margin < 1 or minimum_pairs < 2:
        raise ValueError('invalid reporting thresholds')
    code_files = [ROOT / 'src/red_world_model' / name for name in (
        'environment.py', 'client.py', 'data.py', 'model.py', 'learner.py',
        'outcomes.py', 'train_policy.py', 'gnn_ppo.py', 'graph_input.py', 'blue.py')]
    revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    code_revision = f'{revision}+working-tree-{digest(code_files)[:16]}'
    eval_seed = pilot['evaluation_seed']
    count = pilot['evaluation_episodes']
    scenario_ids = [f'seed-{eval_seed + i}' for i in range(count)]
    protocol = {
        'learner_role': 'red', 'network_hosts': 15,
        'horizon': pilot['steps_per_episode'],
        'training_steps': pilot['training_interactions_per_arm'],
        'evaluation_manifest': f'pilot-seeds-{eval_seed}-{eval_seed + count - 1}',
        'environment_revision': code_revision,
        'network_digest': digest([NETWORK]),
        'defender_config_digest': digest([ROOT / 'src/red_world_model/blue.py']),
        'endpoint_definition': 'first observed RLARTAgent Red escalated flag in episode',
        'information_contract': 'native Red observation and native legal mask, mapping repair for observed hosts',
        'reward_contract': '1 at first observed escalation, 0 otherwise',
        'budget_definition': 'all training environment steps including world-model prefill',
        'comparison_design': 'system_level',
    }
    pair_ids = [f'seed-{row["training_seed"]}' for row in pilot['runs']]
    study = {'schema_version': 1, 'evidence_kind': 'experimental',
             'protocol': protocol, 'pair_ids': pair_ids, 'scenario_ids': scenario_ids,
             'practical_margin': practical_margin,
             'minimum_pairs_for_interval': minimum_pairs,
             'bootstrap_draws': 10000, 'bootstrap_seed': 172}
    artifacts = {}
    for arm in ('world_model', 'gnn_ppo'):
        runs = []
        for row in pilot['runs']:
            data = row[arm]
            evaluations = data['evaluation']['episodes']
            if [item['seed'] for item in evaluations] != list(range(eval_seed, eval_seed + count)):
                raise ValueError('evaluation panel differs from declared manifest')
            runs.append({
                'pair_id': f'seed-{row["training_seed"]}',
                'run_id': f'{arm}-{row["training_seed"]}',
                'training_seed': row['training_seed'],
                'training_steps': pilot['training_interactions_per_arm'],
                'code_revision': code_revision,
                'config_digest': checkpoint_config_digest(Path(data['checkpoint']), arm, pilot),
                'checkpoint_digest': digest([Path(data['checkpoint'])]),
                'episodes': [{'scenario_id': f'seed-{item["seed"]}',
                              'observed_steps': item['steps'],
                              'first_escalation_step': item['first_escalation_step'],
                              'window_complete': item['steps'] == pilot['steps_per_episode']}
                             for item in evaluations],
            })
        artifacts[arm] = {'arm': arm, 'evidence_kind': 'experimental',
                          'protocol': protocol,
                          'representation': 'red_vector_100_slots' if arm == 'world_model'
                          else 'red_slot_graph_ring_100_nodes', 'runs': runs}
    report = compare(study, artifacts['world_model'], artifacts['gnn_ppo'])
    report['scope_note'] = 'development pilot, not a confirmatory RQ1 finding'
    output_dir.mkdir(parents=True, exist_ok=False)
    write_json(output_dir / 'study.json', study)
    write_json(output_dir / 'world_model.json', artifacts['world_model'])
    write_json(output_dir / 'gnn_ppo.json', artifacts['gnn_ppo'])
    write_json(output_dir / 'report.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot-report', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--practical-margin', type=float, default=0.10)
    parser.add_argument('--minimum-pairs', type=int, default=8)
    args = parser.parse_args()
    report = export(args.pilot_report, args.output_dir,
                    practical_margin=args.practical_margin,
                    minimum_pairs=args.minimum_pairs)
    print(json.dumps(report['world_model_minus_gnn_ppo']))


if __name__ == '__main__':
    main()
