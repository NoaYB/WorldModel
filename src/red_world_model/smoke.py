"""CPU-only real 15-host integration smoke, with exclusive output paths."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import uuid
import numpy as np
import torch
from red_world_model.client import SimulatorClient, ROOT
from red_world_model.data import RedReplay
from attackers.world_model.model import RedModelConfig, tensor_batch
from attackers.world_model.learner import RedLearner


def run_smoke(output_root: Path, *, steps=12):
    if not 4 <= steps <= 50:
        raise ValueError('bounded smoke requires 4 to 50 steps per episode')
    torch.set_num_threads(1)
    torch.manual_seed(20261116)
    np.random.seed(20261116)
    rng = np.random.default_rng(20261116)
    run = Path(output_root)/('red-vector15-smoke-'+uuid.uuid4().hex[:12])
    run.mkdir(parents=True, exist_ok=False)
    replay = RedReplay()
    records, updates = [], []
    with SimulatorClient(steps=steps) as client:
        for episode in range(2):
            cursor = 0
            def prefill(frame):
                nonlocal cursor
                candidate = cursor
                cursor += 1
                if candidate < 3 and frame.legal[candidate]:
                    return candidate
                return int(rng.choice(np.flatnonzero(frame.legal)))
            transitions = client.collect(prefill, seed=20261116+episode)
            replay.add(transitions)
            records.append({'phase': 'prefill', 'steps': len(transitions),
                'return': sum(t.reward for t in transitions), **client.request('metrics')})
        example = replay.episodes[0]
        learner = RedLearner(RedModelConfig(example['values'].shape[-1], example['mask'].shape[-1]))
        def update():
            batch = tensor_batch(replay.sample(rng, 2))
            logs = {'wm': learner.wm.step(batch),
                    'ac': learner.update_actor_critic(batch, integration_only=True)}
            if not all(np.isfinite(v) for group in logs.values() for v in group.values()):
                raise ValueError('non-finite smoke update')
            updates.append(logs)
        update()
        for episode in range(2):
            learner.reset_policy()
            transitions = client.collect(learner.act, seed=20261118+episode)
            replay.add(transitions)
            records.append({'phase': 'learned_actor_collection', 'steps': len(transitions),
                'return': sum(t.reward for t in transitions), **client.request('metrics')})
            update()
        replay.save(run/'replay.npz')
        learner.save(run/'checkpoint.pt')
        restored = RedLearner.load(run/'checkpoint.pt')
        for first, second in ((learner.model, restored.model), (learner.actor, restored.actor),
                              (learner.critic, restored.critic)):
            for key, value in first.state_dict().items():
                torch.testing.assert_close(value, second.state_dict()[key], rtol=0, atol=0)
        restored.reset_policy()
        transitions = client.collect(restored.act, seed=20261120)
        records.append({'phase': 'loaded_actor_collection', 'steps': len(transitions),
            'return': sum(t.reward for t in transitions), **client.request('metrics')})
        # Loaded policy transitions are checked and saved separately; the training
        # replay remains exactly the checkpoint's pre-load collection snapshot.
        loaded_replay = RedReplay(); loaded_replay.add(transitions)
        loaded_replay.save(run/'loaded_policy_replay.npz')
        if not any(r['blue_responses'] > 0 for r in records):
            raise AssertionError('smoke never exercised an active Blue response')
        if any(r['blue_responses'] > 3 for r in records):
            raise AssertionError('Blue budget exceeded')
        if restored.wm.steps != 3 or restored.ac_steps != 3:
            raise AssertionError('checkpoint update counters differ')
        report = {'status': 'PASSED', 'scope': 'integration_only_not_policy_effectiveness',
            'network': '15-host-network.yaml', 'representation': 'vector', 'device': 'cpu',
            'observation_dim': example['values'].shape[-1], 'action_dim': example['mask'].shape[-1],
            'imagination_horizon': 1, 'predictive_fidelity': 'NOT_VERIFIED',
            'native_reward': 'reward_decoy_hits', 'valid_targets': 'servers',
            'blue_rule': 'new-alert-decoy-v1', 'blue_budget': 3,
            'wm_updates': restored.wm.steps, 'ac_updates': restored.ac_steps,
            'environment_steps': sum(r['steps'] for r in records),
            'episodes': records, 'updates': updates, 'checkpoint_exact': True,
            'training_replay_episodes': len(replay.episodes)}
        with (run/'report.json').open('x') as file:
            json.dump(report, file, indent=2, allow_nan=False)
        client.stderr.seek(0)
        with (run/'simulator.log').open('x') as file:
            file.write(client.stderr.read())
    return run, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--integration-smoke', action='store_true', required=True)
    parser.add_argument('--steps', type=int, default=12)
    parser.add_argument('--output-root', type=Path, default=ROOT/'outputs/red_world_model')
    args = parser.parse_args()
    path, report = run_smoke(args.output_root, steps=args.steps)
    print(json.dumps({'run': str(path), 'status': report['status'],
                      'steps': report['environment_steps'],
                      'wm_updates': report['wm_updates'], 'ac_updates': report['ac_updates']}))


if __name__ == '__main__': main()
