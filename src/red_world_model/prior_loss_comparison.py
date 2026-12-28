"""Matched, bounded CPU WM comparison. Only train/validation archives are read."""
from __future__ import annotations
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import resource
import signal
import subprocess
import sys
import time
import uuid

import numpy as np
import torch
from online.wm_step import WorldModelStepper
from red_world_model.data import RedReplay
from red_world_model.diagnostics import diagnose_model
from attackers.world_model.model import RedModelConfig, RedWorldModel
from red_world_model.validation_metrics import batch_all_episodes
from attackers.world_model.wm_training import ValidationCheckpointSelector, sha256


class ArmTimeLimit(TimeoutError): pass


@contextmanager
def arm_deadline(seconds):
    """Hard Linux process timer covers initialization, updates and evaluation."""
    if not 0 < seconds <= 300:
        raise ValueError('arm time cap must be positive and at most 300 seconds')
    def expired(*_): raise ArmTimeLimit('five-minute-or-lower arm budget exhausted')
    previous = signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def write_json(path, value):
    with Path(path).open('x') as file:
        json.dump(value, file, indent=2, allow_nan=False)


def tensor_digest(mapping):
    result = hashlib.sha256()
    for key, value in sorted(mapping.items()):
        value = value.detach().cpu().contiguous()
        result.update(key.encode())
        result.update(str((str(value.dtype), tuple(value.shape))).encode())
        result.update(value.numpy().tobytes())
    return result.hexdigest()


def make_schedule(seed, episodes, updates, batch_size=4):
    if not 1 <= updates <= 200 or episodes < 1 or batch_size != 4:
        raise ValueError('invalid bounded comparison batch budget')
    return np.random.default_rng(seed).integers(episodes, size=(updates, batch_size)).tolist()


def scheduled_batch(train, indices):
    selected = RedReplay()
    selected.episodes = [train.episodes[index] for index in indices]
    return batch_all_episodes(selected)


class GuardedWMStepper(WorldModelStepper):
    """Same AdamW/warmup objective, fail before stepping on non-finite gradients."""
    def step(self, batch):
        self.model.train()
        lr = self._set_lr()
        self.opt.zero_grad(set_to_none=True)
        loss, logs = self.model.loss(batch)
        if not torch.isfinite(loss) or not all(np.isfinite(v) for v in logs.values()):
            raise FloatingPointError('non-finite training objective')
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip,
                                             error_if_nonfinite=True)
        self.opt.step()
        self.steps += 1
        if not all(bool(torch.isfinite(p).all()) for p in self.model.parameters()):
            raise FloatingPointError('non-finite model parameter')
        return {**logs, 'lr': lr, 'grad_norm': float(norm)}


def _new_model(saved, weight):
    config = RedModelConfig(**{**saved['model_config'], 'prior_prediction_weight': weight})
    model = RedWorldModel(config).cpu()
    model.load_state_dict(saved['model'], strict=True)
    for key, tensor in model.state_dict().items():
        if not torch.equal(tensor, saved['model'][key]):
            raise AssertionError('starting checkpoint tensor mismatch: '+key)
    return model


def run_arm(directory, *, weight, saved, train, validation, schedule, input_hashes,
            seed, validation_interval, max_seconds, stepper_factory=GuardedWMStepper):
    directory.mkdir(exist_ok=False)
    started = time.monotonic()
    cpu_started = time.process_time()
    result = {'status': 'RUNNING', 'weight': weight, 'history': [], 'validations': [],
              'updates_completed': 0}
    try:
        with arm_deadline(max_seconds):
            random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
            model = _new_model(saved, weight)
            result['initial_tensor_sha256'] = tensor_digest(model.state_dict())
            result['initial_tensors_equal_to_source'] = True
            stepper = stepper_factory(model, lr=3e-4, weight_decay=1e-4,
                grad_clip=1., device='cpu', warmup_steps=20)
            result['fresh_optimizer_empty'] = len(stepper.opt.state) == 0
            if not result['fresh_optimizer_empty']: raise AssertionError('optimizer not fresh')
            selector = ValidationCheckpointSelector(model, validation, directory/'best_model.pt',
                        seed=seed, input_hashes={s: input_hashes[s] for s in ('train','validation')})
            write_json(directory/'configuration.json', {
                'weight': weight, 'model_config': model.config_dict(), 'seed': seed,
                'updates': len(schedule), 'batch_size_episodes': 4, 'lr': 3e-4,
                'weight_decay': 1e-4, 'warmup_steps': 20, 'grad_clip': 1.,
                'device': 'cpu', 'threads': 1, 'max_seconds': max_seconds,
                'validation_interval': validation_interval, 'initial_source_update': 200,
                'sample_schedule': schedule, 'selection': 'common full-validation prior forecast loss',
                'input_hashes': input_hashes, 'actor_critic_updates': 0, 'environment_steps': 0})
            def validate(update):
                selector.consider(update)
                analysis = diagnose_model(model, validation, seed=seed+50_000)
                item = {'update': update, 'selection': selector.history[-1], 'analysis': analysis,
                        'elapsed_seconds': time.monotonic()-started}
                result['validations'].append(item)
                write_json(directory/f'validation_{update:04d}.json', item)
                print(json.dumps({'arm': directory.name, 'update': update,
                    'validation_loss': selector.history[-1]['prior_forecast_loss'],
                    'observation_mae': analysis['metrics']['prior_one_step_observation_prediction']['values']['overall_mae_on_known_values']}), flush=True)
            validate(0)
            with (directory/'training.jsonl').open('x') as log:
                for update, indices in enumerate(schedule, 1):
                    batch = scheduled_batch(train, indices)
                    batch_hash = tensor_digest(batch)
                    logs = stepper.step(batch)
                    item = {'update': update, 'episode_indices': indices, 'batch_sha256': batch_hash,
                            'elapsed_seconds': time.monotonic()-started, **logs}
                    log.write(json.dumps(item, allow_nan=False)+'\n'); log.flush()
                    result['history'].append(item)
                    result['updates_completed'] = stepper.steps
                    if update % validation_interval == 0: validate(update)
            selected = selector.seal()
            result.update(selected_update=selected.update, selected_validation_loss=selected.validation_loss)
            with (directory/'final_checkpoint.pt').open('xb') as file:
                torch.save({'model_config': model.config_dict(), 'model': model.state_dict(),
                    'world_model_stepper': stepper.state_dict(), 'update': stepper.steps,
                    'torch_rng': torch.get_rng_state(), 'python_rng': random.getstate(),
                    'numpy_rng': np.random.get_state(), 'seed': seed}, file)
            final_analysis = {s: diagnose_model(model, replay, seed=seed+50_000)
                              for s,replay in (('train',train),('validation',validation))}
            selected_saved = torch.load(selected.path, map_location='cpu', weights_only=True)
            selected_model = RedWorldModel(RedModelConfig(**selected_saved['model_config']))
            selected_model.load_state_dict(selected_saved['model'], strict=True)
            selected_analysis = {s: diagnose_model(selected_model, replay, seed=seed+50_000)
                                 for s,replay in (('train',train),('validation',validation))}
            result.update(status='COMPLETED', selected=selected_analysis, final=final_analysis)
    except ArmTimeLimit as error:
        result.update(status='TIME_LIMIT', error=str(error))
    except Exception as error:
        result.update(status='FAILED', error=f'{type(error).__name__}: {error}')
    result['elapsed_seconds'] = time.monotonic()-started
    result['cpu_seconds'] = time.process_time()-cpu_started
    result['process_peak_rss_mib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
    write_json(directory/'report.json', result)
    return result


def run_comparison(checkpoint, dataset_dir, output_root, *, seed=20261119, updates=200,
                   validation_interval=20, max_seconds=300, stepper_factory=GuardedWMStepper):
    if not 1 <= updates <= 200 or not 1 <= validation_interval <= updates or not 0 < max_seconds <= 300:
        raise ValueError('comparison exceeds approved budget')
    torch.set_num_threads(1)
    checkpoint, dataset_dir = Path(checkpoint), Path(dataset_dir)
    # Strict whitelist: no test path, test archive, or test metadata is opened.
    paths = {'initial_checkpoint': checkpoint,
             'train': dataset_dir/'train.npz', 'validation': dataset_dir/'validation.npz'}
    input_hashes = {key: sha256(path) for key,path in paths.items()}
    train, validation = RedReplay.load(paths['train']), RedReplay.load(paths['validation'])
    if len(train.episodes)!=20 or len(validation.episodes)!=5:
        raise ValueError('requires frozen 20-train/5-validation pilot')
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if saved['update'] != 200: raise ValueError('initial checkpoint must be update 200')
    schedule = make_schedule(seed, len(train.episodes), updates)
    run = Path(output_root)/('prior-loss-comparison-'+uuid.uuid4().hex[:12])
    run.mkdir(parents=True, exist_ok=False)
    git_commit = subprocess.check_output(['git','rev-parse','HEAD'], text=True).strip()
    git_diff = subprocess.check_output(['git','diff'], text=True)
    with (run/'source.diff').open('x') as file: file.write(git_diff)
    configuration = {'created_utc': datetime.now(timezone.utc).isoformat(), 'git_commit':git_commit,
        'argv':sys.argv, 'cwd':str(Path.cwd()), 'input_paths':{k:str(p) for k,p in paths.items()},
        'input_sha256': input_hashes, 'seed': seed, 'schedule':schedule, 'updates_per_arm':updates,
        'validation_interval':validation_interval,'max_seconds_per_arm':max_seconds,
        'device':'cpu','threads':1,'actor_critic_updates':0,'environment_steps':0,
        'environment':{k:os.environ.get(k) for k in ('CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS','MKL_NUM_THREADS','PYTHONPATH')}}
    write_json(run/'configuration.json',configuration)
    reference = _new_model(saved, 0.)
    reference_analysis = {s: diagnose_model(reference, replay, seed=seed+50_000)
                          for s,replay in (('train',train),('validation',validation))}
    results = {}
    started = time.monotonic()
    for name, weight in (('baseline',0.),('prior_loss',1.)):
        result = run_arm(run/name, weight=weight, saved=saved, train=train, validation=validation,
            schedule=schedule, input_hashes=input_hashes, seed=seed,
            validation_interval=validation_interval,max_seconds=max_seconds,
            stepper_factory=stepper_factory)
        results[name] = result
        if result['status'] != 'COMPLETED': break  # no silent retry/other-arm continuation
    complete = len(results)==2 and all(r['status']=='COMPLETED' for r in results.values())
    same_initial = complete and results['baseline']['initial_tensor_sha256']==results['prior_loss']['initial_tensor_sha256']
    same_batches = complete and [(r['episode_indices'],r['batch_sha256']) for r in results['baseline']['history']]==[(r['episode_indices'],r['batch_sha256']) for r in results['prior_loss']['history']]
    unchanged = input_hashes=={key:sha256(path) for key,path in paths.items()}
    report = {'status': 'COMPLETED' if complete and same_initial and same_batches and unchanged else 'STOPPED_OR_FAILED',
        'reference':reference_analysis,'arms':results,'initial_tensors_identical':same_initial,
        'batch_sequences_identical':same_batches,'inputs_unchanged':unchanged,
        'total_optimizer_updates':sum(r['updates_completed'] for r in results.values()),
        'elapsed_arms_seconds':time.monotonic()-started,'test_loaded':False,
        'actor_critic_updates':0,'environment_steps':0,'git_commit':git_commit}
    write_json(run/'report.json', report)
    print(json.dumps({'run':str(run),'status':report['status'],'updates':report['total_optimizer_updates'],
                      'identical_start':same_initial,'identical_batches':same_batches}),flush=True)
    return run,report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',required=True,type=Path)
    parser.add_argument('--dataset-dir',required=True,type=Path)
    parser.add_argument('--output-root',required=True,type=Path)
    args=parser.parse_args()
    _,report=run_comparison(args.checkpoint,args.dataset_dir,args.output_root)
    if report['status']!='COMPLETED': raise SystemExit(1)


if __name__=='__main__':main()
