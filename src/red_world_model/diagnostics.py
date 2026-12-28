"""Read-only checkpoint diagnosis on train/validation only; no fitting or test."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import uuid

import torch

from red_world_model.data import RedReplay
from attackers.world_model.model import RedModelConfig, RedWorldModel
from red_world_model.validation_metrics import (
    HOST_FIELDS,
    _binary_classification_stats,
    _categorical_stats,
    batch_all_episodes,
    eligible_forecast_steps,
    score_model,
)
from attackers.world_model.wm_training import prior_forecast_loss


def load_checkpoint(checkpoint: Path) -> dict:
    """Load historical best_model.pt or full final_checkpoint.pt safely on CPU.

    Tries weights_only=True first; falls back to weights_only=False only when
    loading a local full training checkpoint containing RNG state objects.
    """
    checkpoint = Path(checkpoint)
    try:
        return torch.load(checkpoint, map_location='cpu', weights_only=True)
    except Exception as error:
        if 'Weights only load failed' not in str(error):
            raise
        return torch.load(checkpoint, map_location='cpu', weights_only=False)


def compare_fields(prediction, batch):
    """Separate persistence, actual changes, newly known fields, and prevalence.

    Reset, padding, invalid-predecessor, and post-episode-boundary rows are
    excluded via eligible_forecast_steps(). 'Changed' requires both values to
    be known; newly-known targets are reported separately, not mislabeled as
    changes. Errors are in native units. Binary classification metrics and
    categorical accuracy are reported separately from scalar MAE with explicit
    denominators and class counts.
    """
    values, known = batch['values'].float(), batch['known'].bool()
    forecast_valid = eligible_forecast_steps(batch)
    truth, previous = values[:, 1:], values[:, :-1]
    prediction = prediction[:, 1:]
    keep = known[:, 1:] & forecast_valid[:, 1:, None]
    both = keep & known[:, :-1]
    changed = both & (truth != previous)
    unchanged = both & (truth == previous)
    newly_known = keep & ~known[:, :-1]
    fields = values.shape[-1]
    if (fields - 1) % 7:
        raise ValueError('diagnostic requires the native seven-field schema')
    result = {}
    for offset, name in enumerate((*HOST_FIELDS, 'quadrant')):
        ids = ([fields - 1] if name == 'quadrant'
               else list(range(offset, fields - 1, 7)))
        target, pred, copy = truth[..., ids], prediction[..., ids], previous[..., ids]
        is_binary = name not in ('type', 'quadrant')
        groups = {}
        for group, source_mask in [('all_known', keep), ('changed', changed),
                                   ('unchanged', unchanged), ('newly_known', newly_known)]:
            mask = source_mask[..., ids]
            count = int(mask.sum())
            row = {
                'field_type': 'binary' if is_binary else 'categorical',
                'count': count,
                'model_mae': None,
                'persistence_mae': None,
                'model_raw_mae': None,
                'persistence_raw_mae': None,
                'model_accuracy': None,
                'persistence_accuracy': None,
            }
            if is_binary:
                model_bin = _binary_classification_stats(pred >= 0.5, target.bool(), mask)
                pers_bin = _binary_classification_stats(copy >= 0.5, target.bool(), mask)
                if count:
                    raw_model_mae = float((pred - target).abs()[mask].mean())
                    raw_pers_mae = float((copy - target).abs()[mask].mean())
                    row.update(
                        model_mae=raw_model_mae,
                        persistence_mae=raw_pers_mae,
                        model_raw_mae=raw_model_mae,
                        persistence_raw_mae=raw_pers_mae,
                        model_accuracy=model_bin['accuracy'],
                        persistence_accuracy=pers_bin['accuracy'],
                    )
                row.update(
                    positive_count=model_bin['positive_count'],
                    negative_count=model_bin['negative_count'],
                    true_positive=model_bin['true_positive'],
                    false_positive=model_bin['false_positive'],
                    true_negative=model_bin['true_negative'],
                    false_negative=model_bin['false_negative'],
                    model_binary_classification=model_bin,
                    persistence_binary_classification=pers_bin,
                )
            else:
                model_cat = _categorical_stats(pred, target, mask)
                pers_cat = _categorical_stats(copy, target, mask)
                row.update(
                    model_mae=model_cat['raw_mae'],
                    persistence_mae=pers_cat['raw_mae'],
                    model_raw_mae=model_cat['raw_mae'],
                    persistence_raw_mae=pers_cat['raw_mae'],
                    model_rounded_mae=model_cat['rounded_mae'],
                    persistence_rounded_mae=pers_cat['rounded_mae'],
                    model_accuracy=model_cat['categorical_accuracy'],
                    persistence_accuracy=pers_cat['categorical_accuracy'],
                    model_categorical_accuracy=model_cat['categorical_accuracy'],
                    persistence_categorical_accuracy=pers_cat['categorical_accuracy'],
                    model_exact_match_count=model_cat['exact_match_count'],
                    persistence_exact_match_count=pers_cat['exact_match_count'],
                    class_counts=model_cat['class_counts'],
                    observed_class_count=model_cat['observed_class_count'],
                )
            groups[group] = row
        result[name] = groups
    return result


def diagnose_model(model, replay, *, seed):
    was_training = model.training
    try:
        metrics = score_model(model, replay, seed=seed)
        batch = batch_all_episodes(replay)
        model.eval()
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.manual_seed(seed)
            post, prior = model.observe(batch)
            prior_prediction = model.observation_head(prior.feat).reshape_as(batch['values'])
            post_prediction = model.observation_head(post.feat).reshape_as(batch['values'])
            prior_fields = compare_fields(prior_prediction, batch)
            posterior_fields = compare_fields(post_prediction, batch)
        prior_loss = prior_forecast_loss(model, replay, seed=seed)
    finally:
        model.train(was_training)
    return {
        'metrics': metrics,
        'field_diagnostics': prior_fields,
        'posterior_field_diagnostics': posterior_fields,
        'full_split_prior_loss': prior_loss,
    }


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_diagnostics(checkpoint: Path, dataset_dir: Path, output_root: Path, *, seed=20261119):
    """Only named train/validation archives are opened; test is never inspected."""
    checkpoint, dataset_dir = Path(checkpoint), Path(dataset_dir)
    torch.set_num_threads(1)
    before = {'checkpoint': file_hash(checkpoint)}
    before.update({s: file_hash(dataset_dir/(s+'.npz')) for s in ('train', 'validation')})
    saved = load_checkpoint(checkpoint)
    # Initialization consumes RNG but all scores use isolated fixed RNG scopes.
    with torch.random.fork_rng(devices=[]):
        model = RedWorldModel(RedModelConfig(**saved['model_config']))
    model.load_state_dict(saved['model'])
    model.eval()
    results = {}
    for split in ('train', 'validation'):
        replay = RedReplay.load(dataset_dir/(split+'.npz'))
        results[split] = diagnose_model(model, replay, seed=seed)
    after = {'checkpoint': file_hash(checkpoint)}
    after.update({s: file_hash(dataset_dir/(s+'.npz')) for s in ('train', 'validation')})
    if before != after:
        raise AssertionError('existing diagnostic inputs were changed')
    output = Path(output_root)/('train-validation-diagnosis-'+uuid.uuid4().hex[:12])
    output.mkdir(parents=True, exist_ok=False)
    report = {'scope': 'existing checkpoint; train/validation only; no fitting or selection',
              'checkpoint': str(checkpoint), 'checkpoint_update': saved['update'],
              'checkpoint_selection_repeated': False,
              'historical_checkpoint_selection_warning': 'sampled validation with replacement; not reselected here',
              'dataset_dir': str(dataset_dir), 'seed': seed, 'input_sha256': before,
              'inputs_unchanged': True, 'test_opened': False,
              'optimizer_updates': 0, 'simulator_steps': 0, 'splits': results}
    with (output/'report.json').open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    return output, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--dataset-dir', required=True, type=Path)
    parser.add_argument('--output-root', required=True, type=Path)
    parser.add_argument('--seed', type=int, default=20261119)
    args = parser.parse_args()
    output, report = run_diagnostics(args.checkpoint, args.dataset_dir, args.output_root, seed=args.seed)
    print(json.dumps({'output': str(output), 'optimizer_updates': 0,
                      'test_opened': False, 'inputs_unchanged': report['inputs_unchanged']}))


if __name__ == '__main__': main()
