"""Standalone synthetic reconstruction experiment."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from hashlib import sha256
from itertools import product
import json
import os
import sys
from pathlib import Path
import platform
import subprocess
import time
import uuid

import numpy as np

GENERATOR_SEEDS = (1103, 2207, 3313)
FIT_SEEDS = (17, 29, 43, 59, 71)
DRAW_SEEDS = (101, 202, 303)
SIZES = (20_000, 5_000, 10_000)
H = np.ones((1, 1))
for _ in range(4):
    H = np.block([[H, H], [H, -H]])
H /= 4
PROJECTION = H[:4].T
INTERFACES = ('raw', 'encoder', 'drop_four', 'prefix_256', 'pre_sampling', 'emitted')
CLEAN_POSITIVE = ('raw', 'encoder', 'pre_sampling')


@dataclass(frozen=True)
class Condition:
    imbalanced: bool
    mixed: bool
    masked: bool

    @property
    def prior(self):
        return np.tile([.05, .20, .50, .80], 4) if self.imbalanced else np.full(16, .5)

    @property
    def name(self):
        return '_'.join((('imbalanced' if self.imbalanced else 'balanced'),
                         ('mixed' if self.mixed else 'identity'),
                         ('masked' if self.masked else 'clean')))


def rng(*key):
    return np.random.default_rng(np.random.SeedSequence(key))


def generate(condition, seed, split, size):
    bits = rng(seed, split, 0).random((size, 16)) < condition.prior
    mask = rng(seed, split, 1).random((size, 16)) >= (.25 if condition.masked else 0)
    return bits, mask


def class_probabilities(probability):
    a, b = probability[:, :8:2], probability[:, 1:8:2]
    return np.stack(((1-a)*(1-b), (1-a)*b, a*(1-b), a*b), axis=-1)


def pack(bit, categorical, continuous):
    return np.concatenate((bit, categorical.reshape(len(bit), 16), continuous), axis=1)


def expected_targets(probability):
    return pack(probability, class_probabilities(probability), (probability - .5) @ PROJECTION)


def targets(bits):
    return expected_targets(bits.astype(float))


def oracle(bits, mask, prior):
    return expected_targets(np.where(mask, bits, prior))


def representations(condition, bits, mask):
    clean = (bits & mask).astype(float)
    raw = np.column_stack((clean @ H if condition.mixed else clean, mask))
    recovered = np.rint(raw[:, :16] @ H.T) if condition.mixed else raw[:, :16]
    encoded = np.column_stack((recovered, mask))
    dropped = encoded.copy()
    dropped[:, :4] = dropped[:, 16:20] = 0
    prefix = np.zeros_like(encoded)
    prefix[:, :8] = encoded[:, :8]
    noisy = .1 + .8 * np.where(mask, bits, condition.prior)
    return dict(zip(INTERFACES[:-1], (raw, encoded, dropped, prefix, np.column_stack((noisy, mask)))))


def emit(pre, seed):
    sampled = rng(seed).random(pre[:, :16].shape) < pre[:, :16]
    return np.column_stack((sampled, pre[:, 16:]))


def prevalence_target(y):
    return y.mean(axis=0)


def score(prediction, y, visible, scale, reference):
    probability = prediction[:, :16].clip(0, 1)
    cat = prediction[:, 16:32].reshape(-1, 4, 4).clip(1e-9)
    cat /= cat.sum(axis=-1, keepdims=True)
    truth = y[:, :16].astype(bool)
    hit = (probability >= .5) == truth
    cat_truth = y[:, 16:32].reshape(-1, 4, 4).argmax(axis=-1)
    cat_hit = cat.argmax(axis=-1) == cat_truth
    log_loss = -np.log(np.take_along_axis(cat, cat_truth[..., None], axis=-1)[..., 0])
    error = (prediction[:, 32:] - y[:, 32:]) / scale
    squared = (probability - truth) ** 2
    ref_squared = (reference[:, :16] - truth) ** 2
    cat_visible = visible[:, :8].reshape(-1, 4, 2).all(axis=-1)
    complete = visible.all(axis=1)

    def mean(values):
        return float(values.mean()) if values.size else None

    def macro(values):
        defined = [x for x in values if x is not None]
        return float(np.mean(defined)) if defined else None

    outcomes = {}
    for scope, bit_mask, cat_mask, row_mask in (
        ('overall', np.ones_like(visible), np.ones_like(cat_visible), np.ones_like(complete)),
        ('visible', visible, cat_visible, complete),
        ('masked', ~visible, ~cat_visible, ~complete),
    ):
        bits, classes = [], []
        for j, active in enumerate(bit_mask.T):
            positive = active & truth[:, j]
            negative = active & ~truth[:, j]
            rates = [mean(hit[subset, j]) for subset in (positive, negative)]
            bits.append({'positive': int(positive.sum()), 'negative': int(negative.sum()),
                         'balanced_accuracy': macro(rates) if None not in rates else None,
                         'brier': mean(squared[active, j]),
                         'oracle_excess_brier': mean((squared-ref_squared)[active, j])})
        for j, active in enumerate(cat_mask.T):
            masks = [active & (cat_truth[:, j] == label) for label in range(4)]
            classes.append({'class_support': [int(m.sum()) for m in masks],
                            'macro_recall': macro([mean(cat_hit[m, j]) for m in masks]),
                            'log_loss': mean(log_loss[active, j])})
        mse = mean(error[row_mask] ** 2)
        outcomes[scope] = {
            'macro_binary_brier': macro([bit['brier'] for bit in bits]),
            'macro_binary_balanced_accuracy': macro([bit['balanced_accuracy'] for bit in bits]),
            'oracle_excess_brier': macro([bit['oracle_excess_brier'] for bit in bits]),
            'bit_support': int(bit_mask.sum()),
            'bits': bits,
            'categorical': classes,
            'categorical_support': int(cat_mask.sum()),
            'continuous_support': int(row_mask.sum()) * error.shape[1],
            'continuous_mae': mean(np.abs(error[row_mask])),
            'continuous_rmse': None if mse is None else float(np.sqrt(mse)),
            'whole_vector_count': int(row_mask.sum()),
            'whole_vector_exact_recovery': mean(hit[row_mask].all(axis=1)),
        }
    return outcomes


def feature_map(seed, nonlinear):
    if not nonlinear:
        return lambda x: x
    random = rng(seed)
    weights = random.normal(size=(32, 64)) / np.sqrt(32)
    bias = random.normal(scale=.5, size=64)
    return lambda x: np.column_stack((x, np.maximum(0, x @ weights + bias)))


def fit(x, y, transform):
    features = transform(x)
    location = features.mean(axis=0)
    target_mean = y.mean(axis=0)
    centered = features - location
    covariance = centered.T @ centered
    covariance.flat[::len(location) + 1] += .001 * len(x)
    coefficients = np.linalg.solve(covariance, centered.T @ (y - target_mean))
    return lambda source: (transform(source) - location) @ coefficients + target_mean


def analytic_controls():
    states = (np.arange(65536)[:, None] >> np.arange(16) & 1).astype(bool)
    full = np.ones_like(states)
    balanced = Condition(False, True, False)
    encoded = representations(balanced, states, full)
    y = targets(states)
    expected = expected_targets(np.column_stack((np.full((len(states), 4), .5), states[:, 4:])))
    prefix = encoded['prefix_256'][:, :8].astype(int)
    codes = prefix @ (1 << np.arange(8))
    restored = np.column_stack((prefix, np.zeros_like(prefix))).astype(bool)
    pairs = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    xor_truth = np.array([False, True, True, False])
    xor = np.abs(pairs[:, 0] - pairs[:, 1]).astype(bool)
    hidden = full.copy()
    hidden[:, 0] = False
    mixed_prior = Condition(True, True, True).prior
    masked = oracle(states, hidden, mixed_prior)
    empirical_prevalence = prevalence_target(y)
    return {
        'clean_bit_exact': float((encoded['encoder'][:, :16] == states).all(axis=1).mean()),
        'clean_target_max_error': float(np.abs(expected_targets(encoded['encoder'][:, :16]) - y).max()),
        'prevalence_max_error': float(np.abs(empirical_prevalence - expected_targets(np.full((1, 16), .5))[0]).max()),
        'oracle_hidden_probability_max_error': float(np.abs(masked[:, 0] - .05).max()),
        'oracle_visible_probability_max_error': float(np.abs(masked[:, 1:16] - states[:, 1:]).max()),
        'oracle_conditional_target_max_error': float(np.abs(
            masked - (.95 * targets(states & hidden) + .05 * targets(states | ~hidden))
        ).max()),
        'drop_four_brier': float(((expected[:, :16] - states)**2).mean()),
        'prefix_codes': int(np.unique(codes).size),
        'prefix_exact': float((restored == states).all(axis=1).mean()),
        'xor_linear_accuracy': float((pairs.any(axis=1) == xor_truth).mean()),
        'xor_nonlinear_accuracy': float((xor == xor_truth).mean()),
    }


def validate_controls(controls):
    for key, value in {
        'clean_bit_exact': 1, 'clean_target_max_error': 0, 'prevalence_max_error': 0,
        'oracle_hidden_probability_max_error': 0, 'oracle_visible_probability_max_error': 0,
        'oracle_conditional_target_max_error': 0, 'drop_four_brier': .0625,
        'prefix_codes': 256, 'prefix_exact': 256 / 65536,
        'xor_linear_accuracy': .75, 'xor_nonlinear_accuracy': 1,
    }.items():
        if not np.isclose(controls[key], value, rtol=0, atol=1e-10):
            raise ValueError(f'analytic control {key}: expected {value}, got {controls[key]}')


def split_evidence(data):
    state_coverage = []
    manifest = []
    for i, (bits, mask) in enumerate(data):
        source_ids = np.packbits(bits, axis=1)
        payload = np.packbits(np.column_stack((bits, mask)), axis=1)
        states = {row.tobytes() for row in source_ids}
        identities = np.column_stack((np.full(len(bits), i), np.arange(len(bits)))).astype('<i8')
        state_coverage.append(states)
        manifest.append({
            'split_index': i, 'examples': len(bits),
            'unique_source_states': len(states),
            'duplicate_source_rows': len(bits) - len(states),
            'duplicate_source_mask_rows': len(bits) - np.unique(payload, axis=0).shape[0],
            'payload_sha256': sha256(payload.tobytes()).hexdigest(),
            'identity_sha256': sha256(identities.tobytes()).hexdigest(),
        })
    return {
        'splits': manifest,
        'duplicate_record_ids': 0,  # IDs are constructed from distinct split indices and row indices.
        'common_source_states': {
            f'{a}_{b}': len(state_coverage[a] & state_coverage[b])
            for a, b in ((0, 1), (0, 2), (1, 2))
        },
    }


def summarize(rows):
    clean = [row for row in rows if row['split'] == 2]
    groups = {}
    for row in clean:
        key = '/'.join((row['condition'], row['interface'], row['family']))
        groups.setdefault(key, []).append(row)

    def means_by(rows, seed_key):
        grouped = {}
        for row in rows:
            grouped.setdefault(row[seed_key], []).append(row['metrics']['overall']['macro_binary_brier'])
        return {key: float(np.mean(values)) for key, values in grouped.items()}

    summary = {}
    for key, group in groups.items():
        checkpoints = {}
        for row in group:
            checkpoints.setdefault((row['generator_seed'], row['fit_seed']), []).append(row)
        nested = {}
        for (generator, fit_seed), subset in checkpoints.items():
            values = list(means_by(subset, 'draw_seed').values())
            if len(values) > 1:
                nested[f'{generator}/{fit_seed}'] = {
                    'by_draw': means_by(subset, 'draw_seed'), 'sample_sd': float(np.std(values, ddof=1)),
                }
        positive = (key.split('/')[0].endswith('_clean') and
                    group[0]['interface'] in CLEAN_POSITIVE)
        summary[key] = {
            'brier_by_generator_seed': means_by(group, 'generator_seed'),
            'brier_by_fitting_seed': means_by(group, 'fit_seed'),
            'nested_draw_variability': nested,
            'positive_control': ({
                'rows': len(group), 'passed': sum(
                    row['metrics']['overall']['macro_binary_brier'] <= .01 and
                    row['metrics']['overall']['macro_binary_balanced_accuracy'] >= .99
                    for row in group
                ),
            } if positive else None),
        }
    return summary


def run(output, *, smoke=False):
    start = time.perf_counter()
    cpu_start = time.process_time()
    controls = analytic_controls()
    validate_controls(controls)
    sizes = (256, 96, 128) if smoke else SIZES
    generators = GENERATOR_SEEDS[:1] if smoke else GENERATOR_SEEDS
    seeds = FIT_SEEDS[:1] if smoke else FIT_SEEDS
    manifest = {}
    rows = []
    for condition_args in product((False, True), repeat=3):
        condition = Condition(*condition_args)
        for generator in generators:
            data = [generate(condition, generator, i, sizes[i]) for i in (0, 1)]
            y_train = targets(data[0][0])
            scale = y_train[:, 32:].std(axis=0)
            scale[scale == 0] = 1
            train = representations(condition, *data[0])
            probes = {}
            for fit_seed in seeds:
                for nonlinear in (False, True):
                    family = 'relu' if nonlinear else 'linear'
                    transform = feature_map(fit_seed, nonlinear)
                    x_train = {**train, 'emitted': emit(train['pre_sampling'], fit_seed)}
                    for name, x in x_train.items():
                        probes[fit_seed, family, name] = fit(x, y_train, transform)

            for split in (1, 2):
                if split == 2:
                    data.append(generate(condition, generator, split, sizes[split]))
                bits, mask = data[split]
                y = targets(bits)
                reference = oracle(bits, mask, condition.prior)
                inputs = representations(condition, bits, mask)
                emitted = {draw: emit(inputs['pre_sampling'], draw) for draw in DRAW_SEEDS}

                def record(interface, family, fit_seed, draw, prediction):
                    rows.append(dict(condition=condition.name, generator_seed=generator,
                                     fit_seed=fit_seed, draw_seed=draw, split=split,
                                     interface=interface, family=family,
                                     metrics=score(prediction, y, mask, scale, reference)))

                record('oracle', 'analytic', None, None, reference)
                record('prevalence', 'analytic', None, None,
                       np.broadcast_to(prevalence_target(y_train), y.shape))
                for (fit_seed, family, name), predict in probes.items():
                    if name == 'emitted':
                        for draw, sampled in emitted.items():
                            record(name, family, fit_seed, draw, predict(sampled))
                    else:
                        record(name, family, fit_seed, None, predict(inputs[name]))

            manifest[f'{condition.name}/{generator}'] = split_evidence(data)
            print(f'completed {condition.name}/{generator}', flush=True)

    out = output / f'{"smoke" if smoke else "full"}-{uuid.uuid4().hex[:12]}'
    out.mkdir(parents=True, exist_ok=False)
    source = Path(__file__)
    report = {
        'controls': controls, 'generator_seeds': generators, 'fit_seeds': seeds,
        'draw_seeds': DRAW_SEEDS, 'sizes': sizes, 'smoke': smoke,
        'numpy': np.__version__, 'python': platform.python_version(),
        'platform': platform.platform(), 'processor': platform.processor(),
        'argv': sys.argv, 'openblas_num_threads': os.environ.get('OPENBLAS_NUM_THREADS'),
        'git_head_at_run': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
        'protocol_sha256': sha256(source.with_name('PROTOCOL.md').read_bytes()).hexdigest(),
        'source_sha256': sha256(source.read_bytes()).hexdigest(),
        'datasets': manifest, 'summary': summarize(rows), 'score_rows': len(rows),
    }
    with (out / 'scores.jsonl').open('x') as file:
        for row in rows:
            file.write(json.dumps(row, allow_nan=False, separators=(',', ':')) + '\n')
    report['scores_sha256'] = sha256((out / 'scores.jsonl').read_bytes()).hexdigest()
    report['wall_seconds'] = time.perf_counter() - start
    report['cpu_seconds'] = time.process_time() - cpu_start
    with (out / 'report.json').open('x') as file:
        json.dump(report, file, allow_nan=False, indent=2)
    print(out)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--output', type=Path, default=Path('outputs/synthetic_reconstruction'))
    args = parser.parse_args()
    run(args.output, smoke=args.smoke)


if __name__ == '__main__':
    main()
