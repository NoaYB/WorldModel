"""Paired binary Brier decomposition on standalone synthetic interfaces."""
from __future__ import annotations

import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import platform
import subprocess
import time
import uuid

import numpy as np

from synthetic_reconstruction import benchmark as b

TRACKS = ('iid', 'correlated', 'disjoint')
PARITIES = ((0, None), (1, 0), (1, 1))
PAIR_STATES = np.array([(0, 0), (0, 1), (1, 0), (1, 1)])
PAIR_PRIOR = np.array([.45, .05, .05, .45])


def generate(track, condition, seed, split, size):
    bits, mask = b.generate(condition, seed, split, size)
    if track == 'correlated':
        toggle = b.rng(seed, split, 2).random((size, 8)) < .10
        bits[:, 1::2] = bits[:, ::2] ^ toggle
    if track == 'disjoint':
        for start, parity in zip((0, 8), PARITIES[split]):
            if parity is not None:
                bits[:, start+7] = np.logical_xor.reduce(bits[:, start:start+7], axis=1) ^ bool(parity)
    return bits, mask


def evidence(condition, interface, x):
    """Likelihood of each feature of the observed representation given each bit."""
    if interface == 'prefix_256':
        value = x[:, :8].astype(bool)
        likelihood = np.ones((len(x), 16, 2))
        likelihood[:, :8, 0] = ~value
        likelihood[:, :8, 1] = np.where(value, 1., .25 if condition.masked else 0.)
        return likelihood

    visible = x[:, 16:].astype(bool)
    values = x[:, :16]
    if interface == 'raw' and condition.mixed:
        values = values @ b.H.T
    threshold = .5
    values = values >= threshold
    if interface == 'emitted':
        p_one = np.where(values, .9, .1)
        return np.stack((np.where(visible, 1-p_one, 1.),
                         np.where(visible, p_one, 1.)), axis=-1)
    return np.stack((~visible | ~values, ~visible | values), axis=-1).astype(float)


def posterior(track, condition, split, likelihood):
    if track == 'correlated':
        left = likelihood[:, ::2, PAIR_STATES[:, 0]]
        right = likelihood[:, 1::2, PAIR_STATES[:, 1]]
        weights = left * right * PAIR_PRIOR
        probabilities = weights / weights.sum(axis=-1, keepdims=True)
        return (probabilities @ PAIR_STATES).reshape(-1, 16)

    prior = condition.prior
    weights = likelihood * np.stack((1-prior, prior), axis=-1)
    q = weights[..., 1] / weights.sum(axis=-1)
    if track == 'disjoint':
        for start, parity in zip((0, 8), PARITIES[split]):
            if parity is None:
                continue
            block = q[:, start:start+8]
            signed = 1 - 2*block
            sign = (-1)**parity
            normalizer = 1 + sign * signed.prod(axis=1)
            for j in range(8):
                other = signed[:, :j].prod(axis=1) * signed[:, j+1:].prod(axis=1)
                block[:, j] *= (1 - sign * other) / normalizer
    return q


def oracle(track, condition, split, interface, x):
    return posterior(track, condition, split, evidence(condition, interface, x))


def decompose(bits, raw_mean, interface_mean, prediction, visible):
    raw = (raw_mean - bits)**2
    interface = (interface_mean - bits)**2
    fitted = (prediction - bits)**2
    info = interface - raw
    excess = fitted - interface
    total = fitted - raw
    metrics = {
        'raw_oracle': raw, 'interface_oracle': interface, 'readout': fitted,
        'information_loss': info, 'excess_readout': excess, 'total_excess': total,
        'residual': total - (info + excess),
        'oracle_distance_squared': (interface_mean - raw_mean)**2,
        'readout_distance_squared': (prediction - interface_mean)**2,
    }
    scores = {}
    for scope, mask in [('overall', np.ones_like(visible)), ('visible', visible), ('masked', ~visible)]:
        counts = mask.sum(axis=0)
        supported = counts > 0
        # Apply the same per-bit and per-example weights to every paired contrast.
        scores[scope] = {'count': int(counts.sum())}
        for name, values in metrics.items():
            scores[scope][name] = (
                float(((values * mask).sum(axis=0)[supported] / counts[supported]).mean())
                if supported.any() else None
            )
    return scores


def verify_oracles():
    states = ((np.arange(65536)[:, None] >> np.arange(16)) & 1).astype(bool)
    checks = {}
    for track, imbalanced, mixed, masked in product(TRACKS, (False, True), (False, True), (False, True)):
        if track != 'iid' and (imbalanced or mixed):
            continue
        condition = b.Condition(imbalanced, mixed, masked)
        track_error = 0.
        for split in range(3):
            bits, visible = generate(track, condition, 123, split, 3)
            representations = b.representations(condition, bits, visible)
            representations['emitted'] = b.emit(representations['pre_sampling'], 93)
            if track == 'correlated':
                pairs = 2*states[:, ::2] + states[:, 1::2]
                prior = PAIR_PRIOR[pairs].prod(axis=1)
            else:
                prior = np.where(states, condition.prior, 1-condition.prior).prod(axis=1)
            if track == 'disjoint':
                for start, parity in zip((0, 8), PARITIES[split]):
                    if parity is not None:
                        prior *= states[:, start:start+8].sum(axis=1) % 2 == parity
            for name, x in representations.items():
                likelihood = evidence(condition, name, x)
                for row in range(len(x)):
                    mass = prior * likelihood[row, np.arange(16), states.astype(int)].prod(axis=1)
                    expected = mass @ states.astype(float) / mass.sum()
                    actual = oracle(track, condition, split, name, x[row:row+1])[0]
                    track_error = max(track_error, float(np.max(np.abs(actual - expected))))
        checks[f'{track}/{condition.name}'] = track_error
    if max(checks.values()) > 1e-10:
        raise AssertionError(f'conditional oracle disagrees with enumeration: {checks}')
    return checks


CONTRASTS = ('information_loss', 'excess_readout', 'total_excess')


def summarize(rows):
    cells = {}
    for row in rows:
        key = '/'.join(row[k] for k in ('track', 'condition', 'interface', 'family'))
        cells.setdefault(key, {}).setdefault(row['generator_seed'], {}).setdefault(row['fit_seed'], []).append(row)

    summary = {}
    for key, generators in cells.items():
        cell = {}
        for scope in ('overall', 'visible', 'masked'):
            if next(iter(next(iter(generators.values())).values()))[0]['metrics'][scope]['count'] == 0:
                continue
            scope_summary = {}
            for metric in ('raw_oracle', 'interface_oracle', 'readout', *CONTRASTS):
                fit_values = {}
                draw_sd = {}
                generator_values = {}
                for gen, fits in generators.items():
                    means = []
                    for fit_seed, draws in fits.items():
                        values = [r['metrics'][scope][metric] for r in draws]
                        mean = float(np.mean(values))
                        fit_values.setdefault(fit_seed, []).append(mean)
                        means.append(mean)
                        if len(values) > 1:
                            draw_sd[f'{gen}/{fit_seed}'] = float(np.std(values, ddof=1))
                    generator_values[gen] = float(np.mean(means))
                values = list(generator_values.values())
                scope_summary[metric] = {
                    'mean': float(np.mean(values)), 'by_generator': generator_values,
                    'generator_sd': float(np.std(values, ddof=1)) if len(values) > 1 else None,
                    'generator_range': [min(values), max(values)],
                    'by_fit': {seed: float(np.mean(v)) for seed, v in fit_values.items()},
                    'draw_sd_by_checkpoint': draw_sd,
                }
            cell[scope] = scope_summary
        summary[key] = cell
    return summary


def run(output, smoke):
    wall = time.perf_counter()
    cpu = time.process_time()
    checks = verify_oracles()
    sizes = (256, 96, 128) if smoke else b.SIZES
    generators = b.GENERATOR_SEEDS[:1] if smoke else b.GENERATOR_SEEDS
    fitting = b.FIT_SEEDS[:1] if smoke else b.FIT_SEEDS
    rows, datasets = [], {}
    for track in TRACKS:
        for imbalanced, mixed, masked in product((False, True), repeat=3):
            if track != 'iid' and (imbalanced or mixed):
                continue
            condition = b.Condition(imbalanced, mixed, masked)
            for generator in generators:
                train, validation = (generate(track, condition, generator, i, sizes[i])
                                     for i in (0, 1))
                x_train = b.representations(condition, *train)
                y_train = b.targets(train[0])
                probes = {}
                for seed in fitting:
                    x_train['emitted'] = b.emit(x_train['pre_sampling'], seed)
                    for family in ('linear', 'relu'):
                        transform = b.feature_map(seed, family == 'relu')
                        for interface, x in x_train.items():
                            probes[seed, family, interface] = b.fit(x, y_train, transform)

                evaluation = generate(track, condition, generator, 2, sizes[2])
                bits, visible = evaluation
                representation = b.representations(condition, bits, visible)
                raw_reference = oracle(track, condition, 2, 'raw', representation['raw'])
                draws = {name: {None: x} for name, x in representation.items()}
                draws['emitted'] = {seed: b.emit(representation['pre_sampling'], seed)
                                    for seed in b.DRAW_SEEDS}
                for name, samples in draws.items():
                    for draw_seed, x in samples.items():
                        reference = oracle(track, condition, 2, name, x)
                        if name == 'emitted':
                            # With raw visible values available, the emitted value
                            # supplies no additional conditional evidence.
                            channels = (evidence(condition, 'raw', representation['raw']) *
                                        evidence(condition, 'emitted', x))
                            joint = posterior(track, condition, 2, channels)
                        for fit_seed, family in product(fitting, ('linear', 'relu')):
                            prediction = probes[fit_seed, family, name](x)[:, :16].clip(0, 1)
                            metrics = decompose(bits, raw_reference, reference, prediction, visible)
                            if name == 'emitted':
                                joint_metrics = decompose(bits, raw_reference, joint, prediction, visible)
                                for scope in metrics:
                                    metrics[scope]['raw_plus_emitted_oracle'] = joint_metrics[scope]['interface_oracle']
                            rows.append(dict(track=track, condition=condition.name, interface=name,
                                             generator_seed=generator, fit_seed=fit_seed,
                                             draw_seed=draw_seed, family=family, metrics=metrics))
                manifest = b.split_evidence((train, validation, evaluation))
                if track == 'disjoint' and any(manifest['common_source_states'].values()):
                    raise AssertionError('disjoint track shares source patterns across splits')
                datasets[f'{track}/{condition.name}/{generator}'] = manifest
                print(f'completed {track}/{condition.name}/{generator}', flush=True)
    root = output / f'{"smoke" if smoke else "full"}-{uuid.uuid4().hex[:12]}'
    root.mkdir(parents=True, exist_ok=False)
    with (root / 'scores.jsonl').open('x') as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False, separators=(',', ':')) + '\n')
    source = Path(__file__)
    paths = (source, source.with_name('DECOMPOSITION_PROTOCOL.md'), Path(b.__file__))
    report = dict(checks=checks, sizes=sizes, generator_seeds=generators, fitting_seeds=fitting,
                  draw_seeds=b.DRAW_SEEDS, datasets=datasets, rows=len(rows), summary=summarize(rows),
                  numpy=np.__version__, python=platform.python_version(),
                  git_head=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                  sha256={p.name: sha256(p.read_bytes()).hexdigest() for p in (*paths, root/'scores.jsonl')},
                  wall_seconds=time.perf_counter()-wall, cpu_seconds=time.process_time()-cpu)
    (root / 'report.json').write_text(json.dumps(report, allow_nan=False, indent=2))
    print(root)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--output', type=Path, default=Path('outputs/synthetic_reconstruction/phase7b'))
    args = parser.parse_args()
    run(args.output, args.smoke)
