"""Matched support intervention and generator-paired bootstrap."""
from __future__ import annotations

import argparse
import csv
import hashlib
from itertools import product
import json
from pathlib import Path
import subprocess
import time
import uuid

import numpy as np

from synthetic_reconstruction import benchmark as b
from synthetic_reconstruction import decomposition as d

GENERATORS = tuple(range(71001, 71021))
ARMS = ('same', 'shifted')
PRIMARY = {
    'raw_support_shift': (('raw', 'relu', 'shifted'), ('raw', 'relu', 'same')),
    'emitted_support_shift': (('emitted', 'relu', 'shifted'), ('emitted', 'relu', 'same')),
    'emitted_readout_family': (('emitted', 'linear', 'same'), ('emitted', 'relu', 'same')),
}
MARGIN = .001


def training_pair(condition, generator, size):
    # Use an independent training stream. The second parity stays odd in both arms.
    train, mask = b.generate(condition, generator, 0, size)
    for start in (0, 8):
        train[:, start+7] = ~np.logical_xor.reduce(train[:, start:start+7], axis=1)
    shifted = train.copy()
    shifted[:, 7] ^= True
    return {'same': (train, mask), 'shifted': (shifted, mask)}


def interval(values, indices):
    lower, upper = np.quantile(values[indices].mean(axis=1), [.05/6, 1-.05/6])
    return {
        'mean': float(values.mean()), 'lower': float(lower), 'upper': float(upper),
        'generator_sd': float(values.std(ddof=1)),
        'directional': bool(lower > 0 or upper < 0),
        'practical': ('meaningful' if lower > MARGIN or upper < -MARGIN else
                      'small' if lower > -MARGIN and upper < MARGIN else 'unresolved'),
    }


def analyze(rows):
    masked = {(r['interface'], r['family'], r['arm'], r['generator'], r['fit'], r['draw']): r
              for r in rows if r['masked']}
    results = {}
    for name, (left, right) in PRIMARY.items():
        paired = {}
        for key, row in masked.items():
            if key[:3] != left:
                continue
            comparator = masked[right + key[3:]]
            if any(row[k] != comparator[k] for k in ('raw_oracle', 'interface_oracle', 'information_loss')):
                raise AssertionError('paired oracles must be identical')
            paired.setdefault(key[3], {}).setdefault(key[4], []).append(
                row['excess_readout'] - comparator['excess_readout'])
        generators = sorted(paired)
        replicate = np.array([np.mean([np.mean(v) for v in paired[g].values()])
                              for g in generators])
        if len(generators) > 1:
            indices = b.rng(72031).integers(len(generators), size=(20_000, len(generators)))
            result = interval(replicate, indices)
        else:
            result = {'mean': float(replicate[0])}
        fit_means = {fit: float(np.mean([np.mean(paired[g][fit]) for g in generators]))
                     for fit in paired[generators[0]]}
        spread = [float(np.std(draws, ddof=1)) for fits in paired.values()
                  for draws in fits.values() if len(draws) > 1]
        result.update(by_generator=dict(zip(generators, replicate.tolist())), by_fit=fit_means,
                      fit_sd=float(np.std(list(fit_means.values()), ddof=1)) if len(fit_means)>1 else None,
                      draw_sd_range=[min(spread), max(spread)] if spread else None)
        results[name] = result
    return results


def run(output, smoke):
    wall, cpu = time.perf_counter(), time.process_time()
    checks = d.verify_oracles()
    generators = GENERATORS[:1] if smoke else GENERATORS
    fits = b.FIT_SEEDS[:1] if smoke else b.FIT_SEEDS
    train_size, eval_size = (1024, 256) if smoke else (20_000, 10_000)
    rows, manifests = [], {}
    for masked, generator in product((False, True), generators):
        condition = b.Condition(False, False, masked)
        training = training_pair(condition, generator, train_size)
        evaluation = d.generate('disjoint', condition, generator, 2, eval_size)
        evidence = b.split_evidence((training['same'], training['shifted'], evaluation))
        if evidence['common_source_states']['1_2'] or evidence['common_source_states']['0_1']:
            raise AssertionError('shifted training overlaps same-support or evaluation states')
        manifests[f'{masked}/{generator}'] = evidence
        bits, visible = evaluation
        eval_x = b.representations(condition, bits, visible)
        samples = {name: {None: x} for name, x in eval_x.items()}
        samples['emitted'] = {draw: b.emit(eval_x['pre_sampling'], draw) for draw in b.DRAW_SEEDS}
        raw = d.oracle('disjoint', condition, 2, 'raw', eval_x['raw'])
        references = {(name, draw): d.oracle('disjoint', condition, 2, name, x)
                      for name, variants in samples.items() for draw, x in variants.items()}
        for arm, (train, mask) in training.items():
            inputs = b.representations(condition, train, mask)
            targets = b.targets(train)
            for fit_seed in fits:
                inputs['emitted'] = b.emit(inputs['pre_sampling'], fit_seed)
                for family in ('linear', 'relu'):
                    transform = b.feature_map(fit_seed, family == 'relu')
                    for name, x in inputs.items():
                        predict = b.fit(x, targets, transform)
                        for draw, source in samples[name].items():
                            metrics = d.decompose(bits, raw, references[name, draw],
                                                  predict(source)[:, :16].clip(0, 1), visible)['overall']
                            if abs(metrics['residual']) > 1e-12:
                                raise AssertionError('decomposition residual exceeds tolerance')
                            if not masked and name == 'raw' and family == 'linear' and metrics['readout'] >= .01:
                                raise AssertionError('intact raw positive control fails')
                            rows.append(dict(masked=masked, generator=generator, arm=arm, fit=fit_seed,
                                             family=family, interface=name, draw=draw, **metrics))
        print(f'completed generator {generator}, masked={masked}', flush=True)
    primary = analyze(rows)
    out = output / f'{"smoke" if smoke else "full"}-{uuid.uuid4().hex[:12]}'
    out.mkdir(parents=True, exist_ok=False)
    scores = out / 'scores.csv'
    with scores.open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    paths = (Path(__file__), Path(__file__).with_name('WORKSHOP_PROTOCOL.md'),
             Path(b.__file__), Path(d.__file__), scores)
    report = dict(primary=primary, generator_seeds=generators, fit_seeds=fits, draw_seeds=b.DRAW_SEEDS,
                  train_size=train_size, evaluation_size=eval_size, rows=len(rows), manifests=manifests,
                  enumeration=checks, max_residual=max(abs(r['residual']) for r in rows),
                  sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
                  git_head=subprocess.check_output(['git','rev-parse','HEAD'], text=True).strip(),
                  numpy=np.__version__, wall_seconds=time.perf_counter()-wall,
                  cpu_seconds=time.process_time()-cpu)
    (out/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    print(out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--output', type=Path, default=Path('outputs/synthetic_reconstruction/phase7c'))
    args = parser.parse_args()
    run(args.output, args.smoke)
