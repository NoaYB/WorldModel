"""Analytic controls for generic sequence evaluation. Standard library only."""
from dataclasses import dataclass, replace
from itertools import product
import json
from math import sqrt
from statistics import fmean, pvariance


@dataclass(frozen=True)
class Episode:
    identity: str
    origin: str
    values: tuple[int | None, ...]


@dataclass(frozen=True)
class Prediction:
    episode: str
    target_time: int
    input_time: int
    probability: float


def evaluate(episodes, predictions, task):
    """Score observed targets with immediate-prior or current input access."""
    if task not in ('forecast', 'reconstruction'):
        raise ValueError('unknown task')
    by_id = {episode.identity: episode for episode in episodes}
    if len(by_id) != len(episodes):
        raise ValueError('duplicate episode identity')
    eligible, seen = {}, set()
    losses, changes = {}, {True: [], False: []}
    for episode in episodes:
        for target_time, target in enumerate(episode.values):
            input_time = target_time - (task == 'forecast')
            if target is not None and input_time >= 0 and episode.values[input_time] is not None:
                eligible[episode.identity, target_time] = (input_time, target)
    for row in predictions:
        key = (row.episode, row.target_time)
        if key not in eligible or key in seen or row.input_time != eligible[key][0]:
            raise ValueError(f'ineligible or temporally misaligned record: {row}')
        if not 0 <= row.probability <= 1:
            raise ValueError('probability outside [0,1]')
        seen.add(key)
        input_time, target = eligible[key]
        loss = (row.probability - target) ** 2
        losses.setdefault(row.episode, []).append(loss)
        if task == 'forecast':
            changes[by_id[row.episode].values[input_time] != target].append(loss)
    if seen != eligible.keys():
        raise ValueError('missing eligible prediction')
    per_episode = {identity: {'count': len(loss), 'brier': fmean(loss)}
                   for identity, loss in losses.items()}
    return {
        'count': len(eligible),
        'scalar_brier': fmean(x for loss in losses.values() for x in loss) if losses else None,
        'episode_macro_brier': fmean(x['brier'] for x in per_episode.values()) if losses else None,
        'per_episode': per_episode,
        'changed': {'count': len(changes[True]), 'brier': fmean(changes[True]) if changes[True] else None},
        'unchanged': {'count': len(changes[False]), 'brier': fmean(changes[False]) if changes[False] else None},
    }


def predictions(episodes, task):
    for episode in episodes:
        for t, value in enumerate(episode.values):
            source = t - (task == 'forecast')
            if source >= 0 and value is not None and episode.values[source] is not None:
                yield Prediction(episode.identity, t, source, episode.values[source])


def nominal_accuracy(target, predicted):
    if len(target) != len(predicted) or not target:
        raise ValueError('nominal scores require equal nonempty sequences')
    return fmean(x == y for x, y in zip(target, predicted))


def require_disjoint(train, evaluation):
    for key in ('identity', 'origin'):
        left = {getattr(row, key) for row in train}
        right = {getattr(row, key) for row in evaluation}
        if left & right:
            raise ValueError(f'overlap by {key}: {sorted(left & right)}')


def rejected(function, *args):
    try:
        function(*args)
    except ValueError:
        return True
    return False


def sequence_control():
    episodes = (Episode('switch', 'a', (0, 0, 0, 1, 1, None, 1)),
                Episode('steady', 'b', (1,) * 21))
    causal = tuple(predictions(episodes, 'forecast'))
    current = tuple(predictions(episodes, 'reconstruction'))
    # Synthetic generator timeline is predeclared independently of observed values.
    scheduled = [replace(row, probability=int(row.episode == 'steady' or row.target_time >= 3))
                 for row in causal]
    return {
        'persistence_forecast': evaluate(episodes, causal, 'forecast'),
        'current_observation_reconstruction': evaluate(episodes, current, 'reconstruction'),
        'known_schedule_forecast': evaluate(episodes, scheduled, 'forecast'),
        'current_input_rejected_in_forecast': rejected(evaluate, episodes, current, 'forecast'),
        'shifted_target_rejected': rejected(evaluate, episodes, (replace(causal[0], target_time=2), *causal[1:]), 'forecast'),
        'observed_targets': sum(x is not None for e in episodes for x in e.values),
        'missing_targets': sum(x is None for e in episodes for x in e.values),
        'nominal_accuracy': nominal_accuracy(('warm', 'cool', 'warm'), ('warm', 'warm', 'warm')),
        'nominal_accuracy_relabeled': nominal_accuracy((7, 999, 7), (7, 7, 7)),
    }


def dependence_control():
    # Eight independent B~Bernoulli(.5) blocks, with 20 identical copies in each.
    # Enumerate the entire sample-mean distribution, ignoring row labels.
    means = [fmean(bits) for bits in product((0, 1), repeat=8)]
    correct = sqrt(pvariance(means))
    independent_rows_assumption = sqrt(.25 / (8 * 20))
    return {
        'independent_episodes': 8, 'scalar_rows': 160, 'exact_sampling_sd': correct,
        'iid_scalar_assumption_sd': independent_rows_assumption,
        'sd_understatement_factor': correct / independent_rows_assumption,
    }


def fitting_control():
    # Each fit uses four independent Bernoulli(.5) training records.
    # Its stochastic prediction is Bernoulli(p), where p is fitted prevalence.
    means = [fmean(bits) for bits in product((0, 1), repeat=4)]
    within = fmean(p * (1 - p) for p in means)
    across = pvariance(means)
    return {
        'equiprobable_training_samples_enumerated': len(means),
        'conditional_inference_variance_at_prevalence_half': .25,
        'expected_within_fit_inference_variance': within,
        'between_fit_mean_variance': across,
        'unconditional_draw_variance': within + across,
        'between_fit_variance_remaining_with_infinite_draws_per_fit': across,
    }


def overlap_control():
    # Episode origin is an arbitrary grouping token. Labels on genuinely new
    # origins are unknown to the lookup rule, which then predicts .5.
    train = (Episode('train-a', 'a', (0,)), Episode('train-b', 'b', (1,)))
    clean = (Episode('eval-c', 'c', (0,)), Episode('eval-d', 'd', (1,)))
    overlap = tuple(replace(row, identity='eval-' + row.origin) for row in train)
    lookup = {row.origin: row.values[0] for row in train}

    def score(rows):
        return fmean((lookup.get(row.origin, .5) - row.values[0])**2 for row in rows)

    require_disjoint(train, clean)
    return {
        'disjoint_brier': score(clean), 'renamed_overlap_brier': score(overlap),
        'disjoint_accepted': True, 'renamed_overlap_rejected': rejected(require_disjoint, train, overlap),
        'renamed_overlap_episode_ids_disjoint': not ({e.identity for e in train} & {e.identity for e in overlap}),
    }


def run():
    return {
        'scope': 'illustrative generic synthetic controls only',
        'sequence': sequence_control(),
        'dependence': dependence_control(),
        'fitting': fitting_control(),
        'partition': overlap_control(),
    }


if __name__ == '__main__':
    print(json.dumps(run(), indent=2, sort_keys=True, allow_nan=False))
