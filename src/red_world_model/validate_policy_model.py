"""Held-out one-step forecast check for a Red policy world-model checkpoint."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from red_world_model.client import SimulatorClient
from red_world_model.data import RedReplay
from attackers.world_model.learner import RedLearner
from attackers.world_model.model import RedModelConfig, RedWorldModel
from attackers.world_model.wm_training import prior_forecast_loss
from red_world_model.validation_metrics import batch_all_episodes


def event_head_diagnostics(model, replay: RedReplay, *, seed: int):
    if model.action_event_head is None:
        return None
    batch = batch_all_episodes(replay)
    batch_size, time = batch['valid'].shape
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(seed)
        post, _ = model.observe(batch)
        feature = post.feat.reshape(batch_size, time, -1)[:, :-1].reshape(-1, post.feat.shape[-1])
        action = batch['action'][:, 1:].argmax(-1).reshape(-1)
        predicted = model.action_event_head(feature, action)
    target = batch['reward'][:, 1:].reshape(-1)
    valid = (batch['valid'][:, :-1].bool() & batch['valid'][:, 1:].bool()
             & batch['reward_valid'][:, 1:].bool()).reshape(-1)
    positive = valid & (target > 0)
    negative = valid & (target == 0)
    if not positive.any() or not negative.any():
        return {'positive_steps': int(positive.sum()), 'zero_steps': int(negative.sum()),
                'event_roc_auc': None}
    comparisons = predicted[positive][:, None] - predicted[negative][None, :]
    return {'positive_steps': int(positive.sum()), 'zero_steps': int(negative.sum()),
            'event_roc_auc': float(((comparisons > 0).float() +
                                    0.5 * (comparisons == 0).float()).mean()),
            'positive_predicted_mean': float(predicted[positive].mean()),
            'zero_predicted_mean': float(predicted[negative].mean())}


def reward_diagnostics(model, replay: RedReplay, *, seed: int):
    batch = batch_all_episodes(replay)
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(seed)
        _, prior = model.observe(batch)
        predicted = model.reward_head(prior.feat)
    target = batch['reward'].reshape(-1)
    valid = batch['reward_valid'].bool().reshape(-1) & batch['valid'].bool().reshape(-1)
    positive = valid & (target > 0)
    negative = valid & (target == 0)
    auc = None
    if positive.any() and negative.any():
        comparisons = predicted[positive][:, None] - predicted[negative][None, :]
        auc = float(((comparisons > 0).float() + 0.5 * (comparisons == 0).float()).mean())
    return {'positive_steps': int(positive.sum()), 'zero_steps': int(negative.sum()),
            'event_roc_auc': auc,
            'positive_predicted_mean': float(predicted[positive].mean()) if positive.any() else None,
            'zero_predicted_mean': float(predicted[negative].mean()) if negative.any() else None,
            'positive_mae': float((predicted[positive] - target[positive]).abs().mean()) if positive.any() else None,
            'zero_mae': float(predicted[negative].abs().mean()) if negative.any() else None}


def legal_mask_diagnostics(model, replay: RedReplay, *, seed: int):
    """One-step held-out quality of masks used for multi-step imagination."""
    if model.legal_head is None:
        return None
    batch = batch_all_episodes(replay)
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(seed)
        _, prior = model.observe(batch)
        previous = torch.cat((batch['mask'][:, :1], batch['mask'][:, :-1]), 1)
        previous_values = torch.cat((batch['values'][:, :1], batch['values'][:, :-1]), 1)
        progress = model.transition_head.progress_from_values(
            previous_values.reshape(-1, model.cfg.observation_dim), model.cfg.action_dim)
        predicted = imagined_legal_mask(
            model, prior.feat, previous.reshape(-1, model.cfg.action_dim),
            batch['action'].reshape(-1, model.cfg.action_dim), progress=progress)[0]
    labels = batch['mask'].bool().reshape_as(predicted)
    valid = torch.zeros_like(batch['valid'].bool())
    valid[:, 1:] = batch['valid'][:, 1:].bool() & batch['valid'][:, :-1].bool()
    valid = valid.reshape(-1, 1).expand_as(labels)
    true_positive = int((predicted & labels & valid).sum())
    false_positive = int((predicted & ~labels & valid).sum())
    false_negative = int((~predicted & labels & valid).sum())
    exact = ((predicted == labels) | ~valid).all(-1)
    rows = valid.any(-1)
    return {'transitions': int(rows.sum()),
            'exact_mask_accuracy': float(exact[rows].float().mean()) if rows.any() else None,
            'legal_precision': true_positive / max(true_positive + false_positive, 1),
            'legal_recall': true_positive / max(true_positive + false_negative, 1),
            'false_legal_actions': false_positive}


def imagined_legal_mask(model, feature, previous_mask, action, *, progress=None):
    count_logits, movement_logits = model.transition_head(feature, action)
    if model.cfg.use_swept_discovery:
        if progress is None:
            raise ValueError('progress history required for structured discovery')
        count, movement_probability, progress = model.transition_head.advance_progress(
            count_logits, action, previous_mask, progress,
            min_positive_probability=model.cfg.swept_discovery_min_probability)
    else:
        count_probability, count = count_logits.softmax(-1).max(-1)
        count = torch.where(count_probability >= model.cfg.discovery_threshold,
                            count, torch.zeros_like(count))
        movement_probability = movement_logits.sigmoid()
    mask = model.legal_head.predict(feature, previous_mask, action,
                                    discovery_count=count,
                                    movement_probability=movement_probability,
                                    movement_threshold=model.cfg.movement_threshold)
    return mask, progress


def multistep_diagnostics(model, replay: RedReplay, *, seed: int,
                          horizon: int = 15, max_starts: int = 2000):
    """Open-loop forecasts from real posterior states, following held-out actions."""
    if model.legal_head is None:
        return None
    batch = batch_all_episodes(replay)
    size, length = batch['valid'].shape
    starts = [(episode, t) for episode in range(size) for t in range(length - 1)
              if batch['valid'][episode, t] and batch['valid'][episode, t + 1]]
    if not starts:
        return []
    rng = np.random.default_rng(seed)
    if len(starts) > max_starts:
        starts = [starts[int(i)] for i in sorted(rng.choice(len(starts), max_starts,
                                                            replace=False))]
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(seed)
        post, _ = model.observe(batch)
        episode = torch.tensor([item[0] for item in starts], dtype=torch.long)
        time = torch.tensor([item[1] for item in starts], dtype=torch.long)
        state = post[episode * length + time]
        mask = batch['mask'][episode, time].bool()
        progress = model.transition_head.progress_from_values(
            batch['values'][episode, time], model.cfg.action_dim)
        outcomes = []
        for depth in range(1, horizon + 1):
            keep = (time + depth < length) & batch['valid'][episode,
                                                              (time + depth).clamp(max=length - 1)].bool()
            if not keep.any():
                break
            episode, time, state, mask, progress = (
                episode[keep], time[keep], state[keep], mask[keep], progress[keep])
            target_time = time + depth
            action = batch['action'][episode, target_time]
            state = model.rssm.img_step(state, action, sample=False)
            mask, progress = imagined_legal_mask(
                model, state.feat, mask, action, progress=progress)
            target_mask = batch['mask'][episode, target_time].bool()
            target_reward = batch['reward'][episode, target_time]
            prediction = model.reward_head(state.feat)
            positive = prediction[target_reward > 0]
            negative = prediction[target_reward == 0]
            auc = None
            if positive.numel() and negative.numel():
                comparisons = positive[:, None] - negative[None, :]
                auc = float(((comparisons > 0).float() +
                             .5 * (comparisons == 0).float()).mean())
            true_legal = int((mask & target_mask).sum())
            false_legal = int((mask & ~target_mask).sum())
            total_legal = int(target_mask.sum())
            slots = (model.cfg.action_dim - 1) // 6
            predicted_hosts = mask[:, :slots * 6].reshape(-1, slots, 6)
            actual_hosts = target_mask[:, :slots * 6].reshape(-1, slots, 6)
            predicted_present = predicted_hosts[:, :, 0]
            actual_present = actual_hosts[:, :, 0]
            predicted_current = predicted_hosts[:, :, 4]
            actual_current = actual_hosts[:, :, 4]
            outcomes.append({'horizon': depth, 'transitions': len(episode),
                             'exact_mask_accuracy': float((mask == target_mask).all(-1).float().mean()),
                             'legal_precision': true_legal / max(true_legal + false_legal, 1),
                             'legal_recall': true_legal / max(total_legal, 1),
                             'false_legal_actions': false_legal,
                             'false_present_hosts': int((predicted_present & ~actual_present).sum()),
                             'missing_present_hosts': int((~predicted_present & actual_present).sum()),
                             'false_current_hosts': int((predicted_current & ~actual_current).sum()),
                             'missing_current_hosts': int((~predicted_current & actual_current).sum()),
                             'max_predicted_present_hosts': int(predicted_present.sum(-1).max()),
                             'predicted_over_18_hosts': int((predicted_present.sum(-1) > 18).sum()),
                             'positive_steps': int(positive.numel()), 'event_roc_auc': auc})
    return outcomes


def validate(checkpoint: Path, *, episodes: int, steps: int, seed: int):
    if episodes < 1 or not 4 <= steps <= 50:
        raise ValueError('positive episodes and 4–50 steps required')
    learner = RedLearner.load(checkpoint)
    rng = np.random.default_rng(seed)
    replay = RedReplay(capacity=episodes)
    outcomes = []
    with SimulatorClient(steps=steps, reward_mode=learner.reward_mode) as client:
        for episode in range(episodes):
            replay.add(client.collect(
                lambda frame: int(rng.choice(np.flatnonzero(frame.legal))),
                seed=seed + episode))
            outcomes.append(client.request('metrics')['escalation_observed'])
    trained = prior_forecast_loss(learner.model, replay, seed=seed + 100_000)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        baseline = RedWorldModel(RedModelConfig(**learner.model.config_dict()))
    initial = prior_forecast_loss(baseline, replay, seed=seed + 100_000)
    return {'checkpoint': str(checkpoint), 'reward_mode': learner.reward_mode,
            'evaluation_seed_start': seed, 'episodes': episodes,
            'positive_episodes': sum(outcomes),
            'trained': trained, 'random_initialization': initial,
            'reward_diagnostics': reward_diagnostics(learner.model, replay, seed=seed + 100_000),
            'initial_reward_diagnostics': reward_diagnostics(baseline, replay, seed=seed + 100_000),
            'action_event_diagnostics': event_head_diagnostics(learner.model, replay,
                                                               seed=seed + 100_000),
            'initial_action_event_diagnostics': event_head_diagnostics(baseline, replay,
                                                                       seed=seed + 100_000),
            'legal_mask_diagnostics': legal_mask_diagnostics(learner.model, replay,
                                                              seed=seed + 100_000),
            'initial_legal_mask_diagnostics': legal_mask_diagnostics(baseline, replay,
                                                                      seed=seed + 100_000),
            'multistep_diagnostics': multistep_diagnostics(learner.model, replay,
                                                           seed=seed + 100_000)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--episodes', type=int, default=5)
    parser.add_argument('--steps', type=int, default=50)
    parser.add_argument('--seed', type=int, default=99111)
    args = parser.parse_args()
    print(json.dumps(validate(args.checkpoint, episodes=args.episodes,
                              steps=args.steps, seed=args.seed), allow_nan=False))


if __name__ == '__main__':
    main()
