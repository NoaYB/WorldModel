"""Held-out prediction metrics for the fixed-schema Red Vector model."""
from __future__ import annotations

import numpy as np
import torch

from red_world_model.data import RedReplay


HOST_FIELDS = ("type", "sweeped", "scanned", "discovered", "on_host",
               "escalated", "impacted")
BINARY_HOST_FIELDS = ("sweeped", "scanned", "discovered", "on_host",
                      "escalated", "impacted")
CATEGORICAL_FIELDS = ("type", "quadrant")


def batch_all_episodes(replay: RedReplay) -> dict[str, torch.Tensor]:
    """Visit each episode once, in stored order; pad only the time dimension.

    Replay sampling with replacement is appropriate for optimization, never
    for reporting a full-split score or choosing its best checkpoint.
    """
    if not replay.episodes:
        raise ValueError("cannot score an empty replay")
    length = max(len(ep["valid"]) for ep in replay.episodes)
    batch = {}
    for key in replay.episodes[0]:
        rows = []
        for episode in replay.episodes:
            value = episode[key]
            pad = length - len(value)
            if pad:
                value = np.pad(value, [(0, pad)] + [(0, 0)] * (value.ndim - 1))
            rows.append(value)
        batch[key] = torch.as_tensor(np.stack(rows))
    return batch


def eligible_forecast_steps(batch: dict[str, torch.Tensor]) -> torch.Tensor:
    """Boolean [B, T] mask of eligible one-step transition evaluation rows.

    Excludes:
    - reset frames (t = 0, no preceding transition),
    - invalid / padded frames (~valid[:, t]),
    - transitions with an invalid predecessor (~valid[:, t - 1]),
    - any rows strictly after an episode boundary (terminated or truncated).
    The final terminal or truncated transition itself remains eligible.
    """
    valid = batch["valid"].bool()
    eligible = torch.zeros_like(valid)
    if valid.shape[1] <= 1:
        return eligible
    eligible[:, 1:] = valid[:, 1:] & valid[:, :-1]
    terminated = batch.get("terminated")
    truncated = batch.get("truncated")
    if terminated is not None or truncated is not None:
        ended = torch.zeros_like(valid)
        if terminated is not None:
            ended = ended | terminated.bool()
        if truncated is not None:
            ended = ended | truncated.bool()
        eligible[:, 1:] &= ~(ended.long().cumsum(1)[:, :-1] > 0)
    return eligible


def _binary_classification_stats(pred_positive: torch.Tensor,
                                 target_positive: torch.Tensor,
                                 mask: torch.Tensor,
                                 *, threshold: float = 0.5) -> dict:
    """Compute binary classification counts and metrics with empty/single-class safety."""
    mask = mask.bool()
    count = int(mask.sum())
    if count == 0:
        return {
            "count": 0,
            "positive_count": 0,
            "negative_count": 0,
            "true_positive": 0,
            "false_positive": 0,
            "true_negative": 0,
            "false_negative": 0,
            "accuracy": None,
            "precision": None,
            "recall": None,
            "specificity": None,
            "f1": None,
            "balanced_accuracy": None,
            "positive_prevalence": None,
            "predicted_positive_rate": None,
            "both_classes_present": False,
            "threshold": threshold,
        }
    pred = pred_positive[mask].bool()
    truth = target_positive[mask].bool()
    pos = int(truth.sum())
    neg = count - pos
    tp = int((pred & truth).sum())
    fp = int((pred & ~truth).sum())
    tn = int((~pred & ~truth).sum())
    fn = int((~pred & truth).sum())
    pred_pos = tp + fp
    accuracy = (tp + tn) / count
    precision = (tp / pred_pos) if pred_pos > 0 else None
    recall = (tp / pos) if pos > 0 else None
    specificity = (tn / neg) if neg > 0 else None
    f1 = (2 * tp / (2 * tp + fp + fn)) if (pos > 0 and (2 * tp + fp + fn) > 0) else None
    both_classes = pos > 0 and neg > 0
    balanced_accuracy = (0.5 * (recall + specificity)) if both_classes else None
    return {
        "count": count,
        "positive_count": pos,
        "negative_count": neg,
        "true_positive": tp,
        "false_positive": fp,
        "true_negative": tn,
        "false_negative": fn,
        "accuracy": float(accuracy),
        "precision": None if precision is None else float(precision),
        "recall": None if recall is None else float(recall),
        "specificity": None if specificity is None else float(specificity),
        "f1": None if f1 is None else float(f1),
        "balanced_accuracy": None if balanced_accuracy is None else float(balanced_accuracy),
        "positive_prevalence": float(pos / count),
        "predicted_positive_rate": float(pred_pos / count),
        "both_classes_present": both_classes,
        "threshold": threshold,
    }


def _class_counts(values: torch.Tensor) -> dict[str, int]:
    if values.numel() == 0:
        return {}
    unique, counts = torch.unique(values, sorted=True, return_counts=True)
    result = {}
    for label, count in zip(unique.tolist(), counts.tolist()):
        key = str(int(label)) if float(label).is_integer() else str(label)
        result[key] = int(count)
    return result


def _categorical_stats(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> dict:
    mask = mask.bool()
    count = int(mask.sum())
    if count == 0:
        return {
            "count": 0,
            "exact_match_count": 0,
            "raw_mae": None,
            "rounded_mae": None,
            "categorical_accuracy": None,
            "rounded_accuracy": None,
            "class_counts": {},
            "observed_class_count": 0,
        }
    p = pred[mask]
    t = target[mask]
    rounded = p.round()
    exact = int((rounded == t).sum())
    classes = _class_counts(t)
    return {
        "count": count,
        "exact_match_count": exact,
        "raw_mae": float((p - t).abs().mean()),
        "rounded_mae": float((rounded - t).abs().mean()),
        "categorical_accuracy": float(exact / count),
        "rounded_accuracy": float(exact / count),
        "class_counts": classes,
        "observed_class_count": len(classes),
    }


def present_host_slots_from_batch(known: torch.Tensor, valid_steps: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Identify host slots observed as known at least once on valid_steps.

    Returns:
        present_slots: bool tensor [host_slots]
        present_feature_mask: bool tensor [n_fields] (present host fields + quadrant)
    """
    n_fields = known.shape[-1]
    host_slots = (n_fields - 1) // len(HOST_FIELDS)
    if host_slots * len(HOST_FIELDS) + 1 != n_fields:
        raise ValueError("Red observation dimensions do not match the seven-field schema")
    if known.shape[1] == 0:
        present_slots = torch.zeros(host_slots, dtype=torch.bool, device=known.device)
    else:
        host_known = known[..., :-1].bool().reshape(
            known.shape[0], known.shape[1], host_slots, len(HOST_FIELDS)
        )
        step_mask = valid_steps.bool()[:, :, None, None]
        present_slots = (host_known & step_mask).any(dim=(0, 1, 3))
    feature_mask = torch.ones(n_fields, dtype=torch.bool, device=known.device)
    feature_mask[:-1] = present_slots.repeat_interleave(len(HOST_FIELDS))
    return present_slots, feature_mask


def _observation_scores(prediction: torch.Tensor, batch: dict[str, torch.Tensor]) -> dict:
    values = batch["values"].float()
    known = batch["known"].bool()
    valid = batch["valid"].bool()
    keep = known & valid.unsqueeze(-1)
    abs_error = (prediction - values).abs()
    field_metrics: dict[str, dict] = {}

    n_fields = values.shape[-1]
    host_slots = (n_fields - 1) // len(HOST_FIELDS)
    if host_slots * len(HOST_FIELDS) + 1 != n_fields:
        raise ValueError("Red observation dimensions do not match the seven-field schema")

    binary_indices = []
    for field_index, name in enumerate(HOST_FIELDS):
        indices = torch.arange(field_index, host_slots * len(HOST_FIELDS),
                               len(HOST_FIELDS))
        field_keep = keep[..., indices]
        field_pred = prediction[..., indices]
        field_true = values[..., indices]
        if field_index == 0:
            stats = _categorical_stats(field_pred, field_true, field_keep)
            field_metrics[name] = {
                "field_type": "categorical",
                "mae": stats["raw_mae"],
                **stats,
            }
        else:
            binary_indices.append(indices)
            count = int(field_keep.sum())
            raw_mae = float(abs_error[..., indices][field_keep].mean()) if count else None
            binary_stats = _binary_classification_stats(
                field_pred >= 0.5, field_true.bool(), field_keep, threshold=0.5
            )
            field_metrics[name] = {
                "field_type": "binary",
                "count": count,
                "mae": raw_mae,
                "raw_mae": raw_mae,
                "binary_accuracy": binary_stats["accuracy"],
                "binary_classification": binary_stats,
            }

    quadrant_index = n_fields - 1
    quadrant_keep = keep[..., quadrant_index]
    quadrant_stats = _categorical_stats(
        prediction[..., quadrant_index], values[..., quadrant_index], quadrant_keep
    )
    quadrant = {
        "field_type": "categorical",
        "historical_mae_definition": "rounded_mae",
        **quadrant_stats,
    }

    # Semantic-group aggregates separating binary fields from categorical fields
    if binary_indices:
        all_bin_idx = torch.cat(binary_indices)
        bin_keep = keep[..., all_bin_idx]
        bin_count = int(bin_keep.sum())
        bin_pred = prediction[..., all_bin_idx]
        bin_true = values[..., all_bin_idx]
        binary_summary = {
            "fields_included": list(BINARY_HOST_FIELDS),
            "raw_scalar_mae": float(abs_error[..., all_bin_idx][bin_keep].mean()) if bin_count else None,
            "binary_classification": _binary_classification_stats(
                bin_pred >= 0.5, bin_true.bool(), bin_keep, threshold=0.5
            ),
        }
    else:
        binary_summary = {
            "fields_included": list(BINARY_HOST_FIELDS),
            "raw_scalar_mae": None,
            "binary_classification": _binary_classification_stats(
                torch.empty(0, dtype=torch.bool),
                torch.empty(0, dtype=torch.bool),
                torch.empty(0, dtype=torch.bool),
            ),
        }

    type_indices = torch.arange(0, host_slots * len(HOST_FIELDS), len(HOST_FIELDS))
    cat_indices = torch.cat([type_indices, torch.tensor([quadrant_index], dtype=torch.long)])
    cat_keep = keep[..., cat_indices]
    cat_stats = _categorical_stats(
        prediction[..., cat_indices], values[..., cat_indices], cat_keep
    )
    categorical_summary = {
        "fields_included": list(CATEGORICAL_FIELDS),
        "count": cat_stats["count"],
        "exact_match_count": cat_stats["exact_match_count"],
        "raw_scalar_mae": cat_stats["raw_mae"],
        "rounded_scalar_mae": cat_stats["rounded_mae"],
        "categorical_accuracy": cat_stats["categorical_accuracy"],
    }

    observed_count = int(keep.sum())
    return {
        "eligible_row_count": int(valid.sum()),
        "observed_value_count": observed_count,
        "overall_mae_on_known_values": (float(abs_error[keep].mean())
                                        if observed_count else None),
        "overall_mae_semantics_warning": (
            "Pooled raw scalar MAE mixes binary host flags and integer-coded "
            "categorical fields (type, quadrant); consult semantic_summaries, "
            "fields, and quadrant for type-appropriate metrics."
        ),
        "semantic_summaries": {
            "binary_fields": binary_summary,
            "categorical_fields": categorical_summary,
        },
        "fields": field_metrics,
        "quadrant": quadrant,
    }


def _knownness_scores(logits: torch.Tensor, batch: dict[str, torch.Tensor],
                      *, already_probabilities: bool = False,
                      present_slots: torch.Tensor | None = None,
                      present_feature_mask: torch.Tensor | None = None) -> dict:
    target = batch["known"].bool()
    valid_steps = batch["valid"].bool()
    valid = valid_steps.unsqueeze(-1).expand_as(target)
    count = int(valid.sum())
    positives = int((target & valid).sum())
    negatives = count - positives
    probability = (logits.clamp(0, 1) if already_probabilities
                   else torch.sigmoid(logits))
    brier = float(((probability - target.float()).square()[valid]).mean()) if count else None
    prediction = probability >= 0.5
    binary_stats = _binary_classification_stats(prediction, target, valid, threshold=0.5)

    n_fields = target.shape[-1]
    host_slots = (n_fields - 1) // len(HOST_FIELDS)
    if present_slots is None or present_feature_mask is None:
        present_slots, present_feature_mask = present_host_slots_from_batch(target, valid_steps)

    present_valid = valid_steps.unsqueeze(-1) & present_feature_mask[None, None, :]
    present_count = int(present_valid.sum())
    present_pos = int((target & present_valid).sum())
    present_neg = present_count - present_pos
    present_brier = (
        float(((probability - target.float()).square()[present_valid]).mean())
        if present_count else None
    )
    present_binary = _binary_classification_stats(
        prediction, target, present_valid, threshold=0.5
    )
    excluded_entries = count - present_count
    present_indices = [int(i) for i in torch.nonzero(present_slots, as_tuple=False).flatten().tolist()]

    return {
        "scope": "full_observation_vector",
        "eligible_row_count": int(valid_steps.sum()),
        "feature_dim": n_fields,
        "count": count,
        "known_positive": positives,
        "unknown_or_padding": negatives,
        "brier": brier,
        "threshold_accuracy": binary_stats["accuracy"],
        "binary_classification": binary_stats,
        "sensitivity_excluding_never_present_host_slots": {
            "is_sensitivity_analysis": True,
            "scope": "split_observed_present_host_slots_plus_quadrant_sensitivity_only",
            "note": (
                "Sensitivity analysis restricted to host slots observed as known "
                "at least once on the evaluated eligible rows of this split, plus "
                "the quadrant slot. Depends on split occupancy and must not "
                "silently replace the primary full-vector knownness metric."
            ),
            "total_host_slots": host_slots,
            "present_host_slot_count": len(present_indices),
            "never_present_host_slot_count": host_slots - len(present_indices),
            "present_host_slot_indices": present_indices,
            "excluded_never_present_entries": excluded_entries,
            "excluded_never_present_fraction": (
                float(excluded_entries / count) if count else None
            ),
            "count": present_count,
            "known_positive": present_pos,
            "unknown_or_padding": present_neg,
            "brier": present_brier,
            "threshold_accuracy": present_binary["accuracy"],
            "binary_classification": present_binary,
        },
    }


def _kl_stats_safe(model, post, prior, valid_mask: torch.Tensor) -> dict:
    flat_valid = valid_mask.bool().reshape(-1)
    count = int(flat_valid.sum())
    if count == 0:
        stats = {
            "kl_raw": None,
            "kl_below_free": None,
            "post_entropy": None,
            "prior_entropy": None,
        }
    else:
        stats = dict(model.rssm.kl_stats(post, prior, flat_valid))
    cfg = getattr(model.rssm, "cfg", None)
    free_nats = float(cfg.free_nats) if cfg is not None and hasattr(cfg, "free_nats") else None
    return {
        **stats,
        "eligible_row_count": count,
        "free_nats_floor": free_nats,
    }


def score_model(model, replay: RedReplay, *, seed: int = 0) -> dict:
    """Score all complete episodes using one-step prior predictions.

    Observation/reward/continuation predictions are read from the RSSM prior,
    conditioned on the preceding action, not the posterior that sees the target
    observation. Matched posterior reconstruction on the identical eligible
    forecast rows is reported alongside prior predictions. A separately named
    historical all-valid-rows posterior diagnostic (including reset frames) is
    retained for reproducibility with pre-correction reports.
    """
    batch = batch_all_episodes(replay)
    model = model.to("cpu")
    was_training = model.training
    model.eval()
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(seed)
        post, prior = model.observe(batch)
        all_valid_steps = batch["valid"].bool()
        valid = all_valid_steps.reshape(-1)
        forecast_valid = eligible_forecast_steps(batch)
        reward_valid = (forecast_valid & batch["reward_valid"].bool()).reshape(-1)
        prior_observation = model.observation_head(prior.feat)
        post_observation = model.observation_head(post.feat)
        prior_known = model.known_head(prior.feat)
        post_known = model.known_head(post.feat)

        forecast_present_slots, forecast_present_mask = present_host_slots_from_batch(
            batch["known"].bool(), forecast_valid
        )
        all_valid_present_slots, all_valid_present_mask = present_host_slots_from_batch(
            batch["known"].bool(), all_valid_steps
        )

        def score_obs(pred, known_logits, valid_steps, *,
                      row_scope: str, matched_to_prior: bool,
                      present_slots: torch.Tensor,
                      present_feature_mask: torch.Tensor) -> dict:
            shaped = pred.reshape_as(batch["values"])
            known_shaped = known_logits.reshape_as(batch["values"])
            scoring_batch = {**batch, "valid": valid_steps}
            return {
                "evaluation_row_scope": row_scope,
                "matched_to_prior_rows": matched_to_prior,
                "eligible_row_count": int(valid_steps.sum()),
                "values": _observation_scores(shaped, scoring_batch),
                "known_mask": _knownness_scores(
                    known_shaped, scoring_batch,
                    present_slots=present_slots,
                    present_feature_mask=present_feature_mask,
                ),
            }

        matched_scope = (
            "eligible_one_step_forecast_rows_excluding_reset_invalid_and_post_boundary"
        )
        historical_scope = "historical_all_valid_rows_including_reset_frames"

        prior_obs = score_obs(
            prior_observation, prior_known, forecast_valid,
            row_scope=matched_scope, matched_to_prior=True,
            present_slots=forecast_present_slots,
            present_feature_mask=forecast_present_mask,
        )
        posterior_obs_matched = score_obs(
            post_observation, post_known, forecast_valid,
            row_scope=matched_scope, matched_to_prior=True,
            present_slots=forecast_present_slots,
            present_feature_mask=forecast_present_mask,
        )
        posterior_obs_historical = score_obs(
            post_observation, post_known, all_valid_steps,
            row_scope=historical_scope, matched_to_prior=False,
            present_slots=all_valid_present_slots,
            present_feature_mask=all_valid_present_mask,
        )
        reset_rows = int(all_valid_steps[:, 0].sum()) if all_valid_steps.shape[1] else 0
        posterior_obs_historical["includes_reset_frames"] = True
        posterior_obs_historical["reset_frame_count"] = reset_rows
        posterior_obs_historical["extra_known_targets_vs_matched"] = (
            posterior_obs_historical["values"]["observed_value_count"]
            - posterior_obs_matched["values"]["observed_value_count"]
        )

        # A mandatory non-learning comparator: copy the preceding Red vector
        # into the current step on the identical eligible forecast rows.
        persistence_batch = {
            "values": batch["values"][:, 1:],
            "known": batch["known"][:, 1:],
            "valid": forecast_valid[:, 1:],
        }
        persistence_values = batch["values"][:, :-1].float()
        persistence_prediction = {
            "evaluation_row_scope": matched_scope,
            "matched_to_prior_rows": True,
            "eligible_row_count": int(forecast_valid[:, 1:].sum()),
            "values": _observation_scores(persistence_values, persistence_batch),
            "known_mask": _knownness_scores(
                batch["known"][:, :-1].float(), persistence_batch,
                already_probabilities=True,
                present_slots=forecast_present_slots,
                present_feature_mask=forecast_present_mask,
            ),
            "prediction_scope": "copy previous observed Red vector; t=0 omitted",
        }

        reward_target = batch["reward"].float().reshape(-1)
        reward_prediction = model.reward_head(prior.feat)
        reward_count = int(reward_valid.sum())
        reward_errors = (reward_prediction - reward_target).abs()
        reward_score = {
            "count": reward_count,
            "mae_native_reward": (float(reward_errors[reward_valid].mean())
                                  if reward_count else None),
            "zero_prediction_baseline_mae": (
                float(reward_target[reward_valid].abs().mean()) if reward_count else None),
        }

        cont_target = batch["cont"].float().reshape(-1)
        cont_probability = model.cont_head(prior.feat)
        cont_count = int(reward_valid.sum())
        if cont_count:
            labels = cont_target[reward_valid]
            probabilities = cont_probability[reward_valid]
            prevalence = labels.mean()
            cont_score = {
                "count": cont_count,
                "continued": int((labels == 1).sum()),
                "terminated": int((labels == 0).sum()),
                "brier": float((probabilities - labels).square().mean()),
                "constant_prevalence_baseline_brier": float((prevalence - labels).square().mean()),
                "termination_discrimination_estimable": bool(
                    (labels == 0).any() and (labels == 1).any()),
                "target_semantics": "1 for non-terminated transitions; time-limit truncations bootstrap as 1",
            }
        else:
            cont_score = {"count": 0, "continued": 0, "terminated": 0,
                          "brier": None,
                          "constant_prevalence_baseline_brier": None,
                          "termination_discrimination_estimable": False,
                          "target_semantics": "1 for non-terminated transitions; time-limit truncations bootstrap as 1"}

        terminated_count = int(batch["terminated"].bool().sum())
        truncated_count = int(batch["truncated"].bool().sum())
        latent_all_valid = _kl_stats_safe(model, post, prior, all_valid_steps)
        latent_matched = _kl_stats_safe(model, post, prior, forecast_valid)
        latent = {
            **latent_all_valid,
            "row_scope": historical_scope,
            "matched_forecast_rows": {
                **latent_matched,
                "row_scope": matched_scope,
            },
        }
        outputs = (prior_observation, post_observation, prior_known, post_known,
                   reward_prediction, cont_probability)
        finite = all(bool(torch.isfinite(output).all()) for output in outputs)
        if not finite:
            raise FloatingPointError("non-finite Red World Model validation output")

        prior_mae = prior_obs["values"]["overall_mae_on_known_values"]
        post_mae = posterior_obs_matched["values"]["overall_mae_on_known_values"]
        matched_summary = {
            "evaluation_row_scope": matched_scope,
            "eligible_row_count": int(forecast_valid.sum()),
            "known_value_denominator": prior_obs["values"]["observed_value_count"],
            "full_vector_knownness_denominator": prior_obs["known_mask"]["count"],
            "present_slots_knownness_denominator": (
                prior_obs["known_mask"]["sensitivity_excluding_never_present_host_slots"]["count"]
            ),
            "prior_overall_mae_on_known_values": prior_mae,
            "posterior_overall_mae_on_known_values": post_mae,
            "persistence_overall_mae_on_known_values": (
                persistence_prediction["values"]["overall_mae_on_known_values"]
            ),
            "prior_minus_posterior_overall_mae": (
                None if prior_mae is None or post_mae is None else float(prior_mae - post_mae)
            ),
            "prior_full_knownness_brier": prior_obs["known_mask"]["brier"],
            "posterior_full_knownness_brier": posterior_obs_matched["known_mask"]["brier"],
            "persistence_full_knownness_brier": persistence_prediction["known_mask"]["brier"],
            "prior_present_slots_knownness_brier": (
                prior_obs["known_mask"]["sensitivity_excluding_never_present_host_slots"]["brier"]
            ),
            "posterior_present_slots_knownness_brier": (
                posterior_obs_matched["known_mask"]["sensitivity_excluding_never_present_host_slots"]["brier"]
            ),
            "persistence_present_slots_knownness_brier": (
                persistence_prediction["known_mask"]["sensitivity_excluding_never_present_host_slots"]["brier"]
            ),
            "quadrant_count": prior_obs["values"]["quadrant"]["count"],
            "prior_quadrant_raw_mae": prior_obs["values"]["quadrant"]["raw_mae"],
            "posterior_quadrant_raw_mae": posterior_obs_matched["values"]["quadrant"]["raw_mae"],
            "persistence_quadrant_raw_mae": persistence_prediction["values"]["quadrant"]["raw_mae"],
            "prior_quadrant_rounded_mae": prior_obs["values"]["quadrant"]["rounded_mae"],
            "posterior_quadrant_rounded_mae": posterior_obs_matched["values"]["quadrant"]["rounded_mae"],
            "persistence_quadrant_rounded_mae": persistence_prediction["values"]["quadrant"]["rounded_mae"],
            "historical_all_valid_posterior_row_count": int(all_valid_steps.sum()),
            "historical_all_valid_posterior_known_value_denominator": (
                posterior_obs_historical["values"]["observed_value_count"]
            ),
            "historical_all_valid_posterior_overall_mae": (
                posterior_obs_historical["values"]["overall_mae_on_known_values"]
            ),
        }

        result = {
            "episodes": len(replay.episodes),
            "valid_observations": int(valid.sum()),
            "one_step_forecast_observations": int(forecast_valid.sum()),
            "termination_flags": {"terminated": terminated_count,
                                  "truncated": truncated_count},
            "prior_one_step_observation_prediction": prior_obs,
            "posterior_observation_reconstruction_diagnostic": posterior_obs_matched,
            "historical_posterior_all_valid_rows_diagnostic": posterior_obs_historical,
            "matched_prior_vs_posterior_summary": matched_summary,
            "persistence_observation_baseline": persistence_prediction,
            "prior_one_step_reward_prediction": reward_score,
            "prior_continuation_prediction": cont_score,
            "rssm_prior_posterior_dynamics": latent,
            "finite_outputs": finite,
            "prediction_scope": "one_step_prior_forecast; no multi-step imagined legality claim",
            "evaluation_protocol_metadata": {
                "evaluation_seed": seed,
                "stochastic_rssm_inference": True,
                "training_objective": (
                    "Posterior Smooth L1 on known values (all valid rows) + "
                    "posterior knownness BCE (all valid rows) + posterior reward "
                    "two-hot CE + posterior continuation BCE + balanced KL with "
                    "free_nats floor + optional prior_prediction_weight * "
                    "(prior Smooth L1 + prior knownness BCE on eligible transitions)."
                ),
                "checkpoint_selection_metric": (
                    "Deterministic full-validation prior_forecast_loss: prior "
                    "Smooth L1 on known values + prior knownness BCE + prior "
                    "native-reward two-hot CE (+ prior continuation BCE only "
                    "when both continuation classes are present)."
                ),
                "reporting_metrics": (
                    "Matched eligible-row prior vs posterior vs persistence "
                    "comparison: raw scalar MAE (pooled and per-field), distinct "
                    "raw and rounded quadrant MAE, categorical exact-match "
                    "accuracy with observed class counts, binary classification "
                    "metrics (TP/FP/TN/FN, accuracy, precision, recall, F1, "
                    "balanced accuracy), full-vector knownness Brier/accuracy "
                    "with never-present-host-slot exclusion as an explicitly "
                    "labeled sensitivity analysis, and native-scale reward MAE."
                ),
            },
        }
    model.train(was_training)
    return result
