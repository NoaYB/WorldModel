# Red World Model — Offline Evaluation Methodology and Metric Definitions

**Scope:** Fixed-schema 15-host Red Vector World Model (`701` observation scalars = `100` host slots × `7` fields + `1` quadrant).  
**Last updated:** 2026-11-24

This document defines the corrected offline evaluation and reporting protocol implemented in:
- `src/red_world_model/validation_metrics.py`
- `src/red_world_model/diagnostics.py`
- `src/red_world_model/comparison_report.py`
- `src/red_world_model/reevaluate_comparison.py`

No training objective, learning architecture, simulator policy, or historical artifact is altered by these evaluation definitions.

---

## 1. Distinction Between Training, Checkpoint Selection, and Reporting Metrics

| Stage | Module / Function | Exact Objective / Formula | Row Eligibility |
|---|---|---|---|
| **Training objective** | `src/red_world_model/model.py` (`RedWorldModel.loss`) | Posterior Smooth L1 on known observation values + Posterior knownness BCE + Posterior reward two-hot cross-entropy + Posterior continuation BCE + DreamerV3 balanced KL (`beta_dyn=0.5`, `beta_rep=0.1`, `free_nats=1.0`) + optional `prior_prediction_weight * (prior Smooth L1 + prior knownness BCE)` | Base posterior terms: all `valid` rows (including reset `t=0`). Reward/cont: `valid & reward_valid`. Optional prior terms: eligible transitions (`t >= 1`, `valid[t] & valid[t-1]`, not strictly after `terminated | truncated`). |
| **Checkpoint selection metric** | `src/red_world_model/wm_training.py` (`prior_forecast_loss`) | Deterministic full-validation sum: Prior Smooth L1 on known values + Prior knownness BCE + Prior native-reward two-hot CE (+ Prior continuation BCE only when both continuation classes `0` and `1` appear) | All episodes visited exactly once in order; `valid` rows excluding reset `t=0` (`forecast_valid`). |
| **Reporting & diagnostic metrics** | `src/red_world_model/validation_metrics.py` (`score_model`), `diagnostics.py` (`compare_fields`, `diagnose_model`) | Raw native-unit scalar MAE (pooled and per-field), distinct raw vs rounded quadrant MAE, categorical exact-match accuracy with class counts, binary classification metrics (TP/FP/TN/FN, accuracy, precision, recall, specificity, F1, balanced accuracy), full-vector knownness Brier & accuracy + never-present-slot sensitivity analysis, native-scale reward MAE, continuation Brier, and unclamped KL/entropy stats | Matched eligible one-step transition rows via `eligible_forecast_steps(batch)` across prior, matched posterior, and persistence. Historical all-valid posterior (including `t=0`) is preserved under a separate key. |

Because the training loss optimizes Smooth L1, BCE, two-hot cross-entropy, and free-bits KL while reporting uses MAE, Brier, and discrete classification metrics, training loss reductions do not automatically imply proportional reductions in every reported metric.

---

## 2. Eligible Evaluation Rows (Matched Prior vs Posterior vs Persistence)

`eligible_forecast_steps(batch)` defines a single boolean `[B, T]` mask shared across:
- `prior_one_step_observation_prediction`
- `posterior_observation_reconstruction_diagnostic` (matched)
- `persistence_observation_baseline`
- `prior_one_step_reward_prediction` and `prior_continuation_prediction` (intersected with `reward_valid`)
- `diagnostics.compare_fields()` (both prior and posterior)

A row `(b, t)` is eligible iff:
1. `t >= 1` (reset frame `t = 0` has no preceding transition),
2. `valid[b, t]` is `True` (excludes padded and invalid rows),
3. `valid[b, t - 1]` is `True` (excludes transitions with an invalid predecessor), and
4. `(terminated | truncated)` has not occurred at any earlier step `s < t` (the final terminal/truncated transition itself remains eligible; any post-boundary rows are excluded).

### Preserved Historical All-Valid Posterior Metric
Historical reports (`prior-loss-comparison-92b1b5f9b420`) scored posterior reconstruction over all `valid` rows including `t = 0` reset frames, adding `+120` known observation targets on train (`43,464 -> 43,584`) and `+30` on validation (`11,483 -> 11,513`), and `+14,020` / `+3,505` knownness entries (`701,000 -> 715,020` train; `175,250 -> 178,755` validation).

To preserve full reproducibility without contaminating matched comparisons:
- `posterior_observation_reconstruction_diagnostic` now uses the **matched** `eligible_forecast_steps` rows (`matched_to_prior_rows: true`).
- `historical_posterior_all_valid_rows_diagnostic` preserves the **historical** all-valid-rows posterior (`matched_to_prior_rows: false`, `includes_reset_frames: true`, recording `reset_frame_count` and `extra_known_targets_vs_matched`).
- `matched_prior_vs_posterior_summary` places prior, matched posterior, and persistence side by side on identical denominators.

---

## 3. Observation Field Semantics and Metric Separation

The 701-dimensional Red observation vector combines two distinct semantic types:
- **6 binary host fields** per host slot: `sweeped`, `scanned`, `discovered`, `on_host`, `escalated`, `impacted` (values in `{0, 1}`).
- **2 integer-coded categorical fields**: host `type` (per host slot) and global `quadrant` (values in `{1, 2, 3, 4}`).

Because the existing observation head outputs unconstrained scalars, `_observation_scores()` reports:
1. **Pooled scalar MAE** (`overall_mae_on_known_values`, denominator `observed_value_count`) with an explicit `overall_mae_semantics_warning` noting that it mixes binary and categorical fields.
2. **Semantic-group summaries** (`semantic_summaries.binary_fields` and `semantic_summaries.categorical_fields`) with separate counts and type-appropriate metrics.
3. **Binary classification metrics** (threshold `>= 0.5`) separately from `raw_mae`: `count`, `positive_count`, `negative_count`, `true_positive`, `false_positive`, `true_negative`, `false_negative`, `accuracy`, `precision`, `recall`, `specificity`, `f1`, `balanced_accuracy`, `positive_prevalence`, `predicted_positive_rate`, and `both_classes_present`. When a class is absent (e.g., validation `impacted` has `positive_count = 0`), undefined rates (`recall`, `f1`, `balanced_accuracy`) return `null` rather than `0.0` or `1.0`.
4. **Categorical metrics** (`type`, `quadrant`) separately from scalar error: `count`, `exact_match_count`, `raw_mae`, `rounded_mae`, `categorical_accuracy`, `class_counts`, and `observed_class_count`.
5. **Quadrant raw vs rounded MAE**: `quadrant` no longer exposes an ambiguous `mae` key. Instead it reports `raw_mae` (consistent with pooled MAE and `field_diagnostics`) and `rounded_mae` (matching the historical `quadrant["mae"]` definition) as distinct fields.

Unknown values (`known == False`) are excluded from all observation-value metrics and included as negative targets (`0`) in knownness evaluation.

---

## 4. Knownness Denominators and Sensitivity Analysis

- **Primary metric (`known_mask`)**: Full observation vector across all eligible rows (`scope: "full_observation_vector"`). For 250 validation rows × 701 features, `count = 175,250`; for 1,000 train rows × 701 features, `count = 701,000`. Reports Brier score, threshold accuracy (`p >= 0.5`), and full binary classification counts/metrics.
- **Sensitivity analysis (`sensitivity_excluding_never_present_host_slots`)**: Explicitly flagged with `is_sensitivity_analysis: true`. Restricts evaluation to host slots observed as known at least once on the split's evaluated eligible rows, plus the quadrant entry. On the 15-host pilot splits, 16 of 100 host slots appear (`0..15`) and 84 never appear (`147,000 / 175,250 = 83.88%` on validation; `588,000 / 701,000 = 83.88%` on train), leaving `28,250` validation and `113,000` train entries. Because this subset depends on observed split occupancy, it is strictly a sensitivity analysis and never replaces the primary full-vector metric.

---

## 5. Known Limitations and Caveats

1. **Stochastic RSSM inference seed sensitivity:** `RSSM.observe()` uses stochastic categorical sampling (`sample=True`) inside `obs_step`. With a fixed seed (`fork_rng`), evaluation is bit-deterministic, but changing the inference seed (e.g., `20311119` vs `20261119`) shifts validation prior MAE by `~0.002–0.003`, which is comparable to the `~0.0036` Arm A vs Arm B difference at seed `20311119`.
2. **KL free-nats floor:** Training logs clamp per-step KL at `free_nats = 1.0`. Evaluation exposes unclamped `kl_raw`, `kl_below_free`, `post_entropy`, and `prior_entropy` on both all-valid and matched forecast rows alongside `free_nats_floor`.
3. **Limited validation coverage:** The validation split has only 5 episodes (250 transitions), zero true terminations (`terminated = 0`), zero positive `impacted` targets (`positive_count = 0`), only 15 positive `escalated` targets, and only one observed host `type` class (`{"1": 113}`, zero class-2 hosts).
4. **Dataset reuse caveat:** As documented in `PHASE6_PROGRESS.md`, 29 of 30 episode seeds overlap between the earlier and later pilot collections; no held-out test set was opened or scored in this evaluation-correction stage.
5. **No performance claim from metric fixes:** Correcting measurement inconsistencies clarifies what the existing checkpoints actually do; it does not improve model weights or resolve the underlying reconstruction bottleneck.
