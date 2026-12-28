# Phase 6.2 — matched WM-only prior-loss experiment (USER APPROVED, EXECUTION RECORDED SEPARATELY)

**Date:** 2026-11-19. **Authorization:** the user separately approved this bounded
matched comparison after the implementation tests. No broader training is approved.
No Actor-Critic, additional data collection, simulator execution or horizon
extension is included. The installed simulator, Blue and native reward stay fixed.

## Hypothesis and scope

The existing objective supervises observation/knownness on the current posterior;
forecast quality is measured on the prior. The categorical prior network is
mainly supervised by balanced KL, which is below the free-nat floor in ~98% of
recorded validation steps. A direct prior prediction auxiliary loss might improve
forecasting. It is not guaranteed to preserve unchanged fields or solve the
rare-transition imbalance. No residual decoder, rescaling, changed-field
weighting or additional model parameters are part of this first comparison.

New objective:

`L = L_legacy + lambda * (prior_known_value_SmoothL1 + prior_known_mask_BCE)`.

The original posterior reconstruction, reward, continuation and KL losses keep
their historical definitions. Their reset reconstruction behavior is unchanged;
only the new forecast objective excludes reset. The new loss excludes invalid
current/previous steps and targets after episode termination/truncation, but
includes the final transition itself. Host padding/unknown values are excluded
from value loss. Knownness still has false labels on unknown/padded host slots
at real timesteps; time-padding steps are excluded entirely.

## Fixed inputs (read-only)

- Initial checkpoint for BOTH arms:
  `outputs/red_world_model/training/red-vector15-wm-fit-3a3d75345554/best_model.pt`.
- Dataset directory:
  `outputs/red_world_model/validation/red-vector15-validation-4309d9f62fa8/`.
- Only `train.npz` (20 complete episodes, 1,000 transitions) and
  `validation.npz` (5 complete episodes, 250 transitions) may be loaded.
- Do not open/deserialize/score `test.npz`. This is model development, not a
  final held-out result. Historical split-reuse limitations remain.
- Network/scenario, native 701-value observation and 1,200-action schema, reward
  `reward_decoy_hits`, targets `servers`, and Blue budget 3 remain unchanged.

## Matched arms and execution budget

| Setting | Baseline continuation | Prior-loss continuation |
|---|---|---|
| `prior_prediction_weight` | 0.0 | 1.0 |
| Initial model tensors | Existing update-200 checkpoint | Identical tensors |
| New optimizer | AdamW, empty state | Same |
| Learning rate / weight decay | 3e-4 / 1e-4 | Same |
| Warmup / gradient clip | 20 updates / 1.0 | Same |
| New update budget | 200 | 200 |
| Batch | 4 whole train episodes, with replacement | Same sampled indices/order |
| Seed | 20261119 | Same |
| Compute | CPU, one Torch/OMP/MKL thread | Same |
| Validation | Updates 0,20,...,200; full split once | Same |
| AC updates / real environment steps | 0 / 0 | 0 / 0 |

There is no saved WM optimizer in this checkpoint, so both arms intentionally
start identical fresh optimizers. Log the initial tensor equality and training
sample indices; reset all RNGs identically for both arms. Validation must use
isolated fixed RNG scopes so it does not consume the training RNG stream.
There are no extra stochastic calls in the auxiliary head computation.

**Total proposed cap:** 400 new WM updates, at most 5 minutes wall time per arm
(10 minutes total). Stop on the first reached update/time limit, any non-finite
loss/gradient, or preservation failure; record interruption instead of silently
retrying. Planning estimate: roughly 2–10 minutes total on one CPU thread;
actual training runtime has not been benchmarked for the new loss. Provision
about 2 GiB host RAM as an estimate, not a measured guarantee. No GPU/Slurm job.

## Selection, measurements and interpretation

For each arm, choose the minimum corrected full-validation prior forecast score:
known-value SmoothL1 + known-mask BCE + native reward two-hot CE. Do NOT add the
auxiliary training weight to this common selection criterion. Continuation is
excluded from selection while there are no termination examples. Include update
0 and retain the earliest checkpoint on ties. Save selected and final weights in
new exclusive run directories, never replacing existing historical checkpoints.

Report both selected and final checkpoints, and the unmodified initial checkpoint:

1. Known-value observation MAE; unchanged and changed fields separately.
2. Known-mask Brier versus persistence (copy previous known mask).
3. `scanned` and `discovered` transition counts, correct changes, positive recall
   and false positives; show counts, not percentages alone.
4. Newly-known `type` accuracy/MAE and its class distribution. Current validation
   known types contain only type 1; do not claim categorical generalization.
5. Reward MAE versus zero prediction; report regressions as well as gains.
6. Individual base/prior loss terms, raw KL/free-bit rate, gradient norms,
   optimizer counts, sample order, full configuration, input hashes and timing.

Overall MAE/Brier are compared with the existing checkpoint, matched continuation
control and persistence; reward with the control, initial model and zero baseline.
Do not compare the two arms' total training losses as if they had the same
objective. A candidate is a promising local improvement only if it improves both
validation observation MAE and known-mask Brier over the matched control without
reducing correctly predicted scanned/discovered changes or worsening reward MAE.
Any tradeoff must be reported rather than converted into an unconditional PASS.
A single seed and few changes cannot establish significance, effective policy
learning, generalization, or a multi-step fidelity gate.

## Runner safety and approval gate

The current `wm_training.fit_world_model` historically opens test after selection;
**do not use that entrypoint for this comparison**. After approval, add a dedicated
train/validation-only comparison runner reusing the corrected selector and
metrics, with a regression fixture that succeeds without any test archive.
No comparison runner or new training has been launched in the implementation
milestone. The existing default trainer still builds lambda=0 unless explicitly
configured elsewhere; the new option currently lives in `RedModelConfig`.

After the approved experiment, stop for review. Do not automatically tune lambda,
add residual/delta heads, collect another dataset, train AC, or lengthen imagination.
