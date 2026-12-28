# Phase 6 — 15-host Red Vector prediction validation

**Status date:** 2026-11-19  
**Current scope:** User-authorized optional prior prediction loss implementation
and unit/integration/regression checks, following the completed validation repair.
**No new fitting, policy update, simulator run, dataset collection, or CyberWheel
modification was performed in either current implementation/repair stage.**

## Current milestone state

| Milestone | Actual state | Evidence / remaining limitation |
|---|---|---|
| 6.0 — isolation/preservation | VERIFIED | Independent feature worktree; original 120-file snapshot, 152-entry source manifest, saved CyberWheel patch/YAML checked. |
| 6.1 — fixed-policy data collection | COMPLETED historically | Two separate collections of 30 × 50 steps, each split 20 train / 5 validation / 5 test. These collections share 29 identical episodes; see below. |
| 6.2 — one-step prediction metrics | IMPLEMENTED; selection batching REPAIRED | Prior forecasts distinguished from posterior reconstruction; full-split iteration without replay sampling; reset excluded from all forecast targets. |
| 6.3 — Blue/action synchronization | PARTIALLY VERIFIED | Existing controller/native-mask checks and collection summaries; general candidate removal and sustained topology changes not verified. No additional simulator checks in this repair stage. |
| 6.4 — WM-only pilot fitting | COMPLETED historically, limited conclusions | Two 200-update CPU runs, zero AC updates. First invalidated; second numerically complete but selected with sampled validation and insufficient predictive quality. |
| 6.5 — validation repair / diagnosis | COMPLETED within authorized first stage | 14 focused offline regression tests passed; existing update-200 checkpoint diagnosed on all 20 train and 5 validation episodes; no re-selection or fitting. |
| 6.6 — optional prior prediction loss | IMPLEMENTED / TESTED, NOT TRAINED | Default weight zero; 29 focused checks passed; experiment requires separate approval. |
| Multi-step imagination / policy training | NOT RUN / NOT AUTHORIZED in this stage | Horizon remains 1; future legal masks and adequate predictive fidelity remain unresolved. |

The previously inconsistent entries saying fitting was NOT STARTED or unapproved
were historical text. Actual fitting artifacts and commits prove it occurred.
This document now distinguishes those historical runs from the current repair.

## Historical Phase 6 artifacts and protocol

Commits: `f5b866f` added collection/metrics; `4af075e` added WM fitting and the
reset-frame scorer correction. Blue and reward contracts were not changed:
`new-alert-decoy-v1`, response budget 3, native `reward_decoy_hits`,
`valid_targets=servers`, evaluator-only successful impact on a real non-decoy
server. Blue-before-Red and termination/truncation semantics are retained.

| Artifact | Path under `outputs/red_world_model/` | Historical result |
|---|---|---|
| Initial dataset | `validation/red-vector15-validation-4e4465b44cbd/` | 20/5/5 episodes, 1,500 steps, legal-random Red collection only. |
| First WM fit | `training/red-vector15-wm-fit-7cddd6240bcf/` | 200 updates; COMPLETED technically, INVALIDATED for research inference. |
| Re-collected / re-split dataset | `validation/red-vector15-validation-4309d9f62fa8/` | 20/5/5 episodes, 1,500 steps; not an entirely independent new dataset. |
| Later WM fit | `training/red-vector15-wm-fit-3a3d75345554/` | 200 updates; existing selected checkpoint is update 200. |

Each fit used CPU, seed 20261119, batch 4 episodes, learning rate 3e-4,
weight decay 1e-4, warmup 20, clip 1, validation every 20 updates. AC updates
were zero. Each dataset has 30 truncations, no true terminations and zero
real-server task successes; Blue made 41 responses, never over 3 per episode.
The random collection policy is not a model-free RL baseline.

The first fit included reset observations in prior forecast scoring; test values
were inspected. That attempt is retained without modification but must not be
used for research conclusions. The next fit excluded reset frames and delayed
test loading until after selection. Its historical validation score decreased
from 4.9037 at initialization to 1.1863 at update 200. This is a numerical fitting
result, not evidence of a useful attacker or a baseline-beating state predictor.

Historical exact corrected fitting command (NOT executed in the repair stage):

```bash
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src /home/noayo/noa_t/CyberWorld/CyberWorld-768Dnotzip/.venvs/modeling/bin/python -B -m red_world_model.wm_training --dataset-dir outputs/red_world_model/validation/red-vector15-validation-4309d9f62fa8
```

## Audit findings and validity restrictions

1. **With-replacement evaluation:** `prior_forecast_loss()` previously called
   `RedReplay.sample(..., len(episodes))`. At the historical selection seed the
   validation indices were `[2, 1, 0, 3, 3]`: four unique episodes, with one
   duplicated and another omitted. Historical selection losses and
   `split_loss_summary.json` must not be called full-split scores. The separate
   `score_model()` MAE/Brier calculation already visited all episodes.
2. **Dataset reuse:** 29 of 30 seeds/episodes are identical across the two
   collections. Four of the five later test episodes previously appeared in
   the old train/validation data. Within the later split there is no train/test
   overlap and the later model was freshly initialized; nevertheless this is
   not a pristine new holdout for the development process. A genuinely new
   holdout needs future approval. No test scoring was repeated in this stage.
3. **No informative termination labels:** continuation=1 for all pilot
   transitions; truncation still bootstraps. Discrimination of true termination
   cannot be claimed. No labels were altered to manufacture both classes.
4. **Existing checkpoint remains historical:** only its selected update-200
   weights survive, not every intermediate checkpoint. Re-scoring those weights
   does not establish that update 200 would win a corrected historical ranking.
   No checkpoint was reselected or overwritten in this repair stage.

## Repair implementation

- `validation_metrics.batch_all_episodes()` visits every stored episode exactly
  once in order, padding only time. Both scoring paths use it; optimization
  replay sampling is unchanged.
- `prior_forecast_loss()` now reports `forecast_transitions`; reset and padding
  are excluded from observation, known-mask, reward and continuation forecast
  losses. `score_model()` defensively excludes reset from reward/continuation
  scoring even if an input reset reward-valid flag were incorrect.
- `wm_training.ValidationCheckpointSelector` accepts validation replay only,
  snapshots train/validation hashes, and seals a `SelectedCheckpoint` before
  the trainer can hash/load/score test. It cannot reconsider candidates after
  sealing or overwrite a checkpoint that existed before its construction.
- `diagnostics.py` loads an existing WM checkpoint and only train/validation
  archives. It produces full-split metrics plus changed, unchanged and
  newly-known field groups, class counts, and binary true/false positives.
  Outputs are exclusive-create; weights/data are unchanged. No test path is
  loaded by this entrypoint. Hash-only preservation of archives is separate
  from prediction analysis and never supplies test data to selection.

## Regression execution — current stage

All commands ran from
`/home/noayo/noa_t/phase5_isolated/CyberWorld-red-wm-feature` using the existing
Python 3.12 modeling environment. Environment for every logged command:

```bash
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src:tests
```

The exact argv, environment, cwd, UTC start time, duration, exit code and complete
stdout/stderr are saved under:

`outputs/red_world_model/validation_repair/validation-repair-81b73364ac58/`

in `commands.jsonl` and numbered `.log` files. Commands are reproducible using
the saved `record_command.py` wrapper; the commands it executed were:

```bash
/home/noayo/noa_t/CyberWorld/CyberWorld-768Dnotzip/.venvs/modeling/bin/python -B -m unittest test_validation_protocol.ValidationBatchTests
/home/noayo/noa_t/CyberWorld/CyberWorld-768Dnotzip/.venvs/modeling/bin/python -B -m unittest test_validation_protocol
/home/noayo/noa_t/CyberWorld/CyberWorld-768Dnotzip/.venvs/modeling/bin/python -B -m unittest test_validation_protocol test_prediction_diagnostics
/home/noayo/noa_t/CyberWorld/CyberWorld-768Dnotzip/.venvs/modeling/bin/python -B -m unittest test_validation_protocol test_prediction_diagnostics test_red_data
```

| Log | Result | Actual unittest time |
|---|---|---|
| `01_validation_batching.log` | 4 tests passed, exit 0 | 0.179 s |
| `02_checkpoint_isolation.log` | 6 tests passed, exit 0 | 0.564 s |
| `03_diagnostic_regression.log` | 10 tests passed, exit 0 | 0.319 s |
| `05_final_regression.log` | 14 tests passed, exit 0 | 0.364 s |

No failing test occurred. The counts are successive overlapping suites, not
34 distinct tests. Final count: **14 distinct tests, zero failures/skips**.
Tests use synthetic ragged episodes with unique markers to detect omission,
duplication and weighting errors; extreme reset values/logits and incorrect
reset flags verify defensive exclusion. Test-score changes from -10000 to
+10000 cannot alter selected checkpoint. Actual trainer control flow is exercised
with a **no-op mocked optimizer/stepper**: its 200 mock calls perform no gradients
or parameter updates. Another diagnostic test has no `test.npz` file at all;
its train/validation-only entrypoint still succeeds. Existing training/simulator
regressions were deliberately not run in this no-new-training stage.

## Train/validation-only prediction diagnosis

Actual command, exit 0 (see `04_train_validation_diagnosis.log`):

```bash
/home/noayo/noa_t/CyberWorld/CyberWorld-768Dnotzip/.venvs/modeling/bin/python -B -m red_world_model.diagnostics --checkpoint outputs/red_world_model/training/red-vector15-wm-fit-3a3d75345554/best_model.pt --dataset-dir outputs/red_world_model/validation/red-vector15-validation-4309d9f62fa8 --output-root outputs/red_world_model/validation_repair/validation-repair-81b73364ac58
```

Result JSON:
`outputs/red_world_model/validation_repair/validation-repair-81b73364ac58/train-validation-diagnosis-72584ef6de1c/report.json`.
Seed 20261119; same existing update-200 checkpoint, no fitting/re-selection.
All 20 train episodes (1,000 forecasts) and all 5 validation episodes (250
forecasts) were scored. Reset observations do not contribute forecast targets.
No test archive was deserialized or scored. No simulator was started.

| Metric | Train model | Train baseline | Validation model | Validation baseline |
|---|---:|---:|---:|---:|
| Known-value MAE | 0.19653 | 0.01104 persistence | 0.19121 | 0.01010 persistence |
| Known-mask Brier | 0.03687 | 0.00159 persistence | 0.03998 | 0.00168 persistence |
| Native reward MAE | 2.54979 | 2.73300 zero | 2.25158 | 2.42000 zero |

Corrected full-split prior loss is 1.19075 train and 1.17634 validation. These
are new diagnostic scores, **not** corrected historical model-selection results;
old scores used different episode sampling and cannot establish improvement.

### Field-specific validation weaknesses

MAE below uses raw native units for both model and persistence (including raw
quadrant); binary/categorical accuracy is reported separately. The older
quadrant summary rounds predictions before its quadrant-specific MAE, so use
the new field-diagnostic values for this table.

| Field | Model MAE | Persistence MAE | Model accuracy | Persistence accuracy |
|---|---:|---:|---:|---:|
| type | 0.19958 | 0.07080 | 91.15% | 92.92% |
| sweeped | 0.19833 | 0.02588 | 91.54% | 97.41% |
| scanned | 0.40526 | 0.01456 | 64.26% | 98.54% |
| discovered | 0.19124 | 0.00431 | 93.15% | 99.57% |
| on_host | 0.12231 | 0.00216 | 96.33% | 99.78% |
| escalated | 0.08353 | 0.00054 | 99.19% | 99.95% |
| impacted | 0.07431 | 0 | 100% | 100% |
| quadrant | 0.74602 | 0.08333 | 45.00% | 91.67% |

- `scanned` is the largest binary-field weakness: only 4/27 known-value changes
  were predicted correctly, and 142/613 positive known values were recognized.
  Even unchanged scanned values have MAE 0.40545 versus zero for persistence.
- `discovered`: 0/8 changes recognized; only 1/113 positive values recognized.
  Its high overall accuracy largely reflects negative prevalence.
- `on_host`: 0/4 changes recognized despite high overall accuracy; tiny change
  count means no robust generalization conclusion.
- `escalated`: 0/15 positive values recognized, including 0/1 changes. Accuracy
  of 99.19% is not evidence of useful escalation prediction.
- `impacted`: validation contains zero positive values/changes. Its 100% accuracy
  is non-discriminative. Train has four positive values and one change; none
  recognized. An impacted flag alone is not evaluator real-server task success.
- `quadrant`: low accuracy even when unchanged; phase/time representation is
  poorly reconstructed, not just poorly forecast at boundaries.
- A limited positive signal: on eight newly-known `type` values the model has
  87.5% rounded accuracy versus 0% for persistence's previous unknown-zero value;
  on nine `sweeped` changes it recognizes 4. These small counts do not validate
  general predictive quality or outweigh the large persistence deficit.

**Interpretation:** state persistence dominates the data, but the model also
misses rare real changes. Low loss and high accuracy on mostly-negative fields
are insufficient. These observations support investigating stable-state
reconstruction and rare-change supervision, not increasing imagination horizon
or training the policy now. Root causes are hypotheses, not established by this
fixed-checkpoint diagnosis. No architecture/reward/loss change was made.

## Preservation and next approval boundary

Historical datasets/checkpoints/configuration reports were hashed before this
stage into `preservation_before.json`; final hashes are recorded separately.
The installed CyberWheel was not edited. The original preservation checker was
run against the existing snapshot, with exact command saved in log 06:

```bash
/home/noayo/noa_t/CyberWorld/CyberWorld-768Dnotzip/.venvs/cyberwheel/bin/python -B -m red_world_model.preservation --check outputs/red_world_model/red-vector15-smoke-537ca24b114d/preservation_before_legacy.json
```

Next recommended action, requiring user approval: define a narrowly bounded
model-improvement hypothesis and validation criterion on current train/validation,
then approve a fitting budget if desired. Before any final research claim,
collect a genuinely non-overlapping holdout under a frozen protocol. No new
training, dataset collection, policy learning or longer imagination is authorized
by completion of this repair stage. Stop and wait for the user's next approval.

Final preservation results for this stage: `06_original_preservation.log` exited
0 with 120 runtime files / 152 manifest entries preserved (including saved
CyberWheel patch and YAML checks). `08_artifact_preservation.log` exited 0:
all **19 pre-existing dataset/training artifact files** have identical hashes,
and their file set is unchanged. `preservation_after.json` records the result.
Syntax parsing of all five changed/new Python files passed; `git diff --check`
passed. The only current-stage outputs are in the new repair directory.

## Phase 6.2 — optional prior prediction loss: IMPLEMENTED / TESTED, NOT TRAINED

The user explicitly approved implementation and unit/integration/regression tests,
including gradient checks, while withholding approval for any new training.
Work started from clean commit `69a9077` in the isolated feature worktree.

### Code change and backward compatibility

`src/red_world_model/model.py` adds `RedModelConfig.prior_prediction_weight=0.0`,
rejecting negative/non-finite values, plus `prior_prediction_losses()`. With a
positive weight the objective adds prior observation SmoothL1 and known-mask BCE
using the existing heads and RSSM prior. No new trainable parameters, input fields,
action mapping, reward/continuation/KL definition, Blue policy or RSSM code changed.
There is no residual/delta decoder or changed-field weighting in this milestone.

Default zero bypasses the auxiliary calculations entirely. A regression executes
the exact `model.py` source retrieved from Git commit `69a9077` as the frozen
reference. Default and explicit-zero configurations have bit-identical initial
tensors, total loss, log keys/values, RNG consumption and all parameter gradients.
Old synthetic and actual update-200 checkpoints load strictly without extra
state-dict parameters. The new scalar is included in configuration serialization;
old configuration dictionaries omit it and correctly default to zero.

The existing posterior reconstruction loss remains unchanged, including reset
reconstruction; changing it would violate zero-weight compatibility. Only the
NEW prior objective excludes reset, time padding and post-episode-boundary rows.
The last real terminal/truncated transition is included. Unknown/padded host
values are not observation targets; false knownness labels at real timesteps
remain intentional known-mask targets, as in the existing definition.

### Causality and gradient evidence

- Altering values at t and later leaves prior features through t bit-identical
  with a fixed RNG, while posterior logits at t change and later priors can change.
- Altering the known mask at t alone leaves prior[t] identical but changes the
  posterior[t]. The target known mask is used only as a supervised label.
- Autograd of the prediction at t with respect to observation inputs reaches
  earlier observations, with exactly zero gradients at t and all future times.
  This checks the prediction graph, not the loss's legitimate target-label path.
- In an isolated one-step test with detached past state, auxiliary backward
  reaches `prior_net` and both prediction heads; it does not reach the current
  observation embedding or current posterior network.
- In a sequence, auxiliary gradients DO reach historical posterior parameters
  through recurrence. This is legitimate past information; no blanket posterior
  detach or disabling of learning through history was introduced.
- Action[t] is the incoming action leading to observation[t]; changing a future
  action does not change earlier priors, while its own prior changes. No second
  action shift was introduced.
- Tests poison reset/padding/post-boundary and unknown value targets, verify
  target-count weighting, retain final terminal targets, cover reset-only zero
  loss, check non-unit auxiliary scaling, and confirm finite backward gradients.

### Actual checks and artifacts

New evidence directory:
`outputs/red_world_model/prior_loss_implementation/prior-loss-implementation-2ed958f510e9/`.
`commands.jsonl` records exact argv/cwd/environment/start/duration/exit codes;
numbered `.log` files retain complete stdout/stderr. Existing environments only.
Commands executed from the feature root with:
`PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src:tests`.

```bash
/home/noayo/noa_t/CyberWorld/CyberWorld-768Dnotzip/.venvs/modeling/bin/python -B -m unittest test_prior_prediction_loss
/home/noayo/noa_t/CyberWorld/CyberWorld-768Dnotzip/.venvs/modeling/bin/python -B -m unittest test_prior_loss_integration test_validation_protocol test_prediction_diagnostics test_red_data
/home/noayo/noa_t/CyberWorld/CyberWorld-768Dnotzip/.venvs/modeling/bin/python -B -m unittest test_prior_prediction_loss test_prior_loss_integration test_validation_protocol test_prediction_diagnostics test_red_data
```

Results: initial 10 unit tests passed (3.509 s, exit 0); 16 integration/regression
checks passed (1.558 s, exit 0); after adding extra causal/scaling checks the final
suite had **29 distinct tests passed, zero failures/skips** (2.400 s, exit 0).
These are overlapping runs, not additive test counts. No simulator or real
optimizer step occurred. The prior-stage selector regression still exercises
trainer control flow only with a no-op mocked stepper, never real training.

Integration uses existing train/validation replay and the saved update-200 model.
The real replay backward check uses two 51-frame train episodes with 701 observation
values and 1,200 action slots. Base loss was 1.66162515, auxiliary observation
0.04611722, auxiliary knownness 0.17833039, and total at lambda=1 was 1.88607275.
All were finite, prior-network gradients were finite/nonzero, and parameters
were bit-identical after backward because no optimizer was stepped.

Full-validation predictions from the same checkpoint were identical at lambda=0
and lambda=1: observation MAE 0.19120984, known-mask Brier 0.03998338, reward MAE
2.25158000. This is expected: only the training objective changed, not weights or
inference. **No measured predictive improvement is claimed.** No test replay was
loaded; test archives receive metadata-only preservation checks in this stage.

### Next proposed experiment — separate approval required

See `PHASE6_PRIOR_LOSS_EXPERIMENT_PLAN.md`: two matched arms from the SAME existing
checkpoint with fresh identical AdamW optimizers and sample order; lambda 0 vs 1,
200 WM updates each, CPU one thread, no AC, no simulator, no test. Full-validation
selection at updates 0,20,...,200 uses the SAME unweighted forecast criterion.
Compare selected/final checkpoints against the original checkpoint, persistence
and zero reward, including rare-change counts and newly-known type limitations.
Proposed cap: 400 total updates / 10 minutes total wall time (5 per arm), stopping
on whichever limit is first; runtime/memory estimates are not measurements.
The old trainer opens test after selection, so a future comparison must use a
new train/validation-only runner, not that entrypoint. No new training runner
was executed. Stop and await a separate training approval.

Final implementation-stage preservation checks: log 05 exited 0, preserving the
19 historical artifact files (17 content hashes; two test archives checked by
size/mtime only, with no test content read). Log 06 exited 0 on the original
120-file snapshot and 152-entry manifest, including the saved simulator patch
and YAML checks. Syntax parsing and `git diff --check` passed.

## Approved matched comparison — runner prepared (2026-11-19)

The user approved exactly two CPU-only continuation arms, lambda=0 and lambda=1,
from the same existing update-200 checkpoint, 200 new WM updates each and five
minutes per arm. No test data, simulator, AC, reward/Blue change or horizon
extension is authorized. `prior_loss_comparison.py` is a separate train/validation
only runner; it does not call the historical test-opening fitting entrypoint.
It freezes a shared 200x4 episode schedule, verifies every initial tensor against
the source checkpoint, records actual batch-content hashes, checks finite
loss/gradients before AdamW steps, evaluates full validation at 0/20/.../200,
and enforces a SIGALRM deadline covering each entire arm. It stops the experiment
on timeout/failure rather than retrying. Selected/final checkpoints and per-update
logs/metrics use new directories. Comparison rendering reads only saved metrics.

Preflight evidence directory:
`outputs/red_world_model/prior_loss_comparison_evidence/comparison-evidence-35d4f1c03a32/`.
Initial runner tests: 4 passed (exit 0); focused regression: 33 passed (exit 0);
report/runner checks: 6 passed (exit 0); final preflight: **35 passed**, exit 0,
2.398 s unittest time. These overlap, not additive counts. Runner tests replace
updates with a no-op mock; no preflight optimizer step is real. Fixtures have
no test archive. Matching initial weights, identical batches, earliest-tie
selection, exclusive output and stop-on-timeout are tested. Exact argv/env/cwd,
complete stdout/stderr and exit codes are in `commands.jsonl` and numbered logs.
The actual experiment is recorded separately after execution; no conclusions
are inferred from these preflight fixtures.

## Phase 6.3 — Evaluation methodology corrections and offline re-evaluation (2026-11-24)

Following the read-only implementation audit of commit `079641d`, evaluation and
reporting inconsistencies were corrected without modifying the training
objective, learning architecture, simulator, Blue policy, or historical outputs.
No model training, Actor-Critic updates, simulator steps, or test-set reads were
performed.

### Evaluation corrections implemented

- **`src/red_world_model/validation_metrics.py`**:
  - Added `eligible_forecast_steps()` excluding reset frames (`t=0`), invalid
    rows, transitions with invalid predecessors, and rows strictly after
    `terminated | truncated` boundaries (retaining the final terminal/truncated
    transition itself).
  - Matched `posterior_observation_reconstruction_diagnostic` to the exact same
    eligible rows as `prior_one_step_observation_prediction` and
    `persistence_observation_baseline`, while preserving the historical
    all-valid-rows posterior (including reset frames) under
    `historical_posterior_all_valid_rows_diagnostic` and adding
    `matched_prior_vs_posterior_summary`.
  - Replaced ambiguous `quadrant["mae"]` with distinct `raw_mae` and
    `rounded_mae`, plus `categorical_accuracy`, `exact_match_count`, and
    `class_counts`.
  - Separated binary classification metrics (`TP/FP/TN/FN`, accuracy, precision,
    recall, specificity, F1, balanced accuracy, with `null` safety on
    empty/single-class fields) and categorical metrics from pooled raw scalar
    MAE, adding `semantic_summaries`.
  - Kept full-vector knownness Brier/accuracy as the primary metric and added
    `sensitivity_excluding_never_present_host_slots` as an explicitly labeled
    sensitivity analysis with full counts and excluded-entry fractions.
  - Added `evaluation_protocol_metadata` documenting training objective vs
    checkpoint selection vs reporting metrics, and matched-row KL diagnostics
    alongside `free_nats_floor`.
- **`src/red_world_model/diagnostics.py`**:
  - Updated `compare_fields()` to use `eligible_forecast_steps()`, report raw vs
    rounded categorical MAE, and report full binary confusion/classification
    metrics; updated `diagnose_model()` to emit matched
    `posterior_field_diagnostics` and restore `model.training` state after
    `prior_forecast_loss()`; added `load_checkpoint()` supporting both legacy
    `best_model.pt` and RNG-bearing `final_checkpoint.pt`.
- **`src/red_world_model/comparison_report.py`**:
  - Extended summary tables with counts, matched posterior MAE, raw vs rounded
    quadrant MAE, and present-slot knownness sensitivity while remaining
    backward-compatible with historical `report.json` schemas.
- **`src/red_world_model/reevaluate_comparison.py`**:
  - Added read-only train/validation-only offline re-evaluation runner producing
    exclusive outputs, SHA-256 input invariance verification, and side-by-side
    historical-vs-corrected diffs.
- **`src/models/rssm.py`**:
  - Corrected `_stack()` docstring from "time-major flattened" to "batch-major
    flattened" (`[B, T, ...] -> [B*T, ...]`); no runtime code changed.
- **`docs/EVALUATION_METHODOLOGY.md`**:
  - Added full metric specification and limitations reference.

### Regression verification and offline re-evaluation

Exact test command (exit 0; **45 passed, 0 failed** in 3.016 s; includes all 35
existing offline tests plus 10 new tests in `tests/test_evaluation_corrections.py`):

```bash
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src:tests /home/noayo/noa_t/CyberWorld/CyberWorld-768Dnotzip/.venvs/modeling/bin/python -B -m unittest test_evaluation_corrections test_comparison_report test_prior_loss_comparison test_prior_prediction_loss test_prior_loss_integration test_validation_protocol test_prediction_diagnostics test_red_data -v
```

Exact offline re-evaluation command (exit 0; `inputs_unchanged: true`,
`test_opened: false`, `optimizer_updates: 0`, `simulator_steps: 0`):

```bash
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src /home/noayo/noa_t/CyberWorld/CyberWorld-768Dnotzip/.venvs/modeling/bin/python -B -m red_world_model.reevaluate_comparison --shared-start outputs/red_world_model/training/red-vector15-wm-fit-3a3d75345554/best_model.pt --arm-a outputs/red_world_model/prior_loss_comparisons/prior-loss-comparison-92b1b5f9b420/baseline/final_checkpoint.pt --arm-b outputs/red_world_model/prior_loss_comparisons/prior-loss-comparison-92b1b5f9b420/prior_loss/final_checkpoint.pt --dataset-dir outputs/red_world_model/validation/red-vector15-validation-4309d9f62fa8 --historical-report outputs/red_world_model/prior_loss_comparisons/prior-loss-comparison-92b1b5f9b420/report.json --output-root outputs/red_world_model/evaluation_corrections --seed 20311119 --secondary-seed 20261119
```

New output directory (historical artifacts untouched):
`outputs/red_world_model/evaluation_corrections/corrected-evaluation-9e8a027cf9e8/`

Key validation results at primary comparison seed `20311119` (`N_rows=250`,
`N_known=11,483`, `N_knownness_full=175,250`, `N_knownness_present=28,250`,
`N_quadrant=240`):

| Metric | Shared start | Arm A final | Arm B final | Persistence |
|---|---:|---:|---:|---:|
| Prior pooled MAE (mixed semantics, N=11,483) | 0.19380 | 0.16902 | 0.16544 | 0.01010 |
| Matched posterior pooled MAE (N=11,483) | 0.18021 | 0.16073 | 0.16259 | — |
| Historical all-valid posterior MAE (N=11,513) | 0.18024 | 0.16066 | 0.16253 | — |
| Prior binary raw MAE / F1 / bal. acc (N=11,130) | 0.18166 / 0.7813 / 0.8417 | 0.15682 / 0.7906 / 0.8427 | 0.15281 / 0.7916 / 0.8446 | 0.00791 / 0.9829 / 0.9835 |
| Prior quadrant raw MAE / rounded MAE / cat. acc (N=240) | 0.75268 / 0.76250 / 41.67% | 0.75900 / 0.76667 / 32.50% | 0.77220 / 0.76667 / 31.25% | 0.08333 / 0.08333 / 91.67% |
| Matched post. quadrant raw / rounded / cat. acc (N=240) | 0.70809 / 0.72083 / 45.83% | 0.72495 / 0.66667 / 36.25% | 0.75998 / 0.70417 / 35.00% | — |
| Prior full-vector knownness Brier (N=175,250) | 0.04021 | 0.02278 | 0.02265 | 0.00168 |
| Matched post. full-vector knownness Brier (N=175,250) | 0.03964 | 0.02217 | 0.02230 | — |
| Prior knownness Brier sensitivity (16 present slots + quad, N=28,250) | 0.13253 | 0.12620 | 0.12624 | 0.01044 |
| Matched post. knownness Brier sensitivity (N=28,250) | 0.13012 | 0.12259 | 0.12413 | — |
| Prior native reward MAE (N=250; zero baseline=2.42000) | 2.26380 | 2.20614 | 2.21460 | 2.42000 (zero) |
