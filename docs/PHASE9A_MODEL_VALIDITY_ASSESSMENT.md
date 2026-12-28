# Phase 9A — World Model scientific validity assessment

**Status** Completed at the Phase 9A review gate on 2026-11-24. Phase 9 as a
whole remains open. The review used saved evidence and aggregate arithmetic.
It generated no new model outputs, fitted models, simulator runs, synthetic
experiments, or test invocations. The held-out cybersecurity dataset remained
unopened.

## Repository and evidence sources

The starting revision was `87517c930c6facc08cab36311cea718760d7681e` on
`feature/red-world-model`, worktree
`/home/noayo/noa_t/phase5_isolated/CyberWorld-red-wm-feature`. The only
preexisting untracked file was `docs/PHASE6_EVALUATION_CLOSURE.md`.
This review leaves the file unchanged. The architecture and code are unchanged.

Source labels used below:

- **Integration** — [Phase 5 bounded smoke](PHASE5_PROGRESS.md), saved report
  `outputs/red_world_model/red-vector15-smoke-537ca24b114d/report.json`.
- **Primary** — [Corrected evaluation](../outputs/red_world_model/corrected_evaluations/corrected-evaluation-90ce1bf5b58d/corrected_evaluation_report.json),
  revision `80c5e8e`. Use `summary_tables`, `secondary_seed_summary_tables`,
  and `detailed_splits` for aggregate, sensitivity, and field-level evidence.
- **Matched** — [Matched comparison](../outputs/red_world_model/prior_loss_comparisons/prior-loss-comparison-92b1b5f9b420/report.json),
  revision `079641d`.
- **Audit** — [Phase 6 progress and audit](PHASE6_PROGRESS.md),
  [evaluation corrections](PHASE6_EVALUATION_CORRECTIONS.md), and
  [Phase 8 evidence register](PHASE8_EVIDENCE_REVIEW.md).

All six archived input hashes in Primary matched the current files (checkpoint
bytes, train and validation archives, and Matched). The score archive
digests for all three Phase 7–7C runs matched their reports. These checks
establish file integrity. They provide no new empirical replicate.

## 9A.1 — Validity evidence matrix

Statuses describe evidence within the stated scope. “Preliminary” means the
available development result can answer a narrower question than the
scientific claim. “Unsupported” means the reviewed record is inadequate for
the indicated claim. “Not evaluated” means the relevant assessment is absent.

| Dimension | Existing evidence and source | Current limitation | Supported conclusion | Unsupported conclusion | Status |
| --- | --- | --- | --- | --- | --- |
| Implementation validity | Integration completed 60 steps, 3 WM updates, 3 AC updates. Audit records exact-once validation, matched scoring, and 37- and 45-test correction suites from separate commands. | Bounded 15-host setting. The recorded tests address software and protocol behavior. | The recorded prototype executes the exercised path and the corrected evaluator has regression coverage. | Predictive quality, policy utility, or production reliability. | Supported for bounded integration |
| Reconstruction | Primary, seed 20311119. Arm B posterior MAE .162588 and unchanged MAE .161039 versus persistence .010102 and 0. Posterior balanced accuracy .849031 and categorical accuracy .558074. | Target is available to the posterior. Narrow class support, mixed-field pooling, and fixed weights. | A reconstruction shortfall on the scored development split. | Scientifically validated reconstruction or localized encoder/latent/head failure. | Preliminary |
| One-step prediction | Primary. Arm B prior MAE .165442 versus .010102 persistence. Changed MAE .730351 versus 1.000000; newly known .114032 versus .176271. Native reward MAE 2.214596 versus 2.420000 zero reward. | Observed replay distribution, hindsight-defined strata, sparse changes, no independent confirmation. | A descriptive comparison of stored one-step predictions in this regime, with effects in different directions by endpoint. | Reliable superiority, performance under other input distributions, or usefulness in a downstream policy. | Preliminary |
| Multi-step prediction | Audit records horizon 1 for the bounded work. Primary covers one-step scoring. | No matched held-forward multi-horizon fidelity report. | Available evidence covers at most the documented one-step regime. | Error accumulation, long-horizon fidelity, and rollout validity. | Not evaluated |
| Uncertainty and calibration | Primary. Full/restricted prior knownness Brier .022651/.126243 for Arm B; continuation Brier .000084568 versus 0 for always-continue on 250 continued, zero terminated transitions. Two inference draws. | Brier combines multiple aspects of probability quality. Reviewed archives lack a calibration assessment and usable termination contrast. | Descriptive scores under stated support; inference sensitivity can be observed. | Calibration, valid prediction intervals, termination discrimination, and variance across fits. | Preliminary scores; calibration unsupported |
| Generalization | Primary covers five validation episodes on the historical 15-host configuration. Audit documents split reuse. | No pristine independent evaluation or other validated Red topology/size. | Observed held-back development comparison within this collection. | Transfer across episodes outside the development process, topologies, scales, or defender regimes. | Unsupported |
| Statistical reliability | Matched has identical starting tensors, matched batches, two 200-update arms, one training seed. Primary has two inference seeds and 64 changed values. | Dependent scalar targets and repeated stochastic draws within fitted models. No directly usable saved per-episode metric table identified. | A paired descriptive contrast conditional on the saved weights and data. | Confidence intervals for model effects, training stability, significance, or population superiority. | Preliminary |
| Evaluation independence | Audit records 29/30 shared seeds, prior exposure of 4/5 later historical test episodes, and early test inspection. Primary records no test opening. | Within-revision split separation does not erase cross-revision development exposure. | Train/validation corrected scores have a development-only interpretation. | Independent confirmation from either historical test partition. | Unsupported for confirmatory evaluation |
| Reproducibility | Primary input hashes match. Phase 8 reconciled two saved summary tables and the historical comparison. Audit records commands and software checks. | This establishes artifact traceability and reported reruns only. No new run or independent environment replication in 9A. Intermediate checkpoint history is incomplete. | Historical inputs and corrected results can be identified and checked. | Independent replication of training outcomes or corrected historical checkpoint ranking. | Supported for artifact traceability |

## 9A.2 — Statistical interpretation

Using saved count-weighted subgroup MAEs for Arm B at seed 20311119:

| Group | Count | Weight in pooled MAE | Prior contribution | Posterior contribution | Persistence contribution |
| --- | ---: | ---: | ---: | ---: | ---: |
| Unchanged | 11,124 | 96.8736% | .158441469 | .156004268 | 0 |
| Changed | 64 | 0.5573% | .004070580 | .003852974 | .005573456 |
| Newly known | 295 | 2.5690% | .002929497 | .002730759 | .004528433 |
| Total | 11,483 | 100% | .165441546 | .162588002 | .010101890 |

The unchanged group accounts for about 95.77% of Arm B's prior pooled error
and 95.95% of its posterior pooled error. The displayed decomposition
reproduces the pooled scores to rounding precision. It is a descriptive sum
of absolute errors, separate from the conditional squared-loss decomposition
used in Phase 7.

Persistence copies the preceding observed value. For a retrospectively
selected target that was previously known and equals that value, its absolute
error is zero by definition. Persistence uses an available forecast rule
whose optimality depends on the unknown target law. A conditional oracle
would optimize expected loss under that law given the permitted information
set. Under absolute loss this is generally a conditional median. For binary
Brier it is a conditional event probability. The retrospective changed
subset is suitable for diagnosis and cannot be selected by a forecaster
before observing the outcome.

The 64 changes are scalar entries from 250 transitions in five episodes.
Fields, slots, and neighboring times share state and history. The natural
candidate for paired aggregation is episode, with additional grouping if
episode seeds or related scenario families are dependent. The corrected
reports, historical matched report, and earlier train/validation diagnosis
reviewed here expose aggregate counts and scores, without a directly usable
episode-level predictive metric table. Episode-to-episode ranges and
dispersion remain unavailable for this review. No confidence interval or
significance result is inferred from the scalar entries.

At 20311119, Arm B prior/posterior pooled MAE is
.165441543/.162588000, gap .002853543. At 20261119 it is
.163231358/.163226083, gap .000005275. A/B prior changed-value MAE order
reverses across these inference draws. The fitting seed remains fixed.
The experiment supports sensitivity to sampling for saved weights and gives
no estimate of stability across independently trained checkpoints.

Mixed-field scalar MAE weights binary fields and integer-coded categories
in their native units. An arbitrary relabeling can change categorical MAE.
At the primary seed, Arm B prior/posterior/persistence binary balanced
accuracy is .844581/.849031/.983464 and categorical accuracy
.532578/.558074/.920680. Only one host-type class appears (113 targets).
Validation has 15 positive escalated and zero positive impacted targets,
and zero true terminations. Empty and rare classes constrain interpretation
even when an aggregate is finite.

The full knownness denominator contains 175,250 entries, with 147,000
(83.88%) from 84 never-present slots. The observed-slot sensitivity
uses 28,250 entries. Arm B prior Brier moves from .022651 to .126243.
Persistence moves from .001683 to .010442. These are scores for different
populations of entries. The comparison diagnoses occupancy sensitivity and
does not identify calibration. Five episodes have limited variation and
coverage even when scalar denominators are large.

## 9A.3 — Evaluation independence and checkpoint provenance

| Evidence | Revision, split, and exposure | Classification | Permitted inference |
| --- | --- | --- | --- |
| Phase 5 integration | Bounded 15-host smoke, 5 episodes × 12 steps. | Historical exploratory engineering evidence | The exercised pipeline integrates. |
| Initial Phase 6 fit | Dataset `validation/red-vector15-validation-4e4465b44cbd`, 30 episodes × 50 transitions, split 20/5/5. Fit `training/red-vector15-wm-fit-7cddd6240bcf`. Audit records reset contamination and historical inspection of early test values. | Invalidated for research inference | Retain provenance and failure history. |
| Later Phase 6 collection and shared start | Dataset `validation/red-vector15-validation-4309d9f62fa8`, also 20/5/5. Later split has no within-revision train/test overlap per Audit, but 29/30 episode seeds recur and 4/5 later historical test episodes appeared in earlier train/validation. Shared checkpoint is `training/red-vector15-wm-fit-3a3d75345554/best_model.pt`, saved update 200 from a fresh historical fit. | Train/validation development evidence; historical test exploratory and exposed at project level | Score surviving weights on development data. Historical ranking cannot be reconstructed under corrected selection because intermediate weights are missing. |
| Matched comparison | `prior_loss_comparisons/prior-loss-comparison-92b1b5f9b420`. Both arms start from the later shared checkpoint. Final checkpoints are `baseline/final_checkpoint.pt` and `prior_loss/final_checkpoint.pt`, 200 additional WM updates per arm. One matched training seed, with weights 0 and 1 for the auxiliary term. | Development evidence | Compare this pair descriptively under the recorded schedule. |
| Corrected evaluation | `corrected_evaluations/corrected-evaluation-90ce1bf5b58d`. Same later train/validation inputs and surviving checkpoints. It reports `test_opened=false` and zero optimization or simulator steps. | Development evidence | Aligned descriptive comparisons and interpretation of measurement corrections. |
| Phase 7–7C | Standalone synthetic controls with known laws. | Independent methodological evidence on synthetic sources | Validate the synthetic controls within their design. They do not confirm original-model performance. |

**Independent confirmation of the original model:** none established. The
provenance review used saved audit documentation and train/validation
artifact records. Historical test-archive bytes and outcomes were not
inspected in Phase 9A. Freeze a future access policy and data-provenance
definition for review before any confirmatory evaluation.

## 9A.4 — General model validity standards

| Principle | Minimum reporting standard |
| --- | --- |
| Information sets | State what history, inputs, masks, and timing a predictor and comparator can use. Keep reconstruction with target access distinct from forecasting without it. |
| Metrics | Prespecify target types, masks, aggregation, scoring rule, missingness and prevalence treatment. Match rows across methods. Distinguish selection loss from report metrics. |
| Comparator access | Use comparable information, tuning opportunities and evaluation conditions. Document deliberate differences. Label simple rules as baselines and define the stronger mathematical conditions for an oracle. |
| Evaluation independence | Split at the actual dependence and exposure unit. Track prior uses across revisions, preprocessing, model selection and reporting. Separate development, exploratory, and confirmatory uses. |
| Units and uncertainty | Pair methods on shared evaluation units. Report within-episode and across-fit dependence, disclose replication counts, and use intervals only under defensible assumptions. Report inference variability separately from fit variability. |
| Practical significance | Specify a meaningful effect size before evaluation. Interpret an interval against both zero and that margin. Keep a numerically small effect, an uncertain effect, and evidence of equivalence distinct. |
| Coverage | Publish class and subgroup denominators, distinguish truncation from termination, and record absent classes explicitly. Calibration claims require suitable probability/label summaries and adequate event support. |
| Reproducibility | Archive code, configuration, versions, hashes, seeds, exact metrics and eligible rows. An independently repeatable result is stronger evidence than a matching hash. |
| Negative outcomes | Preserve adverse results, failures and unsupported endpoints. Describe the tested scope and the alternative explanations left open. |

## 9A.5 — Generic controls

The aggregate identity above explains the persistence and class-weighting
behavior directly. Existing Phase 7 controls illustrate oracle risk under
known synthetic laws. Those methods do not supply a conditional reference
for the original model. No further generic experiments were needed.

## 9A.6 — Progression decision and supervisor review

| Claim | Assessment | Reason |
| --- | --- | --- |
| Technically integrated prototype | Supported | Bounded 15-host integration and software verification. |
| Scientifically validated predictive model | Unsupported | Preliminary one-step and reconstruction metrics exist. Independent confirmation, calibration, and multi-step evidence remain missing. |
| Generalization | Unsupported | Narrow dependent development evidence and no pristine original-model evaluation. |
| Comparative performance | Partially supported | Fixed-checkpoint comparisons to persistence and zero reward are descriptive. A robust across-fit or policy-level comparison is unsupported. |
| RQ1, model-based versus model-free | Unsupported | No eligible matched model-free comparison. |
| RQ2, vector versus graph, and intended scale comparisons | Unsupported | No matched representation comparison or validated larger-scale Red result. |

Supervisor review should settle: (1) which validity endpoints and coverage
are required before RQ1/RQ2, (2) the primary comparison and practical effects,
(3) independence, group definitions and evaluation access, (4) the unit
of analysis and required independent fit replication, (5) whether any
passive diagnostics are justified and what claims they could support, and
(6) what constitutes a negative result versus insufficient evidence. PPO
and graph/scale design remain later research decisions.

## Exit assessment

All eight Phase 9A criteria are met. Validity dimensions, independence,
statistical interpretation, claim boundaries, general standards, missing
evidence, and supervisor decisions are documented. Integrity checks passed
for the six recorded Phase 6 inputs and the three synthetic score archives.
Historical artifacts and the existing Phase 6 closure were preserved. This
is a completed assessment, with Phase 9 overall awaiting a reviewed scope.
