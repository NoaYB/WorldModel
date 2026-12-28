# Phase 8 evidence review

**Status** Completed at the research review gate on 2026-11-24. All numerical
results come from saved evidence. Phase 8 used repository inspection, report
reconciliation, SHA-256 verification, and documentation. No test suite,
model inference, fitting, simulator, synthetic experiment, or manuscript work
was run. The held-out cybersecurity archive remained unopened.

## Repository and provenance

- Feature worktree `/home/noayo/noa_t/phase5_isolated/CyberWorld-red-wm-feature`,
  branch `feature/red-world-model`, starting HEAD
  `65b6377ebce7abf640a8025b4d9506022fc41c84`. The sole untracked file was
  the existing Phase 6 closure. Its SHA-256 is
  `938b456f99aa666a3add16fb1ec6cd58d4af650695096aa55ae79c23934bebe8`.
- Baseline worktree is clean on `main` at `5dd3292`. The original runtime
  checkout is clean on `main` at `4e02e31`, and its modeling interpreter
  reports Python 3.12.15.
- Historical commits `7f5857b` (integration), `69a9077` (exact-once
  validation), `17581bd` (optional prior loss), `079641d` (matched
  runner), `80c5e8e` (evaluation definitions), `2a409c8` (synthetic
  benchmark), `89d1ca2` (oracles), and `65b6377` (matched synthetic
  validation) are present.
- Current source and the saved Arm B config agree on a 701-scalar input
  schema from 100 reserved slots with seven fields each plus quadrant.
  The seven host fields are type, sweeped, scanned, discovered, on_host,
  escalated, and impacted. Values and knownness produce 1,402 encoder
  inputs and a 32-dimensional embedding. The RSSM has 32 deterministic
  units and four groups of four categorical classes, yielding 48
  features for observation, knownness, reward, and continuation heads.
  Actor and Critic are present. The saved native action capacity is
  1,200. The installed feature prototype uses the fixed
  `new-alert-decoy-v1` defender. Firewall and IDS research extensions
  are pending. The 100 reserved slots describe schema capacity.
  The verified Red integration used a 15-host network.
  [World Model](../src/red_world_model/model.py) · [RSSM](../src/models/rssm.py) ·
  [Learner](../src/red_world_model/learner.py) · [Scripted defender](../src/red_world_model/blue.py) ·
  [Phase 5 record](PHASE5_PROGRESS.md)

### Evidence and integrity register

| Evidence | Source and verification |
| --- | --- |
| Phase 5 integration | [Progress record](PHASE5_PROGRESS.md) and `outputs/red_world_model/red-vector15-smoke-537ca24b114d/report.json`. Historical 5 × 12 steps, 3 World Model and 3 Actor-Critic updates. Integration only. |
| Phase 6 corrected primary archive | [Saved report](../outputs/red_world_model/corrected_evaluations/corrected-evaluation-90ce1bf5b58d/corrected_evaluation_report.json). Recorded revision `80c5e8e`. Verified all six input hashes (three checkpoints, train and validation archives, historical comparison JSON), both CSV summaries against JSON, and the separate historical comparison against its embedded copy. |
| Parallel correction artifact | `outputs/red_world_model/evaluation_corrections/corrected-evaluation-9e8a027cf9e8/corrected_evaluation_report.json` records HEAD `079641d`. Input hashes, inference seeds, and both summary tables exactly match the primary archive. The recorded HEAD differs. Use the post-commit artifact for code provenance. |
| Historical matched run | `outputs/red_world_model/prior_loss_comparisons/prior-loss-comparison-92b1b5f9b420/report.json`. One matched training seed and 200 World Model updates per arm. Optional prior weights A = 0, B = 1. |
| Regression records | The [correction reproduction record](PHASE6_EVALUATION_CORRECTIONS.md) documents 37 passed, zero failures or skips. The [progress log](PHASE6_PROGRESS.md#regression-verification-and-offline-re-evaluation) separately records 45 passed, zero failed for another command and output directory. The matched runner had a historical 35-test preflight. Counts belong to different invocations and are not additive. None was rerun in Phase 8. |
| Synthetic archives | Compared each score file to its own archived digest. Phase 7 `full-620c5845b92c` has 3,936 rows. Phase 7B `phase7b/full-3de3e3853bd3` has 2,880. Phase 7C `phase7c/full-415f738ffa1f` has 6,400. Existing protocols, results, plots, tables, and outline were preserved. |

## Consolidated numerical evidence

All main scores below come from the primary corrected report's
`summary_tables`, except the historical posterior and secondary-seed table.
Pairs denote prior / matched posterior. The persistence column copies the
preceding observation and knownness. The reward comparator predicts zero.

| Coverage | Train | Validation |
| --- | ---: | ---: |
| Episodes / matched rows | 20 / 1,000 | 5 / 250 |
| Known values | 43,464 | 11,483 |
| Changed / unchanged / newly known | 264 / 42,084 / 1,116 | 64 / 11,124 / 295 |
| Binary / categorical / quadrant values | 41,802 / 1,662 / 925 | 11,130 / 353 / 240 |
| Full / observed-slot knownness entries | 701,000 / 113,000 | 175,250 / 28,250 |
| Truncations / true terminations | 20 / 0 | 5 / 0 |

### Validation at inference seed 20311119

| Metric | Shared start | Arm A | Arm B | Baseline |
| --- | ---: | ---: | ---: | ---: |
| Pooled value MAE | .193800 / .180208 | .169016 / .160726 | .165442 / .162588 | .010102 |
| Changed value MAE | .772331 / .772385 | .729876 / .685881 | .730351 / .691308 | 1.000000 |
| Unchanged value MAE | .191791 / .178280 | .167167 / .159460 | .163555 / .161039 | .000000 |
| Newly known value MAE | .144081 / .124451 | .117067 / .094536 | .114032 / .106296 | .176271 |
| Full knownness Brier | .040210 / .039642 | .022782 / .022171 | .022651 / .022300 | .001683 |
| Observed-slot knownness Brier | .132529 / .130116 | .126202 / .122590 | .126243 / .124135 | .010442 |
| Binary balanced accuracy | .841702 / .843274 | .842716 / .847298 | .844581 / .849031 | .983464 |
| Categorical accuracy | .577904 / .606232 | .541076 / .566572 | .532578 / .558074 | .920680 |
| Prior native reward MAE | 2.263797 | 2.206142 | 2.214596 | 2.420000 |

Train pooled MAE was .195845/.181075, .169383/.159564, and
.166945/.161775 for start, A, and B, versus .011044 for persistence.
The primary report includes the corresponding train field, knownness,
classification, and target-group details.

| Inference seed | A pooled prior / posterior | B pooled prior / posterior | A / B prior changed MAE |
| --- | ---: | ---: | ---: |
| 20311119 | .169016 / .160726 | .165442 / .162588 | .729876 / .730351 |
| 20261119 | .166114 / .161026 | .163231 / .163226 | .697423 / .695238 |

Validation type labels are 113 class 1 and zero class 2. Quadrant counts
are 70/62/65/43. The six binary fields each have 1,855 known targets.
Positive counts in field order are 1,628 sweeped, 613 scanned, 113
discovered, 250 on_host, 15 escalated, and zero impacted. Balanced accuracy
uses both classes where supported. Pooled scalar MAE combines binary and
numeric categorical values. Type and quadrant accuracy depend on the
rounding convention and class coverage.

## Findings by evidence class

| Class | Verified observation or research boundary | Conditions and limitation |
| --- | --- | --- |
| Confirmed implementation | Historical selection sampled validation episodes with replacement. Recorded indices `[2,1,0,3,3]` covered four of five. `69a9077` repaired exact-once validation. | [Audit](PHASE6_PROGRESS.md#audit-findings-and-validity-restrictions). Surviving historical checkpoint can be rescored. Corrected selection of an update cannot be reconstructed from missing intermediate weights. |
| Confirmed implementation | Phase 5 completed 60 steps and 3 WM + 3 AC updates. | [Integration record](PHASE5_PROGRESS.md#milestone-56--real-end-to-end-15-host-vector-smoke). One bounded prototype smoke with no task-success event. |
| Confirmed measurement | Historical posterior included 120 additional train and 30 additional validation known targets from reset frames. Arm B validation historical posterior .162529 becomes .162588 on matched rows. | Corrected and historical reports, seed 20311119. An eligibility definition change. |
| Confirmed measurement | Arm B posterior raw and rounded quadrant MAE were .759981 and .704167 for the same 240 targets. | Corrected report. Averaging distances between numeric class IDs is convention-dependent. |
| Confirmed measurement | 84 of 100 slots never appeared on eligible rows. They contribute 147,000 of 175,250 validation knownness entries (83.88%). | Full-vector Brier remains primary for the fixed schema. Observed-slot Brier uses a split-derived sensitivity mask. A outranks B on the restricted Brier at seed 20311119 despite the reverse full-vector ranking. |
| Confirmed empirical | Persistence leads all checkpoints on pooled MAE and both knownness scopes. Model predictions have lower changed and newly known scalar MAE in the scored split. | Corrected report. 96.87% of known validation targets were unchanged. Changed strata are defined with the target and represent 64 correlated scalar entries. |
| Confirmed empirical | Arm B posterior has limited pooled advantage. The prior-minus-posterior gap is .002854 at seed 20311119 and .000005 at 20261119. | Identical masks, same weights, two inference draws. A/B changed-value rank reverses. The draws do not quantify fitting variability. |
| Confirmed empirical | Arm B posterior unchanged `scanned` MAE .393372 over 1,781 targets. It contributes about 700.60 units of absolute error, the largest of the unchanged-field contributions. | Primary report `detailed_splits.validation.arm_b_final.posterior_field_diagnostics`, seed 20311119. A field-level symptom, with no component attribution. |
| Synthetic-only | 6/6 analytic controls and 360/360 intact learned rows passed in Phase 7. Phase 7B clean emitted Brier .090239438 comprises loss .090053333 and excess .000186104. Masked emitted loss/excess is .067583424/.028666240. | [Phase 7](../synthetic_reconstruction/RESULTS.md) · [Phase 7B](../synthetic_reconstruction/DECOMPOSITION_RESULTS.md). The channels and true conditional distributions were known. |
| Synthetic-only | Phase 7C raw/emitted parity-shift contrasts −.000001012/−.000002140 have adjusted intervals [−.000007701,.000005539]/[−.000009766,.000005647]. Masked readout-family contrast .001614498 has adjusted interval [.001600161,.001629797]. | [Phase 7C](../synthetic_reconstruction/WORKSHOP_RESULTS.md). Twenty generator replicates. The ±.001 margin applies to this design. Readout family and width differ together. |
| Unresolved hypotheses | Encoder loss, latent compression or sampling, head capacity or fitting, data coverage, and objective weighting could contribute. | End-to-end scores supply no independent measurement of these interfaces. |
| Unsupported claims | Reliable prior-loss improvement, policy improvement, multistep fidelity, new-topology generalization, a scale result, or an advantage over PPO or graph/vector alternatives. | One matched training seed, no comparative policy result, no independent evaluation regime for these claims. |

The two historical collections share **29/30 episode seeds**. The existing
audit records that four of five episodes in the later historical test
partition appeared in old train/validation data and that the early fit
had test values inspected. The early fit is invalidated for research
inference. The later split had no within-split train/test overlap according
to the saved audit, but it is not pristine for the overall development
process. Phase 8 did not inspect held-out data. [Historical audit](PHASE6_PROGRESS.md#audit-findings-and-validity-restrictions)

## What transfers from synthetic work

For squared loss, if an interface is generated from the raw information
set and independent channel randomness, conditional means define the
Bayes references. The total excess over the raw reference splits into
the loss from the interface and the readout excess above its own
reference. This holds for an appropriate Brier endpoint under the
specified information sets. It does not turn the mixed-field MAE into
a decomposable Brier endpoint.

In a recurrent model, the information set must specify history,
visibility, prior versus posterior timing, and stochastic state. The
target conditional law is unknown. Synthetic analytic probabilities
come from known generators and cannot serve as the real model's
conditional expectations. Persistence is a feasible baseline and is
perfect by construction on values selected as unchanged. A fitted probe
only demonstrates recoverability within its class and data budget.
Excess over persistence, or a gap between two fitted probes, supplies
neither the optimal readout risk nor a component-level information-loss
estimate. Pooling masks coverage and semantics, and multiple inference
draws from the same weights are not independent training experiments.
A proposed validity study must distinguish observable bounds or proxy
comparisons from any claim of an exact oracle.

## Phase 9 review proposal

**Purpose.** Define the evidence threshold for claims about reconstruction,
causal one-step prediction, uncertainty, and generalization before designing
any intervention. Keep the current split as development evidence.

**Proposed evidence.** Start with a reviewed measurement plan defining
information sets, eligible rows, unknown-value handling, categorical versus
binary metrics, target subgroup counts, available comparators, and matched
episode-level summaries. Specify the unit of analysis as episode for
within-split comparisons and independent training replicates for claims
about fit variability. Determine which passive, frozen representations or
saved predictions are available under scope. If separately authorized,
propose capacity- and budget-matched recoverability checks and controls.
Treat fitted references as achievable risks with uncertainty. Freeze
hypotheses, criteria, data provenance, and the distinction between
development and future independent evaluation before inspecting new data.

**Approval prerequisites.** Supervisor agreement on the primary validity
endpoints and effect sizes, data independence and holdout policy, allowed
offline scope, computational budget, and criteria for progressing to a
comparative research phase. Any new data, fitted models, or later experiments
require separate authorization. Future Phase 9 work must discriminate
negative results, weak class support, and a genuine inability to establish
validity.

## Phase 8 exit assessment

| Criterion | Assessment |
| --- | --- |
| Repository verified | Met. Worktrees, branch, commits, docs, source config and runtime interpreter were verified. |
| Existing evidence consolidated | Met. Corrected results, class support, seed comparisons and test records are recorded above. |
| Findings traceable | Met. Saved reports and historical logs have named paths and integrity checks. |
| Synthetic and original evidence separated | Met. Populations and scope are explicit. |
| Open questions registered | Met. See [decision log](RESEARCH_DECISION_LOG.md). |
| Existing limits understood | Met for the present review. Independence, support, objectives, and interpretation restrictions are documented. |
| Phase 9 proposal available | Met. Proposal above is awaiting review. |
| Unsupported performance claims excluded | Met. Phase 8 closes at the review gate. |
