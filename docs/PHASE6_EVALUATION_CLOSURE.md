# Phase 6 evaluation closure and reconstruction study protocol

## Executive summary

Phase 6 closes the offline measurement correction. The corrected evaluator
compares prior, posterior, and persistence on identical eligible rows. The
saved checkpoints have substantial error on unchanged values, which dominate
pooled MAE. All three checkpoints have lower raw scalar MAE than persistence on
the observed changed targets. Neither result identifies a reconstruction
bottleneck or measures policy quality. The synthetic study below is a proposed
diagnostic with known information and capacity controls.

## Repository and evidence

The feature worktree started this closure clean on `feature/red-world-model`
at `5ee1ee51e6daf421714dc9733b65e9ef7c0462fb`. That revision adds two
documentation files or updates relative to the evaluation implementation
revision `80c5e8eab4b0a31e07fa5735fa0d231d27772cfa`. The corrected report
records the latter revision. Its two CSV summaries were checked against the
JSON, and its standalone historical comparison matched the embedded copy.
SHA-256 matched for the three checkpoints, train and validation archives, and
the historical report. The closure used existing outputs and regression
tests. The evaluation regression command in the reproduction document passed
37 tests with zero failures or skips in 11.359 seconds. The held-out archive,
simulator, and optimizer were outside the closure scope.

- Corrected run: `outputs/red_world_model/corrected_evaluations/corrected-evaluation-90ce1bf5b58d`
- Original comparison: `outputs/red_world_model/prior_loss_comparisons/prior-loss-comparison-92b1b5f9b420`
- [Metric definitions](EVALUATION_METHODOLOGY.md) and [reproduction commands](PHASE6_EVALUATION_CORRECTIONS.md)

## Findings by evidence type

| Type | Finding |
| --- | --- |
| Confirmed implementation and documentation defects | The earlier validation pipeline sampled with replacement. Commit `69a9077` repaired full-split validation. The RSSM stack docstring described the wrong flattening order. Its correction was documentation only. The implementation audit found no tensor alignment or finite-value masking error on the audited data. |
| Confirmed measurement defects | Historical prior and posterior aggregates used different eligible rows. The historical quadrant MAE key used rounded predictions while pooled MAE used raw scalars. Comparing these scores required explicit row and rounding definitions. |
| Metric design and scope | Full-vector Brier is valid for the reserved input schema and reflects its many unused coordinates. The observed-slot sensitivity is descriptive and depends on the evaluated split. Pooled MAE mixes binary values and numeric class IDs. Training loss, checkpoint selection loss, and reporting metrics answer different questions. |
| Empirical findings | Persistence leads on pooled observation MAE and knownness Brier. Checkpoints lead on raw scalar MAE for the observed changed values. Posterior access to the current observation yields limited pooled improvement for Arm B, dependent on inference seed. |
| Unresolved hypotheses | Encoder information loss, compression or stochastic sampling in the latent, decoder capacity, fitting quality, and objective weighting can each contribute. The reported metrics do not isolate those mechanisms. |

### Coverage and imbalance

| Eligible quantity | Train | Validation |
| --- | ---: | ---: |
| Episodes / transition rows | 20 / 1,000 | 5 / 250 |
| Truncations / true terminations | 20 / 0 | 5 / 0 |
| Known scalar values | 43,464 | 11,483 |
| Unchanged / changed / newly known | 42,084 / 264 / 1,116 | 11,124 / 64 / 295 |
| Binary targets | 41,802 | 11,130 |
| Type labels 1 / 2 | 654 / 83 | 113 / 0 |
| Quadrant labels 1 / 2 / 3 / 4 | 237 / 244 / 286 / 158 | 70 / 62 / 65 / 43 |
| Full / observed-slot knownness entries | 701,000 / 113,000 | 175,250 / 28,250 |

Validation’s six binary fields each contribute 1,855 known targets. Positive
counts in field order are sweeped 1,628, scanned 613, discovered 113, on_host
250, escalated 15, and impacted 0. Only 6.55% of full-vector validation
knownness entries are positive, compared with 40.65% on the observed-slot
scope. Sixteen of 100 slots appear. The 84 absent slots contribute 147,000
entries (83.88% of the full validation denominator). Unchanged values are
96.87% of known targets. These are dependent scalar counts within five
episodes. The earlier and later pilot collections also share 29 of 30
episode seeds, as documented in the [Phase 6 progress log](PHASE6_PROGRESS.md).

### Validation results and inference-seed sensitivity

| Prior metric at seed 20311119 | Shared start | Arm A | Arm B | Persistence |
| --- | ---: | ---: | ---: | ---: |
| Pooled observation MAE | .193800 | .169016 | .165442 | .010102 |
| Changed-value MAE | .772331 | .729876 | .730351 | 1.000000 |
| Full-vector knownness Brier | .040210 | .022782 | .022651 | .001683 |
| Observed-slot knownness Brier | .132529 | .126202 | .126243 | .010442 |

| Inference seed | A prior / matched posterior MAE | B prior / matched posterior MAE | A / B prior changed-value MAE |
| --- | --- | --- | --- |
| 20311119 | .169016 / .160726 | .165442 / .162588 | .729876 / .730351 |
| 20261119 | .166114 / .161026 | .163231 / .163226 | .697423 / .695238 |

Arm B’s prior-to-posterior gap falls from .002854 to .000005 between these
draws. A and B swap rank on changed-value MAE, with small differences at both
seeds. Two inference draws describe observed sensitivity within the same
checkpoints. They provide no estimate of variability across independently
trained checkpoints. The historical prior pooled MAE and full-vector Brier
reproduce exactly. The historical all-valid posterior adds 120 train and 30
validation known targets. Arm B’s validation posterior pooled MAE moves from
.162529 to .162588 when those reset rows are removed. Its raw and rounded
posterior quadrant MAE are .759981 and .704167 over the same 240 targets.

### What the posterior comparison can establish

Posterior reconstruction traverses the encoder, the latent transformation and
sampling, and the fitted observation head. A small advantage over the prior
shows that access to the current observation yields limited end-to-end gain
in these runs. The encoder could drop target information, the latent could
lose information present in the encoder output, or the head could fail to use
information present in its input. A prior/posterior comparison changes which
information the pipeline can see. It supplies no direct measurements at the
intermediate interfaces. Even a failed probe can reflect probe capacity,
optimization, or sample coverage. End-to-end scores cannot identify the
cause, and results on synthetic controls would validate the diagnostic
procedure rather than establish a cause in the saved checkpoints.

## Proposed synthetic reconstruction benchmark

**Scope.** A standalone static reconstruction task with no actions, rewards,
policies, simulator, or project data. Use independent examples as the unit of
analysis. Sequence reconstruction and forecasting would be separate studies.

**Generator and targets.** Generate a 16-bit source vector from independent
Bernoulli variables. The balanced clean condition uses probability .5 for
every bit. Make a second condition with prespecified minority rates (.05 and
.20 on designated bits) and fixed seed-independent bit assignments. The
targets are the original bits, four categorical labels formed by disjoint
bit pairs, and continuous signed projections of the centered bit vector,
with all projections and scales fixed in the manifest. Expose either the
source bits or a fixed invertible orthogonal encoding of them as input. Add
a separate corruption track by masking whole source coordinates before the
transform, with an explicit visibility mask. Include independent masking and
a deterministic block mask whose placement is independent of the source. Use a
fixed probability or block size declared before the run. In the masking
track, analytically compute conditional Bernoulli/class probabilities and
conditional means from the visible bits and source probabilities. A masked
target is still available to the scorer. Report visible, masked, and overall
scores with counts. Conditions on correlated sources or measurement noise
would require their own oracle.

**Splits and reproducibility.** Provisional sizes are 16,384 train, 4,096
development, and 8,192 sealed synthetic evaluation examples per condition.
Use disjoint example IDs and independent generator streams. Repeated bit
patterns are expected in IID sampling. If compositional generalization is
studied, use a separately labeled split with disjoint source patterns and
explicit class support. Use five independent fit seeds crossed with three
generator seeds, and three fixed inference seeds per stochastic checkpoint.
Pair runs on the same examples and fit-seed schedule. Freeze generator,
split IDs, transforms, preprocessing fit on training only, hyperparameter
budgets, configurations, and acceptance criteria before evaluation. Log
code revision, dependencies, hardware, seeds, hashes, and per-example
outputs. Record exact tie rules and tolerances. Reproduce a fixed-seed run
within a declared numerical tolerance on the recorded environment.

| Control | Purpose and expected result |
| --- | --- |
| Train-prevalence and train-mean predictors | Establish no-input base rates for binary, categorical, and continuous targets. |
| Analytic clean inverse and masked conditional oracle | Verify label alignment and masking. The clean inverse reconstructs exactly. The masked oracle measures irreducible uncertainty under each proper scoring loss. |
| Frozen identity encoder and injective latent | Verify that linear probes recover clean bits and linear projections when the information and readout are sufficient. |
| Encoder drop control | Zero four designated clean bits at the encoder output while holding downstream transformations fixed and injective. Recovery on those independent balanced bits stays at chance. Recovery on the other 12 remains possible. |
| Latent capacity control | Give the latent the full encoder output and constrain it to at most 256 distinct states with no side channels, skips, or sample IDs. For the uniform clean source and deterministic whole-vector decoding, population exact reconstruction is at most 256 / 65,536. Use all 65,536 source vectors for the exact-cardinality audit. An explicit prefix code retaining eight bits is a positive reference. |
| Head capacity control | Use a fixed source-bit representation and a separate XOR target on two balanced independent bits. Compare a linear threshold with an explicit XOR-capable decoder. Exhaustively score the four input pairs, conditioning on any other bits, to check a .75 upper bound for the linear threshold and exact recovery for the nonlinear reference. |

**Component comparisons.** Freeze the representation and train capacity-matched
linear and nonlinear probes separately on input, encoder output, pre-sampling
latent parameters, and emitted latent. Each probe uses the same target,
examples, development criterion, and tuning budget. Include a deterministic
latent control with the same encoder and a head refit with the same frozen
latent. A recovery gap between encoder and latent supports loss at that
interface under the chosen probes. A gap between pre-sampling parameters and
emitted latent tests the role of sampling. Improved recovery after a head
refit establishes decodable information under the refit, with capacity and
optimization distinguished using same-capacity refits and fitting diagnostics.
These are separate interventions. Jointly changing the encoder, latent, and
head would defeat attribution.

**Metrics.** Use macro-average binary Brier across the 16 bits as the primary
reconstruction metric. Report per-bit balanced accuracy and class supports,
categorical log loss and macro recall with class support, standardized
continuous MAE/RMSE, and whole-vector exact bit recovery. Report calibration
and oracle excess Brier on masked examples. Report per-generator and per-fit
seed results and paired example-level differences. Resample independent
example IDs within a generator and show variation across generator and fit
seeds separately. Inference draws are nested within checkpoints. Undefined
class rates are recorded explicitly.

**Provisional acceptance criteria for protocol review.**

1. Analytic clean control has 100% exact bit and categorical recovery, with
   standardized continuous MAE at most 1e-6 in the reference implementation.
   The independent masked oracle returns declared priors on hidden bits.
2. On the balanced clean population, the encoder-drop reference has Brier
   .25 on the four missing bits and zero on the retained bits. The exact
   latent-cardinality and XOR controls satisfy the bounds above. Treat
   violations as protocol failures requiring investigation.
3. Fully observed learned positive controls reach at least 99% macro binary
   balanced accuracy and macro Brier at most .01 in each generator replicate
   at the prespecified budget. Inspect failures before interpreting probes.
4. For a synthetic localization claim, predeclare the interface and affected
   target group. Require at least .02 paired excess Brier and a paired 95%
   interval excluding zero on each generator replicate, alongside a recovery
   intervention improving Brier by at least .02 on the same targets. Show
   seed-wise results and ordinary fit variability. Any exploratory groups are
   labeled as such. These are proposed operating thresholds for the synthetic
   study and have no direct interpretation for the offline World Model.

## Academic claims and milestones

The methodology correction, descriptive persistence comparison, error
breakdowns, and observed inference-seed sensitivity can be reported for this
specific split and these checkpoints. Claims about the root cause, robust
auxiliary-loss gains, out-of-split generalization, multi-step fidelity, and
policy performance require additional evidence.

1. Review and freeze the synthetic generator, endpoints, probe budgets, and
   provisional thresholds before implementation.
2. Implement and validate the analytic, information-loss, and head-capacity
   controls before using learned encoders or latents in the synthetic study.
3. Run the synthetic component comparisons, publish per-seed evidence, and
   decide whether a separately scoped frozen-checkpoint diagnostic is
   justified. A matched multi-training-seed study requires a separate
   protocol and authorization.
