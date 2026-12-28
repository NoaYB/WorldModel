# Phase 9B — Validity gate and independent evaluation methodology

**Decision** CONDITIONAL GO for supervisor review of an independent evaluation
protocol. GO for bounded integration and development-only descriptions.
NO-GO for scientific predictive validity, independent confirmation,
generalization, robust comparative claims, and progression to Phase 10.
The gate concerns evidence quality. It requires no favorable model result.

## Claim-specific gate

“Approval” refers to decisions needed for further research, rather than
permission to report facts already established.

| Dimension | Status and existing evidence | Missing evidence | Does it block a scientific claim? | Supervisor review |
| --- | --- | --- | --- | --- |
| Technical correctness | GO for exercised 15-host integration. Phase 5 ran 60 steps and three WM and AC updates each. Historical Phase 6 regression records cover evaluator behavior. | Verification of paths and regimes outside the bounded exercise. | Blocks broader technical claims only. | Established scope stands. Review any expansion. |
| Predictive validity | NO-GO for validation. On the saved split, B prior pooled MAE .165442 versus .010102 persistence. Changed MAE .730351 versus 1.000000. Posterior .162588. | Independent evidence with adequate coverage, primary endpoints and decision margins. Calibration and multi-step evidence are needed only for claims about those properties. | Yes for robust prediction or component attribution. Development scores remain reportable. | Approve which claims and endpoints the independent study must cover. |
| Evaluation independence | NO-GO. Historical revisions share 29/30 seeds. Four later test episodes had earlier train/validation exposure. | Provenance-based exclusion, grouped splits, access rules, and a reserved independent evaluation population. | Yes for independent confirmation. | Approve data provenance and access policy and any new data scope. |
| Statistical reliability | NO-GO for population effects across fits. Five episodes, 64 changed scalars, one matched training seed and two inference draws. No usable per-episode predictive table was identified in 9A. | Paired episode/group summaries and independent fitting replicates for training-level claims. | Yes for training stability, significance or reproducible superiority; the fixed-checkpoint description stands. | Agree on sampling units, replication, precision and interpretation rules. |
| Reproducibility | GO for traceability. Six original inputs and three prior synthetic score archives match recorded hashes. New generic output repeats byte-for-byte. | Independently repeated original-model evidence for replication claims. | Blocks replication claims, while existing artifacts remain verifiable. | Approve scope of any future independent run. |
| Generalization | NO-GO. The saved 15-host observations come from a narrow development regime. | Define target population and verify independent episode, regime, topology or size coverage appropriate to each claim. | Yes for generalization. | Specify in-scope target population and defensible breadth. |
| Comparative research | NO-GO to start Phase 10. Fixed-checkpoint baseline comparisons are descriptive. | Independent evaluation design and claim-specific criteria, fair comparator information and budgets, literature verification, replication. | Yes for either original RQ and for progression to an implementation or execution phase. | Approve method choice, comparison design, budget and defensive regimes. |

The development result “Arm B has lower pooled MAE than persistence on this
split” is contradicted by the saved scores. The broader population
hypothesis is insufficiently tested. The changed-subset advantage is a
different descriptive result. A future independent study can support a
negative result if its coverage, precision, and protocol justify it.
Failure to establish benefit by itself does not prove equivalence.

Source evidence: [Phase 9A matrix and provenance](PHASE9A_MODEL_VALIDITY_ASSESSMENT.md),
[Phase 8 audit](PHASE8_EVIDENCE_REVIEW.md),
[corrected report](../outputs/red_world_model/corrected_evaluations/corrected-evaluation-90ce1bf5b58d/corrected_evaluation_report.json).

## Standalone verification and observed results

The example uses two deterministic generic sensor episodes, one with a
scheduled switch and one steady. Forecasts follow a strict contract:
only same-episode t−1 observations for target t, with positive controls
allowed the predeclared generator schedule. Reconstruction uses the
current observation. Rows with a missing target or required input are
excluded. The example does not impute or forward-fill. This strict
eligibility contract is illustrative; it is not a proposed change to the
original evaluator.

| Check | Actual result | Analytic expectation and implication |
| --- | --- | --- |
| Forecast alignment | 24 eligible rows. Both a target shift and current-input forecast were rejected. | Two episode starts, one missing target and its next row excluded from 28 raw slots. Explicit metadata verifies the claimed alignment, while a real predictor's access also needs source auditing. |
| Current-input reconstruction | 27 observed targets, Brier 0. | Copying the observed target is an identity control. It measures no forecasting skill. |
| Known-schedule forecast | Brier 0 on the same 24 rows as persistence. | The synthetic generator schedule gives the switch time without borrowing future observations. |
| Persistence and rare change | Scalar Brier 1/24 = .0416667, episode macro Brier .125, changed Brier 1 on 1 row, unchanged Brier 0 on 23 rows. | Short episode .25 over 4 rows and long episode 0 over 20 rows. Scalar weighting and equal episode weighting answer different questions. The pooled score conceals the missed change. |
| Nominal field | Accuracy 2/3 under both text and arbitrary numeric IDs. | Exact-match accuracy is invariant to bijective relabeling of a nominal field. Binary probabilities use Brier. |
| Dependent rows | Exact mean sampling SD .176776695 versus .039528471 under a false IID-row assumption. Understatement factor 4.472136. | Enumerating eight independent fair Bernoulli blocks, each repeated 20 times, gives variance .25/8. Treating all 160 rows as independent gives .25/160. These SDs are design illustrations, without original-model intervals. |
| Independent fits versus inference | Expected within-fit draw variance .1875; between-fit variance of means .0625; total .25. At fitted prevalence .5, conditional draw variance .25. | Exact enumeration of 16 equiprobable four-record training sets. A Bernoulli output with fitted prevalence p has conditional variance p(1−p). More inference draws at one fit do not reduce variation across independent fits. |
| Partition overlap | Disjoint origin Brier .25. Renamed, overlapping origin Brier 0 and the split guard rejects it; record IDs alone are disjoint. | The lookup memorizes original labels. It predicts .5 for genuinely unseen origins. Provenance IDs supplement record IDs, and lack of overlap does not by itself guarantee representativeness. |

## Reproduction and verification

From the feature worktree, with Python 3.13.9 and the standard library:

```bash
python3 -B -m unittest -v evaluation_methodology.test_sequence_example
python3 -B -m evaluation_methodology.sequence_example
python3 -B -m evaluation_methodology.sequence_example | cmp - evaluation_methodology/phase9b_results.json
```

Seven tests passed, zero failures or skips, in 0.003 s. The generated
report matched the saved JSON byte-for-byte. Report SHA-256:
`8f4bc1e5a0c7d01a4fd3be708c5d584869bad8cd5dcaff1c40cdc68826f79209`.
No failures occurred. The negative controls passed by rejecting invalid
inputs. No original-model execution or held-out access occurred. The six
recorded Phase 6 input hashes and the three historical synthetic score
hashes matched. The untracked Phase 6 closure is byte-identical and remains
untracked.

[Code](../evaluation_methodology/sequence_example.py) ·
[Tests](../evaluation_methodology/test_sequence_example.py) ·
[Saved results](../evaluation_methodology/phase9b_results.json) ·
[Supervisor discussion brief](PHASE9B_SUPERVISOR_DECISIONS.md)
