# Phase 7 synthetic reconstruction results

## Reproduction

Run from the feature worktree. The Python environment provides NumPy 2.4.4.
The benchmark imports NumPy and the standard library only.

```bash
OPENBLAS_NUM_THREADS=1 ../../CyberWorld/CyberWorld-768Dnotzip/.venvs/modeling/bin/python -B -m unittest -v synthetic_reconstruction.test_benchmark
OPENBLAS_NUM_THREADS=1 ../../CyberWorld/CyberWorld-768Dnotzip/.venvs/modeling/bin/python -B -m synthetic_reconstruction.benchmark --smoke
OPENBLAS_NUM_THREADS=1 ../../CyberWorld/CyberWorld-768Dnotzip/.venvs/modeling/bin/python -B -m synthetic_reconstruction.benchmark
```

The archived protocol was fixed before sealed scores were produced. The
report records protocol and benchmark source SHA-256, Git HEAD at execution,
data identities and payload hashes, software versions, and a digest for
the full seed-level JSONL. The code and protocol hashes fingerprint the
uncommitted sources used during the run. Five unit tests passed, with zero
failures or skips. Two smoke runs produced identical scores across 288
rows. The final smoke used the same code and protocol as the full run.

## Interpretation limits

The probes fit a closed-form regression on fixed, deliberately constructed
representations. This checks whether controlled representation failures leave
the expected signatures. It does not estimate failure mechanisms in a learned
recurrent encoder or a previously trained checkpoint. The stochastic
comparison uses a known flip mechanism, and the head-capacity claim uses the
explicit XOR control. The random-ReLU probe is a capacity comparison without
task-specific tuning. The positive control thresholds apply to bits, while
categorical loss and continuous errors have separate scales. Correlated
sources, alternative missingness mechanisms, and disjoint source-state
generalization remain outside this run.

Macro Brier against the raw-input oracle quantifies total lost recoverability.
For a deliberately lossy representation, excess relative to that raw-input
oracle combines the information lost by design and the remaining readout gap.
Rich probes and controlled interventions are needed to distinguish these terms.
The conditional mean is the continuous squared-error oracle; its MAE is
descriptive. This study did not estimate confidence intervals for component
localization, invoke the separate Phase 6 proposal for such intervals, or
draw conclusions about a project checkpoint.

The Phase 6 closure document stayed byte-identical and retained its
preexisting untracked status. No project datasets, models, checkpoints,
policies, or simulator were used.

## Full execution

The full run completed all 24 condition/generator cells with 3,936 score
rows, 1,968 each on validation and sealed synthetic evaluation. Runtime
was 89.28 s wall and 88.27 CPU s with one
OpenBLAS thread. The output directory uses about 7.3 MiB and is
`outputs/synthetic_reconstruction/full-620c5845b92c`. All 360 sealed positive-control rows passed both thresholds.
The full score SHA-256 is `60225312a8a18f2e412b5ea0ee0f75eb538ad443c52031c9de012cc4ac9fff60`.

| Analytic verification | Observed |
| --- | ---: |
| Clean inverse exact bit vectors | 100% |
| Target reconstruction / prevalence max error | 0 / 0 |
| Masked hidden and visible bit-probability max errors | 0 / 0 |
| Masked conditional target max error versus enumerated completions | 2.22e-16 |
| Macro Brier after four balanced bits dropped | 0.062500 |
| Prefix latent codes / full-vector exact rate | 256 / 0.00390625 |
| XOR linear OR reference / nonlinear XOR reference | 0.75 / 1.00 |

### Sealed macro binary Brier by condition

Cells average generator seeds, fitting seeds, and inference draws where
applicable. Probe columns use the nonlinear random-ReLU ridge family.

| Condition | Raw oracle | Prevalence | Raw | Encoder | Drop four | Prefix | Pre-sampling | Decoder |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| balanced_identity_clean | 0.000000 | 0.250009 | 0.000026 | 0.000026 | 0.062618 | 0.125153 | 0.000040 | 0.090239 |
| balanced_identity_masked | 0.062526 | 0.250009 | 0.062743 | 0.062743 | 0.109610 | 0.175326 | 0.062738 | 0.158775 |
| balanced_mixed_clean | 0.000000 | 0.250009 | 0.000026 | 0.000026 | 0.062618 | 0.125153 | 0.000040 | 0.090239 |
| balanced_mixed_masked | 0.062526 | 0.250009 | 0.062752 | 0.062743 | 0.109610 | 0.175326 | 0.062738 | 0.158775 |
| imbalanced_identity_clean | 0.000000 | 0.154406 | 0.000026 | 0.000026 | 0.038363 | 0.077543 | 0.000040 | 0.069046 |
| imbalanced_identity_masked | 0.038720 | 0.154406 | 0.038867 | 0.038867 | 0.067519 | 0.109952 | 0.038870 | 0.105696 |
| imbalanced_mixed_clean | 0.000000 | 0.154406 | 0.000023 | 0.000026 | 0.038363 | 0.077543 | 0.000040 | 0.069046 |
| imbalanced_mixed_masked | 0.038720 | 0.154406 | 0.038875 | 0.038867 | 0.067519 | 0.109952 | 0.038870 | 0.105696 |

The balanced identity/clean nonlinear prefix probe recovered whole vectors
at rate 0.003827. The emitted decoder achieved Brier 0.090239 and balanced
accuracy 0.899930, near the .09 and .90 Bayes predictions. The imbalanced
identity/clean prefix exact rate was 0.090787. The uniform source cardinality
bound does not transfer to a distribution concentrated on particular states.

On balanced identity/masked examples, oracle visible/hidden Brier was
0 / 0.250000. Raw probes scored 0.000163 / 0.250381 and the emitted decoder
0.100860 / 0.332420. Raw overall excess Brier was 0.000217. The raw probe
was close to the binary oracle yet had categorical log loss 0.635980
versus oracle 0.347313. The decoder's log loss was 1.565007. Raw and decoder
macro categorical recall were 0.764562 and 0.639213. Their standardized
continuous MAE/RMSE were 0.393264/0.500263 and 0.634494/0.795977.

### Seed variation and support

For balanced identity/clean, emitted decoder Brier by generator seed
1103, 2207, and 3313 was 0.09001630, 0.09060742, and 0.09009459. By
fitting seed 17, 29, 43, 59, and 71 it was 0.09022093, 0.09024647,
0.09023305, 0.09025260, and 0.09024414. Within-fit sample standard
deviations across the three stochastic draws ranged from 0.000240 to
0.000495. The archived summary gives corresponding marginal and nested
statistics for every condition, interface and family, with each individual
seed result in the score archive.

At generator seed 1103, balanced train/validation/evaluation source-state
counts were 17,309/4,819/9,284. Train and sealed evaluation shared 2,428
different patterns. Under imbalance those counts were 4,404/1,974/2,973
and 2,003 train/evaluation common patterns. Under masking, repeated
source-plus-mask rows ranged from 0 to 1 across the balanced splits for
that seed and were 189/10/47 for their imbalanced counterparts. Record IDs
were disjoint by construction. Recurrence is expected under IID sampling
from a finite, especially nonuniform, distribution.
