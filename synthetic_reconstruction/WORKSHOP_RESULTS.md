# Phase 7C matched support results

## Reproduction

Run from the feature worktree with its NumPy and Matplotlib environment.

```bash
export OPENBLAS_NUM_THREADS=1
../../CyberWorld/CyberWorld-768Dnotzip/.venvs/modeling/bin/python -B -m unittest synthetic_reconstruction.test_benchmark synthetic_reconstruction.test_decomposition synthetic_reconstruction.test_workshop
../../CyberWorld/CyberWorld-768Dnotzip/.venvs/modeling/bin/python -B -m synthetic_reconstruction.workshop --smoke
../../CyberWorld/CyberWorld-768Dnotzip/.venvs/modeling/bin/python -B -m synthetic_reconstruction.workshop
MPLCONFIGDIR=/tmp/phase7c-matplotlib ../../CyberWorld/CyberWorld-768Dnotzip/.venvs/modeling/bin/python -B -m synthetic_reconstruction.workshop_figures outputs/synthetic_reconstruction/phase7c/full-415f738ffa1f outputs/synthetic_reconstruction/phase7c/full-415f738ffa1f/publication-reproduction
```

The full run scored 6,400 rows on 40 visibility/generator blocks in 136.31 s
wall and 131.09 CPU s. The smoke scored 64 rows in 4.55 s. Fourteen tests
passed. Exhaustive posterior checks over 65,536 states agreed within
6.12e-13. Maximum decomposition residual was 2.47e-19. The maximum
intact clean linear raw Brier was 3.98e-6, below the .01 gate. All 3,200
paired rows per arm had identical raw and interface oracle risks and
identical representation loss. All 40 blocks had zero shifted/evaluation
state overlap and nonzero same-support/evaluation overlap. Score archive
SHA-256 is
`4244a42b177f3b6bf35ac52e7f948dc3d7d04bbcbdbbf299ce711b2ef328168e`.
The Phase 7 and 7B archives and preexisting Phase 6 report were unchanged.

## Primary contrasts

All outcomes below use masked evaluation and excess above the appropriate
interface oracle. The adjusted percentile intervals use 20,000 paired
generator bootstrap resamples and target approximate 95% familywise
coverage across the three prespecified contrasts. Units are Brier × 1,000.

| Contrast | Mean | Adjusted interval | Generator SD | Practical conclusion |
| --- | ---: | ---: | ---: | --- |
| Raw nonlinear, shifted minus same | −0.001012 | [−0.007701, 0.005539] | 0.012567 | Small under ±1 margin |
| Emitted nonlinear, shifted minus same | −0.002140 | [−0.009766, 0.005647] | 0.014803 | Small under ±1 margin |
| Same-support emitted, linear minus nonlinear | 1.614498 | [1.600161, 1.629797] | 0.028482 | Meaningful nonlinear advantage |

The two support intervals include zero and lie entirely inside the
prespecified practical margin. This supports small effects for this
intervention and these readouts. It leaves sensitivity of other families
and other support shifts open. The family interval excludes zero and
lies above the margin. The nonlinear features improve masked emitted
Brier under this budget. The comparison changes feature family and
width together and does not attribute the gain to one of those features.
In the clean same-support emitted condition the descriptive ordering
reverses, with Brier .090137453 for linear and .090239005 for nonlinear.
That clean comparison is outside the primary interval family.

Marginal fit-seed SDs of the contrasts were 2.324e-6, 2.628e-6, and
8.727e-5 Brier respectively. The raw contrast has no stochastic draw.
Within-fit draw SDs ranged from 1.770e-6 to 4.087e-5 for the emitted
support contrast and from 6.038e-6 to 1.477e-4 for the emitted family
contrast. These fixed-seed summaries describe separate variability
sources. The confidence intervals resample 20 generator blocks only
and condition on the fitting and draw schedule. The approximate
bootstrap coverage depends on the generator means being representatively
sampled and independent across blocks. No row-level inference is used.

### Selected masked absolute risks

| Interface, family, support | Raw oracle | Information loss | Excess | Total |
| --- | ---: | ---: | ---: | ---: |
| Raw, nonlinear, same | .054164 | .000000 | .008580 | .062744 |
| Raw, nonlinear, shifted | .054164 | .000000 | .008579 | .062743 |
| Emitted, linear, same | .054164 | .075373 | .030777 | .160314 |
| Emitted, nonlinear, same | .054164 | .075373 | .029163 | .158699 |
| Emitted, nonlinear, shifted | .054164 | .075373 | .029161 | .158697 |

The same-support control leaves substantial readout excess. In the
primary masked emitted comparison it is .029163 for the nonlinear
family, even though the shift effect is negligible at the specified
margin. The evidence separates the measured support intervention
from this remaining gap. The oracle comparison cannot partition the
remaining gap into capacity, feature choice, regularization, and data
limitations. The result concerns the chosen parity change, with an
unchanged second parity, and does not retroactively attribute the
effects of Phase 7B's different support intervention.

## Publication assets

The full run directory contains `publication/paired_contrasts.pdf`,
`risk_components.pdf`, SVG versions, both LaTeX tables, and the
decomposition CSV. The forest plot shows generator contrasts as dots,
paired means as diamonds, and adjusted intervals as horizontal lines.
Shading marks the practical margin. The stacked plots show the raw
oracle, representation information loss, and readout excess on the
same Brier scale for clean and masked evaluation.

The workshop outline frames squared-loss projection as established
mathematics and the synthetic controls as an empirical contribution.
Related-work comparison, external validation decisions, venue scope,
and independent reproduction remain publication decisions. The
CyberWorld pilot is motivating preliminary evidence only.
