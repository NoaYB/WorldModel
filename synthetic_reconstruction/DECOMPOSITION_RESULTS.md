# Phase 7B reconstruction error decomposition

## Mathematical interpretation

Let Y be the binary target vector, X the raw observation with its mask,
Z an interface, and f the fitted readout of Z. Condition on a fixed
evaluation distribution and on the fitted readout, with independent
evaluation examples. For stochastic interfaces, the channel uses random
draws independent of Y given X. Thus Y → X → Z is Markov. The conditional
means m_X = E[Y|X] and m_Z = E[Y|Z] obey E[m_X|Z] = m_Z.
Write R(h) = E[||Y-h||²/16]. Expanding each squared difference, the cross
term vanishes by conditional expectation:

- R(m_Z) − R(m_X) = E[||m_X−m_Z||²/16].
- R(f) − R(m_Z) = E[||f−m_Z||²/16].
- R(f) − R(m_X) is the sum of these two quantities.

The first term is irreducible information loss relative to the raw oracle.
The second is excess readout risk for the representation. This derivation
requires the correct evaluation-distribution conditional probabilities and
Brier scoring on common targets. It also requires that the readout use
only its stated interface at evaluation. For emitted samples the raw
and joint raw-plus-emitted oracles have equal population risk.

The paired empirical estimators subtract per-example squared losses before
aggregation. Their differences can be negative even though the population
terms are nonnegative. The archive supplies squared predictor distances as
companion estimates. These differ from paired differences due to finite
samples. For visibility strata that supply information hidden from the
interface, such as prefix zeros without flags, even population stratum
differences need not be nonnegative. The primary claims concern overall
risk. The numerical residual tests arithmetic, and enumeration tests the
conditional probabilities.

### Oracles and analytical expectations

Raw and intact encode the same evidence. Pre-sampling values and flags
recover that evidence as well. The drop-four oracle ignores the first
four observation values and flags. With balanced independent clean
targets, this costs 4/16 × .25 = .0625. A clean prefix loses half the bits,
giving .125. A masked prefix zero under a balanced prior has posterior
one-probability .25/(1+.25) = .20. Under the clean independent balanced
source, a visible emitted bit gives posterior .9 or .1 and risk .09.
Hidden emissions supply no conditional evidence about their target bit.

For the correlated track, the oracle multiplies the observed evidence
likelihoods by pair-state probabilities and normalizes over the four
states. For the disjoint track, each independent evidence distribution is
conditioned on the split's group parity. If q_i is the probability of
bit i before parity conditioning and s is +1 for even and −1 for odd,
the conditioned probability is q_i [1 − s product_(j≠i)(1−2q_j)] /
[1 + s product_j(1−2q_j)]. A known parity can resolve one remaining
uncertain bit. The oracle comparison uses evaluation parity, so readout
excess in this track can include distribution shift.

## Reproduction

Run from the feature worktree.

```bash
export OPENBLAS_NUM_THREADS=1
../../CyberWorld/CyberWorld-768Dnotzip/.venvs/modeling/bin/python -B -m unittest -v synthetic_reconstruction.test_benchmark synthetic_reconstruction.test_decomposition
../../CyberWorld/CyberWorld-768Dnotzip/.venvs/modeling/bin/python -B -m synthetic_reconstruction.decomposition --smoke
../../CyberWorld/CyberWorld-768Dnotzip/.venvs/modeling/bin/python -B -m synthetic_reconstruction.decomposition
```

The standalone implementation changes only Phase 7B files. The Phase 7
benchmark and artifacts remain unchanged. The CyberWorld data, models, and
environment were outside the experiment. The Phase 6 closure document
remains preserved.

## Verification and completed run

Eleven tests passed in 4.084 s, including the five Phase 7 tests. The smoke
scored 192 rows in 4.67 s. In 12 conditions, analytic posterior means matched
a sum over all 65,536 source states for three examples per split and six
interfaces. Maximum absolute discrepancy was 6.12e-13. The full run took
68.75 s wall and 67.99 CPU s, with one OpenBLAS thread. It scored 2,880
rows in 36 condition/generator cells. The run reproduced all 1,920 historical
sealed learned IID Brier scores within 1.41e-15. The Phase 7 archive SHA-256
was unchanged. The phase 7B score SHA-256 is
`b1ca4029d5a90658737c652dae47fb777cca44085e739e56bfc9972f02266873`.

Full output is in `outputs/synthetic_reconstruction/phase7b/full-3de3e3853bd3`.
It includes all condition, interface, family, seed, draw, and visibility
results, protocol and source hashes, and split manifests. The maximum paired
residual was 4.08e-18, and the raw-plus-emitted reference exactly reproduced
raw-oracle risk. Overall contrasts were nonnegative in all archived rows.
There were 28 negative visible-stratum and 86 negative masked-stratum excess
estimates at tolerance 1e-12, with minima −0.00018361 and −0.00057056.
The archive retains their signs.

## Nonlinear probe results

Balanced identity clean IID, averaging first over draws, then fitting seeds
and generators:

| Interface | Raw oracle | Interface oracle | Readout | Information loss | Readout excess |
| --- | ---: | ---: | ---: | ---: | ---: |
| Raw | 0 | 0 | .000025833 | 0 | .000025833 |
| Intact encoder | 0 | 0 | .000025833 | 0 | .000025833 |
| Four-bit drop | 0 | .062500000 | .062618367 | .062500000 | .000118367 |
| 256-code prefix | 0 | .125000000 | .125153480 | .125000000 | .000153480 |
| Pre-sampling | 0 | 0 | .000039675 | 0 | .000039675 |
| Emitted | 0 | .090053333 | .090239438 | .090053333 | .000186104 |

The clean IID degradation is dominated by representation loss. With
balanced IID masking, emitted readout Brier .158775185 comprises raw oracle
risk .062525521, loss .067583424, and excess .028666240. On hidden bits
alone, raw and emitted oracle Brier were both .25, while the readout was
.332419783. The readout failed to use the available visibility cue well.
This diagnostic does not isolate readout capacity from objective,
regularization, and finite training data.

| Track and visibility, emitted | Raw oracle | Interface oracle | Readout | Information loss | Readout excess |
| --- | ---: | ---: | ---: | ---: | ---: |
| IID balanced clean | .000000000 | .090053333 | .090239438 | .090053333 | .000186104 |
| IID balanced masked | .062525521 | .130108944 | .158775185 | .067583424 | .028666240 |
| IID imbalanced clean | .000000000 | .068916597 | .069046186 | .068916597 | .000129589 |
| IID imbalanced masked | .038720130 | .090408085 | .105696203 | .051687954 | .015288119 |
| Correlated clean | .000000000 | .072296402 | .072437728 | .072296402 | .000141326 |
| Correlated masked | .032608021 | .100989910 | .132890104 | .068381889 | .031900194 |
| State-disjoint clean | .000000000 | .088632416 | .090305758 | .088632416 | .001673341 |
| State-disjoint masked | .054138542 | .129553203 | .158833550 | .075414661 | .029280347 |

Correlated masking lowered the raw oracle from .062526 to .032608 because
a visible partner informs a missing bit. The nonlinear raw readout still
had excess .015259 with zero representation loss. The state-disjoint
track verified zero cross-split source-state overlap for all six cells.
Its masked raw excess was .008619 despite zero loss of the available
evidence. Train and evaluation have different parity support, so transfer
and readout effects cannot be distinguished by this contrast alone.

### Paired descriptive uncertainty

For balanced IID clean emission, loss by generator 1103/2207/3313 was
.08983167/.09042833/.08990000 (SD .00032655). Excess was
.00018464/.00017908/.00019459 (SD .00000786). Excess means by fitting seed
17/29/43/59/71 were .00016759/.00019314/.00017972/.00019926/.00019081.
Within-fit draw SD ranges were .00024761–.00048531 for loss and
.00000081–.00002486 for excess. For masked emission, generator SD was
.00047866 for loss and .00026457 for excess. The archive contains the
corresponding generator estimates, ranges, fit means and draw SDs for
every condition. Three generator replicates provide descriptive
variability with limited precision. The 2,880 score rows reuse cases and
fits and are not independent replicates.

## Limits and next research decisions

These results demonstrate component decomposition on specified synthetic
sources with known channels. Squared Brier gives the displayed orthogonal
decomposition. Other endpoints need their own decision-theoretic
reference. Comparing a readout with a known conditional oracle identifies
excess prediction risk, which can include limited feature capacity,
regularization, finite training data, and support shift. Comparisons with
matching parity support and controlled readout refits would test these
separately. More generator replicates would support a stronger uncertainty
analysis. The experiment does not establish a cause in the Phase 6
checkpoint pipeline.
