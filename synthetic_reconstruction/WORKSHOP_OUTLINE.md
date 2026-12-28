# Workshop manuscript outline

**Working title**
Separating information loss from readout error in controlled reconstruction benchmarks

## Abstract

Reconstruction scores can bundle uncertainty already present in the input,
information discarded by an interface, and a readout's failure to use
available evidence. We use exact conditional Brier references to measure
these components on 16-bit synthetic sources. Controlled information loss,
noise, masking, source dependence, and a matched parity-support
intervention test the interpretation of probe results. The study produces
a reproducible validation of the diagnostic in these settings. Across 20
paired generator replicates, neither chosen parity-support contrast reached
the .001 practical margin, while the masked emitted nonlinear readout
improved excess Brier by .001614 (adjusted interval [.001600, .001630]). The
CyberWorld pilot motivates the question and supplies no component-level
validation.

## Introduction and motivation

Introduce the distinction between input uncertainty, representation loss,
and excess risk for a given readout. Use one paragraph of preliminary
CyberWorld motivation. On five validation episodes and 11,483 known target
values, Arm B prior, matched posterior, and persistence pooled MAE were
.165442, .162588, and .010102 at one inference seed. The posterior's access
to the observation yielded limited pooled improvement. Those figures are
mixed-field scalar MAE with only 64 changed values, and the synthetic
estimand is binary Brier. This motivates a controlled diagnostic question.

## Research questions

1. Do conditional oracles recover the error signatures of deliberately
   degraded interfaces?
2. How much of the excess under masking persists after accounting for
   the information exposed by the readout's interface?
3. Under a fixed evaluation distribution and identical fitting data budget,
   how much does one parity-support change affect excess risk for the
   specified readout families?

## Related work and verification agenda

- Proper scoring and quadratic regret. Establish terminology with
  [Gneiting and Raftery (2007)](https://doi.org/10.1198/016214506000001437).
- Conditional decompositions of proper scores. Compare estimands,
  information sets and terms with
  [Allen, Ferro, and Kwasniok (2023)](https://doi.org/10.1002/qj.4478).
  Review the linked erratum before submission.
- Representation probes and control tasks. Compare the contribution of
  readout families and probe controls with
  [Alain and Bengio (2016)](https://arxiv.org/abs/1610.01644) and
  [Hewitt and Liang (2019)](https://arxiv.org/abs/1909.03368).
- Remaining literature verification. Search analytic bottleneck
  benchmarks, missing-data reconstruction with known posterior, paired
  generator-resampled inference, parity under support shift, and
  world-model evaluation. Verify the original CyberWorld and CyberWheel
  citations before including the motivation and audit their relevance to
  the manuscript's scope.

## Mathematical foundations

State the established conditional expectation projection identity under
squared loss. Define the raw and interface sigma fields, the Markov
condition for a randomized interface, and the fitted readout. Distinguish
population risks, paired empirical estimates, and visibility strata when
flags are absent. Cite scoring-rule work and present the proof as background.

## Experimental methodology and synthetic benchmark

- Phase 7 verifies exact inverse, independent-mask oracle, known bit loss,
  256-code cardinality, XOR discrimination, and positive controls.
- Phase 7B computes representation-conditional oracles and reports separate
  IID, correlated, and state-disjoint tracks.
- Phase 7C fixes test parity at odd/odd and pairs training examples across
  odd/odd versus even/odd, with identical masks, emission uniforms, sample
  counts, and per-family fitting rules. Neither family uses tuning on
  evaluation. Report the different feature widths. Describe the three
  prespecified primary contrasts and paired generator bootstrap with
  multiplicity adjustment.

## Results

Present the analytic control limits and the Phase 7B clean versus masked
decomposition. Use the Phase 7C primary table and forest plot for effect
sizes, intervals, and the practical margin. Use the component plot to show
on the original Brier scale where the readout still has avoidable error.
Separate observations about transfer from observations about readout
families. Treat the only externally motivated example as preliminary.

## Limitations

The inputs are static, low-dimensional binary sources. Phase 7C changes
a single parity constraint while holding the evaluation law fixed.
Fixed feature maps and ridge fitting may not exploit high-order parity.
Equal data and fitting rules do not imply equal model capacity or FLOPs.
Bootstrap coverage is approximate at 20 generator blocks and conditions
on the specified seed schedule and synthetic distributions. An analytic
oracle is unavailable for the original checkpoint. The synthetic results
cannot identify where the original model loses information.

## Reproducibility

Release a minimal standalone package, frozen protocols, test commands,
seed schedules, hashes, environment versions, and score and figure
regeneration instructions. Explain paired streams, split IDs, and
observable state overlaps. Include the score archive and vector figures.

## Conclusion

Summarize the contribution as a controlled empirical validation of an
oracle-based diagnostic. Restrict conclusions to the studied distributions,
interfaces, and readout families. Identify the need for defensible
references before interpreting a real learned representation.

## Contribution assessment and publication blockers

| Claim | Status |
| --- | --- |
| Conditional-mean optimality and squared-loss projection | Established mathematics. Cite the literature. |
| A reproducible control suite that reports both information loss and readout excess across visibility and support shifts | Supported empirical and engineering contribution. Novelty relative to prior benchmarks requires the literature comparison. |
| Evidence about the specified parity intervention and readout families | Supported within this design. Report effect direction and magnitude with intervals. |
| Attribution of the historical World Model failure or evidence of downstream policy improvement | Requires a different study and much stronger evidence. |

Before submission, compare the protocol against the closest conditional
proper-score and synthetic probe studies, verify primary world-model
citations, choose a workshop and check its requirements, and reproduce
the release bundle on a fresh environment. Decide whether to scope the
manuscript as a synthetic methods paper or add a separately authorized
external validation. The latter needs a defensible reference distribution
or clear partial-identification bounds.
