# Phase 7C prespecified synthetic controls

The evaluation distribution is uniform on 16-bit vectors with odd parity in
each eight-bit block. Both training arms share the same first seven bits of
each block and the same masks. The same-support arm uses odd/odd parity.
The shifted arm uses even/odd, changing just one parity constraint. Test
examples, masks, and emission uniforms are identical across arms and
independent of training streams. Same-support samples can repeat source
states across splits. Shifted training states are disjoint from evaluation.
This design estimates the effect of changing the specified training support
with the evaluation law fixed.

Use 20 independent generator streams keyed by seeds 71001 through 71020,
20,000 train and 10,000 evaluation examples per generator and arm, clean and
independently .25-masked visibility, and the six Phase 7B interfaces.
Retain Phase 7's five fit seeds, three emitted draw seeds, 32-feature
linear and 96-feature random-ReLU ridge, ridge strength .001, and one
closed-form solve per fitted cell. Fit on train only. No selection uses
evaluation scores. Compare fixed families at equal sample budget and
regularization, with unequal feature counts by design. Use Phase 7B's
parity-aware oracle for the common evaluation distribution. Interface
oracles and information loss must be identical across training arms.

Three primary contrasts all use masked evaluation and overall macro binary
Brier excess above the interface oracle:

1. Raw nonlinear readout, shifted minus same-support.
2. Emitted nonlinear readout, shifted minus same-support.
3. Same-support emitted readout, linear minus nonlinear.

Pair cases, generation, readout seeds, and emitted draws. Average draws
within fit, then fits within each generator. Use 20,000 paired generator
bootstrap resamples, with replacement and seed 72031. Report Bonferroni
adjusted percentile intervals with quantiles .05/6 and 1-.05/6, targeting
95% familywise coverage approximately. The procedure assumes independent,
identically generated replicate blocks and a representative empirical
distribution of their paired means. Report generator SD separately from
descriptive SD of marginal fit-seed means and within-fit draw SDs. The
latter use fixed seeds and do not expand the primary sample size. Other
contrasts and interval-free decompositions are descriptive.

Declare a directional difference when the interval excludes zero.
Require the entire interval beyond ±.001 for a practically meaningful
direction. Label an interval wholly inside ±.001 as compatible only with
small effects under this margin. Otherwise leave practical significance
unresolved. The .001 margin is a synthetic design choice. It does not
transfer to the World Model.

Before full execution, require Phase 7B analytic enumeration checks,
the new tests, and a successful smoke run. In every run require paired
oracle identity, expected parity support and a decomposition residual
below 1e-12. Intact clean raw linear probes in both arms must achieve
macro Brier below .01 on each generator. Report all outcomes regardless
of whether differences meet the statistical or practical criteria.
