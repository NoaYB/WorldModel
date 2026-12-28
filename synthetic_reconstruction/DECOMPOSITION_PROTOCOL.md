# Phase 7B frozen protocol

Primary endpoint is macro binary Brier. Phase 7 code and artifacts remain
unchanged. Rerun the existing eight IID conditions with the Phase 7 generator,
interfaces, probes, seeds, and 20,000 / 5,000 / 10,000 split sizes. Fit on train
only and score the sealed synthetic split only. Validate implementation with
analytic checks and a smoke run first. Full execution uses one OpenBLAS thread.

Two additional tracks each use balanced identity inputs, clean and .25
independent masking, and the same split sizes and seed schedule:

- Correlated source: adjacent pairs are independent of other pairs. Each pair
  assigns (.45, .05, .05, .45) to (00, 01, 10, 11). This preserves balanced
  marginals and gives within-pair correlation .8. Generate the first bit
  uniformly and XOR it with an independent Bernoulli(.10) toggle.
- State-disjoint transfer: two independent eight-bit groups have conditioned
  parity. Train fixes the first group to even and leaves the second free.
  Validation uses (odd, even) and evaluation uses (odd, odd). Each split is
  uniform over its support, with disjoint supports by construction. Use an
  XOR-computed final bit for each conditioned group. The oracle knows the
  distribution of the scored split. Readout excess therefore includes
  transfer error. This is a prespecified support shift, with no implication
  of arbitrary unseen-state generalization.

For all tracks retain the original representation transformations. In the
emitted channel the hidden coordinate's emission uses the Phase 7 marginal
fill probability and is independent of the hidden source bit. Visible
coordinates independently flip at .10. The prefix omits visibility flags,
so observed zeros can be actual zeros or masked ones. In masked conditions
a prefix zero has likelihood 1 given a zero bit and .25 given a one bit.
Drop-four preserves only flags and observations for retained coordinates.
Pre-sampling probabilities with flags recover the visible evidence exactly.
Correlated oracles sum the four possibilities per pair. State-disjoint
oracles condition the independent evidence likelihood on each known parity.

For a fixed condition and interface, report the raw-input oracle risk,
interface oracle risk, readout risk, oracle minus raw (information loss),
readout minus interface oracle (excess), and their telescoping residual.
Compute contrasts per example before averaging. For stochastic emission also
report the conditional reference for the visible-plus-emitted channel.
The raw-input and visible-plus-emitted conditional means coincide because
the emission is conditionally independent of the target given the raw input.
Population contrasts are nonnegative by conditional expectation. Retain
signed empirical values. The telescoping residual checks arithmetic only.

For uncertainty, pair on the same generated cases, emitted draw and fitted
readout. Average draws within fit, then fits within generator. Report the
three generator estimates, their sample SD, and min/max, plus fitting means
and within-checkpoint inference draw SDs separately. These are descriptive.
No standard errors built from rows, formal significance claims, or
generalization beyond the defined regimes. Shared generator streams pair
clean with masked variants and input layouts within a track.

Archive detailed seed-level metrics and dataset hashes in a new output
directory. Record code and protocol hashes and elapsed time.

Report overall and visibility strata. Population nonnegativity is asserted
for the overall risk. The oracle is optimal for a restricted stratum only
when the restriction is measurable at that interface. In particular,
prefix codes omit masks, so a stratum-specific oracle would use additional
information. The decomposition also reports squared distances between
predictors as nonnegative estimates of population contrasts. Signed paired
loss differences remain the primary estimates.
