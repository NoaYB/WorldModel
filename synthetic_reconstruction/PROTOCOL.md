# Frozen synthetic reconstruction protocol v1

This CPU-only experiment uses NumPy and generated static records. It has no
dependencies on the surrounding project's observations or models.

## Design

Cross two source distributions, two input layouts, and two visibility regimes
for eight conditions. Source coordinates are independent Bernoulli draws.
Balanced probabilities are .5 everywhere. Imbalanced probabilities repeat
(.05, .20, .50, .80) four times. Clean inputs expose all bits. Masked inputs
hide each coordinate independently with probability .25 and fill hidden
coordinates with zero. Mixed inputs apply a normalized 16-point Sylvester
Hadamard matrix after filling. All raw inputs append the 16 visibility flags.

Targets are 16 source bits, four four-class labels formed by the first eight
bits in adjacent pairs (code 2a+b), and four signed Hadamard projections
of the centered source. Use exact source-conditional probabilities and
projection means as oracle predictions. Continuous targets use train-only
standard deviations as scales. Report a categorical target as masked if
either constituent bit is hidden, and a continuous target as masked if any
contributing bit is hidden. Continuous projections are dense.

Generator seeds are 1103, 2207, 3313. Independent NumPy SeedSequence streams,
keyed by generator seed, split index and bit/mask stream, produce 20,000
train, 5,000 validation and 10,000 sealed synthetic evaluation records per
condition. Shared random uniforms pair conditions within a seed. Unique
(split,index) identities are disjoint. Report duplicate source patterns,
duplicate source-plus-mask payloads and cross-split state overlap. Finite
state recurrence is expected under independent sampling. No source state
deduplication or compositional generalization claim applies.

## Representations and fitting

Score raw input, an exact inverse encoder, a four-bit drop encoder, an
eight-bit prefix latent with at most 256 deterministic codes in every
case, and a stochastic latent before and after emission. Encoder output
uses intact visible bits plus flags. Dropped bits and flags are zeroed.
The prefix latent uses the first eight zero-filled bits, omits flags, and zeroes
other coordinates. For stochastic representation, the pre-sampling latent
uses oracle bit probabilities followed by a symmetric .10 flip channel.
The emitted representation samples these probabilities independently with
flags retained. Compare the intact encoder as the deterministic reference.
The study uses deliberately constructed representations, rather than
end-to-end fitting of the encoder and latent.

Each interface supplies 32 features. Fit the same linear ridge probe and
the same 96-feature random-ReLU ridge probe (32 original plus 64 features)
on all training records. The 64 fitted-seed-specific random features use
Gaussian weights scaled by 1/sqrt(32) and Gaussian biases of scale .5.
An unpenalized intercept is included via train centering. Ridge strength is
.001 in mean squared loss units. Solve once per interface and family with
all binary, categorical one-hot, and continuous targets as joint RHS columns.
Use five fitting seeds (17, 29, 43, 59, 71), including a seeded training emission
for the stochastic interface. Each deterministic linear fit is identical
across fitting seeds by design. Score emitted-latent probes on three
independent draws (101, 202, 303), holding each trained probe fixed. Other
interfaces have one deterministic score. The fitted nonlinear emitted-latent
readout is the decoder, and its predictions are scored directly alongside
the linear readout. No refit, hyperparameter search, or checkpoint selection
uses validation or evaluation scores. The runner finishes all fits and
validation scoring for a condition and generator seed before scoring its
sealed partition. The configuration and fitting rules are fixed before any
sealed evaluation is generated.

Clip binary predictions to [0,1], threshold at .5, and floor categorical
scores at 1e-9 before normalization and log loss. Resolve ties by lowest
categorical index. Report macro Brier and balanced accuracy across supported
bits, per-bit positive/negative support and rates, exact recovery on complete
eligible vectors, per-group categorical log loss and macro recall over
supported classes, standardized continuous MAE/RMSE, and by-scope Brier minus
the raw-input oracle Brier on identical examples. Absent supports yield null.
Report analytic, validation, and sealed scores separately. Preserve all seed
rows and summarize generator, fit, and nested inference variation separately.

## Analytic expectations and acceptance

- Invertibility follows from H H^T = I. Clean reconstruction of bit and
  categorical targets is exact and continuous error is below 1e-6.
- Train-prevalence/means are intercept-only squared-error minimizers;
  class frequencies minimize empirical log loss.
- With independent bits and content-independent masks, visible bits are fixed
  and hidden bits retain their source probabilities. Bernoulli expected
  Brier is p(1-p). Class probabilities factor within pairs and expected
  continuous targets are projections of conditional bit means.
- Dropping four independent balanced bits gives .25 Brier on those bits
  and zero on unaltered bits. Macro Brier is .0625 for the clean drop control.
- For uniform clean input and deterministic whole-vector decoding, 256
  codes reconstruct at most 256 of 65,536 states exactly. A prefix code
  reconstructs eight bits exactly and gives .25 Brier on the other eight.
- XOR positives are opposite corners of a square. The midpoints of the
  positive and negative pairs coincide, so a linear threshold cannot
  separate them. The population accuracy ceiling is 3/4, achieved by OR.
  An explicit nonlinear XOR decoder recovers all four cases.
- The clean stochastic channel has expected per-bit Bayes Brier .09 and
  balanced accuracy .90 under the balanced source. The pre-sampling real
  probabilities preserve the clean bit identity. Apply learned targets
  (balanced accuracy >= .99 and Brier <= .01) only to intact clean
  interfaces, including the pre-sampling representation, and assess each
  full-run seed row. Corruption, deliberate loss, compression and noise have
  different ceilings and are evaluated against their appropriate controls.

Save all output to a fresh directory under outputs/synthetic_reconstruction.
