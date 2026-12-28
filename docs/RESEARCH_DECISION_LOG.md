# Research decision and unresolved-question log

Status as of 2026-11-24, at the Phase 9A review gate. Pending decisions
below are proposals for supervisor review. Approval is recorded only when
supported by a historical source.

## Recorded decisions

| Record | Decision and basis |
| --- | --- |
| Phase 5 prototype | The historical scope approved the fixed decoy-based Blue rule and a bounded 15-host prototype. Current extensions for firewalls and IDS are open. [Progress](PHASE5_PROGRESS.md) |
| Phase 6 metric repair | Exact-once validation, matched eligible evaluation rows, explicit raw/rounded metrics, and knownness scopes. Historical results remain traceable. [Methodology](EVALUATION_METHODOLOGY.md) |
| Phase 6 interpretation | Use the two saved inference seeds as sensitivity checks. The 200-update A/B comparison represents one matched training seed. |
| Phase 7–7C preservation | Preserve completed synthetic methods/results. Their mathematical conditions and effect sizes belong to their defined populations. |
| Phase 8 boundary | Review existing sources and integrity, document the proposed validity gate, and stop for review. [Evidence inventory](PHASE8_EVIDENCE_REVIEW.md) |
| Phase 9A validity | Bounded technical integration is supported; predictive evidence is preliminary, comparative evidence is descriptive, and independent confirmation is absent. [Validity assessment](PHASE9A_MODEL_VALIDITY_ASSESSMENT.md) |

## Unresolved questions and required decisions

| Priority | Question | Why unresolved | Decision for review |
| --- | --- | --- | --- |
| Phase 9 gate | Which validity claims are necessary before comparative research? | Pooled mixed-field MAE aggregates 96.87% unchanged targets and hides field-specific behavior. | Choose field-appropriate primary endpoints, target coverage thresholds, and practical effects. |
| Phase 9 gate | What causes posterior reconstruction error? | Limited posterior gain and elevated stable scanned error traverse encoder, latent, and head. The true conditional law is unknown. | Decide whether a frozen, passive recoverability diagnostic is justified, what interfaces are available, and what bounded claims probes can support. |
| Phase 9 gate | How should an independent evaluation be established? | Historical collections share 29 of 30 episode seeds, and saved audit reports development exposure across partitions. | Freeze provenance, split/grouping policy, independence criteria, access protocol, and approval for any future independent data. |
| Phase 9 gate | What inference and fitting variability matters? | Two inference draws reuse the same weights and the historical A/B comparison used one training seed. | Specify paired episode analysis and independent fit replication requirements before new work. |
| Phase 9 gate | What evidence supports prediction, uncertainty and robustness? | One-step saved metrics, no true terminations, narrow topology and class support. | Determine support requirements and separate reconstruction, forecast, calibration, continuation, and generalization claims. |
| Phase 10 | Is PPO the intended comparator, and what is a fair budget? | No matched model-free evidence is present. | Verify original primary literature, baseline availability, tuning policy, and common interaction/compute/evaluation budgets. |
| Phases 11–12 | Which topology, size, representation, and defensive regimes are in scope? | Only the 15-host Red vector prototype is documented as integrated. | Agree on sequencing, controlled capacity and data matching, and whether firewall/IDS work is required before comparison. |
| Phases 13–15 | What replication, novelty and evidence threshold justifies a research conclusion or submission? | Synthetic checks and one offline development comparison leave both original RQs unanswered. | Agree on preregistered comparisons, independent replicates, uncertainty and literature review before final claims. |

## Threats to validity and reproducibility

- **Internal validity.** Different objective, selection, and reporting losses
  answer different questions. One matched seed and prior/posterior timing
  comparisons cannot isolate the component causing errors.
- **Construct validity.** Numeric class IDs distort the interpretation of
  pooled MAE. Split occupancy changes the knownness denominator. Stratified
  errors depend on target class and availability.
- **External validity.** Few episodes, reuse across collections, no true
  terminations, and sparse event labels constrain generalization.
- **Statistical validity.** Scalar entries and repeated inference draws are
  dependent. Distinguish episode and training-level units, run-level seeds,
  and practical effect sizes.
- **Provenance.** Historical logs record different test suites and corrected
  run HEADs. Keep input hashes, exact commands, run revision, masks, and
  saved report identities together. Retain restricted historical evidence
  with its caveats.
- **Novelty and interpretation.** Conditional squared-loss decomposition
  is established theory. The contribution of synthetic controls depends
  on comparison with prior work. Higher synthetic probe quality supplies
  no direct estimate of original-model information loss.

## Next review

Review the completed Phase 9A assessment. Agree on primary endpoints,
coverage thresholds, group-aware independence and access policy, and
replication requirements before approving any further Phase 9 scope.
Phase 9A used saved evidence only. The remainder of Phase 9 is pending.
