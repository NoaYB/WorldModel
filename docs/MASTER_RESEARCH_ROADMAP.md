# CyberWorld M.Sc. research roadmap

Research at Ben-Gurion University under Prof. Asaf Shabtai. The project
uses CyberWorld's Dreamer-style architectural principles in CyberWheel.
The reference setting learns Blue against scripted Red. This thesis
studies learning Red against scripted Blue. The prototype uses the fixed
decoy policy `new-alert-decoy-v1`. Firewall and IDS extensions remain
future requirements.

## Original questions

1. **Model-based versus model-free RL.** Compare sample efficiency,
   computational cost, generalization, scalability and stability under
   comparable evaluation. PPO is a proposed comparator. Verify the
   original literature and obtain supervisor agreement before selecting it.
2. **Vector versus graph representations.** Test representation effects
   under matched data, topology, capacity and compute budgets. Separate
   these from the 15/25/50/100-host scaling objective.

The historical architecture audit reports Blue-side recipes and planned
comparisons. The bounded Red prototype has verified 15-host integration.
Schema capacity and configuration recipes provide no larger-scale Red
results. [Earlier audit](03_scalability_representation_audit.md) ·
[Adaptation design](04_attacker_adaptation_design.md)

## Completed milestones

| Phase | Verified scope |
| --- | --- |
| 1–4 | Environment and architecture review, bounded infrastructure work, and adaptation design. Earlier records describe configuration and source assumptions. |
| 5 | Bounded 15-host integration, 60 environment steps, three World Model updates and three Actor-Critic updates. [Progress record](PHASE5_PROGRESS.md) |
| 6 | Offline development evidence, exact-once validation, a single matched prior-loss training seed, and corrected matched metrics. Validation Arm B prior/posterior/persistence MAE .165442/.162588/.010102. [Evidence review](PHASE8_EVIDENCE_REVIEW.md) |
| 7–7C | Standalone synthetic benchmark, analytical conditional oracles, and matched support/readout comparisons with 20 generators. Six analytic controls and 360 intact learned rows passed in Phase 7. Established synthetic behavior and a reproducible diagnostic. [Benchmark](../synthetic_reconstruction/RESULTS.md) · [Decomposition](../synthetic_reconstruction/DECOMPOSITION_RESULTS.md) · [Matched study](../synthetic_reconstruction/WORKSHOP_RESULTS.md) |
| 8 | Evidence inventory, historical integrity checks, decision register, and a proposal for review. The review gate is reached. [Exit assessment](PHASE8_EVIDENCE_REVIEW.md#phase-8-exit-assessment) |
| 9A | Scientific validity assessment and evaluation independence audit complete. Model validity and further scope are pending review. [Validity assessment](PHASE9A_MODEL_VALIDITY_ASSESSMENT.md) |
| 9B | Claim-specific validity gate and standalone sequence methodology checks complete. See the supervisor decision brief. [Gate](PHASE9B_VALIDITY_GATE.md) |

## Phase gates

| Phase | Status at Phase 9B review gate | Deliverable and dependency |
| --- | --- | --- |
| 7 | Completed | Preserve the independent synthetic artifacts, code, figures, and outline. |
| 8 | Completed | Review the evidence inventory and open decisions with the supervisor. |
| 9 | 9A and 9B completed; independent evaluation pending | Conditional GO for supervisor protocol review. Confirmatory claims and entry into Phase 10 remain NO-GO. |
| 10 | Pending | Address RQ1 after the validity gate, literature verification, baseline choice, and comparator/budget agreement. |
| 11 | Pending | Review feasibility by size after comparable 15-host results. Pin topology, representation, and data exposure before attributing differences to size. |
| 12 | Pending | Address RQ2 with matched vector/graph comparisons. Use the Phase 11 setup to control scale and agree on capacity and compute matching. |
| 13 | Pending | Plan statistics before the comparative studies, then conduct final cross-study analysis after eligible results exist. Use independent fit replicates, episode-level quantities, and planned multiplicity handling. |
| 14 | Pending | Answer each original RQ from validated results, including negative outcomes. Require scoped generalization and independent novelty review. |
| 15 | Pending | Consider publication after Phase 14 evidence and supervisor review. Preserve the existing synthetic outline as an artifact. |

The roadmap remains aligned with RQ1 and RQ2. The bounded synthetic work
informs methodology. The comparative research questions require their own
evidence. Phase 9B closes at the supervisor review gate. Phase 9 remains open.
