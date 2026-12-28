# RQ1 offline reporting for 15-host CyberWheel

## Intended RQ1 architecture

| Component | Role in RQ1 |
| --- | --- |
| Red GNN-PPO | Model-free adversarial baseline. A graph encoder and pooling layer produce an embedding from Red-visible graph observations. A masked categorical actor and scalar critic consume that embedding. PPO learns from on-policy simulator transitions and Red rewards. |
| Red World Model | Proposed model-based Red approach. The current prototype uses Red's native vector with explicit knownness, Red rewards, and a paired-role session. |
| Blue | Use the same scripted `ReactiveBlueDefender` implementation, configuration, and reset rules for both arms. |
| Environment | CyberWheel using `15-host-network.yaml`, with common scenario conditions, horizon, and interaction budgets. |

The intended GNN-PPO path is **Red observation → graph encoder → pooling → actor and critic**. The actor uses the Red legal-action mask during sampling and PPO updates. The critic estimates Red return. The GNN-PPO and vector World Model comparison is system-level. A representation-controlled comparison would require both arms to use the same representation. [Generic GNN-PPO network](../src/models/ppo_agent.py#L28) · [Red environment and scripted Blue](../src/red_world_model/environment.py#L22) · [Red vector](../src/red_world_model/data.py#L10)

## Existing code and missing components

| Existing component | Status for RQ1 |
| --- | --- |
| Legacy `gp_graph` | The CyberWheel driver learns Blue using Blue observations, action masks, and rewards. Its 15-host smoke used scripted Red `ServerDowntime`. [Configuration](../src/configs/experiment/gp_graph.yaml#L2) · [Environment responses](../src/sim/env_server.py#L189) · [Smoke metadata](../../../CyberWorld/CyberWorld-768Dnotzip/results/gp_smoke_n15/dreamer_gp_smoke_n15_p1_sd_perfect_random.json#L19) |
| Standalone synthetic GNN-PPO | Exercises the generic graph encoder, actor, critic, and PPO on two-class marker adjacency on a 15-node ring. Its observations, actions, and rewards are synthetic. [Synthetic implementation](../synthetic_gnnppo/README.md) |
| Red World Model bridge | Supplies Red observations, legal-action masks, rewards, and episode boundaries against scripted Blue. Its historical `task_success` is successful non-decoy server impact. [Bridge](../src/red_world_model/environment.py#L22) |

The intended CyberWheel Red GNN-PPO baseline is pending. The missing components are:

1. A Red observation-to-graph contract with explicit knownness and topology visibility rules. Define how the observation and legal-action mask preserve the study's common information contract.
2. A Red GNN-PPO training entry point, on-policy collector and update integration, and checkpoint configuration using the shared Red environment and scripted Blue. Define how collection and value estimation handle termination and truncation.
3. A common evaluator-side privilege-escalation endpoint for both arms, with first-event timing, window completeness, and no endpoint instrumentation exposed as policy input.
4. Paired training and evaluation evidence for both Red arms, with common rewards, budgets, and held-out scenarios and with checkpoint provenance for the offline report.

## Input contract

Run from the feature tree root. The standard-library CLI reads three JSON documents and writes a JSON report to stdout.

```sh
python -B -m evaluation_methodology.rq1_report study.json world_model.json gnn_ppo.json
python -B -m unittest evaluation_methodology.test_rq1_report
```

The study document declares the planned run pairs, scenarios, practical margin, minimum number of independent run pairs for inference, and bootstrap configuration. This example shows the structure with one synthetic pair. It yields descriptive results.

```json
{
  "schema_version": 1,
  "evidence_kind": "synthetic",
  "protocol": {
    "learner_role": "red",
    "network_hosts": 15,
    "horizon": 12,
    "training_steps": 100,
    "evaluation_manifest": "synthetic-panel-v1",
    "environment_revision": "synthetic-env",
    "network_digest": "synthetic-network",
    "defender_config_digest": "synthetic-defender",
    "endpoint_definition": "synthetic escalation event v1",
    "information_contract": "synthetic visibility and legality v1",
    "reward_contract": "synthetic reward v1",
    "budget_definition": "all training environment steps including prefill",
    "comparison_design": "system_level"
  },
  "pair_ids": ["pair-0"],
  "scenario_ids": ["scenario-0"],
  "practical_margin": 0.05,
  "minimum_pairs_for_interval": 8,
  "bootstrap_draws": 10000,
  "bootstrap_seed": 172
}
```

Each arm document contains `arm` (`world_model` or `gnn_ppo`), `evidence_kind`, a copy of the study's `protocol` object, a `representation` identifier, and a `runs` array. Each run has the following shape.

```json
{
  "pair_id": "pair-0",
  "run_id": "synthetic-wm-0",
  "training_seed": 0,
  "training_steps": 100,
  "code_revision": "synthetic-revision",
  "config_digest": "synthetic-config",
  "checkpoint_digest": "synthetic-checkpoint",
  "wall_seconds": 5.2,
  "peak_memory_bytes": 1024,
  "episodes": [
    {
      "scenario_id": "scenario-0",
      "observed_steps": 12,
      "first_escalation_step": 4,
      "window_complete": true
    }
  ]
}
```

For experimental inputs, freeze and version the actual manifest, seeds, configuration digests, checkpoint selection, and protocol before interpretation. Scenario IDs must resolve to the same conditions across arms and pairs. Set `window_complete` only when the trace supports ascertaining the endpoint over the eligible window, through the cap or a protocol-defined terminal outcome. A null step with a complete window is a known no-event episode. A null step with an incomplete window is unknown. A supplied event step is one-based and certifies the first eligible event, even if observation stopped after that event. Submit a planned episode with partial evidence as an explicit incomplete record. The CLI rejects missing or duplicate scenario and run-pair records, mismatched protocol and training-step counts, repeated within-arm training seeds and run IDs, and mismatched representation identifiers in a representation-controlled comparison.

Use one report per prespecified interaction budget, with checkpoint provenance for each budget, to study learning efficiency. Optional per-run time and peak memory are preserved for audit. Define their measurement boundary, hardware, and thread settings before comparing costs. The CLI checks declared consistency. Independent training and evaluation, equality of available information, and correctness of recorded events require upstream provenance review.

## Analysis and interpretation

The primary effect is the World Model minus GNN-PPO escalation-rate difference. Both arms use the same fixed scenario panel per pair. The report includes counts, known failure rates when outcomes are complete, missing-outcome bounds, and the median observed step among episodes with an event. The conditional median describes only those episodes. Missing-outcome bounds describe the range obtained by assigning unknown binary outcomes and have no sampling confidence level.

The seeded percentile bootstrap resamples independent run pairs and keeps each scenario panel intact. Its 95% interval targets training-run variability conditional on this fixed panel. Scenario-population and topology generalization require additional evidence. The input minimum is a reporting gate, and analysts should choose a sample size based on precision. Small numbers of pairs can yield unstable intervals. Degenerate pair differences and incomplete outcomes produce an inconclusive finding. The report can favor either arm, fall within the prespecified practical margin, or remain inconclusive. Input SHA-256 hashes and the study settings are embedded in the report. The JSON label `synthetic` identifies test evidence.

Synthetic tests exercise report generation and validate findings in both directions, practical similarity, inconclusive cases, incomplete outcomes, and incompatible inputs. No actual Red-versus-Red comparison can be calculated until both experimental inputs are supplied.
