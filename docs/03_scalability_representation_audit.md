# Phase 3 — Scalability and Representation Audit

**Audit date:** 2026-11-15  
**Canonical document location:** this CyberWorld-768D checkout.  
**Scope:** Paper-linked artifact, this checkout's configurations/source, the earlier Phase 2 report, and the separately installed CyberWheel runtime checkout. Read-only; no setup, training, simulation, or artifact writes.

## Executive findings

- The paper evaluates a **Blue defender** on 15-host networks for its representation/sample-efficiency experiments and 15/25/50/100 for scalability. It does not evaluate a learning Red attacker.
- The source/configuration in this checkout supports all four host-count recipes, but only 15-host vector training is documented as smoke-tested. Scale recipes are not completed results.
- Vector and graph encoders consume the same defender-visible per-node values; graph adds GAT message passing over a topology edge list. Changing representation on one topology is distinct from changing topology/size.
- The architecture family accepts variable node counts, but transfer of a trained checkpoint across sizes is not established; graph edges, node order, and action dimensions are configuration-specific.
- The Phase 3 role audit found the required paired setup is feasible in CyberWheel in principle, but the current wrapper remains Blue-learning/Red-scripted. The role-reversal source review used the installed CyberWheel tree at `../../../CyberWorld/CyberWorld-768Dnotzip/cyberwheel`; this checkout itself vendors only the patch, not the simulator source.

## 1. Paper, artifact, and provenance

The paper [CyberWorld, arXiv:2609.31893v1](https://arxiv.org/abs/2609.31893) describes a Dreamer-style **defender** in CyberWheel. Its abstract and §§3–4/Appendix F report representation and scale experiments. The paper links the [anonymous CyberWorld artifact README](https://anonymous.4open.science/r/CyberWorld-768D/README.md); the README's high-level experiment description agrees with the paper.

This checkout contains the CyberWorld source and scripts, but no vendored CyberWheel source tree. Its `cyberwheel_patch/` describes the upstream changes; the separately installed runtime checkout used for the earlier inspection is under the sibling `CyberWorld/CyberWorld-768Dnotzip/` workspace folder. This checkout and the runtime tree both sit under the workspace's parent Git repository, whose remote is not the paper artifact. Therefore the source is paper-aligned, but the local files cannot be certified as a byte-for-byte authenticated copy of the public snapshot.

The earlier reports, which document the environment inspection and 15-host smoke, are in the sibling runtime checkout: [Phase 1 cluster audit](../../../CyberWorld/CyberWorld-768Dnotzip/docs/01_cluster_audit.md) and [Phase 2 architecture/smoke report](../../../CyberWorld/CyberWorld-768Dnotzip/docs/02_cyberworld_architecture.md). The smoke report records a 250-step 15-host vector test only; it explicitly says this was not evidence of learning or paper reproduction.

## 2. Paper claims, code support, and tests

| Item | Paper | This checkout | Actually verified by Phase 2 |
|---|---|---|---|
| Network sizes | 15 for RQ1/RQ2; 25/50/100 for RQ3 | 15-host `phase1.yaml` plus 25/50/100 entries in `scale.yaml`; network YAML names are used by the recipes | Only 15-host vector was exercised |
| Representation | Vector, graph/GAT, plus additional modality arms | `ez_vector`, `ez_graph`; graph needs per-network edges | The Phase 2 test did not verify graph training |
| Baselines | CyberWheel PPO and graph-encoder-matched GNN-PPO | Scripts/configs exist | Full baselines and scale sweeps were not reproduced by Phase 2 |
| Cross-size transfer | Results are per size; no 15→100 checkpoint transfer claim | Variable-node model components exist | Not tested |

The presence of recipes is not proof that those experiment jobs ran. The earlier smoke did not generate 25/50/100 training evidence.

## 3. Network size setup

The recipe sets host-count-specific network YAMLs, episode lengths, decoy capacities and reserved observation slots. The `scale.yaml` comments and run entries provide the configurations; `scale.sh` fixes total environment interaction budget at 52,500 steps and about 0.64 gradient updates per environment step. The 15-host reference uses 50-step episodes and 5 decoys; larger entries use longer episodes and scale decoy slots. See [phase1.yaml](../src/configs/runs/phase1.yaml#L25-L37), [scale.yaml](../src/configs/runs/scale.yaml#L1-L35), [25-host entries](../src/configs/runs/scale.yaml#L30-L47), [50-host entries](../src/configs/runs/scale.yaml#L116-L135), [100-host entries](../src/configs/runs/scale.yaml#L202-L221), and [scale.sh](../scripts/scale.sh#L21-L46).

| Physical hosts | Network YAML | Zones | Steps/episode | Decoy cap | Slots/zone | Observation nodes* |
|---:|---|---:|---:|---:|---:|---:|
| 15 | `15-host-network.yaml` | 3 | 50 | 5 | 5 | 30 |
| 25 | `25-host-network.yaml` | 3 | 85 | 8 | 8 | 49 |
| 50 | `50-host-network.yaml` | 5 | 170 | 17 | 17 | 135 |
| 100 | `100-host-network.yaml` | 7 | 335 | 33 | 33 | 331 |

\* Model nodes include physical hosts plus reserved decoy slots. The larger counts follow `hosts + zones × slots_per_zone`; the 15-host total is also recorded by the Phase 2 smoke report. These are not physical-host counts.

The network/topology itself changes with size. The graph builder uses same-zone adjacency plus configured interfaces. Graph metadata must be generated for the matching network and preserve the node ordering; see [CyberWheel adapter](../src/obs/adapters/cyberwheel.py#L101-L160), [edge exporter](../src/entrypoints/edges.py#L1-L55), and [model edge loader](../src/models/build.py#L72-L92). Thus a vector-vs-graph result at one fixed size is a representation comparison; a 15-vs-100 result is a scale/topology comparison.

The 100-host PPO config generator switches network compatibility from `small` to `medium` to fit the physical-host plus decoy observation bound. This is a baseline/environment constraint, not proof the job completed; see [scale.sh](../scripts/scale.sh#L198-L213).

## 4. Exact encoders and dimensions

Both paper numeric arms use the same per-node observation tensor, documented by the Phase 2 report as `[N,5]`: `present`, `is_decoy`, `isolated`, `alert_now`, `alert_ever`. These are **Blue-visible** inputs. The state head reconstructs four role bits per node. The fixed slots and hidden-annotation separation are documented in [cyberwheel.py](../src/obs/adapters/cyberwheel.py#L38-L62) and the [Phase 2 report](../../../CyberWorld/CyberWorld-768Dnotzip/docs/02_cyberworld_architecture.md#L65-L80).

- **Vector:** `NodeTokenEncoder` projects each node's fields through an MLP, adds a learned node-identity embedding and applies LayerNorm. `CrossModalFusion` uses self-attention and learned-query attention pooling to produce a fixed-width latent input. See [NodeTokenEncoder](../src/models/obs_encoders.py#L67-L98) and [CrossModalFusion](../src/models/obs_encoders.py#L274-L326).
- **Graph:** `GraphNodeEncoder` uses those same node features/identity embeddings, then residual message passing over a fixed `[2,E]` edge list. Defaults are two GAT layers and four heads; GraphSAGE is an implementation option, while the paper graph arm is GAT. It uses the same fusion/pooling pathway. See [GraphNodeEncoder](../src/models/obs_encoders.py#L100-L185), [encoder factory](../src/models/obs_encoders.py#L329-L351), and [model construction](../src/models/build.py#L95-L149).

For a controlled representation comparison, fix the network YAML, seeds, scenario, observation fields, interaction budget, model-training recipe, and policy contract; vary only whether message passing uses the corresponding adjacency.

## 5. Variable node inputs versus checkpoint transfer

The vector and graph encoders and state head support a runtime node count; their learned identity tables are bounded at 512, and attention pooling gives the RSSM a fixed-width input. These facts support **instantiating the same architecture family** at the four configured sizes.

They do not prove that one trained checkpoint transfers across those sizes. Graph `edge_index` is topology-specific; node IDs follow an adapter-specific ordering; and the action dimension can change with the environment. The paper's scale study is a per-size evaluation, not a 15-host-to-100-host checkpoint-transfer test. **Variable-node implementation support: yes. Cross-size trained-checkpoint generalization: unverified.**

## 6. Metrics and baselines in the paper

- Primary sample-efficiency measure: environment steps until trailing-10 episode return first exceeds the `deploy_then_stop` control; report mean ± standard deviation over seeds and identify non-crossing runs.
- World Model vector/graph and GNN-PPO use the same per-size interaction budget and three seeds. CyberWheel PPO uses a much longer budget at 15 hosts (up to 3.2M environment steps); the paper reports PPO through 50 hosts, not 100.
- Supplementary reporting includes learning curves, post-crossing/stability analysis, prediction/fidelity metrics, training/collection time per environment step and peak GPU memory.
- The paper's reward/control are **defender** metrics. They are not attacker success rate and cannot be carried over by sign inversion. An attacker study needs its own simulator-local task success metric, while keeping interaction budgets, seeds, held-out episodes and resource accounting comparable.

Experiment entry points in this checkout include [osc.sh](../scripts/osc.sh), [scale.sh](../scripts/scale.sh), [gnnppo.sh](../scripts/gnnppo.sh), [run_ppo.sh](../scripts/run_ppo.sh) and [final.sh](../scripts/final.sh). The paper/artifact README documents the [representation](../README.md#L49-L78), [baseline/scale](../README.md#L79-L102), and [reporting](../README.md#L103-L129) recipes. They are recipes, not completed-run evidence.

## 7. Current reproduction status and resource caveats

The earlier Phase 2 report confirms the CyberWheel and modeling environments were available in the sibling runtime checkout. The target checkout shown in the workspace contains the CyberWorld source but not the installed CyberWheel tree or Phase 2 result files. It also has no completed scale sweep in the workspace. Thus the original full scale experiment is possible in principle using the project scripts and approved runtime environment, but **not established/reproduced here**.

The public README gives an approximate 45 GB GPU memory requirement for graph at 100 hosts; the paper reports about 43 GB. The local scale script records an N=100 graph wiring smoke OOM with only about 26 GB free. Treat this as a high-memory requirement; use approved HPC allocations only. PPO uses CPU parallel environments and large jobs may be long. No experiment was launched for this audit.

## 8. Required role reversal — Phase 3 interface audit

The intended architecture is **learning Red attacker versus scripted active Blue defender**. The current wrapper in this checkout still forces Blue RL-enabled and Red scripted; see [env_factory.py](../src/sim/env_factory.py#L230-L310). The installed CyberWheel runtime source that was audited is in the sibling `CyberWorld/CyberWorld-768Dnotzip/cyberwheel` tree, not vendored here.

That runtime source exposes a red-side `RLARTAgent`/`RedObservation` interface and can accept per-role actions in one `CyberwheelRL.step()`. The step order is **Blue first, then Red**; it returns role-specific observations and reward components. See [CyberwheelRL](../../../CyberWorld/CyberWorld-768Dnotzip/cyberwheel/cyberwheel/cyberwheel_envs/cyberwheel_rl.py#L60-L150), [RLARTAgent](../../../CyberWorld/CyberWorld-768Dnotzip/cyberwheel/cyberwheel/red_agents/rl_red_agent.py#L25-L83), and [RedObservation](../../../CyberWorld/CyberWorld-768Dnotzip/cyberwheel/cyberwheel/observation/red_observation.py#L1-L72). This simulator adapter is not a trained World Model.

The target checkout has scripted Blue policies in [blue_policies.py](../src/sim/blue_policies.py#L24-L176). An active static control exists, but it does not react to attacker observations. A fixed reactive rule is feasible if the paired runner supplies Blue's **own** policy-visible observation and action mask. As Blue acts before Red, responses to Red behavior are one turn delayed. The `evaluation=True` simulator `info` includes privileged data, so it must be filtered from both policies. Do not feed the full environment, network, history, or evaluator metadata to either side.

The required future changes are to the role selection in [env_factory.py](../src/sim/env_factory.py#L230-L310), the joint observation/action protocol and collector in [env_server.py](../src/sim/env_server.py#L82-L227) and [driver.py](../src/online/driver.py#L103-L165), the Blue-specific transition contract in [sequences.py](../src/data/sequences.py#L122-L190) and [replay.py](../src/online/replay.py#L1-L60), and the observation adapter. The RSSM/replay/optimizer concepts may be reusable; Blue's current observation, action, reward and task heads are not automatically Red-compatible. **No source was changed and no attacker was implemented in Phase 3.**

## 9. Answers

1. **Are all four sizes supported?** Configured in source; only 15-host vector smoke is documented as verified.
2. **How configured?** Host-count-specific network YAML/run sweep, with size-scaled steps, decoy cap, reserved slots and per-network graph metadata; 52,500 total environment-step budget in the original recipe.
3. **Exact representations?** Vector: per-node five-field MLP + node ID + self-attention/attention pooling. Graph: same node tensor and IDs plus 2-layer, 4-head GAT on static per-network adjacency, then shared pooling/RSSM.
4. **Same architecture across sizes?** Same architecture family can be instantiated; a trained checkpoint transferring across sizes is unverified.
5. **Practical attacker path?** Keep CyberWheel; adapt the role-specific observation/action/reward bridge and maintain a fixed, active Blue script. First resolve observation/mask synchronization and information boundaries. Detailed implementation awaits approval.
6. **Can CyberWheel be retained?** Yes; it is the paper simulator and provides paired role interfaces.
7. **What first?** The Phase 4 design and approval gate, then a short, isolated paired-role Phase 5 smoke; not a long training run.

## References

- [CyberWorld paper](https://arxiv.org/abs/2609.31893)
- [Paper-linked artifact README](https://anonymous.4open.science/r/CyberWorld-768D/README.md)
- [Phase 1/2 reports from the sibling runtime checkout](../../../CyberWorld/CyberWorld-768Dnotzip/docs/)
