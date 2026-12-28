# Standalone GNN-PPO integration benchmark

This benchmark classifies whether two markers on a synthetic 15-node ring are adjacent. An observation contains two binary marker channels. The action selects one of two classes, and a correct classification earns one point. Each episode ends after eight examples. Class labels and anchor positions are sampled afresh on each transition, so the task has no delayed action consequences. The benchmark imports the repository's generic model modules and uses no CyberWheel simulator or data.

## Original architecture and reuse

| Component | Original implementation | Standalone choice |
| --- | --- | --- |
| Topology and features | The CyberWheel adapter builds a fixed graph from within-zone adjacency and declared bridges, with reserved decoy slots. Its five channels are present, is_decoy, isolated, alert_now, and alert_ever. [Adapter features](../src/obs/adapters/cyberwheel.py#L63) and [topology](../src/obs/adapters/cyberwheel.py#L94) | New fixed 15-node ring with two marker channels. |
| Encoder | The generic graph encoder projects node features, adds learned node identities, and performs residual message passing. The original configuration selects GAT, width 512, two layers, and four heads per layer. The single-stream fusion block applies self-attention and learned query pooling. [Encoder](../src/models/obs_encoders.py#L100), [pooling and fusion](../src/models/obs_encoders.py#L254), and [configuration](../src/configs/experiment/gp_graph.yaml#L2) | Reuses the encoder and fusion directly through the unchanged agent, with width 16 and two heads. |
| Actor and critic | Separate generic MLPs built with the same linear, LayerNorm, and SiLU helper. The actor parameterizes a masked categorical distribution, and the critic emits one scalar per observation. The original server supplies the Blue action mask and Blue reward. [Agent](../src/models/ppo_agent.py#L28), [MLP](../src/models/actorcritic.py#L110), and [Blue server interface](../src/sim/env_server.py#L189) | Reuses both heads, sampling, log probabilities, and value evaluation unchanged. Both synthetic classes are valid during collection. |
| PPO | The on-policy driver computes GAE, a clipped policy surrogate, optional value clipping, entropy regularization, and gradient clipping. Its outer loop uses simulator IPC, action vocabularies, and a Blue return-based crossing metric. [Driver](../src/online/ppo_driver.py#L39) and [PPO update](../src/online/ppo_driver.py#L88) | Reuses the original GAE directly. A standalone update uses the same clipped-policy objective, plus an unclipped squared value loss, entropy bonus, and gradient clipping. It uses rollout-wide advantage normalization and avoids importing the environment-coupled driver. |
| Configuration and tests | Hydra `gp_graph.yaml` inherits `e30_graph.yaml`; PPO has its own schema. The inert suite covers configuration resolution, masking, hand-computed GAE, a conditional graph forward test, and PPO gradient-accumulation parity. [Graph arm](../src/configs/experiment/e30_graph.yaml#L6), [PPO schema](../src/config/schema.py#L380), and [original tests](../tests/test_gnnppo_inert.py#L23) | New typed CPU benchmark configuration and eight dedicated tests. |

## Tensor contract and run instructions

The ring edge list is int64 `[2, 15]`. The encoder symmetrizes it to `[2, 30]` and the GAT layer supplies self-loops. Observations are float32 `[B, 15, 2]`, graph tokens are `[B, 15, 16]`, and pooling returns `[B, 16]`. The actor logits and boolean masks are `[B, 2]`. The critic head yields `[B, 1]`, squeezed to `[B]` for PPO. Actions, log probabilities, entropy, and values each have shape `[B]`. One default update consumes 16 transitions from two complete episodes. [Benchmark implementation](benchmark.py#L24)

From the feature tree, use the repository modeling environment with PyTorch and PyTorch Geometric. The verified interpreter was Python 3.12.15 with PyTorch 2.13.0+cu126 and PyTorch Geometric 2.8.0.post1. The CLI runs on CPU with one Torch thread and deterministic algorithms enabled.

```sh
model_python=../../CyberWorld/CyberWorld-768Dnotzip/.venvs/modeling/bin/python
PYTHONPATH=src "$model_python" -B -m unittest synthetic_gnnppo.test_benchmark
PYTHONPATH=src "$model_python" -B -m synthetic_gnnppo.benchmark --checkpoint signal-ring.pt
```

The CLI writes JSON to stdout. The checkpoint option requires a new file path. The checkpoint contains model state, optimizer state, configuration, and a format version. It supports exact prediction restoration but omits RNG state and training progress for exact mid-run continuation. [Checkpoint code](benchmark.py#L145)

## Verification and limits

- Eight standalone tests passed. They cover graph and observation construction, graph batching, actor and critic outputs, masking, terminal-aware GAE, parameter updates in all three model components, checkpoint restoration, reproducibility, and resource counters. [Standalone tests](test_benchmark.py#L15)
- Four original inert checks passed. The graph fixture check was skipped because `data/phase1/edges.json` was absent. The legacy harness prints PASS after that function returns early, so the displayed PASS line does not count as an executed graph check. [Skip branch](../tests/test_gnnppo_inert.py#L74)
- The default smoke used four episodes, 32 environment steps, two PPO rounds, and eight optimizer steps. The model had 17,715 trainable parameters. Checkpoint reload preserved model state and predictions, and the unit test verified optimizer state. Two fresh CLI processes produced identical training diagnostics and model hashes at seed 172. A test with seed 173 produced a different final hash.
- One checkpoint-enabled process measured 0.188 s wall time, 0.182 s CPU time, 0.055 s collection time, 0.058 s update time, 703,913,984 bytes process peak RSS, and a 288,757-byte checkpoint. Peak RSS includes the runtime and imported libraries. These timings are single-run snapshots on the verified Linux CPU environment. [Measurement boundary](benchmark.py#L171)

The smoke verifies execution and reproducibility in the tested setup. It supplies no estimate of generalization or learning performance. The ring task has an independent label at each step, and the benchmark uses one topology and a small CPU workload. It leaves scalability, cross-platform determinism, and performance across training seeds unmeasured. The original Blue graph architecture and the synthetic benchmark provide no Red GNN-PPO evaluation evidence. The intended CyberWheel comparison still requires independently supplied results with a shared endpoint, conditions, interaction budget, and provenance. [RQ1 offline reporting contract](../evaluation_methodology/RQ1_OFFLINE_REPORTING.md)
