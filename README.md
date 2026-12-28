# WorldModel — Red agent research in CyberWheel

This repository contains Noa's research implementation for comparing three Red agents in the CyberWheel simulator: a world-model policy, GNN-PPO, and vector PPO. They are evaluated against one scripted Blue decoy defender. The 15-host RQ1 experiment and its protocol are under [`RQ1/`](RQ1/).

## Code map

| Component | Location |
| --- | --- |
| Red world model | [`src/attackers/world_model/`](src/attackers/world_model/) |
| Red GNN-PPO | [`src/attackers/gnn_ppo/`](src/attackers/gnn_ppo/) |
| Red PPO | [`src/attackers/ppo/`](src/attackers/ppo/) |
| Scripted Blue defender | [`src/defenders/scripted/`](src/defenders/scripted/) |
| Simulator bridge and common Red data | [`src/red_world_model/`](src/red_world_model/), [`src/sim/`](src/sim/) |
| RQ1 experiment orchestration | [`RQ1/code/`](RQ1/code/) |
| 15-host experiment definition | [`RQ1/experiment_1_15_hosts/`](RQ1/experiment_1_15_hosts/) |

## Provenance and scope

The research is inspired by [CyberWorld: World Models for Sample-Efficient Autonomous Cyber Defense](https://arxiv.org/pdf/2609.31893). The paper links to its [anonymous code artifact](https://anonymous.4open.science/r/CyberWorld-768D/README.md). This repository includes a local CyberWorld-derived baseline and our Red-role extensions; the original local baseline README is preserved at [`docs/LOCAL_CYBERWORLD_BASELINE_README.md`](docs/LOCAL_CYBERWORLD_BASELINE_README.md). We have not completed a file-by-file verification against the online artifact. The Red world model is a local Dreamer-inspired implementation, not a verified copy of the paper's Blue agent or an official DreamerV3 release.

The simulator itself is [ORNL CyberWheel](https://github.com/ORNL/cyberwheel) at commit `6e535b50eea991ed48bb9eeb46b4b267090cc897`, with local patch and configuration overlay in [`cyberwheel_patch/`](cyberwheel_patch/). CyberWheel is installed separately on the cluster and is not vendored here. [`scripts/install_cyberwheel.sh`](scripts/install_cyberwheel.sh) describes the pinned installation.

## Results included

[`outputs/rq1_fresh_seed_validation_20261225/`](outputs/rq1_fresh_seed_validation_20261225/) contains the 15-host report, analysis, provenance manifest, spreadsheet, and a historical source snapshot. Large `.pt` checkpoints and local Python environments remain on the cluster and are omitted from Git. The provenance manifest records their hashes and original paths. The experiment's primary outcome is observed privilege escalation on **any host**, not necessarily on the target server. This 15-host study does not establish scaling to larger networks.

The full `paper`-size validation needs a CUDA GPU. A short CPU integration run after the code reorganization verified that all three attackers train, save checkpoints, and evaluate through CyberWheel with the scripted defender; see [`RQ1/experiment_1_15_hosts/`](RQ1/experiment_1_15_hosts/). Its tiny budget is only a functionality check.

## Research and experiment registry

| Research question / experiment | Current state | Documentation |
| --- | --- | --- |
| RQ1, Experiment 1: three Red agents versus scripted Blue, 15 hosts | Development and fresh-seed validation complete; full post-refactor GPU rerun pending | [`RQ1/EXPERIMENT_RECORD_EN.md`](RQ1/EXPERIMENT_RECORD_EN.md), [`RQ1/experiment_1_15_hosts/README.md`](RQ1/experiment_1_15_hosts/README.md) |
| RQ1 network-size scaling | Not yet run beyond 15 hosts | [`RQ1/README.md`](RQ1/README.md) |
| Further research questions | No experiment registered yet | Add each question and run here when defined |

The original project's Blue-defender experiment scripts remain under `scripts/` and `src/`; they are contextual baseline code and are **not** results of our Red-agent RQ1 study. The old README describing them is preserved in [`docs/LOCAL_CYBERWORLD_BASELINE_README.md`](docs/LOCAL_CYBERWORLD_BASELINE_README.md).
