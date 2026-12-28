# Experiment 1: 15-host Red privilege escalation

This experiment compares a Red World Model, Red GNN-PPO and Red vector PPO in the same 15-host CyberWheel scenario against a scripted Blue defender that places decoys. The primary endpoint is observed privilege escalation on **any host**. The full paper-writing record, including every seed, statistical comparison, server-target outcomes and limitations, is [`../EXPERIMENT_RECORD_EN.md`](../EXPERIMENT_RECORD_EN.md).

## Code and configuration

- RQ1 training and evaluation orchestration: [`../code/rq1_learning_curve.py`](../code/rq1_learning_curve.py).
- Original fresh-seed protocol: [`../../docs/RQ1_FRESH_SEED_VALIDATION_PROTOCOL_HE.md`](../../docs/RQ1_FRESH_SEED_VALIDATION_PROTOCOL_HE.md).
- Rerun command with the same eight training seeds, three budgets and 200 evaluation seeds: [`run.sh`](run.sh). Pass a **new** output directory. The script checks CUDA availability before creating results.
- Network reference: [`15-host-network.reference.yaml`](15-host-network.reference.yaml), SHA256 `9745f0d05353fec5af606072e1450fdd54c4696f14ee53e8a602dd93efbeab48`. The active environment loads `15-host-network.yaml` from the separately installed CyberWheel package; this copy records its contents.
- Shared attackers: [`../../src/attackers/`](../../src/attackers/). Shared scripted defender: [`../../src/defenders/scripted/`](../../src/defenders/scripted/). Simulator bridge: [`../../src/red_world_model/`](../../src/red_world_model/) and [`../../src/sim/`](../../src/sim/).

## Results and reproducibility

- Main fresh-seed report, analysis, spreadsheet, source snapshot and hashes: [`../../outputs/rq1_fresh_seed_validation_20261225/`](../../outputs/rq1_fresh_seed_validation_20261225/). The 72 large checkpoint files remain in their original cluster directory; the provenance manifest records their hashes. They were not moved because the report and manifest preserve their original paths.
- Earlier development panels: [`../../outputs/rq1_compact_validation_20261220/`](../../outputs/rq1_compact_validation_20261220/) and [`../../outputs/rq1_paper_gpu_validation_20261224/`](../../outputs/rq1_paper_gpu_validation_20261224/).
- Short post-refactor integration report: [`integration_smoke_after_agents_refactor_20261228/report.json`](integration_smoke_after_agents_refactor_20261228/report.json). It verifies that all three arms train and evaluate through the scripted defender, but its one-seed, eight-step budget is **not** a result about agent quality.

The 15-host full panel has **not** been rerun after the code reorganization because the current environment has no available CUDA GPU. No experiment at 25, 50 or 100 hosts has been completed for this Red task.
