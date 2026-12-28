# RQ1 eight-seed development manifest

Frozen before execution on 2026-12-15. This is an exploratory development panel, not a confirmatory thesis result.

## Fixed inputs

- Training seeds are 3811, 4811, 5811, 6811, 7811, 8811, 9811, and 10811.
- Evaluation seeds are 200001 through 200020 for every checkpoint.
- Network is `15-host-network.yaml`, with 15 hosts and the native Red observation and action mask.
- Blue policy is `new-alert-decoy-v1`, with a budget of three deployment selections per episode.
- Every episode has a 50-step horizon. Every training run uses 1,100 simulator interactions.
- World Model uses 12 random prefill episodes, 10 policy episodes, and 10 world-model updates before each actor–critic update. GNN-PPO uses 22 on-policy episodes.
- Training reward is one unit at the first observed escalation step and zero otherwise. The episode outcome is whether any escalation is observed within the 50-step window.
- Evaluation uses 20 episodes per checkpoint. The comparison is between complete systems, with Vector World Model and slot-graph GNN-PPO.
- The offline reporting margin is provisionally 0.10 absolute escalation probability, with a minimum of eight independent training pairs and 10,000 bootstrap draws.

## Interpretation limit

These settings were selected after earlier development pilots. The eight-seed panel is useful for checking stability, implementation reliability, and the size of run-to-run variability. A confirmatory protocol requires a subsequent freeze with new training and evaluation seeds, along with a documented decision about representation and the practical margin.
