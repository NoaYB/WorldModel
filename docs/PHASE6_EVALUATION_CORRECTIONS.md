# Offline World Model evaluation

The prior, posterior, and persistence metrics use identical eligible rows. A row
and its predecessor must both be valid and from the same episode. The reset
frame and rows after the first termination or truncation are excluded. The
transition into a terminal or truncated state remains eligible. The historical
posterior diagnostic uses all valid rows, including reset frames.

- Raw scalar MAE uses known targets only and reports their count. The pooled
  measure mixes binary values and numerical class IDs. Per-field diagnostics
  also distinguish changed, unchanged, and newly known targets.
- Binary metrics use a 0.5 threshold. Confusion counts and class supports
  accompany rates. Undefined metrics are serialized as null. Balanced
  accuracy requires both classes, and F1 requires positive target support.
- Categorical accuracy uses rounded predictions and reports target class
  counts. Quadrant raw MAE and rounded MAE measure distinct quantities.
  Rounding uses PyTorch's ties-to-even rule, with no clipping to the observed
  class labels.
- Primary knownness Brier scores every vector coordinate on eligible rows.
  The split-based sensitivity analysis retains the seven coordinates of each
  host slot with at least one known field on an eligible row, plus quadrant.
  This mask uses target observations from the evaluated split and is descriptive.
- Persistence copies the previous vector and knownness mask. The reward
  comparator predicts zero. Reward reporting uses MAE in native reward units.

The training objective uses posterior Smooth L1, knownness BCE, reward two-hot
cross-entropy, continuation BCE, and balanced KL with free nats. Arm B also
uses auxiliary Smooth L1 and knownness BCE on prior predictions. Checkpoint
selection uses the existing seeded, full-validation prior forecast loss
combining Smooth L1, knownness BCE, and reward two-hot CE, with continuation BCE
when both continuation classes occur. It retains its original row rules.
Reporting uses the metrics defined above.

## Reproduction

Run these commands from the feature worktree. The primary inference seed
20311119 matches the historical comparison (20261119 + 50000). Seed 20261119
matches the earlier audit and provides a second draw from the same checkpoints.

```bash
PYTHONPATH=src:tests ../../CyberWorld/CyberWorld-768Dnotzip/.venvs/modeling/bin/python -B -m unittest test_evaluation_corrections test_validation_metrics test_validation_protocol test_prediction_diagnostics test_validation_data test_red_data test_comparison_report test_prior_loss_comparison test_prior_loss_integration
PYTHONPATH=src ../../CyberWorld/CyberWorld-768Dnotzip/.venvs/modeling/bin/python -B -m red_world_model.reevaluate_comparison --shared-start outputs/red_world_model/training/red-vector15-wm-fit-3a3d75345554/best_model.pt --arm-a outputs/red_world_model/prior_loss_comparisons/prior-loss-comparison-92b1b5f9b420/baseline/final_checkpoint.pt --arm-b outputs/red_world_model/prior_loss_comparisons/prior-loss-comparison-92b1b5f9b420/prior_loss/final_checkpoint.pt --dataset-dir outputs/red_world_model/validation/red-vector15-validation-4309d9f62fa8 --output-root outputs/red_world_model/corrected_evaluations --historical-report outputs/red_world_model/prior_loss_comparisons/prior-loss-comparison-92b1b5f9b420/report.json
```

The unittest suite passed 37 tests with zero failures or skips. Comparison
runner tests use mock optimizer steps. The integration backward pass performs
zero optimizer updates. Re-evaluation records input SHA-256 hashes, both
inference seeds, and the source commit. Each run creates a fresh output
directory and reads train and validation only.

There are 1,000 eligible train rows and 250 eligible validation rows, with
43,464 and 11,483 known values respectively. The historical posterior adds
120 train and 30 validation targets from reset frames. Validation has five
episodes and 64 known changed values, and the comparison uses one training
seed. Neither split has true terminations. These results support a paired
development diagnostic with limited class coverage. Evidence about
generalization, policy performance, and the source of reconstruction error is
still missing.
