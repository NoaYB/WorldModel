# RQ1 implementation status

Updated 2026-12-15 after a local code inspection and bounded execution check.

## Verified locally

- `PYTHONPATH=src python -B -m red_world_model.smoke --integration-smoke --steps 4 --output-root /tmp` passed. It completed 20 environment steps, three world model updates, and three actor–critic updates.
- The existing Red world model learner explicitly limits actor–critic updates to `integration_only=True`. Its imagination horizon is one step. This establishes an integration prototype, not a validated DreamerV3 training run.
- `ReactiveBlueDefender` selects `deploy_decoy` after a newly visible alert and has an episode budget of three selections.
- The simulator bridge's `task_success` currently records successful server `impact`. It does not record privilege escalation.
- `synthetic_gnnppo` is a synthetic ring classification benchmark, without a CyberWheel Red interface.

## Environment issue

The active Python has PyTorch but lacks `pytest`, so the attempted test command stopped before collection. The default simulator interpreter path in `client.py` was absent when checked directly, although the bounded smoke succeeded. Resolve and document the interpreter configuration before repeatable experiments.

## Implementation order

1. Establish the simulator and modeling interpreter paths and run the existing test suites.
2. Define and test an evaluator-only privilege escalation event, distinct from server impact.
3. Freeze the 15-host scenario, episode horizon, Blue decoy policy, seeds, and data contract.
4. Extend the Red world model from integration smoke to a documented training and evaluation runner. Validate prediction quality before relying on imagined policy updates.
5. Build a CyberWheel Red GNN-PPO runner using the same legal actions and episode protocol.
6. Run bounded end-to-end checks for both arms, then independent multi-seed experiments at matched interaction budgets.
7. Report escalation rate, uncertainty, learning curves, and compute cost with checkpoint provenance.

No claim of learned attack effectiveness follows from the current smoke result.

## Development update

- `torch-geometric` 2.8.1 was installed under `.local_deps/` and excluded from Git. Use `PYTHONPATH=.local_deps:src` for the Red GNN-PPO runner.
- A one-episode, four-step Red GNN-PPO training pilot completed and saved a checkpoint. Loading that checkpoint and evaluating on a fresh seed also completed.
- A saved Red World Model integration checkpoint loaded and completed a fresh four-step evaluation episode.
- Both fresh episodes had zero observed escalations. These are integration checks and are too short to support a policy-effectiveness claim.
- The native Red observation has 100 host slots and 1,200 action IDs in this 15-host scenario. The GNN input currently uses a fixed ring over slots as an architectural prior. This choice is provisional and requires study design review before confirmatory runs.
- An initial diagnostic of 25 uniformly legal random-policy episodes at 50 steps each falsely reported no escalations because the evaluator read `history.hosts`. The active `RLARTAgent` writes escalation to `observation.obs`. After correcting the tracker, a new 20-episode diagnostic at 50 steps observed escalation in 6 episodes, first at steps 30–46. These are development checks on a random policy, not confirmatory estimates.
- The environment's native Red training reward remains `reward_decoy_hits`. It is not aligned directly to the RQ1 escalation endpoint. Any claim that PPO or the world-model actor learns escalation requires an explicit reward design and positive-event validation.
- An optional `first_escalation` reward mode now yields 1 exactly on the first escalated step. A fixed-seed simulator integration test verified a positive event and reward at step 38.
- An experimental Red world-model policy pilot completed with two prefill episodes, two actor–critic updates, 16 environment steps, checkpoint save, reload, and fresh evaluation. Its reward mode is saved in the checkpoint and applied during evaluation. No escalation occurred in this very short pilot. Predictive fidelity of this policy model is not validated, so this is an execution milestone only.
- A 50-step development pilot with 12 prefill episodes and two policy episodes completed 700 simulator steps and observed escalation in five prefill episodes. The first version's two randomly selected replay batches contained positive examples, but could duplicate an episode. The sampler now selects one positive and one negative episode when both are available and logs the indices and positive reward count. This improves exposure to the sparse event but does not establish learning.
- The revised 50-step world-model pilot completed 700 steps and logged replay pairs `[3, 2]` and `[11, 12]`, each with one positive reward example. A fresh 50-step evaluation at seed 987 observed no escalation.
- A 50-step Red GNN-PPO pilot completed two episodes and 100 simulator steps, saved a checkpoint, and loaded it for fresh 50-step evaluation at seed 987. Training and evaluation observed no escalation. These pilots have unequal training budgets and cannot be compared as RQ1 results.
- A repeatable held-out forecast CLI (`red_world_model.validate_policy_model`) evaluated the trained world-model checkpoint on five new 50-step random-policy episodes starting at seed 99111. One episode had an escalation. Aggregate one-step forecast loss was 4.326725 for the checkpoint versus 4.923741 for a random initialization. This is a single development comparison with one positive episode and does not validate escalation prediction or policy effectiveness.
- Reward-specific diagnostics on that checkpoint showed a predicted reward of -0.397 on the sole positive held-out step, so its imagined reward was unsuitable as evidence of escalation prediction. An experimental binary event head and prior-state reward supervision were added for `escalation_reward=True`, leaving historical native-reward checkpoints on their original head. A 700-step pilot with 20 world-model updates and two actor–critic updates completed. On the same held-out set, predicted event probability was 0.508 on the one positive step and 0.495 on 249 zero-reward steps. This is weak discrimination, and model validity remains unresolved.
- A longer 1,100-step policy pilot initially crashed because the installed RLARTAgent's native mask permitted an action targeting a host absent from its service mapping. The Red bridge now filters such non-executable actions from the policy-visible legal mask. This is an implementation workaround and may expose information through the mask, so its research validity needs review. After that fix, the run completed 100 world-model and 10 actor–critic updates. Seven of its 22 episodes had escalation, including three policy episodes. On 20 independent random-policy validation episodes, the reward head's event ROC AUC was 0.8544 over 10 positive and 990 zero-reward steps, versus 0.4818 for a random initialization. This is promising development evidence for one-step ranking on one split. It does not establish calibrated event probabilities, repeatability across training seeds, or policy advantage. The checkpoint's mean predicted probability remained 0.493 on positive steps and 0.437 on zero-reward steps.
- A matched-interaction **development pilot** trained Red GNN-PPO for 22 episodes of 50 steps, totaling 1,100 interactions. Seven training episodes had escalation. Both this checkpoint and the 1,100-step world-model checkpoint were evaluated on 20 episodes at seeds 99111–99130. World Model observed escalation in 5/20 episodes and GNN-PPO in 6/20. These are single-training-seed pilot numbers. The same evaluation seeds had already been used for world-model forecast diagnostics, so they are development data, not untouched confirmatory evaluation. The arms also differ in representation and training allocation: World Model used 12 random prefill episodes followed by 10 policy episodes, while GNN-PPO used 22 on-policy episodes. No performance ranking is justified from this pilot.

## Native action-mask repair and renewed pilot

The prior mask-filtering workaround was replaced. The bridge now fills the simulator's missing service mapping for hosts already present in Red's observation and returns the native Red action mask unchanged. A first attempt used `all_kcps`, which `RLARTAgent` lacks. The corrected implementation uses its action-space classes and completed a 1,100-step run in each arm. The prior filtered-mask pilot numbers above are retained as historical development results and should not be used as the current comparison.

With the unchanged native mask, the new World Model run observed escalation in 8/22 training episodes and the new GNN-PPO run in 4/22. Fresh 20-episode evaluations at seeds 120001–120020 observed escalation in 6/20 for World Model and 5/20 for GNN-PPO. Both arms used 1,100 training interactions, the same scenario, Blue defender, reward mode, evaluation seeds, and 50-step horizon. This remains a single-training-seed exploratory pilot. The model architectures, representation, and training allocation differ, and the evaluation set is too small for a reliable ranking.

## Two-seed development runner

`red_world_model.rq1_pilot` now coordinates both arms, rejects overlapping training/evaluation seeds, verifies matched interaction counts, saves both checkpoints, and writes a machine-readable report. A two-seed development run completed at `outputs/rq1_pilot_20261215_two_seeds/report.json`, with 1,100 training interactions per arm and 20 shared evaluation seeds beginning at 150001.

| Training seed | World Model evaluation escalations | GNN-PPO evaluation escalations |
| --- | ---: | ---: |
| 1811 | 1/20 | 3/20 |
| 2811 | 7/20 | 3/20 |

The World Model varies substantially between these two training seeds. This is not a confirmatory experiment. The design still needs a prespecified practical effect margin, more independent training runs, a representation validity decision, and explicit checkpoint/provenance review. The evaluation seeds in this table were not used in the prior development checks, but these results are now development data for any subsequent design choices.

The two-seed pilot was exported to the existing RQ1 offline reporter under `outputs/rq1_pilot_20261215_two_seeds/offline_report_v2/`. The export includes network, defender, source-code, checkpoint, and checkpoint-configuration digests. The standard reporter accepted all three input documents and returned `inconclusive_insufficient_run_pairs`, with a descriptive World Model minus GNN-PPO difference of 0.05. The export uses a **provisional** practical margin of 0.10 and a minimum of eight independent pairs. Neither value has been approved as the final study protocol.

## Eight-seed development panel

Inputs were written before execution in `docs/RQ1_EIGHT_SEED_DEVELOPMENT_MANIFEST.md`. Eight independent training seeds, 1,100 interactions per arm, and 20 shared evaluation scenarios per checkpoint completed. The offline report is `outputs/rq1_pilot_20261215_eight_seeds/offline_report/report.json`.

- World Model observed escalation in 41/160 evaluation episodes, or 25.625%.
- GNN-PPO observed escalation in 40/160, or 25.0%.
- World Model minus GNN-PPO was 0.00625. The paired run bootstrap 95% interval was [-0.11875, 0.11250]. The report finding was `inconclusive_interval` under the provisional 0.10 margin.
- A uniformly legal random policy evaluated with eight independent policy RNG seeds on the same 20 scenario seeds observed escalation in 39/160 episodes, or 24.375%. The baseline varied from 2/20 to 8/20 by RNG seed. It was saved as `random_legal_baseline_eight_seeds.json` in the same run directory.

The near-equal random baseline means this panel does not demonstrate a learned advantage for either model. The bootstrap interval addresses variability across the eight model training pairs conditional on this fixed evaluation panel. It does not establish generalization across network topologies or prove the practical margin was chosen independently of pilot evidence. The models' different representations and training allocations also remain part of the complete-system comparison.
