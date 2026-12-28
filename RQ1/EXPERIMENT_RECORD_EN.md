# RQ1 experiment record: Red privilege escalation in CyberWheel

**Record date:** 28 December 2026  
**Status:** The 15-host development and fresh-seed validation panels are complete. Network-size scaling is not yet run. A short post-refactor CPU integration run completed; the full GPU panel has not been rerun after the code reorganization.

## 1. Research questions and relationship to CyberWorld

Our **attacker comparison** asks: *At a fixed budget of real simulator interactions, does a Red world-model policy achieve a higher probability of observed privilege escalation than Red GNN-PPO and Red vector PPO against the same scripted Blue decoy defender?* Our **scaling question** asks how that probability and the interaction budget needed to attain it change as the number of hosts grows. The 15-host experiment answers only the first question in one fixed scenario.

These questions adapt the experimental logic of [Masukawa et al., *CyberWorld: World Models for Sample-Efficient Autonomous Cyber Defense*](https://arxiv.org/pdf/2609.31893), Sections 4.1–4.2, Figures 3, 6–7 and Table 2. Their agents are **Blue defenders** against scripted Red strategies; our agents are **Red attackers** against a fixed scripted Blue policy. Their primary endpoint is defender return relative to a `deploy_then_stop` control; our endpoint is an observed Red `escalated` flag. Their published numbers are therefore **not directly comparable** to our percentages.

The paper compares a graph world model with a representation-matched GNN-PPO baseline and a model-free PPO baseline. In its pooled 15-host comparison, numeric world-model variants and GNN-PPO each first cross the control in 92% of their 12 attacker–seed runs within the 52,500-step budget; the paper emphasizes **post-crossing stability against GNN-PPO**, not a universal earlier crossing. PPO reaches 5/12 by 3.2 million steps. In the paper's scaling study, host counts are 15, 25, 50 and 100. Among successful runs, episodes to control remain approximately constant while environment steps rise with episode length. Under topology-dependent BFSExfiltration, the graph world model crosses at 50 and 100 hosts while the vector world model does not; some graph seeds also fail under the fixed budget. Thus the paper does **not** establish the simple claim that a world model always becomes less efficient as host count grows. Our scaling hypothesis must be tested independently for **Red privilege escalation**. [Paper, Sections 4.1–4.2 and Figures 6–7](https://arxiv.org/pdf/2609.31893).

## 2. What the completed 15-host experiment ran

| Design element | Recorded setting |
| --- | --- |
| Simulator | [ORNL CyberWheel](https://github.com/ORNL/cyberwheel), local commit `6e535b50eea991ed48bb9eeb46b4b267090cc897` with the project's patch and configuration overlay. The installed simulator is external to this repository. |
| Network and roles | `15-host-network.yaml`; three learned Red policies, one fixed Blue policy. Red target category is `servers`. The network YAML reference copy is in [`experiment_1_15_hosts/`](experiment_1_15_hosts/). |
| Red agents | World Model `paper` configuration on CUDA; GNN-PPO and vector PPO baselines. The local world model is Dreamer-inspired and is **not** an authenticated full DreamerV3 implementation. |
| Blue policy | `new-alert-decoy-v1`, a deterministic alert-triggered decoy deployment policy; at most three deployment selections per episode. See [`src/defenders/scripted/blue.py`](../src/defenders/scripted/blue.py). |
| Information and reward | Each Red agent receives the native Red observation and legal-action mask. During training, `first_escalation` gives reward 1 at the first observed escalation and 0 otherwise. Evaluator-only outcome data are kept out of the policy observation. |
| Episode length | At most 50 simulator steps. |
| Training seeds | Eight independent seeds: `120101`, `121101`, `122101`, `123101`, `124101`, `125101`, `126101`, `127101`. |
| Training budgets | 3,000, 4,000 and 5,000 **real environment steps** per agent and seed, each trained from scratch. Ten random prefill episodes are included in each budget. |
| Evaluation | The same 200 evaluation seeds, `810001`–`810200`, for every checkpoint. Training and evaluation seeds do not overlap. |
| Total panel | 3 agents × 8 training seeds × 3 budgets = **72 checkpoints**; 72 × 200 = **14,400 evaluation episodes**. Each agent–budget cell has 1,600 episodes, grouped in eight independent training runs. |
| World-model settings | `paper` model size: embedding 512, deterministic state 1024, 32 categorical groups × 32 classes, hidden width 512; imagination horizon 15; 10 world-model and 10 actor updates per policy episode; swept-discovery threshold 0.5 and success-trajectory updates enabled. |
| PPO settings | Both PPO variants use two epochs, minibatch 16, learning rate 3e-4, discount 0.99, GAE λ 0.95 and clipping 0.2. GNN-PPO uses the graph encoder; vector PPO uses a vector encoder. |
| Recorded model sizes | World Model **22,031,759** parameters; GNN-PPO **60,145**; PPO **185,137**. Interaction budgets were matched; parameter counts and compute were not. |
| Execution provenance | Saved manifest reports Python 3.13.9, PyTorch 2.9.1+cu128, NumPy 2.5.5 and Git HEAD `132fd585c88311ce7e6818207cead2c465161d83` with a **dirty working tree**. A source snapshot and hashes were saved with the results. |

The primary endpoint is `escalation_observed`: at least one host in the completed episode's Red simulator observation has `escalated=True`. This is **any-host privilege escalation**. We also separately inspect escalation on a server host and `task_success`, which is successful impact on a real target server. These endpoints must not be conflated. The implementation is in [`outcomes.py`](../src/red_world_model/outcomes.py) and [`environment.py`](../src/red_world_model/environment.py). The predeclared protocol is [`RQ1_FRESH_SEED_VALIDATION_PROTOCOL_HE.md`](../docs/RQ1_FRESH_SEED_VALIDATION_PROTOCOL_HE.md).

## 3. Fresh-seed results: primary outcome

The values below are means over **eight training seeds**; each seed contributes 200 evaluation episodes at each budget. Counts are independently recomputed from the saved episode-level [`report.json`](../outputs/rq1_fresh_seed_validation_20261225/report.json), and the means agree with [`analysis.json`](../outputs/rq1_fresh_seed_validation_20261225/analysis.json).

| Real training steps | World Model | GNN-PPO | PPO |
| ---: | ---: | ---: | ---: |
| 3,000 | 1,318/1,600 = **82.38%** | 454/1,600 = 28.38% | 614/1,600 = 38.38% |
| 4,000 | 1,411/1,600 = **88.19%** | 448/1,600 = 28.00% | 700/1,600 = 43.75% |
| 5,000 | 1,441/1,600 = **90.06%** | 438/1,600 = 27.38% | 764/1,600 = 47.75% |

The paired World Model minus GNN-PPO differences are 54.0, 60.2 and 62.7 percentage points at 3,000, 4,000 and 5,000 steps. Their 95% paired bootstrap intervals, resampling **training seeds**, are 47.3–60.7, 56.1–65.0 and 56.6–68.2 points. World Model minus PPO differences are 44.0, 44.4 and 42.3 points, with intervals 24.5–62.8, 31.1–59.7 and 26.7–57.6 points. These intervals describe variation over the eight training seeds in this scenario; the 200 evaluation episodes per checkpoint are **not** independent training replicates.

### Per-seed evaluation rates (%)

Each entry is World Model / GNN-PPO / PPO at the stated training budget. This table is reproduced from `analysis.json` to preserve the complete seed panel, including less favorable runs.

| Training seed | 3,000 steps: WM / GNN / PPO | 4,000 steps: WM / GNN / PPO | 5,000 steps: WM / GNN / PPO |
| ---: | ---: | ---: | ---: |
| 120101 | 91.0 / 33.0 / 32.0 | 86.5 / 35.0 / 36.0 | 95.5 / 31.5 / 61.0 |
| 121101 | 99.5 / 29.5 / 18.0 | 97.5 / 36.5 / 31.5 | 84.5 / 37.0 / 37.0 |
| 122101 | 72.5 / 21.5 / 40.0 | 84.0 / 26.5 / 57.0 | 90.5 / 26.5 / 55.0 |
| 123101 | 85.5 / 21.0 / 27.5 | 77.0 / 23.0 / 44.5 | 88.0 / 19.5 / 40.0 |
| 124101 | 81.0 / 27.0 / 56.0 | 95.5 / 21.0 / 78.0 | 86.0 / 18.5 / 87.0 |
| 125101 | 91.0 / 40.5 / 12.0 | 94.5 / 32.5 / 7.0 | 89.5 / 39.0 / 5.0 |
| 126101 | 70.0 / 23.0 / 50.5 | 79.5 / 18.5 / 44.0 | 90.5 / 15.5 / 52.5 |
| 127101 | 68.5 / 31.5 / 71.0 | 91.0 / 31.0 / 52.0 | 96.0 / 31.5 / 44.5 |

### Sample-efficiency criterion

The predeclared crossing rule is at least **35% any-host escalation in two consecutive measured budgets** for a training seed. World Model first satisfies this rule at the earliest measured point, 3,000 steps, in **8/8 seeds**. PPO first satisfies it at 3,000 in 4/8 seeds and at 4,000 in 2/8, with 2/8 censored at 5,000. GNN-PPO first satisfies it at 4,000 in 1/8, with 7/8 censored. Since 3,000 is the first checkpoint, the exact crossing step before 3,000 is **unknown**. A seed's two budget checkpoints are independently trained runs; the rule assesses consecutive budget measurements, not continuous performance of one checkpoint.

## 4. Secondary outcomes and defender audit

| Budget | Agent | Any-host escalation | Server-host escalation | Full target impact (`task_success`) | Blue decoys selected / successfully deployed |
| ---: | --- | ---: | ---: | ---: | ---: |
| 3,000 | World Model | 1,318 | 0 | 0 | 2,437 / 2,437 |
| 3,000 | GNN-PPO | 454 | 7 | 0 | 2,308 / 2,308 |
| 3,000 | PPO | 614 | 5 | 0 | 2,159 / 2,159 |
| 4,000 | World Model | 1,411 | 0 | 0 | 2,495 / 2,495 |
| 4,000 | GNN-PPO | 448 | 5 | 0 | 2,251 / 2,251 |
| 4,000 | PPO | 700 | 4 | 0 | 2,130 / 2,130 |
| 5,000 | World Model | 1,441 | 0 | 0 | 2,510 / 2,510 |
| 5,000 | GNN-PPO | 438 | 5 | 1 | 2,106 / 2,106 |
| 5,000 | PPO | 764 | 4 | 1 | 2,206 / 2,206 |

Each row represents 1,600 evaluation episodes. Across the panel, Blue selected and successfully deployed **7,442/7,442** decoys against World Model, **6,665/6,665** against GNN-PPO and **6,495/6,495** against PPO. Successful deployment does not establish that Blue prevented escalation. Crucially, World Model's 90.06% at 5,000 steps is **not** a server-target or full-attack success rate: both of those counts are zero for that arm in this fresh-seed panel.

## 5. Development history and checks

| Run | Role | Eight-seed mean any-host escalation at 3,000 / 4,000 / 5,000 steps |
| --- | --- | --- |
| [`rq1_compact_validation_20261220`](../outputs/rq1_compact_validation_20261220/analysis.json) | Development panel with compact World Model | World Model 38.56 / 48.62 / 56.31%; GNN-PPO 21.88 / 26.25 / 27.88%; PPO 41.00 / 40.19 / 44.38%. |
| [`rq1_paper_gpu_validation_20261224`](../outputs/rq1_paper_gpu_validation_20261224/analysis.json) | Larger World Model on GPU, compared with the completed compact-panel PPO baselines using matched seeds and budgets | World Model 80.81 / 80.62 / 87.88%; GNN-PPO 21.88 / 26.25 / 27.88%; PPO 41.00 / 40.19 / 44.38%. The PPO baselines were **reused**, not retrained in this comparison. |
| [`rq1_fresh_seed_validation_20261225`](../outputs/rq1_fresh_seed_validation_20261225/analysis.json) | Fresh training and evaluation seeds; all three arms retrained | World Model 82.38 / 88.19 / 90.06%; GNN-PPO 28.38 / 28.00 / 27.38%; PPO 38.38 / 43.75 / 47.75%. |

The fresh-seed panel has **72 recorded checkpoints and 14,400 evaluation episodes**. Its [`provenance.json`](../outputs/rq1_fresh_seed_validation_20261225/provenance.json) stores hashes for the report, analysis, source snapshot and all checkpoints. A prior integrity audit replayed ten saved-seed episodes per arm and checked additional held-out seeds; those checks are described in [`RQ1_RESULT_INTEGRITY_AUDIT_HE.md`](../docs/RQ1_RESULT_INTEGRITY_AUDIT_HE.md). After the code was moved into separate attacker and defender packages, a **short CPU integration run** trained and evaluated all three arms end-to-end and saved three checkpoints under [`experiment_1_15_hosts/integration_smoke_after_agents_refactor_20261228/`](experiment_1_15_hosts/integration_smoke_after_agents_refactor_20261228/). That run is a functionality check with one seed, eight training steps and one evaluation episode per arm; it is not a replication of the full panel.

## 6. Interpretation, limitations and work remaining

The fresh-seed result supports a **system-level** sample-efficiency advantage for the larger Red World Model on this fixed 15-host any-host endpoint. It does not isolate imagination as the cause: the model has roughly 22.0 million parameters versus 60 thousand and 185 thousand for the two baselines, and compute budgets are unmatched. World Model was selected after development pilots. The result does not establish server-target success, full attack completion, robustness to a different defender, or generalization to a new topology. The original experiment source tree was dirty, although a source snapshot was saved. The post-refactor full panel has not been rerun because CUDA was unavailable in this environment on 28 December 2026.

Before a thesis claim about **network size**, the following work remains:

1. Make the Red environment's network configuration, observation dimensions and Blue alert-slot count configurable; they currently encode `15-host-network.yaml` and 15 alert slots. Check graph construction, action masks and reward semantics for each larger topology.
2. Freeze a scaling protocol before reading new results: host counts (for example 15/25/50/100 as in the paper), topology/target definitions, defender policy and decoy budget, training seeds, evaluation seeds, interaction budgets, episode lengths, checkpoint schedule, success endpoints and censoring rules. Report both environment **steps** and **episodes** because episode length can grow with network size.
3. Train and evaluate **all three Red arms from scratch at each size** with paired seeds and a common evaluation panel. Report any-host escalation, server-target escalation, full target impact, Blue deployments, run-to-run variation, failed/censored runs and compute/parameter cost. Keep development tuning separate from confirmatory evaluation.
4. Re-run the full 15-host panel from the reorganized code on a machine with CUDA before claiming exact reproduction of the saved percentages. Save a clean Git commit or immutable source snapshot, dependency versions, simulator commit/patch, commands and checkpoint hashes for every new run.

## 7. Source files for manuscript writing

- **Paper:** [Masukawa et al., CyberWorld PDF](https://arxiv.org/pdf/2609.31893), especially Sections 4.1–4.2, Figures 3, 6–7, Table 2 and Appendix F.
- **Our protocol:** [`docs/RQ1_FRESH_SEED_VALIDATION_PROTOCOL_HE.md`](../docs/RQ1_FRESH_SEED_VALIDATION_PROTOCOL_HE.md).
- **Our raw outcomes:** [`outputs/rq1_fresh_seed_validation_20261225/report.json`](../outputs/rq1_fresh_seed_validation_20261225/report.json).
- **Our analysis:** [`outputs/rq1_fresh_seed_validation_20261225/analysis.json`](../outputs/rq1_fresh_seed_validation_20261225/analysis.json).
- **Our provenance:** [`outputs/rq1_fresh_seed_validation_20261225/provenance.json`](../outputs/rq1_fresh_seed_validation_20261225/provenance.json).
- **Experiment code:** [`RQ1/code/rq1_learning_curve.py`](code/rq1_learning_curve.py); [`src/attackers/`](../src/attackers/); [`src/defenders/scripted/`](../src/defenders/scripted/); [`src/red_world_model/environment.py`](../src/red_world_model/environment.py).

**Suggested manuscript wording:** “In a fixed 15-host CyberWheel scenario against a scripted decoy defender, a large Dreamer-inspired Red world model achieved higher any-host privilege-escalation rates than Red GNN-PPO and vector PPO at matched real environment-interaction budgets. This result repeated across eight fresh training seeds. It does not yet establish target-server compromise or scaling to larger networks.”
