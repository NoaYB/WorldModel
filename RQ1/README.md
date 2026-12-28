# Research Question 1: Red privilege escalation and network size

## Questions

1. **Attacker comparison:** At the same real CyberWheel interaction budget, does a Red world-model policy produce more observed privilege escalations than Red GNN-PPO and Red vector PPO against one scripted Blue decoy defender?
2. **Scaling:** Does that relationship change as the number of hosts grows?

The completed evidence addresses the first question in **one 15-host topology**. Larger host counts have not yet been run. For the full technical record, all eight seed-level results, endpoint definitions, comparison with the CyberWorld paper and remaining work, read [`EXPERIMENT_RECORD_EN.md`](EXPERIMENT_RECORD_EN.md).

## Directory map

| Purpose | Location |
| --- | --- |
| Experiment 1: 15-host network, configuration reference and rerun command | [`experiment_1_15_hosts/`](experiment_1_15_hosts/) |
| RQ1 run orchestration and analysis | [`code/`](code/) |
| Shared World Model, GNN-PPO and PPO implementations | [`../src/attackers/`](../src/attackers/) |
| Shared scripted Blue defender | [`../src/defenders/scripted/`](../src/defenders/scripted/) |
| Red simulator client, observation and outcome tracking | [`../src/red_world_model/`](../src/red_world_model/) |
| CyberWheel environment construction | [`../src/sim/env_factory.py`](../src/sim/env_factory.py) |
| Simulator installed on the cluster | `/home/noayo/noa_t/CyberWorld/CyberWorld-768Dnotzip/cyberwheel/` |

The agents, defender and simulator bridge remain shared infrastructure so later research questions can use them without copying implementation files. RQ1-specific run definitions and analysis live here.

## Run inventory

| Run | Status | Evidence |
| --- | --- | --- |
| Compact World Model development panel, 15 hosts, 8 seeds × 3 budgets | Completed | [`outputs/rq1_compact_validation_20261220/analysis.json`](../outputs/rq1_compact_validation_20261220/analysis.json) |
| Larger `paper`-size World Model development comparison, 15 hosts, 8 seeds × 3 budgets | Completed; reused the earlier PPO baseline panels | [`outputs/rq1_paper_gpu_validation_20261224/analysis.json`](../outputs/rq1_paper_gpu_validation_20261224/analysis.json) |
| Fresh-seed validation of all three agents, 15 hosts, 8 seeds × 3 budgets × 200 evaluation episodes | Completed: 72 checkpoints and 14,400 evaluation episodes | [`outputs/rq1_fresh_seed_validation_20261225/`](../outputs/rq1_fresh_seed_validation_20261225/) |
| CPU integration run after reorganizing attacker and defender packages | Completed with a tiny budget; tests functionality only | [`experiment_1_15_hosts/integration_smoke_after_agents_refactor_20261228/report.json`](experiment_1_15_hosts/integration_smoke_after_agents_refactor_20261228/report.json) |
| Confirmatory rerun from reorganized code on CUDA | Pending | [`experiment_1_15_hosts/run.sh`](experiment_1_15_hosts/run.sh) |
| Network-size scaling beyond 15 hosts | Pending; environment and protocol need extension | Plan in [`EXPERIMENT_RECORD_EN.md`](EXPERIMENT_RECORD_EN.md#6-interpretation-limitations-and-work-remaining) |

**Endpoint warning:** reported rates are for an `escalated` flag on **any host**. They are not target-server compromise rates or full attack completion rates. The fresh-seed World Model panel recorded zero target-server escalations and zero full target impacts. Do not present the 15-host result as a scaling result.
