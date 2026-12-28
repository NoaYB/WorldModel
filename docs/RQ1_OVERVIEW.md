# RQ1 — Comparing a World Model and GNN-PPO in CyberWheel

**Current result (25 December 2026):** The three-arm follow-up with eight new training seeds, three interaction budgets, and 200 new evaluation seeds per checkpoint is complete. The larger DreamerV3-inspired World Model achieved mean privilege-escalation rates of 82.4%, 88.2%, and 90.1% at 3,000, 4,000, and 5,000 training interactions. PPO achieved 38.4%, 43.8%, and 47.8%; GNN-PPO achieved 28.4%, 28.0%, and 27.4%. Paired bootstrap intervals across training seeds for both differences were positive at all three budgets. See the [Hebrew supervisor summary](RQ1_FRESH_SEED_RESULTS_FOR_ASAF_HE.md), [analysis](../outputs/rq1_fresh_seed_validation_20261225/analysis.json), and [protocol](RQ1_FRESH_SEED_VALIDATION_PROTOCOL_HE.md). The result reproduces the advantage with new seeds in the same network, not across new networks.

**Endpoint audit:** These percentages measure escalation observed on *any host*. They do not measure escalation on a target server or completion of the full attack goal. In the new-seed panel, World Model produced no target-server escalation and no full task successes. Model capacity is also unequal: approximately 22.03 million parameters for the paper-size World Model, 60 thousand for GNN-PPO, and 185 thousand for PPO. See the [detailed audit](RQ1_FRESH_SEED_RESULTS_FOR_ASAF_HE.md#ביקורת-נקודות-הקצה--לפני-הצגה).

Noa is conducting this M.Sc. research in Computer Science at Ben-Gurion University of the Negev under the supervision of Prof. Asaf Shabtai. The broader aim is to understand adversarial behavior in simulated networks and use that evidence to inform detection and defense.

## What we are trying to find out

In a 15-host CyberWheel simulation with a scripted Blue defender, how do a DreamerV3-inspired World Model and GNN-PPO compare when each is evaluated in the Red role? The primary outcome is whether a privilege escalation is recorded within a fixed evaluation window. A second question is how performance varies with the number of training interactions. The comparison can favor either approach or remain inconclusive.

## Earlier integration milestones

| Work completed | What the evidence supports |
| --- | --- |
| **Red World Model prototype** | A bounded CyberWheel smoke test completed 60 environment steps, three World Model updates, and three actor–critic updates. This establishes integration in the tested setup. The smoke's success field measures server impact, so escalation requires its own outcome record. [Integration result](../outputs/red_world_model/red-vector15-smoke-537ca24b114d/report.json) · [Smoke endpoint](../src/red_world_model/environment.py#L33) |
| **Original CyberWorld GNN-PPO** | The archived implementation uses a graph encoder and PPO in the Blue role. It supplies reusable model components and Blue integration evidence. [Graph configuration](../src/configs/experiment/gp_graph.yaml) · [Blue environment interface](../src/sim/env_server.py#L189) |
| **Standalone GNN-PPO benchmark** | The neutral 15-node ring benchmark verifies the graph encoder, actor and critic, PPO updates, checkpoint restoration, and same-seed reproducibility in the tested CPU setup. Its eight tests passed. The benchmark measures technical integration on a synthetic classification task. [Benchmark documentation](../synthetic_gnnppo/README.md) |
| **Common offline reporter** | A tested reporting interface accepts independently supplied episode records for both arms. It checks matching study conditions, reports the difference in escalation rates and its uncertainty, and handles incomplete outcomes explicitly. [Reporting contract](../evaluation_methodology/RQ1_OFFLINE_REPORTING.md) |

## Research limits and next confirmation step

- The present comparison evaluates three complete Red systems. It does not isolate the causal contribution of the World Model from differences in representation and architecture.
- The paper-size configuration was selected after earlier development work. The new-seed follow-up was prespecified and completed in the same network. A study across new network scenarios remains to be done.
- The earliest measured budget is 3,000 interactions. The study can show a higher success rate there and more frequent sustained threshold crossings, but cannot measure an earlier crossing time.
- `paper` names a local model-size setting. Fidelity to the original DreamerV3 algorithm requires a separate implementation audit.

## תקציר בעברית

מטרת RQ1 היא להשוות בין World Model,‏ GNN-PPO ו־PPO בתפקיד Red בסימולציית CyberWheel עם 15 מארחים ומגן Blue מתוסרט. הרצת שמונה זרעי אימון והערכה חדשים ושלושה תקציבים הסתיימה לכל שלושת הסוכנים. בתצורת `paper` של מודל העולם התקבל שוב יתרון בשיעור העלאת הרשאות מול שני הבסיסים בכל תקציב שנבדק; בתצורה הקומפקטית הפער מול PPO לא הוכרע. יש לתאר את המודל כמימוש בהשראת DreamerV3 ואת התוצאה כשחזור באותה רשת, ללא טענת הכללה לרשתות אחרות.
