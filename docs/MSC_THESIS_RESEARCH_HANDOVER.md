# MSc Thesis — Research Handover

**Researcher:** Noa, MSc Computer Science, Ben-Gurion University of the Negev

**Supervisor:** Prof. Asaf Shabtai

**Snapshot:** December 15, 2026

**Working title:** Adapting CyberWorld World Models from Autonomous Cyber Defense to Autonomous Cyber Attack: Model Comparison, Network Representation and Scalability

## 1. Motivation and scope

The thesis investigates model-based reinforcement learning and learned representations of simulated cyber environments. The central idea is to study the role reversal of CyberWorld: the original work learns a Blue defender against scripted Red behavior, whereas the proposed research examines Red-agent behavior against a fixed scripted Blue defender. The long-term defensive motivation is to understand weaknesses in simulated defenses and investigate detection, prevention and mitigation. All reported experiments concern controlled simulation or independent synthetic tasks, not real networks. A simulated escalation flag is not evidence of a real vulnerability or successful exploitation.

This handover summarizes the conversation and reported Codex findings. It is not an independently reproduced repository audit, a training specification, or a verbatim transcript. Reported results, proposed experiments and unresolved questions are kept separate.

## 2. Primary research foundation

CyberWorld: World Models for Sample-Efficient Autonomous Cyber Defense — Ryozo Masukawa, Sanggeon Yun, Raheeb Hassan, Hyunwoo Oh, SungHeon Jeong and Mohsen Imani, University of California, Irvine. Preprint, September 25, 2026, arXiv:2609.31893v1. Source: uploaded `2609.31893v1.pdf`, abstract and introduction. Paper.

The paper studies Dreamer-style latent dynamics for defensive decision-making in CyberWheel. It compares per-host vectors, host graphs, combined representations, natural-language telemetry and vector–text fusion with a reconstruction objective. Its motivation is to reduce expensive environment interactions relative to model-free learning. The authors report that their graph variant reaches a strategy-agnostic control in 3.6k–15.8k environment steps across four scoreable attack strategies, while ordinary PPO requires millions of steps or fails within its budget. They also report that graph representations are more robust for topology-dependent adversaries and that, among successful runs, episodes to control remain approximately constant as network size grows from 15 to 100 hosts. These are original-paper defensive results, not results of Noa's Red prototype. The paper also includes GNN-PPO, which is important because ordinary PPO and GNN-PPO are different baselines. Do not attribute the millions-of-steps comparison indiscriminately to GNN-PPO.

### Why CyberWheel rather than CyberBattleSim?

CyberWheel preserves the original study's environment and supports interaction with a scripted defender, including decoy placement. This improves continuity with CyberWorld and reduces changes unrelated to the research question. CyberBattleSim is a plausible alternative, especially for attacker-centered RL, but no direct experimental comparison has established that CyberWheel is superior. Neither full IDS nor firewall integration has been demonstrated in the current prototype.

## 3. Literature review register

The following titles were recovered from earlier literature-review discussions. The complete original reading log and full texts were not available for every item. Entries below are a provisional register, not a verified exhaustive bibliography or a claim that each paper was read in full. Verify exact authors, publication dates, venues and findings before citing in the thesis.

| Work | Relevance / status |
| --- | --- |
| CyberWorld: World Models for Sample-Efficient Autonomous Cyber Defense | Primary foundation; uploaded paper abstract and introduction inspected. |
| From Word to World: Can Large Language Models be Implicit Text-based World Models? | Text-based world modeling and LLMs; recovered title. |
| Darwin Gödel Machine: Open-Ended Evolution of Self-Improving Agents | Self-improving agents; recovered title. |
| Safety, Security, and Cognitive Risks in World Models | Safety and security considerations; recovered title, bibliographic details pending. |
| World Models: Agents That Learn About the World from Subjective Experience | Foundational world-model concepts; recovered title, exact citation pending. |
| A Survey of World Models in Artificial Intelligence | Broad taxonomy; recovered title. |
| Imagination with Transformers: A Survey towards DreamerV4 and Beyond | Transformer-based imagination; recovered title. |
| DynaWeb: Model-Based Reinforcement Learning of Web Agents | Textual/web-agent world modeling; recovered title. |
| Training Agents Inside of Scalable World Models (Dreamer 4) | Scalable learned environments; recovered title. |
| ATAG: AI-Agent Application Threat Assessment with Attack Graphs (arXiv:2506.02859) | Earlier adjacent research discussion on agent security, not confirmed as part of the final thesis reading list. |

Earlier discussions distinguished LLM-based textual world models from dedicated latent/visual dynamics models. This was a finding about the reviewed set, not a universal claim that non-LLM textual world models do not exist.

Additional foundational references identified in CyberWorld itself: Dreamer-family work by Hafner et al. (2020, 2021, 2023), PPO by Schulman et al. (2017), CyberWheel by Oesch et al. (2024). These are reference leads, not proof of completed reading. A full citation audit remains necessary.

## 4. Research questions and evolution

Earlier planning used two questions, emphasizing scalability and vector versus graph representation. Following the supervisor discussion, the working structure became three questions:

- **RQ1 — Model comparison:** compare the proposed Red World Model and intended Red GNN-PPO baseline in the 15-host simulator, examining recorded privilege-escalation outcomes and efficiency without assuming superiority.
- **RQ2 — Representation:** study differences between vector and graph representations of the simulated network.
- **RQ3 — Scalability:** examine how results change across 15, 25, 50 and 100 hosts.

RQ1 is the current priority. RQ2 and RQ3 remain planned, not completed. If GNN-PPO is better, that is a legitimate scientific result; explanations must be supported by evidence rather than post-hoc assumptions. The current vector World Model versus graph PPO comparison would compare whole systems, not isolate the causal effect of model-based learning.

## 5. Current architecture and terminology

- **Red World Model:** existing DreamerV3-inspired prototype. The world model represents predictive dynamics; the Actor selects actions and the Critic estimates future return. These are distinct components of the agent.
- **Blue:** scripted Python defender responding to new alerts with simulated decoys when possible. The budget is three placement selections per episode, not necessarily three successful deployments. This is not a complete IDS or firewall.
- **Red GNN-PPO:** intended model-free comparison arm. No verified CyberWheel implementation has been reported.
- **Original GNN-PPO:** existing Blue-oriented implementation from CyberWorld, not a Red baseline result.
- **Synthetic GNN-PPO:** separate graph classification benchmark, not a cyber agent.

The Red prototype has partial observations and a recurrent latent state; unknown information is distinct from a known negative observation. Simulator flags describe abstract events rather than real operating-system credentials, privilege levels, service downtime or file transfers. The prototype is inspired by DreamerV3, not a demonstrated exact reproduction of every DreamerV3 component.

## 6. Historical implementation and evidence

### Phases 1–4: infrastructure and original-role checks

The environment and original architecture were inspected, and the four network configurations were identified. Only the 15-host environment was locally exercised in the reported checks. Earlier reports describe 18 checks (13 Actor–Critic and five GNN-PPO checks); these are not evidence of learning. The original Blue Vector smoke used 250 environment steps, three world-model and three Actor–Critic updates, without reaching the 986.7 control. An earlier Graph run had one final return of 1,190 over five episodes, insufficient for a trailing-ten crossing criterion; its log reported no crossing. The GNN-PPO execution was a short baseline check. No 25-, 50- or 100-host experimental result has been reported.

### Phase 5: role-reversal prototype

A 15-host integration smoke completed 60 simulator steps, three World Model updates and three Actor–Critic updates. This demonstrated that the components could interact and update parameters, not that the Red agent learned an effective policy.

### Phase 6: predictive-model evaluation

Two historical data collections used 30 episodes each, with 20 training, five validation and five test episodes. Historical data provenance was problematic: 29 of 30 seeds overlapped between revisions, and four of five later test seeds had appeared in earlier training or validation. An early evaluation also exposed test data and had inconsistent reset-row scoring. Corrected results remain development diagnostics rather than independent confirmation.

Reported validation counts: five episodes, 250 transitions, 11,483 known scalar targets; 64 changed, 11,124 unchanged, and 295 newly known. These scalar targets are dependent within episodes. Many reserved observation slots were unused, distorting pooled knownness scores. No true terminal events were observed in that validation set.

| Development metric | WM A | WM B | Persistence |
| --- | --- | --- | --- |
| Prior pooled MAE | 0.169016 | 0.165442 | 0.010102 |
| Prior changed-value MAE | 0.729876 | 0.730351 | 1.000000 |
| Prior unchanged-value MAE | 0.167167 | 0.163555 | 0 |
| Prior newly-known MAE | 0.117067 | 0.114032 | 0.176271 |

These figures are reported for the primary development seed. Persistence simply retains the previous observation. The learned models were worse overall, while some changed-value diagnostics favored them. Conditioning on changes is a diagnostic, not proof of general predictive superiority. No root cause was established. Multi-step forecasting and independent generalization were not established. Categorical numeric MAE has interpretability limitations.

### Phases 7–7C: independent synthetic reconstruction studies

These studies examined information loss, representation bottlenecks, and readout error in non-cyber synthetic data. They do not establish the cause of the CyberWheel model's errors.

- **Phase 7:** analytic controls and 3,936 score rows; intact clean representations performed well in the tested synthetic task.
- **Phase 7B:** 2,880 rows; separated irreducible information loss from excess readout error using Brier risk decomposition. The two components should not be conflated.
- **Phase 7C:** 6,400 rows across 40 generator/visibility blocks. The tested parity support shift had negligible paired contrasts under the specified design, while a nonlinear readout improved a masked synthetic comparison. This is task-specific evidence, not a cyber-policy result or established publication novelty.

### Phases 8–9: evidence review and validity gate

Phase 8 consolidated prior evidence and provenance. Phase 9A documented limitations of the model evaluation. Phase 9B used generic synthetic examples to demonstrate temporal alignment, dependence, leakage and uncertainty pitfalls. Its reported conclusion was conditional readiness for supervisor review, not readiness for confirmatory claims. No new cyber-policy training was reported in these phases.

## 7. Privilege escalation: current RQ1 endpoint

The preliminary endpoint is whether an episode contains at least one recorded escalation flag. This is a simulator-level observation proxy, not verified privilege acquisition on a real machine. The existing historical evaluator for non-decoy server impact is a different endpoint and must not be silently substituted.

Historical random-policy collection: 9/20 episodes (45%) with a recorded escalation flag; 11/20 without. First observed flag steps among the nine positive episodes were 18, 22, 32, 36, 39, 46, 48, 48 and 50, giving a conditional median of 39. A later collection reported 7/20 (35%) and median 43. The collections overlap substantially in seeds and are not independent replications. These numbers are background only, not the requested new RQ1 comparison. They do not measure either learned agent's performance.

Other scenarios discussed with the supervisor include ServerDowntime and Exfiltration. In the simulator these are abstract impact-related scenarios, not verified service outages or actual data transfers. Their inclusion and endpoint semantics remain undecided. DFSImpact was also discussed historically. No scenario-specific success claim is justified without appropriate evidence.

## 8. Latest GNN-PPO milestone

Codex reported a standalone GNN-PPO benchmark on a 15-node synthetic ring. Its task is to classify adjacency of two markers, not to perform cyber actions. It reuses the original graph encoder, Actor, Critic and GAE, with a separate standalone update implementation.

- 32 environment steps, two PPO rounds, eight optimizer steps.
- Encoder, Actor and Critic parameters changed.
- Eight new tests passed; four original inert checks passed and one fixture-dependent check was skipped despite a misleading legacy PASS message.
- Checkpoint reload restored predictions and optimizer state; exact mid-run continuation was not established.
- Two fresh CPU processes at seed 172 reproduced hashes and diagnostics in the tested stack.
- One CPU run: 0.188 s wall time, 0.182 s CPU time, about 671 MiB peak process RSS, 288,757-byte checkpoint. These are single-run synthetic measurements, not comparable cyber-agent efficiency results.
- Python 3.12.15, PyTorch 2.13.0+cu126 and PyTorch Geometric 2.8.0.post1 were reported.

The benchmark establishes technical integration only. Learning performance, delayed consequences, scalability, cross-platform reproducibility and CyberWheel comparison remain unmeasured.

The offline RQ1 reporting interface was also completed: 27 tests passed, including eight new synthetic-record tests. It can summarize independently supplied episode records, report uncertainty and represent negative or inconclusive results. It does not generate attack behavior or supply missing experimental evidence.

The latest documentation update explicitly defines Red GNN-PPO as the intended baseline and Red World Model as the proposed approach. It was documentation-only. No benchmark rerun or Red GNN-PPO implementation was reported.

## 9. Current blockers and supervisor decisions

| Item | Status |
| --- | --- |
| CyberWheel 15-host environment | Existing |
| Red World Model | Prototype, integration verified as reported |
| Blue scripted defender | Existing |
| Original Blue GNN-PPO | Existing |
| Standalone synthetic GNN-PPO | Technical integration verified as reported |
| Offline evaluation interface | Reported ready |
| Red GNN-PPO in CyberWheel | Missing verified implementation |
| Learned Red comparison evidence | Missing |
| Independent confirmatory model validation | Missing |
| RQ2 and RQ3 | Not executed |

The immediate research gap is not another random-policy median or synthetic integration test. It is the absence of valid comparable evidence for both intended research arms. The supervisor should confirm endpoint interpretation, the scope of the comparison, and whether the study claims a whole-system difference or an isolated algorithmic effect. Any implementation or training of autonomous offensive policies is outside the scope of this handover.

For independent results supplied by the supervised research team, the existing offline interface can support scientific review of provenance, comparability, uncertainty, and negative or inconclusive outcomes. Avoid declaring superiority from one run, from overlapping records, or from the original Blue results. A failed or inconclusive comparison is not automatically a software defect.

## 10. Repository and evidence navigation

These are reported paths from Codex, not files opened or verified on the current machine. The handover deliberately omits offensive-policy integration instructions, action mappings and training recipes.

- **Feature repository:** `/home/noayo/noa_t/phase5_isolated/CyberWorld-red-wm-feature`
- **Baseline repository:** `/home/noayo/noa_t/phase5_isolated/CyberWorld-red-wm-baseline`

- `docs/PHASE5_PROGRESS.md` — integration history.
- `docs/PHASE6_EVALUATION_CORRECTIONS.md` — scoring corrections.
- `docs/MASTER_RESEARCH_ROADMAP.md`, `docs/PHASE8_EVIDENCE_REVIEW.md`, `docs/RESEARCH_DECISION_LOG.md` — consolidated roadmap and decisions.
- `docs/PHASE9A_MODEL_VALIDITY_ASSESSMENT.md`, `docs/PHASE9B_VALIDITY_GATE.md`, `docs/PHASE9B_SUPERVISOR_DECISIONS.md` — validity and supervisor decisions.
- `evaluation_methodology/RQ1_OFFLINE_REPORTING.md` — latest RQ1 reporting contract and intended architecture.
- `evaluation_methodology/replay_audit.py`, `evaluation_methodology/scenario_outcomes.py` — historical evidence interpretation.
- `synthetic_gnnppo/README.md`, `benchmark.py`, `test_benchmark.py` — independent synthetic benchmark.
- `synthetic_reconstruction/WORKSHOP_PROTOCOL.md`, `WORKSHOP_RESULTS.md`, `WORKSHOP_OUTLINE.md` — independent synthetic research documentation.

## 11. Publication plans

Noa would like to target a Q1 journal, potentially Cybersecurity (Springer Nature/SpringerOpen). This is a journal, not a conference or workshop. Ordinary submissions are rolling; special collections may have deadlines. Earlier discussion identified Q1 under SCImago and a potentially different JCR quartile; current ranking, category, institutional recognition and fees must be verified before choosing the venue. No acceptance or submission is claimed.

## 12. Continuity note for a new research conversation

I am Noa, an MSc researcher supervised by Prof. Asaf Shabtai. My thesis studies learned world models in simulated cybersecurity, motivated by eventual improvements to network defense. The original CyberWorld paper learns Blue against scripted Red. My research investigates the reversed role, with RQ1 currently focused on comparing intended Red World Model and Red GNN-PPO in a 15-host CyberWheel setting using recorded privilege escalation as a preliminary outcome. The Red World Model prototype and scripted Blue exist. The original GNN-PPO belongs to Blue; a separate synthetic GNN-PPO benchmark is not a Red implementation. The offline reporting interface is ready, but valid comparative Red results are absent. Do not repeat the random-policy median as if it were a new result. Preserve the distinction between simulation flags, actual security events, technical integration and demonstrated learning. Assist with literature verification, documentation, independent offline evaluation and defensive research, and clearly identify uncertainty and missing evidence.

## 13. Source and completeness limitations

This document draws on the supplied conversation, recovered prior research context, reported Codex outputs and the retrieved abstract/introduction of the uploaded CyberWorld preprint. It is a consolidated handover, not an exhaustive source-by-source literature review. The complete reading list, full original paper sections beyond retrieved excerpts, current repository state, raw experimental artifacts and latest journal rankings were not independently verified. Historical phase details are reported summaries; they should be checked against the repository before use in a publication. No new experiment was performed in preparing this file.
