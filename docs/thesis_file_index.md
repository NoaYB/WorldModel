# אינדקס קבצים וראיות — פרויקט התזה CyberWorld

**תאריך בדיקה:** 15 בנובמבר 2026  
**Workspace root:** `/home/noayo/noa_t`  
**תיקיית הפרויקט שמופיעה ב־Explorer (העותק הראשי למסמכי handoff):** `/home/noayo/noa_t/CYBERWORLD: WORLD MODELS FOR SAMPLE EFFICIENT AUTONOMOUS CYBER DEFENSE/CyberWorld-768D (1)`  
**הערה:** סביבת ההרצה, Phase 1/2 והתוצאות המתועדות נמצאים ב־checkout אחות: `/home/noayo/noa_t/CyberWorld/CyberWorld-768Dnotzip`. לא מצאתי copy שלהם בתיקיית Explorer. אין URL ציבורי לקבצים מקומיים; הקישורים במסמך הם קישורי Workspace. הקישורים הציבוריים היחידים שמאומתים כאן הם למאמר ול־README הציבורי של artifact.

## 1. תיקיות פרויקט עיקריות

| רכיב | נתיב מוחלט ב־HPC | קישור/קיום | תפקיד וסטטוס ראיות |
|---|---|---|---|
| Workspace | `/home/noayo/noa_t` | קיים; אין URL ציבורי | כולל את תיקיית הפרויקט, runtime checkout ו־CyberBattleSim. |
| CyberWorld checkout שמופיע ב־Explorer | `/home/noayo/noa_t/CYBERWORLD: WORLD MODELS FOR SAMPLE EFFICIENT AUTONOMOUS CYBER DEFENSE/CyberWorld-768D (1)` | קיים; [README](../README.md) | קוד מקור/קונפיגורציות/סקריפטים. ה־Git root בפועל הוא parent workspace `/home/noayo`, עם remote `akansha-gui`; אין זהות Git עצמאית שמאמתת את העותק מול artifact האנונימי. אין בו תוצאות smoke שנמצאו בבדיקה. |
| CyberWorld runtime checkout | `/home/noayo/noa_t/CyberWorld/CyberWorld-768Dnotzip` | קיים; [README של runtime](../../../CyberWorld/CyberWorld-768Dnotzip/README.md) | מקור ההרצה ששימש בדוחות Phase 1/2, כולל תוצאות, סביבות `.venvs`, CyberWheel המותקן ושינויים מקומיים. זהו checkout נפרד מהתיקייה שבצילום. |
| CyberWheel runtime | `/home/noayo/noa_t/CyberWorld/CyberWorld-768Dnotzip/cyberwheel` | קיים; [קובץ CyberwheelRL](../../../CyberWorld/CyberWorld-768Dnotzip/cyberwheel/cyberwheel/cyberwheel_envs/cyberwheel_rl.py) | CyberWheel נעול ל־commit `6e535b5` בדוח Phase 1, עם תיקונים וקובצי config מקומיים. ה־working tree כולל שינויים; אין לדרוס/לנקות. |
| CyberWheel patch ב־checkout שמופיע ב־Explorer | `/home/noayo/noa_t/CYBERWORLD: WORLD MODELS FOR SAMPLE EFFICIENT AUTONOMOUS CYBER DEFENSE/CyberWorld-768D (1)/cyberwheel_patch` | קיים; [patch](../cyberwheel_patch/cyberwheel_6e535b5.patch) | Patch/קונפיגורציות להפעלת CyberWheel; **לא** ה־runtime package המלא. |
| CyberBattleSim checkout | `/home/noayo/noa_t/CyberBattleSim` | קיים; [README מקומי](../../../CyberBattleSim/README.md) | פרויקט נפרד עם שינויים/קבצים לא קשורים לאינטגרציית World Model הנוכחית. אין צורך להשתמש בו בשלב זה; לא הוכחה סביבת הרצה לתוקף World Model. |

## 2. מסמכי מחקר ודוחות

| מסמך | נתיב מוחלט | קישור | תפקיד / מצב |
|---|---|---|---|
| דוח Phase 1 — cluster audit | `/home/noayo/noa_t/CyberWorld/CyberWorld-768Dnotzip/docs/01_cluster_audit.md` | [01_cluster_audit.md](../../../CyberWorld/CyberWorld-768Dnotzip/docs/01_cluster_audit.md) | מתעד סביבות, GPU/Slurm, קבצים ו־Git state. רטרוספקטיבה מ־2026-11-14; לא בדיקת מצב עדכנית. |
| דוח Phase 2 — architecture/smoke (אנגלית) | `/home/noayo/noa_t/CyberWorld/CyberWorld-768Dnotzip/docs/02_cyberworld_architecture.md` | [02_cyberworld_architecture.md](../../../CyberWorld/CyberWorld-768Dnotzip/docs/02_cyberworld_architecture.md) | מתעד מודל מקורי ו־250-step Vector smoke יחיד ומגבלותיו. |
| דוח Phase 2 בעברית | `/home/noayo/noa_t/CyberWorld/CyberWorld-768Dnotzip/docs/02_cyberworld_architecture_he.md` | [02_cyberworld_architecture_he.md](../../../CyberWorld/CyberWorld-768Dnotzip/docs/02_cyberworld_architecture_he.md) | תרגום/הסבר בעברית לדוח Phase 2. |
| Phase 3 — scalability/representation audit | `/home/noayo/noa_t/CYBERWORLD: WORLD MODELS FOR SAMPLE EFFICIENT AUTONOMOUS CYBER DEFENSE/CyberWorld-768D (1)/docs/03_scalability_representation_audit.md` | [03_scalability_representation_audit.md](03_scalability_representation_audit.md) | ביקורת מאמר/קונפיגורציות/encoders ותפקידים; לא ניסוי. יש גם עותק קודם ב־runtime sibling. זהו הקובץ בתיקיית Explorer. |
| Phase 3 audit — runtime sibling copy | `/home/noayo/noa_t/CyberWorld/CyberWorld-768Dnotzip/docs/03_scalability_representation_audit.md` | [עותק sibling](../../../CyberWorld/CyberWorld-768Dnotzip/docs/03_scalability_representation_audit.md) | עותק תיעוד קודם; עשוי לכלול פירוט מקור ארוך יותר. לקובץ ההגשה השתמשו בעותק בתיקיית Explorer. |
| Phase 4 — paired-role design | `/home/noayo/noa_t/CYBERWORLD: WORLD MODELS FOR SAMPLE EFFICIENT AUTONOMOUS CYBER DEFENSE/CyberWorld-768D (1)/docs/04_attacker_adaptation_design.md` | [04_attacker_adaptation_design.md](04_attacker_adaptation_design.md) | תכנון בלבד; לא מימוש, סימולציה או אימון. |
| Phase 4 design — runtime sibling copy | `/home/noayo/noa_t/CyberWorld/CyberWorld-768Dnotzip/docs/04_attacker_adaptation_design.md` | [עותק sibling](../../../CyberWorld/CyberWorld-768Dnotzip/docs/04_attacker_adaptation_design.md) | עותק קודם; השתמשו בעותק שבתיקיית Explorer למסמכי handoff. |
| יומן התקדמות קודם | `/home/noayo/noa_t/CyberWorld/CyberWorld-768Dnotzip/RESEARCH_PROGRESS.md` | [RESEARCH_PROGRESS.md](../../../CyberWorld/CyberWorld-768Dnotzip/RESEARCH_PROGRESS.md) | תיעוד משימות קודמות; עשוי להכיל סטטוסים היסטוריים שקדמו לדוחות Phase 1–4 הנוכחיים. יש לקרוא לפי תאריך/הקשר ולא להניח שכל ההמלצות עודכנו. |
| walkthrough קוד | `/home/noayo/noa_t/CyberWorld/CyberWorld-768Dnotzip/CYBERWORLD_CODE_WALKTHROUGH.md` | [CYBERWORLD_CODE_WALKTHROUGH.md](../../../CyberWorld/CyberWorld-768Dnotzip/CYBERWORLD_CODE_WALKTHROUGH.md) | הסבר מפורט על מודל ההגנה המקורי, RSSM וה־smoke. |
| ניתוח hyperparameters | `/home/noayo/noa_t/CyberWorld/CyberWorld-768Dnotzip/CYBERWORLD_HYPERPARAMETERS.md` | [CYBERWORLD_HYPERPARAMETERS.md](../../../CyberWorld/CyberWorld-768Dnotzip/CYBERWORLD_HYPERPARAMETERS.md) | השוואת paper/config/smoke; לא תוצאות תוקף. |
| הערות מצגת ישנות | `/home/noayo/noa_t/CyberWorld/CyberWorld-768Dnotzip/PRESENTATION_NOTES.md` | [PRESENTATION_NOTES.md](../../../CyberWorld/CyberWorld-768Dnotzip/PRESENTATION_NOTES.md) | תוכן שקפים על CyberWorld המקורי; מדגיש שהלומד היה המגן. לא מצגת התזה החדשה. |
| דוח התאמה ישן ל־CyberBattleSim | `/home/noayo/noa_t/CyberWorld/CyberWorld-768Dnotzip/CYBERBATTLESIM_ADAPTATION_PLAN.md` | [CYBERBATTLESIM_ADAPTATION_PLAN.md](../../../CyberWorld/CyberWorld-768Dnotzip/CYBERBATTLESIM_ADAPTATION_PLAN.md) | מסמך תכנון נפרד/קודם, לא אישור לעבור סימולטור ולא תוקף World Model ממומש. |
| דוח handoff זה | `/home/noayo/noa_t/CYBERWORLD: WORLD MODELS FOR SAMPLE EFFICIENT AUTONOMOUS CYBER DEFENSE/CyberWorld-768D (1)/docs/thesis_progress_summary_he.md` | [thesis_progress_summary_he.md](thesis_progress_summary_he.md) | סיכום סטטוס בעברית. |
| אינדקס זה | `/home/noayo/noa_t/CYBERWORLD: WORLD MODELS FOR SAMPLE EFFICIENT AUTONOMOUS CYBER DEFENSE/CyberWorld-768D (1)/docs/thesis_file_index.md` | [thesis_file_index.md](thesis_file_index.md) | מפת קבצים/תוצאות. |
| פרומפט Claude | `/home/noayo/noa_t/CYBERWORLD: WORLD MODELS FOR SAMPLE EFFICIENT AUTONOMOUS CYBER DEFENSE/CyberWorld-768D (1)/docs/claude_presentation_prompt.md` | [claude_presentation_prompt.md](claude_presentation_prompt.md) | פרומפט באנגלית למצגת אקדמית. |
| מסמך architecture היסטורי | `/home/noayo/noa_t/CYBERWORLD: WORLD MODELS FOR SAMPLE EFFICIENT AUTONOMOUS CYBER DEFENSE/CyberWorld-768D (1)/docs/ARCHITECTURE.md` | [ARCHITECTURE.md](../docs/ARCHITECTURE.md) | מתאר Phase 0 ואומר שה־World Model לא נבנה; זהו מסמך ישן/לא מקור למימוש העדכני. |

## 3. קוד ומימושים חשובים

| רכיב | נתיב מוחלט | קישור | קיום/משמעות/אימות |
|---|---|---|---|
| World Model | `/home/noayo/noa_t/CYBERWORLD: WORLD MODELS FOR SAMPLE EFFICIENT AUTONOMOUS CYBER DEFENSE/CyberWorld-768D (1)/src/models/worldmodel.py` | [worldmodel.py](../src/models/worldmodel.py) | קיים: encoder/fusion/RSSM/heads/loss; מימוש המקור למגן, לא תוקף מותאם. |
| RSSM | `/home/noayo/noa_t/CYBERWORLD: WORLD MODELS FOR SAMPLE EFFICIENT AUTONOMOUS CYBER DEFENSE/CyberWorld-768D (1)/src/models/rssm.py` | [rssm.py](../src/models/rssm.py) | קיים: prior/posterior ו־imagination. Smoke ביצע עדכונים קצרים, לא בדיקת fidelity ארוכת טווח. |
| Observation encoders | `/home/noayo/noa_t/CYBERWORLD: WORLD MODELS FOR SAMPLE EFFICIENT AUTONOMOUS CYBER DEFENSE/CyberWorld-768D (1)/src/models/obs_encoders.py` | [obs_encoders.py](../src/models/obs_encoders.py) | Vector ו־Graph קיימים בקוד. Graph smoke היסטורי קיים ב־sibling, לא תוצאות scale ולא attacker. |
| Actor-Critic | `/home/noayo/noa_t/CYBERWORLD: WORLD MODELS FOR SAMPLE EFFICIENT AUTONOMOUS CYBER DEFENSE/CyberWorld-768D (1)/src/models/actorcritic.py` | [actorcritic.py](../src/models/actorcritic.py) | קיים למרחב הפעולות של Blue המקורי. |
| Online driver | `/home/noayo/noa_t/CYBERWORLD: WORLD MODELS FOR SAMPLE EFFICIENT AUTONOMOUS CYBER DEFENSE/CyberWorld-768D (1)/src/online/driver.py` | [driver.py](../src/online/driver.py) | קיים, collector כחול-oriented; עוד לא paired red/blue. |
| Replay | `/home/noayo/noa_t/CYBERWORLD: WORLD MODELS FOR SAMPLE EFFICIENT AUTONOMOUS CYBER DEFENSE/CyberWorld-768D (1)/src/online/replay.py` | [replay.py](../src/online/replay.py) | קיים עבור action/observation arrays של המקור. |
| World Model updater | `/home/noayo/noa_t/CYBERWORLD: WORLD MODELS FOR SAMPLE EFFICIENT AUTONOMOUS CYBER DEFENSE/CyberWorld-768D (1)/src/online/wm_step.py` | [wm_step.py](../src/online/wm_step.py) | קיים; Phase 2 בדק שלושה עדכונים. |
| Actor-Critic updater | `/home/noayo/noa_t/CYBERWORLD: WORLD MODELS FOR SAMPLE EFFICIENT AUTONOMOUS CYBER DEFENSE/CyberWorld-768D (1)/src/online/behaviour_step.py` | [behaviour_step.py](../src/online/behaviour_step.py) | קיים; Phase 2 בדק שלושה עדכונים. |
| Environment factory | `/home/noayo/noa_t/CYBERWORLD: WORLD MODELS FOR SAMPLE EFFICIENT AUTONOMOUS CYBER DEFENSE/CyberWorld-768D (1)/src/sim/env_factory.py` | [env_factory.py](../src/sim/env_factory.py) | קיים; במפורש מקנפג Blue RL ו־Red scripted. |
| Scripted Blue policy helpers | `/home/noayo/noa_t/CYBERWORLD: WORLD MODELS FOR SAMPLE EFFICIENT AUTONOMOUS CYBER DEFENSE/CyberWorld-768D (1)/src/sim/blue_policies.py` | [blue_policies.py](../src/sim/blue_policies.py) | קיים; יש policies סטטיות וחוקיות לפי mask. מדיניות תגובתית לתזה עדיין לא חוברה/נבדקה. |
| Installed Red RL interface | `/home/noayo/noa_t/CyberWorld/CyberWorld-768Dnotzip/cyberwheel/cyberwheel/red_agents/rl_red_agent.py` | [rl_red_agent.py](../../../CyberWorld/CyberWorld-768Dnotzip/cyberwheel/cyberwheel/red_agents/rl_red_agent.py) | קיים ב־runtime sibling; adapter של CyberWheel, לא World Model. |
| Installed Red observation | `/home/noayo/noa_t/CyberWorld/CyberWorld-768Dnotzip/cyberwheel/cyberwheel/observation/red_observation.py` | [red_observation.py](../../../CyberWorld/CyberWorld-768Dnotzip/cyberwheel/cyberwheel/observation/red_observation.py) | קיים; צריך לבדוק leakage/synchronization עם שינויי Blue לפני שימוש למדיניות. |
| Joint CyberWheel step | `/home/noayo/noa_t/CyberWorld/CyberWorld-768Dnotzip/cyberwheel/cyberwheel/cyberwheel_envs/cyberwheel_rl.py` | [cyberwheel_rl.py](../../../CyberWorld/CyberWorld-768Dnotzip/cyberwheel/cyberwheel/cyberwheel_envs/cyberwheel_rl.py) | קיים ב־runtime; Blue לפני Red, rewards/observations לשני הצדדים. לא חובר למודל התזה. |
| CyberWheel reward combiner | `/home/noayo/noa_t/CyberWorld/CyberWorld-768Dnotzip/cyberwheel/cyberwheel/reward/rl_reward.py` | [rl_reward.py](../../../CyberWorld/CyberWorld-768Dnotzip/cyberwheel/cyberwheel/reward/rl_reward.py) | קיים; מחשב reward red/blue בנפרד. אין reward study לתוקף. |
| CyberWheel patch | `/home/noayo/noa_t/CYBERWORLD: WORLD MODELS FOR SAMPLE EFFICIENT AUTONOMOUS CYBER DEFENSE/CyberWorld-768D (1)/cyberwheel_patch/cyberwheel_6e535b5.patch` | [cyberwheel_6e535b5.patch](../cyberwheel_patch/cyberwheel_6e535b5.patch) | קיים; תיקוני תאימות שנועדו לגרסת CyberWheel המקורית. |

## 4. קונפיגורציות, scripts, tests ו־HPC

| קבוצה/פריט | נתיב מוחלט | קישור | מצב/מטרה |
|---|---|---|---|
| configs root | `/home/noayo/noa_t/CYBERWORLD: WORLD MODELS FOR SAMPLE EFFICIENT AUTONOMOUS CYBER DEFENSE/CyberWorld-768D (1)/src/configs` | [src/configs](../src/configs) | קיים; base, experiment/run definitions. |
| vector config | `/home/noayo/noa_t/CYBERWORLD: WORLD MODELS FOR SAMPLE EFFICIENT AUTONOMOUS CYBER DEFENSE/CyberWorld-768D (1)/src/configs/experiment/ez_vector.yaml` | [ez_vector.yaml](../src/configs/experiment/ez_vector.yaml) | קיים; מתכון World Model Vector למגן המקורי. |
| graph config | `/home/noayo/noa_t/CYBERWORLD: WORLD MODELS FOR SAMPLE EFFICIENT AUTONOMOUS CYBER DEFENSE/CyberWorld-768D (1)/src/configs/experiment/ez_graph.yaml` | [ez_graph.yaml](../src/configs/experiment/ez_graph.yaml) | קיים; מתכון Graph למגן המקורי. |
| Phase1 run config | `/home/noayo/noa_t/CYBERWORLD: WORLD MODELS FOR SAMPLE EFFICIENT AUTONOMOUS CYBER DEFENSE/CyberWorld-768D (1)/src/configs/runs/phase1.yaml` | [phase1.yaml](../src/configs/runs/phase1.yaml) | קיים; 15-host experiments. |
| Scale run config | `/home/noayo/noa_t/CYBERWORLD: WORLD MODELS FOR SAMPLE EFFICIENT AUTONOMOUS CYBER DEFENSE/CyberWorld-768D (1)/src/configs/runs/scale.yaml` | [scale.yaml](../src/configs/runs/scale.yaml) | קיים; 25/50/100 scale recipes. |
| Smoke script | `/home/noayo/noa_t/CYBERWORLD: WORLD MODELS FOR SAMPLE EFFICIENT AUTONOMOUS CYBER DEFENSE/CyberWorld-768D (1)/scripts/smoke.sh` | [smoke.sh](../scripts/smoke.sh) | קיים; smoke script עלול לכתוב לשמות תוצאות קבועים. אין להריץ ללא בדיקת targets ואישור. |
| Representation sweep | `/home/noayo/noa_t/CYBERWORLD: WORLD MODELS FOR SAMPLE EFFICIENT AUTONOMOUS CYBER DEFENSE/CyberWorld-768D (1)/scripts/osc.sh` | [osc.sh](../scripts/osc.sh) | קיים; queue/smoke/report למקור. |
| Scaling sweep | `/home/noayo/noa_t/CYBERWORLD: WORLD MODELS FOR SAMPLE EFFICIENT AUTONOMOUS CYBER DEFENSE/CyberWorld-768D (1)/scripts/scale.sh` | [scale.sh](../scripts/scale.sh) | קיים; כולל תפריט scale/ppo/metadata. לא קיימים תוצאות scale מלאות. |
| GNN-PPO script | `/home/noayo/noa_t/CYBERWORLD: WORLD MODELS FOR SAMPLE EFFICIENT AUTONOMOUS CYBER DEFENSE/CyberWorld-768D (1)/scripts/gnnppo.sh` | [gnnppo.sh](../scripts/gnnppo.sh) | קיים; baseline של המגן המקורי, לא attacker baseline. |
| PPO script | `/home/noayo/noa_t/CYBERWORLD: WORLD MODELS FOR SAMPLE EFFICIENT AUTONOMOUS CYBER DEFENSE/CyberWorld-768D (1)/scripts/run_ppo.sh` | [run_ppo.sh](../scripts/run_ppo.sh) | קיים; CyberWheel PPO המקורי למגן. |
| Queue runner | `/home/noayo/noa_t/CYBERWORLD: WORLD MODELS FOR SAMPLE EFFICIENT AUTONOMOUS CYBER DEFENSE/CyberWorld-768D (1)/scripts/run_queue.sh` | [run_queue.sh](../scripts/run_queue.sh) | קיים; queue helper. אינו Slurm batch script בפני עצמו. |
| Slurm/HPC batch scripts | — | לא נמצאו ב־`scripts/` שנבדקו | אין להציג queue shell script כ־HPC job script. דרושים job files עתידיים ואישור HPC. |
| Unit tests | `/home/noayo/noa_t/CYBERWORLD: WORLD MODELS FOR SAMPLE EFFICIENT AUTONOMOUS CYBER DEFENSE/CyberWorld-768D (1)/tests/test_actorcritic_inert.py`, `.../tests/test_gnnppo_inert.py` | [tests](../tests) | קיימים; דוח קודם אומר 13+5 passed. אלה בדיקות רכיבים, לא attacker-vs-defender. לא הופעלו מחדש כעת. |

## 5. תוצאות, logs, checkpoints, data, CSV ו־plots

הנתיבים בטבלה הם תחת runtime sibling `/home/noayo/noa_t/CyberWorld/CyberWorld-768Dnotzip` אלא אם צוין אחרת. **הם קיימים, אך כולם תוצאות smoke של Blue/Red-scripted; אף אחד מהם אינו תוצאת תוקף לומד.**

| Artifact | נתיב מוחלט | קישור | מה מוכיח/לא מוכיח |
|---|---|---|---|
| Vector smoke JSON היסטורי | `/home/noayo/noa_t/CyberWorld/CyberWorld-768Dnotzip/results/osc_smoke_ez_vector/dreamer_osc_smoke_ez_vector_p1_bfssd_perfect_late.json` | [Vector JSON](../../../CyberWorld/CyberWorld-768Dnotzip/results/osc_smoke_ez_vector/dreamer_osc_smoke_ez_vector_p1_bfssd_perfect_late.json) | 15-host, 5 episodes/250 steps; לא crossing לפי הקריטריון. |
| Graph smoke JSON היסטורי | `/home/noayo/noa_t/CyberWorld/CyberWorld-768Dnotzip/results/osc_smoke_ez_graph/dreamer_osc_smoke_ez_graph_p1_bfssd_perfect_late.json` | [Graph JSON](../../../CyberWorld/CyberWorld-768Dnotzip/results/osc_smoke_ez_graph/dreamer_osc_smoke_ez_graph_p1_bfssd_perfect_late.json) | 15-host, 5 episodes/250 steps; episode יחיד הגיע 1,190, אך trailing-10 לא חושב ולא crossing. |
| Unique Phase 2 Vector JSON | `/home/noayo/noa_t/CyberWorld/CyberWorld-768Dnotzip/results/phase2_audit_vector_20261114/dreamer_phase2_audit_vector_20261114_p1_bfssd_perfect_late.json` | [Phase 2 JSON](../../../CyberWorld/CyberWorld-768Dnotzip/results/phase2_audit_vector_20261114/dreamer_phase2_audit_vector_20261114_p1_bfssd_perfect_late.json) | 15-host, 5 episodes/250 steps, seed 20261114, 3 WM/AC updates, 3.35s. לא למדידה של הצלחה. |
| GNN-PPO smoke JSON | `/home/noayo/noa_t/CyberWorld/CyberWorld-768Dnotzip/results/gp_smoke_n15/dreamer_gp_smoke_n15_p1_sd_perfect_random.json` | [GNN-PPO JSON](../../../CyberWorld/CyberWorld-768Dnotzip/results/gp_smoke_n15/dreamer_gp_smoke_n15_p1_sd_perfect_random.json) | 15-host, 3×50=150 steps; baseline smoke בלבד. |
| Vector log | `/home/noayo/noa_t/CyberWorld/CyberWorld-768Dnotzip/results/OSC/logs/smoke_ez_vector.log` | [Vector log](../../../CyberWorld/CyberWorld-768Dnotzip/results/OSC/logs/smoke_ez_vector.log) | מאשר 5 episodes, 250 steps, no crossing. |
| Graph log | `/home/noayo/noa_t/CyberWorld/CyberWorld-768Dnotzip/results/OSC/logs/smoke_ez_graph.log` | [Graph log](../../../CyberWorld/CyberWorld-768Dnotzip/results/OSC/logs/smoke_ez_graph.log) | מאשר 5 episodes, 250 steps, no crossing. |
| GNN-PPO log | `/home/noayo/noa_t/CyberWorld/CyberWorld-768Dnotzip/results/GNNPPO/logs/online_gp_smoke_n15.log` | [GNN-PPO log](../../../CyberWorld/CyberWorld-768Dnotzip/results/GNNPPO/logs/online_gp_smoke_n15.log) | מאשר 3 episodes; אין הערכת policy held-out. |
| GNN-PPO checkpoint | `/home/noayo/noa_t/CyberWorld/CyberWorld-768Dnotzip/checkpoints/phase1/gp_smoke_n15_gnnppo_it00001.pt` | [checkpoint](../../../CyberWorld/CyberWorld-768Dnotzip/checkpoints/phase1/gp_smoke_n15_gnnppo_it00001.pt) | ~151 MB checkpoint של **GNN-PPO למגן**, לא World Model attacker. אין צורך להעלות ל־Claude למצגת. |
| 15-host metadata | `/home/noayo/noa_t/CyberWorld/CyberWorld-768Dnotzip/data/phase1/meta.json`, `arrays.npz`, `edges.json` | [data/phase1](../../../CyberWorld/CyberWorld-768Dnotzip/data/phase1) | קיימים. `arrays.npz` בדוח Phase 2 הוא placeholder של 249 bytes, לא training corpus מלא. |
| Scale artifacts | `/home/noayo/noa_t/CyberWorld/CyberWorld-768Dnotzip/results/SCALE`, `data_n25`, `data_n50`, `data_n100` | **לא נמצאו** | אין תוצאות scale grid/metadata ב־workspace בזמן הבדיקה. |
| CSV scale data | `results/SCALE/controls.tsv`, `TABLE.md/.json` | **לא נמצאו** | תוצרים מתוכננים של scripts, לא נתונים שהושגו. |
| Plots/figures של ניסויי המחקר | `results/FINAL/F*.png/.pdf`, `results/SCALE/fig_*.png/.pdf` | **לא נמצאו** | אין plots מחקריים קיימים לתזה. לא להציג screenshots/figures של paper כאילו הם תוצאות מקומיות. |
| Paper PDF מקומי | `/home/noayo/noa_t/CYBERWORLD: WORLD MODELS FOR SAMPLE EFFICIENT AUTONOMOUS CYBER DEFENSE/2609.31893v1.pdf` | [2609.31893v1.pdf](../../2609.31893v1.pdf) | קיים; מאמר מקור, לא תוצאת ניסוי מקומית. גם [arXiv PDF](https://arxiv.org/pdf/2609.31893) ציבורי. |

### מקור ציבורי/URL

- מאמר: https://arxiv.org/abs/2609.31893 וה־PDF: https://arxiv.org/pdf/2609.31893.
- README של artifact אנונימי: https://anonymous.4open.science/r/CyberWorld-768D/README.md.
- קבצים מקומיים, logs, checkpoint ודוחות אינם ידועים כ־web-accessible. אין להמציא להם URL; השתמשו בנתיבי ה־HPC בטבלה.

## 6. הורדת מסמכים למחשב אישי

אפשר לאסוף את שלושת מסמכי ה־handoff לתיקייה שטוחה ב־home בשרת, ואז להוריד אותה דרך ה־login host הרשמי של האוניברסיטה. יש להחליף את placeholder של ה־host; לא זוהה כאן מהו שם login host הציבורי, ואין להשתמש בשם compute node מהטרמינל כתחליף.

בטרמינל השרת:

```bash
mkdir -p "$HOME/thesis_presentation_handoff"
cp '/home/noayo/noa_t/CYBERWORLD: WORLD MODELS FOR SAMPLE EFFICIENT AUTONOMOUS CYBER DEFENSE/CyberWorld-768D (1)/docs/thesis_progress_summary_he.md' "$HOME/thesis_presentation_handoff/"
cp '/home/noayo/noa_t/CYBERWORLD: WORLD MODELS FOR SAMPLE EFFICIENT AUTONOMOUS CYBER DEFENSE/CyberWorld-768D (1)/docs/thesis_file_index.md' "$HOME/thesis_presentation_handoff/"
cp '/home/noayo/noa_t/CYBERWORLD: WORLD MODELS FOR SAMPLE EFFICIENT AUTONOMOUS CYBER DEFENSE/CyberWorld-768D (1)/docs/claude_presentation_prompt.md' "$HOME/thesis_presentation_handoff/"
```

במחשב האישי, עם OpenSSH ו־login host שקיבלת מהאוניברסיטה:

```bash
scp -r <BGU_USERNAME>@<BGU_HPC_LOGIN_HOST>:~/thesis_presentation_handoff ./
```

לגישה מתוך VS Code Remote SSH אפשר גם לפתוח את שלושת הקבצים בתיקיית הפרויקט ולהשתמש ב־Download מתוך Explorer/תפריט הקובץ, או להעביר את מסמכי ההגשה דרך כלי ההעברה המאושר של האוניברסיטה.

## 7. קבצים להעלאה ל־Claude

כדי ש־Claude יבנה מצגת על סמך ראיות ולא ינחש, העלי:

1. `docs/thesis_progress_summary_he.md` ו־`docs/thesis_file_index.md` מהתיקייה שמופיעה ב־Explorer.
2. `docs/03_scalability_representation_audit.md` ו־`docs/04_attacker_adaptation_design.md` מאותה תיקייה.
3. `docs/01_cluster_audit.md` ו־`docs/02_cyberworld_architecture.md` מה־runtime sibling; אלה מסמכי Phase 1/2.
4. `RESEARCH_PROGRESS.md`, `CYBERWORLD_CODE_WALKTHROUGH.md`, `CYBERWORLD_HYPERPARAMETERS.md`, `PRESENTATION_NOTES.md` מה־runtime sibling, אם נדרש פירוט נוסף.
5. שלושת ה־JSON smoke ותוצאות/לוגים המקושרים בסעיף 5. צרפי את ה־logs אם נדרש לאמת timeline ו־runtime.
6. מאמר PDF המקומי או השתמשי בקישור arXiv הציבורי.
7. אין צורך להעלות checkpoint של 151MB; הוא אינו תוקף World Model ואינו נחוץ למצגת.
8. כרגע אין CSV/plots scale של התזה. אם Claude מבקש Figure, להשתמש בדיאגרמות המקוריות או ליצור תרשים סטטוס חדש רק על סמך מספרי ה־smoke שלמעלה, ולסמן אותו בבירור כ־smoke ולא כתוצאה מחקרית.
