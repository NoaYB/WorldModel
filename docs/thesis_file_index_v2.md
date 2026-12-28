# אינדקס קבצים, תוצאות ומיקומי עבודה — CyberWorld MSc thesis

**תאריך ביקורת:** 16 בנובמבר 2026  
**Workspace root:** `/home/noayo/noa_t`  
**מסמך זה הוא גרסה חדשה.** שמות הקבצים המבוקשים ללא suffix כבר קיימים; כדי לא לדרוס אותם נוצרו שלושת המסמכים החדשים עם `_v2`.

## סטטוס קצר

- **תיקיית המקור/מסמכי ההגשה (ה־checkout המופיע בפרויקט):** `/home/noayo/noa_t/CYBERWORLD: WORLD MODELS FOR SAMPLE EFFICIENT AUTONOMOUS CYBER DEFENSE/CyberWorld-768D (1)`
- **תיקיית runtime, דוחות Phase 1/2, תוצאות ו־CyberWheel מותקן:** `/home/noayo/noa_t/CyberWorld/CyberWorld-768Dnotzip`
- **CyberBattleSim נפרד:** `/home/noayo/noa_t/CyberBattleSim`
- לא ידוע על URL ציבורי לקבצים המקומיים, דוחות, logs, checkpoints או results. לא הומצאו קישורים. קישור ציבורי מאומת קיים למאמר ול־README הציבורי של artifact.
- לפי הדוחות והקבצים שנסקרו: **Phase 5 לא התחיל**; Phase 4 הוא design document בלבד.
- הקובץ היחיד בתיקיית checkpoints שנמצא בבדיקת runtime הוא checkpoint של GNN-PPO למגן, לא תוקף ולא World Model attacker. לא נמצאו CSV/TSV של sweep או plots מחקריים.

לפתיחת קובץ מקומי ב־HPC השתמשו למשל ב־`less '/absolute/path/file'`; לרשימת תיקייה `ls -lah '/absolute/path'`. נתיב מקומי אינו URL ואינו נגיש דרך דפדפן ציבורי.

## 1. תיקיות ו־checkouts

| רכיב | נתיב מוחלט ב־HPC | קיים? | URL ציבורי | תפקיד/מצב ראיות |
|---|---|---:|---|---|
| Workspace | `/home/noayo/noa_t` | כן | אין | מכיל את שלושת checkouts/תיקיות הפרויקט הבאים. |
| CyberWorld source ו־handoff checkout | `/home/noayo/noa_t/CYBERWORLD: WORLD MODELS FOR SAMPLE EFFICIENT AUTONOMOUS CYBER DEFENSE/CyberWorld-768D (1)` | כן | אין URL שמאמת עותק זה | מקור קוד, configs, scripts, tests, Phase 3/4 ומסמכי ההגשה. אין בו את ה־runtime results שנמצאו ב־sibling. Git provenance אינו מאמת byte-for-byte מול artifact האנונימי. [README](../README.md) |
| Source docs | `/home/noayo/noa_t/CYBERWORLD: WORLD MODELS FOR SAMPLE EFFICIENT AUTONOMOUS CYBER DEFENSE/CyberWorld-768D (1)/docs` | כן | אין | ארכיטקטורה, audits ותכנון. קובצי handoff מקוריים קיימים, ולכן גרסאות חדשות נשמרו עם `_v2`. |
| Runtime/results checkout | `/home/noayo/noa_t/CyberWorld/CyberWorld-768Dnotzip` | כן | אין URL ציבורי | Checkout ששימש בדוחות Phase 1/2; כולל `.venvs`, CyberWheel מותקן, logs, results, checkpoint ונתוני 15-host. לא לנקות/לאפס; קיימים שינויים וקבצים לא־tracked לפי Phase 1 audit. [README runtime](../../../CyberWorld/CyberWorld-768Dnotzip/README.md) |
| CyberWheel runtime | `/home/noayo/noa_t/CyberWorld/CyberWorld-768Dnotzip/cyberwheel` | כן | מקור upstream: [ORNL/Cyberwheel](https://github.com/ORNL/cyberwheel) | לפי Phase 1, checkout על commit `6e535b5` עם שינויים מקומיים ו־configs. `CyberwheelRL` תומך בממשק שני roles; צעד הסביבה מפעיל Blue לפני Red. אין חיבור למידת Red של CyberWorld. |
| Patch והגדרות CyberWheel | `/home/noayo/noa_t/CYBERWORLD: WORLD MODELS FOR SAMPLE EFFICIENT AUTONOMOUS CYBER DEFENSE/CyberWorld-768D (1)/cyberwheel_patch` | כן | אין | Patch ו־YAML-ים עבור הרצות ההגנה המקוריות; אינו checkout runtime מלא. |
| CyberBattleSim | `/home/noayo/noa_t/CyberBattleSim` | כן | [Microsoft CyberBattleSim](https://github.com/microsoft/CyberBattleSim) | פרויקט נפרד עם artifacts/scripts Qwen מהעבודה הקודמת. לא נמצא בו CyberWorld RSSM attacker אינטגרטיבי, ואין להשתמש בנוכחותו כראיה לתוקף World Model. Phase 1 מדווח שלא נבדק. |

## 2. מסמכי מחקר ודוחות

| מסמך | נתיב מוחלט ב־HPC | קיים? | קישור/URL | סוג ראיה |
|---|---|---:|---|---|
| Phase 1 — cluster audit | `/home/noayo/noa_t/CyberWorld/CyberWorld-768Dnotzip/docs/01_cluster_audit.md` | כן | [פתח ב־workspace](../../../CyberWorld/CyberWorld-768Dnotzip/docs/01_cluster_audit.md) | audit מ־14.11.2026: סביבות, Slurm/GPU, repos, קבצים. לא ריצה חדשה/אימות חי. |
| Phase 2 — architecture/smoke באנגלית | `/home/noayo/noa_t/CyberWorld/CyberWorld-768Dnotzip/docs/02_cyberworld_architecture.md` | כן | [פתח ב־workspace](../../../CyberWorld/CyberWorld-768Dnotzip/docs/02_cyberworld_architecture.md) | מתעד Vector smoke ייחודי ב־15 hosts, 250 steps, תוצאות ומגבלות. |
| Phase 2 — עברית | `/home/noayo/noa_t/CyberWorld/CyberWorld-768Dnotzip/docs/02_cyberworld_architecture_he.md` | כן | [פתח ב־workspace](../../../CyberWorld/CyberWorld-768Dnotzip/docs/02_cyberworld_architecture_he.md) | תרגום/הסבר Phase 2. |
| Phase 3 — audit ב־source checkout | `/home/noayo/noa_t/CYBERWORLD: WORLD MODELS FOR SAMPLE EFFICIENT AUTONOMOUS CYBER DEFENSE/CyberWorld-768D (1)/docs/03_scalability_representation_audit.md` | כן | [03_scalability_representation_audit.md](03_scalability_representation_audit.md) | ביקורת scale/representation/role interfaces, ללא ניסוי. |
| Phase 3 — עותק runtime | `/home/noayo/noa_t/CyberWorld/CyberWorld-768Dnotzip/docs/03_scalability_representation_audit.md` | כן לפי תוצאות ה־workspace search | [פתח ב־workspace](../../../CyberWorld/CyberWorld-768Dnotzip/docs/03_scalability_representation_audit.md) | עותק קודם/ארוך יותר; השתמשו במסמך ה־source checkout כמקור handoff. |
| Phase 4 — paired-role design ב־source checkout | `/home/noayo/noa_t/CYBERWORLD: WORLD MODELS FOR SAMPLE EFFICIENT AUTONOMOUS CYBER DEFENSE/CyberWorld-768D (1)/docs/04_attacker_adaptation_design.md` | כן | [04_attacker_adaptation_design.md](04_attacker_adaptation_design.md) | proposal בלבד; לא מימוש, סימולציה או אימון. |
| Phase 4 — runtime copy | `/home/noayo/noa_t/CyberWorld/CyberWorld-768Dnotzip/docs/04_attacker_adaptation_design.md` | כן לפי תוצאות ה־workspace search | [פתח ב־workspace](../../../CyberWorld/CyberWorld-768Dnotzip/docs/04_attacker_adaptation_design.md) | עותק קודם של design. |
| Progress report חדש בעברית | `/home/noayo/noa_t/CYBERWORLD: WORLD MODELS FOR SAMPLE EFFICIENT AUTONOMOUS CYBER DEFENSE/CyberWorld-768D (1)/docs/thesis_progress_summary_he_v2.md` | כן, נוצר כעת | [thesis_progress_summary_he_v2.md](thesis_progress_summary_he_v2.md) | audit מקיף וסטטוס; לא מכיל תוצאות ניסוי חדשות. |
| File index חדש | `/home/noayo/noa_t/CYBERWORLD: WORLD MODELS FOR SAMPLE EFFICIENT AUTONOMOUS CYBER DEFENSE/CyberWorld-768D (1)/docs/thesis_file_index_v2.md` | כן, נוצר כעת | [thesis_file_index_v2.md](thesis_file_index_v2.md) | מסמך זה; נתיבים וסטטוס artifacts. |
| Claude prompt חדש | `/home/noayo/noa_t/CYBERWORLD: WORLD MODELS FOR SAMPLE EFFICIENT AUTONOMOUS CYBER DEFENSE/CyberWorld-768D (1)/docs/claude_presentation_prompt_v2.md` | כן, נוצר כעת | [claude_presentation_prompt_v2.md](claude_presentation_prompt_v2.md) | prompt standalone למצגת 9 שקפים. |
| RESEARCH_PROGRESS | `/home/noayo/noa_t/CyberWorld/CyberWorld-768Dnotzip/RESEARCH_PROGRESS.md` | כן | [פתח ב־workspace](../../../CyberWorld/CyberWorld-768Dnotzip/RESEARCH_PROGRESS.md) | יומן היסטורי הכולל smoke notes; יש להעדיף Phase 1/2 ו־Phase 3/4 לתמונת סטטוס עדכנית יותר. |
| Code walkthrough | `/home/noayo/noa_t/CyberWorld/CyberWorld-768Dnotzip/CYBERWORLD_CODE_WALKTHROUGH.md` | כן | [פתח ב־workspace](../../../CyberWorld/CyberWorld-768Dnotzip/CYBERWORLD_CODE_WALKTHROUGH.md) | תיאור מפורט של ארכיטקטורת ההגנה וה־smoke. |
| Hyperparameter notes | `/home/noayo/noa_t/CyberWorld/CyberWorld-768Dnotzip/CYBERWORLD_HYPERPARAMETERS.md` | כן | [פתח ב־workspace](../../../CyberWorld/CyberWorld-768Dnotzip/CYBERWORLD_HYPERPARAMETERS.md) | מפריד paper/config/smoke; לא תוצאות תוקף. |
| Presentation notes קודמות | `/home/noayo/noa_t/CyberWorld/CyberWorld-768Dnotzip/PRESENTATION_NOTES.md` | כן לפי workspace inventory | [פתח ב־workspace](../../../CyberWorld/CyberWorld-768Dnotzip/PRESENTATION_NOTES.md) | שקפים קודמים על מערכת ההגנה המקורית. |
| CyberBattleSim adaptation plan | `/home/noayo/noa_t/CyberWorld/CyberWorld-768Dnotzip/CYBERBATTLESIM_ADAPTATION_PLAN.md` | כן | [פתח ב־workspace](../../../CyberWorld/CyberWorld-768Dnotzip/CYBERBATTLESIM_ADAPTATION_PLAN.md) | ניתוח קודם בלבד; אינו proof of integration, ואין בו החלטה לשנות simulator. |
| Historical ARCHITECTURE | `/home/noayo/noa_t/CYBERWORLD: WORLD MODELS FOR SAMPLE EFFICIENT AUTONOMOUS CYBER DEFENSE/CyberWorld-768D (1)/docs/ARCHITECTURE.md` | כן | [ARCHITECTURE.md](ARCHITECTURE.md) | מסמך Phase 0 ישן הטוען ש־World Model לא נבנה; לא לשימוש כתיאור המימוש העדכני. |
| CyberWorld paper PDF מקומי | `/home/noayo/noa_t/CYBERWORLD: WORLD MODELS FOR SAMPLE EFFICIENT AUTONOMOUS CYBER DEFENSE/2609.31893v1.pdf` | מדווח כקיים במסמכי הפרויקט | [PDF ב־arXiv](https://arxiv.org/pdf/2609.31893) | מאמר המקור, לא תוצאה מקומית. |
| Paper abstract | — | כן, URL ציבורי | https://arxiv.org/abs/2609.31893 | המקור לתוצאות המחקר המקורי על מגן. |
| Artifact README | — | כן, URL ציבורי | https://anonymous.4open.science/r/CyberWorld-768D/README.md | README ציבורי שנקשר מהמאמר; אינו מוכיח שה־checkout המקומי byte-identical. |

## 3. קוד מימוש חשוב — CyberWorld המקורי

כל הנתיבים בטבלה זו תחת source checkout: `/home/noayo/noa_t/CYBERWORLD: WORLD MODELS FOR SAMPLE EFFICIENT AUTONOMOUS CYBER DEFENSE/CyberWorld-768D (1)`. הם קיימים בקוד שנבדק; **תוכנם הוא בעיקר pipeline מגן, לא התאמת Red**. תוצאות smoke מאמתות רק execution מוגבל של חלק מהמסלול.

| רכיב/קובץ | נתיב מוחלט ב־HPC | קיים? | מטרת הקובץ | ראיית תוצאה/קישור |
|---|---|---:|---|---|
| World Model | `/home/noayo/noa_t/CYBERWORLD: WORLD MODELS FOR SAMPLE EFFICIENT AUTONOMOUS CYBER DEFENSE/CyberWorld-768D (1)/src/models/worldmodel.py` | כן | encoder/fusion/RSSM/heads/loss; מחווט לקלטי Blue המקוריים. | [worldmodel.py](../src/models/worldmodel.py); smoke קצר במודל המקורי בלבד. |
| RSSM | `/home/noayo/noa_t/CYBERWORLD: WORLD MODELS FOR SAMPLE EFFICIENT AUTONOMOUS CYBER DEFENSE/CyberWorld-768D (1)/src/models/rssm.py` | כן | latent state, posterior/prior, imagined rollouts ו־KL. | [rssm.py](../src/models/rssm.py); אין fidelity ארוך טווח מאומת. |
| Prediction heads | `/home/noayo/noa_t/CYBERWORLD: WORLD MODELS FOR SAMPLE EFFICIENT AUTONOMOUS CYBER DEFENSE/CyberWorld-768D (1)/src/models/heads.py` | כן | state/reward/continue ועוד optional heads. | [heads.py](../src/models/heads.py); לא כל הראשיים הופעלו ב־smoke. |
| Vector/Graph encoders | `/home/noayo/noa_t/CYBERWORLD: WORLD MODELS FOR SAMPLE EFFICIENT AUTONOMOUS CYBER DEFENSE/CyberWorld-768D (1)/src/models/obs_encoders.py` | כן | NodeTokenEncoder ו־GraphNodeEncoder; graph משתמש edge_index. | [obs_encoders.py](../src/models/obs_encoders.py); smoke ישן נפרד ל־Graph, לא attacker study. |
| Actor-Critic | `/home/noayo/noa_t/CYBERWORLD: WORLD MODELS FOR SAMPLE EFFICIENT AUTONOMOUS CYBER DEFENSE/CyberWorld-768D (1)/src/models/actorcritic.py` | כן | Actor categorical policy ו־Critic/returns/loss. | [actorcritic.py](../src/models/actorcritic.py); component checks/updates קצרות בלבד. |
| Online driver | `/home/noayo/noa_t/CYBERWORLD: WORLD MODELS FOR SAMPLE EFFICIENT AUTONOMOUS CYBER DEFENSE/CyberWorld-768D (1)/src/online/driver.py` | כן | איסוף פרקים, replay, online WM/behaviour loop; Blue-specific. | [driver.py](../src/online/driver.py); Phase 2 smoke ל־Vector בלבד. |
| Replay | `/home/noayo/noa_t/CYBERWORLD: WORLD MODELS FOR SAMPLE EFFICIENT AUTONOMOUS CYBER DEFENSE/CyberWorld-768D (1)/src/online/replay.py` | כן | episode arrays, sequence windows, action vocabulary קפוא. | [replay.py](../src/online/replay.py); אין schema Red. |
| WM stepper | `/home/noayo/noa_t/CYBERWORLD: WORLD MODELS FOR SAMPLE EFFICIENT AUTONOMOUS CYBER DEFENSE/CyberWorld-768D (1)/src/online/wm_step.py` | כן | loss/backprop/AdamW של World Model. | [wm_step.py](../src/online/wm_step.py); 3 updates ב־Phase 2 smoke. |
| Behaviour stepper | `/home/noayo/noa_t/CYBERWORLD: WORLD MODELS FOR SAMPLE EFFICIENT AUTONOMOUS CYBER DEFENSE/CyberWorld-768D (1)/src/online/behaviour_step.py` | כן | imagined rollout ועדכוני Actor/Critic. | [behaviour_step.py](../src/online/behaviour_step.py); 3 updates ב־Phase 2 smoke. |
| Env factory | `/home/noayo/noa_t/CYBERWORLD: WORLD MODELS FOR SAMPLE EFFICIENT AUTONOMOUS CYBER DEFENSE/CyberWorld-768D (1)/src/sim/env_factory.py` | כן | כרגע Blue RL-enabled ו־Red scripted; בניית CyberWheel. | [env_factory.py](../src/sim/env_factory.py); מוכיח שה־wrapper עדיין בתפקידים המקוריים. |
| Env server/protocol | `/home/noayo/noa_t/CYBERWORLD: WORLD MODELS FOR SAMPLE EFFICIENT AUTONOMOUS CYBER DEFENSE/CyberWorld-768D (1)/src/sim/env_server.py` | כן | CyberWheel server, JSON-lines, Blue observation/action mask. | [env_server.py](../src/sim/env_server.py); אין paired Red contract. |
| Observation adapter | `/home/noayo/noa_t/CYBERWORLD: WORLD MODELS FOR SAMPLE EFFICIENT AUTONOMOUS CYBER DEFENSE/CyberWorld-768D (1)/src/obs/adapters/cyberwheel.py` | כן | ממפה מצב CyberWheel לתצפית Blue `[N,5]` ול־topology. | [cyberwheel.py](../src/obs/adapters/cyberwheel.py); לא מתאים אוטומטית לתצפית Red. |
| Sequence builder | `/home/noayo/noa_t/CYBERWORLD: WORLD MODELS FOR SAMPLE EFFICIENT AUTONOMOUS CYBER DEFENSE/CyberWorld-768D (1)/src/data/sequences.py` | כן | arrays, shifted previous action, reward/continue targets למגן. | [sequences.py](../src/data/sequences.py); לא הותאם ל־Red. |
| Blue scripted helpers | `/home/noayo/noa_t/CYBERWORLD: WORLD MODELS FOR SAMPLE EFFICIENT AUTONOMOUS CYBER DEFENSE/CyberWorld-768D (1)/src/sim/blue_policies.py` | כן | policies קבועים וחוקיים לפי Blue mask, כולל `DeployThenStop`. | [blue_policies.py](../src/sim/blue_policies.py); helper קיים, אבל policy תגובתי לתזה לא חובר/נבדק. |

## 4. קונפיגורציות, scripts, tests, HPC

| פריט | נתיב מוחלט ב־HPC | קיים? | תפקיד / אימות |
|---|---|---:|---|
| כל configs | `/home/noayo/noa_t/CYBERWORLD: WORLD MODELS FOR SAMPLE EFFICIENT AUTONOMOUS CYBER DEFENSE/CyberWorld-768D (1)/src/configs` | כן | `base`, experiment and run configs; recipes אינם תוצאות. |
| Vector experiment config | `/home/noayo/noa_t/CYBERWORLD: WORLD MODELS FOR SAMPLE EFFICIENT AUTONOMOUS CYBER DEFENSE/CyberWorld-768D (1)/src/configs/experiment/ez_vector.yaml` | כן | מתכון World Model Vector של המקור/מגן. |
| Graph experiment config | `/home/noayo/noa_t/CYBERWORLD: WORLD MODELS FOR SAMPLE EFFICIENT AUTONOMOUS CYBER DEFENSE/CyberWorld-768D (1)/src/configs/experiment/ez_graph.yaml` | כן | מתכון Graph של המקור/מגן. |
| 15-host run matrix | `/home/noayo/noa_t/CYBERWORLD: WORLD MODELS FOR SAMPLE EFFICIENT AUTONOMOUS CYBER DEFENSE/CyberWorld-768D (1)/src/configs/runs/phase1.yaml` | כן | תרחישי CyberWheel מקוריים; לא תצורות attacker adaptation. |
| 25/50/100 scale matrix | `/home/noayo/noa_t/CYBERWORLD: WORLD MODELS FOR SAMPLE EFFICIENT AUTONOMOUS CYBER DEFENSE/CyberWorld-768D (1)/src/configs/runs/scale.yaml` | כן | recipe לגדלים; לא מעיד על ריצות שהושלמו. |
| Smoke script | `/home/noayo/noa_t/CYBERWORLD: WORLD MODELS FOR SAMPLE EFFICIENT AUTONOMOUS CYBER DEFENSE/CyberWorld-768D (1)/scripts/smoke.sh` | כן | עשוי לכתוב בשמות פלט קבועים; לא הורץ כחלק מהביקורת. |
| WM entry script | `/home/noayo/noa_t/CYBERWORLD: WORLD MODELS FOR SAMPLE EFFICIENT AUTONOMOUS CYBER DEFENSE/CyberWorld-768D (1)/scripts/wm.sh` | כן | dispatch לסימולטור/learner; לא הופעל בדוח זה. |
| Scale script | `/home/noayo/noa_t/CYBERWORLD: WORLD MODELS FOR SAMPLE EFFICIENT AUTONOMOUS CYBER DEFENSE/CyberWorld-768D (1)/scripts/scale.sh` | כן | data/control/config/queue recipe; לא ריצת scale שהושלמה. |
| GNN-PPO script | `/home/noayo/noa_t/CYBERWORLD: WORLD MODELS FOR SAMPLE EFFICIENT AUTONOMOUS CYBER DEFENSE/CyberWorld-768D (1)/scripts/gnnppo.sh` | כן | baseline מקור Blue, לא Red attacker baseline. |
| PPO script | `/home/noayo/noa_t/CYBERWORLD: WORLD MODELS FOR SAMPLE EFFICIENT AUTONOMOUS CYBER DEFENSE/CyberWorld-768D (1)/scripts/run_ppo.sh` | כן | PPO של CyberWheel למגן המקורי. |
| Queue runner | `/home/noayo/noa_t/CYBERWORLD: WORLD MODELS FOR SAMPLE EFFICIENT AUTONOMOUS CYBER DEFENSE/CyberWorld-768D (1)/scripts/run_queue.sh` | כן | מפעיל queue, **אינו** Slurm batch file בפני עצמו. |
| Unit-test sources | `/home/noayo/noa_t/CYBERWORLD: WORLD MODELS FOR SAMPLE EFFICIENT AUTONOMOUS CYBER DEFENSE/CyberWorld-768D (1)/tests/test_actorcritic_inert.py` ו־`/home/noayo/noa_t/CYBERWORLD: WORLD MODELS FOR SAMPLE EFFICIENT AUTONOMOUS CYBER DEFENSE/CyberWorld-768D (1)/tests/test_gnnppo_inert.py` | כן | דוח Phase 2 מדווח 13+5 checks שעברו. לא בדיקות attacker pairing; לא הורצו מחדש. |
| HPC/Slurm job files | חיפוש תחת `/home/noayo/noa_t/CYBERWORLD: WORLD MODELS FOR SAMPLE EFFICIENT AUTONOMOUS CYBER DEFENSE/CyberWorld-768D (1)` עבור `*.sbatch`, `*slurm*`, `*.pbs`, `*job*.sh` | לא נמצאו בחיפוש שבוצע | אל תציגו `run_queue.sh` כ־scheduler job script. יש לפעול לפי נהלי BGU HPC לפני הגשות עתידיות. |

## 5. CyberWheel Red/Blue interfaces ו־patch

| קובץ/תיקייה | נתיב מוחלט ב־HPC | קיים? | תפקיד / ראיות |
|---|---|---:|---|
| Red RL simulator adapter | `/home/noayo/noa_t/CyberWorld/CyberWorld-768Dnotzip/cyberwheel/cyberwheel/red_agents/rl_red_agent.py` | כן | ממשק CyberWheel ל־Red; אינו World Model או policy מאומן. |
| Red observation | `/home/noayo/noa_t/CyberWorld/CyberWorld-768Dnotzip/cyberwheel/cyberwheel/observation/red_observation.py` | כן | תצפית Red נפרדת; עוד לא חוברה/אומתה ב־pipeline של התזה. |
| Red discrete action/mask | `/home/noayo/noa_t/CyberWorld/CyberWorld-768Dnotzip/cyberwheel/cyberwheel/red_agents/action_space/red_discrete.py` | כן | action-space/mask של הסימולטור. התאמה לדינמיות/סנכרון אחרי פעולות Blue עדיין פתוחה. |
| Joint environment API | `/home/noayo/noa_t/CyberWorld/CyberWorld-768Dnotzip/cyberwheel/cyberwheel/cyberwheel_envs/cyberwheel_rl.py` | כן | accepts role actions; Blue acts before Red; אין test paired עם CyberWorld learner. |
| Separate reward logic | `/home/noayo/noa_t/CyberWorld/CyberWorld-768Dnotzip/cyberwheel/cyberwheel/reward/rl_reward.py` | כן | reward components נפרדים; אין בחירה/אימות של Red thesis metric. |
| CyberWheel patch source | `/home/noayo/noa_t/CYBERWORLD: WORLD MODELS FOR SAMPLE EFFICIENT AUTONOMOUS CYBER DEFENSE/CyberWorld-768D (1)/cyberwheel_patch/cyberwheel_6e535b5.patch` | כן | patch לתאימות למקור CyberWorld; לא role-reversal implementation. |

## 6. תוצאות, logs, checkpoint, data, CSV ו־plots

הפריטים להלן נמצאו בסריקת runtime checkout ב־16.11.2026. **כל result JSON/log הוא של תצורת Blue learner מול Red scripted; לא של תוקף לומד.**

| Artifact | נתיב מוחלט ב־HPC | קיים? | קישור/URL | מה הוא מאמת ומה לא |
|---|---|---:|---|---|
| Phase 2 Vector result JSON | `/home/noayo/noa_t/CyberWorld/CyberWorld-768Dnotzip/results/phase2_audit_vector_20261114/dreamer_phase2_audit_vector_20261114_p1_bfssd_perfect_late.json` | כן | [פתח תוצאה](../../../CyberWorld/CyberWorld-768Dnotzip/results/phase2_audit_vector_20261114/dreamer_phase2_audit_vector_20261114_p1_bfssd_perfect_late.json) | N=15; 5 episodes/250 steps; seed 20261114; 3 WM/AC updates; returns/losses קיימים. לא crossing, לא G3, לא checkpoint WM. |
| Earlier Vector smoke JSON | `/home/noayo/noa_t/CyberWorld/CyberWorld-768Dnotzip/results/osc_smoke_ez_vector/dreamer_osc_smoke_ez_vector_p1_bfssd_perfect_late.json` | כן | [פתח תוצאה](../../../CyberWorld/CyberWorld-768Dnotzip/results/osc_smoke_ez_vector/dreamer_osc_smoke_ez_vector_p1_bfssd_perfect_late.json) | 15-host, חמש returns, 250 steps; log מדווח never crossed. |
| Earlier Graph smoke JSON | `/home/noayo/noa_t/CyberWorld/CyberWorld-768Dnotzip/results/osc_smoke_ez_graph/dreamer_osc_smoke_ez_graph_p1_bfssd_perfect_late.json` | כן | [פתח תוצאה](../../../CyberWorld/CyberWorld-768Dnotzip/results/osc_smoke_ez_graph/dreamer_osc_smoke_ez_graph_p1_bfssd_perfect_late.json) | 15-host, חמש returns; אחת 1,190 מעל control 986.7, אך אין crossing trailing-10; אין הצלחת למידה מוכחת. |
| GNN-PPO smoke JSON | `/home/noayo/noa_t/CyberWorld/CyberWorld-768Dnotzip/results/gp_smoke_n15/dreamer_gp_smoke_n15_p1_sd_perfect_random.json` | כן | [פתח תוצאה](../../../CyberWorld/CyberWorld-768Dnotzip/results/gp_smoke_n15/dreamer_gp_smoke_n15_p1_sd_perfect_random.json) | 15-host, 3 episodes/150 steps; Blue baseline smoke בלבד. |
| Vector log | `/home/noayo/noa_t/CyberWorld/CyberWorld-768Dnotzip/results/OSC/logs/smoke_ez_vector.log` | כן | [פתח log](../../../CyberWorld/CyberWorld-768Dnotzip/results/OSC/logs/smoke_ez_vector.log) | Original smoke run, five episodes, never crossed control. |
| Graph log | `/home/noayo/noa_t/CyberWorld/CyberWorld-768Dnotzip/results/OSC/logs/smoke_ez_graph.log` | כן | [פתח log](../../../CyberWorld/CyberWorld-768Dnotzip/results/OSC/logs/smoke_ez_graph.log) | Verify original Graph smoke statement/returns. |
| GNN-PPO log | `/home/noayo/noa_t/CyberWorld/CyberWorld-768Dnotzip/results/GNNPPO/logs/online_gp_smoke_n15.log` | כן | [פתח log](../../../CyberWorld/CyberWorld-768Dnotzip/results/GNNPPO/logs/online_gp_smoke_n15.log) | Three episode execution; no held-out eval. |
| GNN-PPO checkpoint | `/home/noayo/noa_t/CyberWorld/CyberWorld-768Dnotzip/checkpoints/phase1/gp_smoke_n15_gnnppo_it00001.pt` | כן, 151,379,622 bytes | [workspace path](../../../CyberWorld/CyberWorld-768Dnotzip/checkpoints/phase1/gp_smoke_n15_gnnppo_it00001.pt) | Baseline checkpoint of **Blue GNN-PPO**; not attacker, not World Model checkpoint. Avoid uploading to Claude unless specifically required. |
| 15-host metadata | `/home/noayo/noa_t/CyberWorld/CyberWorld-768Dnotzip/data/phase1/meta.json` | כן | [meta.json](../../../CyberWorld/CyberWorld-768Dnotzip/data/phase1/meta.json) | Metadata/config/action vocab; not proof of scale. |
| 15-host edge list | `/home/noayo/noa_t/CyberWorld/CyberWorld-768Dnotzip/data/phase1/edges.json` | כן | [edges.json](../../../CyberWorld/CyberWorld-768Dnotzip/data/phase1/edges.json) | Graph metadata ל־15-host ordering. אינו מוכיח Graph schema גלוי ל־Red. |
| arrays.npz | `/home/noayo/noa_t/CyberWorld/CyberWorld-768Dnotzip/data/phase1/arrays.npz` | כן, 249 bytes בדיקה זו | [arrays.npz](../../../CyberWorld/CyberWorld-768Dnotzip/data/phase1/arrays.npz) | Placeholder קטן, לא corpus מלא לאימון. |
| Scale data/results | `/home/noayo/noa_t/CyberWorld/CyberWorld-768Dnotzip/data_n25`, `/home/noayo/noa_t/CyberWorld/CyberWorld-768Dnotzip/data_n50`, `/home/noayo/noa_t/CyberWorld/CyberWorld-768Dnotzip/data_n100`, `/home/noayo/noa_t/CyberWorld/CyberWorld-768Dnotzip/results/SCALE` | לא נמצאו בביקורת Phase 3 | אין | אין scale run/CSV/metadata שניתן לייחס להשלמת sweep. |
| CSV/TSV sweep outputs | `.../results/SCALE/controls.tsv`, `.../results/FINAL/T1..T4.json`, `.md` | לא נמצאו | אין | Outputs המוזכרים ב־README/scripts כמתוכננים, לא תוצאות שנמצאו. |
| Generated thesis figures | `.../results/FINAL/F1..F5` ו־`.../results/FINAL/paper/` | לא נמצאו | אין | אין plots מחקריים מקומיים שניתן להציג כתוצאות. אפשר להציג דיאגרמות ארכיטקטורה וסטטוס שנבנו להצגה, בלי להציגן כתוצאות ניסוי. |

## 7. קבצים להעלאה ל־Claude

כדי לאפשר הכנת מצגת מבוססת ראיות, העלו את הקבצים הבאים (לא את כל ה־checkout):

1. `thesis_progress_summary_he_v2.md`, `thesis_file_index_v2.md`, `claude_presentation_prompt_v2.md` מתוך תיקיית `.../CyberWorld-768D (1)/docs/`.
2. `03_scalability_representation_audit.md` ו־`04_attacker_adaptation_design.md` מאותה תיקיית source.
3. Phase 1/2: `01_cluster_audit.md`, `02_cyberworld_architecture.md` מתוך runtime `.../CyberWorld-768Dnotzip/docs/`.
4. ארבעת JSON-י ה־smoke ואת ה־logs הקשורים, שמפורטים בסעיף 6.
5. מאמר PDF או קישור ציבורי: https://arxiv.org/pdf/2609.31893. לתייג כל paper result כ־reported by original defender study.
6. אופציונלי לפירוט: `CYBERWORLD_CODE_WALKTHROUGH.md`, `CYBERWORLD_HYPERPARAMETERS.md`, `RESEARCH_PROGRESS.md` מה־runtime checkout.
7. אין צורך להעלות checkpoint הגדול, סביבות `.venvs`, או את כל CyberBattleSim. אין להעלות קבצים רגישים שאינם דרושים.

## 8. הורדת דוחות/איורים למחשב אישי

לא נמצא login hostname ציבורי או URL לקבצים המקומיים בסריקה. יש לקבל את שם ה־login host/port ואת שם המשתמש מהוראות BGU HPC; אין להסיק אותם משם compute node או להמציא כתובת.

**אפשרות א׳ — הורדת שלושת מסמכי handoff (מהמחשב האישי עם OpenSSH):**

```bash
scp '<BGU_USERNAME>@<BGU_HPC_LOGIN_HOST>:/home/noayo/noa_t/CYBERWORLD: WORLD MODELS FOR SAMPLE EFFICIENT AUTONOMOUS CYBER DEFENSE/CyberWorld-768D (1)/docs/thesis_progress_summary_he_v2.md' ./
scp '<BGU_USERNAME>@<BGU_HPC_LOGIN_HOST>:/home/noayo/noa_t/CYBERWORLD: WORLD MODELS FOR SAMPLE EFFICIENT AUTONOMOUS CYBER DEFENSE/CyberWorld-768D (1)/docs/thesis_file_index_v2.md' ./
scp '<BGU_USERNAME>@<BGU_HPC_LOGIN_HOST>:/home/noayo/noa_t/CYBERWORLD: WORLD MODELS FOR SAMPLE EFFICIENT AUTONOMOUS CYBER DEFENSE/CyberWorld-768D (1)/docs/claude_presentation_prompt_v2.md' ./
```

החליפו את שני ה־placeholders בפרטי ההתחברות הרשמיים; אם הנתיב כולל רווחים ומעטפת ה־SSH מתקשה, stage-ו את הקבצים בתיקייה קצרה עם שם פשוט ב־home (בלי overwrite), ואז הורידו את התיקייה באמצעות `scp -r`. דוגמה לנתיב staging:
`/home/noayo/thesis_presentation_handoff_v2/`.

**אפשרות ב׳ — הורדת כל התיקייה המקומית ב־VS Code Remote SSH:** השתמשו בפעולת Download/העתקה של Explorer או בכלי העברת הקבצים המאושר של האוניברסיטה. הקבצים והאיורים שייוצרו בעתיד אינם public URLs; יש להוריד אותם מאותו HPC path שבו יווצרו. נכון לביקורת זו לא נמצאו איורים/plots של ניסויי התזה להורדה.

## קישורים ציבוריים מאומתים בלבד

- מאמר: https://arxiv.org/abs/2609.31893
- PDF: https://arxiv.org/pdf/2609.31893
- Paper-linked README: https://anonymous.4open.science/r/CyberWorld-768D/README.md
- CyberWheel upstream repository: https://github.com/ORNL/cyberwheel
- CyberBattleSim upstream repository: https://github.com/microsoft/CyberBattleSim
