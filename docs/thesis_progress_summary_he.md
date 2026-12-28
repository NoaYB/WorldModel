# דוח התקדמות לתזה — CyberWorld: היפוך תפקידים, מדרגיות וייצוג רשת

**תאריך הדוח:** 15 בנובמבר 2026  
**מיועד ל:** פרופ׳ אסף שבתאי  
**תחום:** דיווח ותיעוד בלבד. לא הורצו ניסויים או אימונים חדשים ולא שונה המימוש במסגרת הדוח הזה.

## תקציר מנהלים

מטרת המחקר היא לבדוק אם ארכיטקטורת World Model בסגנון DreamerV3 מ־CyberWorld, שפותחה להגנת רשת, יכולה לשמש ללמידת **תוקף Red**. הארכיטקטורה המבוקשת הופכת את שני התפקידים יחד: **Red יהיה התוקף הלומד**, ו־**Blue יהיה מגן scripted פעיל, קבוע ואינו לומד**. לאחר מכן נבדוק מדרגיות ברשתות של 15, 25, 50 ו־100 מארחים, ונשווה ייצוגי Vector ו־Graph בתנאים מבוקרים.

העבודה עד כה כוללת בדיקת פרויקט וסביבות, בדיקת ארכיטקטורה והרצת smoke קצרה, ביקורת הגדרות scalability/encoders ותכנון התאמה לשני התפקידים. **לא אומן תוקף לומד, לא נבדק מפגש של תוקף לומד מול מגן scripted, ולא הוכחה למידה מוצלחת.**

המחקר המקורי והקוד שבדקנו הם של **מגן לומד מול תוקף scripted**. הקוד הקיים של CyberWorld עדיין מקבע את הסידור המקורי. נמצא שב־CyberWheel קיימים ממשק RL לתוקף ומימושים של מגינים scripted, ולכן השארת CyberWheel היא אפשרות סבירה, אך דרושים adapter, לולאת איסוף ונתוני replay המותאמים לצד Red, וכן חיבור מפורש של מדיניות Blue לתצפית המותרת לה.

> **הסתייגות על מיקום ומקור:** תיקיית הפרויקט שמופיעה ב־Explorer היא התיקייה הראשית למסמכי ההגשה. דוחות Phase 1 ו־2 וקובצי ה־smoke נשמרו עד כה ב־checkout אחות. קוד CyberWheel שרץ בבדיקות נמצא אף הוא ב־checkout האחות, ולא בתיקיית הפרויקט הראשית. לא נמצא hash/remote עצמאי המאמת שהעותק המקומי של CyberWorld זהה בדיוק ל־artifact הציבורי.

## 1. מוטיבציה ומטרת המחקר

CyberWorld המקורי מציג World Model בסגנון DreamerV3 ללמידת דינמיקה של רשת CyberWheel ולשיפור יעילות הדגימות של **מדיניות הגנה**. הוא משווה ייצוגי רשת ומדווח תוצאות ב־15/25/50/100 מארחים. השאלה בתזה אינה רק אם אפשר לשנות תגמול או שם של agent; נדרש להפוך את שני התפקידים:

| מערכת | Red | Blue |
|---|---|---|
| CyberWorld המקורי | תוקף scripted | מגן לומד: World Model + RL |
| ארכיטקטורת התזה | **תוקף לומד: World Model + RL** | **מגן scripted פעיל, קבוע ולא לומד** |

RQ1 בודקת מדרגיות; RQ2 בודקת Vector מול Graph. תוצאות המאמר הן של מגן, ותגמולו אינו מדד הצלחה של תוקף. יש להגדיר ולדווח מדדי תוקף בנפרד, ולא לטעון לשימור תוצאות ללא ראיות.

## 2. מה כוללת ארכיטקטורת CyberWorld המקורית

לפי הקוד והדוח הקודם, הצינור המקורי הוא:

1. CyberWheel מריץ פרק עם Red scripted ו־Blue שמחליט על פעולות הגנה.
2. adapter יוצר תצפית Blue, כולל ייצוג Vector או Graph, מסכת חוקיות ופעולת Blue.
3. replay buffer שומר רצפים; מקודד התצפית מזין RSSM עם posterior על סמך תצפית ו־prior שמתקדם ללא תצפית.
4. ראשי חיזוי משחזרים state/reward/continuation; World Model מתעדכן על דוגמאות replay.
5. Actor-Critic מתאמן על imagined rollouts של ה־RSSM; ביצוע policy נבחן בסימולטור.

הארכיטקטורה המדווחת משתמשת ב־Vector encoder וב־Graph encoder. Vector מעבד מאפיינים לכל node ומוסיף node identity; Graph מוסיף message passing באמצעות GAT על adjacency. בשני המקרים יש attention/pooling לייצוג latent קבוע־רוחב. הפרטים והמקורות נמצאים ב־[Phase 3 audit](03_scalability_representation_audit.md).

**מה ניתן למחזר עקרונית:** RSSM, prior/posterior, replay רצפי, optimizer/לולאת World Model, תבנית ראשי prediction ו־Actor-Critic/imagination. **מה אינו role-neutral במימוש הנוכחי:** תצפית Blue, שדות state, action vocabulary/mask, action conditioning, reward, מדדי הצלחה ו־dataset schema.

## 3. התקדמות לפי שלב

הסטטוסים מבחינים בין תיעוד/בדיקה, מימוש, ותכנון. עצם קיומם של סקריפטים אינו הוכחה שהניסוי המתאים הושלם.

| שלב | סטטוס | מה נעשה ומה הראיות | מה לא הוכח / לא בוצע |
|---|---|---|---|
| **1 — סביבת הפרויקט ו־HPC** | **הושלם ומתועד; לא נבדק מחדש כעת** | דוח Phase 1 מתעד CyberWorld, CyberWheel, סביבות Python נפרדות, זמינות GPU/Slurm, פריטים קיימים ושינויים שיש לשמר. | אין אימות עדכני של כל סביבת cluster/מדיניות HPC; אין להתייחס לדוח הישן כבדיקת מצב חיה. |
| **2 — ארכיטקטורה ו־smoke** | **בדיקת ביצוע מוגבלת הושלמה ומתועדת** | דוח Phase 2 מתעד אימות יבוא ו־18 בדיקות Actor-Critic/GNN-PPO, וה־smoke הייחודי של Vector ב־15 מארחים, 250 צעדים. | לא הוכחה למידה, לא נבדק G3, לא נוצר checkpoint למודל העולם בהרצת Phase 2, לא שוחזר המאמר. |
| **3 — scalability וייצוג** | **ביקורת קוד/מאמר הושלמה; לא ניסוי** | זוהו הגדרות 15/25/50/100, encoders, baseline scripts, מדדים, מגבלות provenance ופער בין תמיכה בקונפיגורציה לבין ריצה. נוסף ניתוח היפוך תפקידים. | רק מסלול 15-host Vector תועד כמאומת ב־Phase 2; scale grid ו־Graph לא אומתו בכל הגדלים. |
| **4 — תכנון התאמה** | **תכנון בלבד הושלם** | הוגדרו דרישות ל־Red לומד ול־Blue scripted, חוזה מידע, סדר הפעולות, תגמול/סיום, reuse מול שינוי, RQ1/RQ2, שאלות פתוחות ו־Phase 5 gate. | לא שונתה ארכיטקטורה ולא נבחרו/אושרו כל פרטי המדיניות וה־reward; נדרש אישור לפני Phase 5. |
| **5 — אבטיפוס paired** | **לא התחיל** | אין. | אין מימוש או smoke משותף של Red לומד מול Blue scripted. |
| **6 — baseline תוקף model-free** | **לא התחיל** | קיימים baselines מקוריים למגן, לא baseline תוקף תקף. | אין baseline Red תואם. |
| **7 — RQ1 scalability** | **לא התחיל** | קיימות תצורות המקור. | אין ארבעה גדלים עם מספר seeds, held-out episodes, ASR/return, משאבים והשוואת attacker. |
| **8 — RQ2 representation** | **לא התחיל** | קיימים Vector/Graph encoders מקוריים למגן. | לא נבדק Vector מול Graph לתוקף תחת אותו מידע ותנאים. |
| **9 — סטטיסטיקה ותוצאות** | **לא התחיל** | קיימים JSON smoke בלבד. | אין ניתוח רב־seed, CSV או plots מחקריים לתוקף. |
| **10 — חבילת deliverables** | **חלקי ברמת תיעוד בלבד** | נוצרו דוחות Phase 3/4 ודוחות presentation handoff זה. | אין קוד תוקף, job scripts, checkpoints, תוצאות/plots של התזה או פרסום. |

### מיקום הדוחות

- Phase 1 ו־Phase 2 נמצאים כרגע ב־checkout האחות: `/home/noayo/noa_t/CyberWorld/CyberWorld-768Dnotzip/docs/01_cluster_audit.md`, `02_cyberworld_architecture.md`, `02_cyberworld_architecture_he.md`.
- מסמכי Phase 3/4 של התזה נמצאים ב־`docs/` של checkout שמופיע ב־Explorer: [03_scalability_representation_audit.md](03_scalability_representation_audit.md), [04_attacker_adaptation_design.md](04_attacker_adaptation_design.md).
- מסמכי handoff חדשים נמצאים באותה תיקייה: [thesis_progress_summary_he.md](thesis_progress_summary_he.md), [thesis_file_index.md](thesis_file_index.md), [claude_presentation_prompt.md](claude_presentation_prompt.md).

## 4. היפוך תפקידי Red/Blue — מה באמת התקדם

### מגן scripted: תכנון, לא מימוש לתזה

בקוד המקור קיימת שכבת `BluePolicy` עם policies חוקיים־לפי־mask, כולל `DeployThenStop`. זהו policy פעיל וקבוע אך אינו מגיב לתצפיות התוקף. ב־Phase 4 הוצע candidate של כלל scripted שמגיב ל־Blue-visible alert, עם budget ותיעדוף קבועים. הוא **לא נכתב בקוד, לא אושר סופית ולא נבדק**. לכן התשובה: מגן scripted תוכנן; ה־policy הנדרש לתזה לא מומש/אומת.

### תוקף לומד: ממשק סביבתי קיים, pipeline לא הותאם

בסימולטור CyberWheel שהותקן ב־checkout האחות יש `RLARTAgent`/`RedObservation` ומסכת פעולות Red. אלה ממשק סוכן בסימולטור, לא World Model מאומן. ה־wrapper של CyberWorld עדיין מגדיר Red כ־scripted ואת Blue כ־RL-enabled. לא נבנתה התאמת World Model לאובזרבציות, פעולות או תגמול Red.

- **תצפית Red:** קיים API של red observation, אך חוזה התצפית לא עבר אימות leakage מקצה לקצה בתצורת התזה. אין להחליף אותה ב־Blue `[N,5]` או להזין `history`/`network` פנימיים.
- **פעולות Red ומסכה:** קיימים action-space/mask בסימולטור, אך אין חיבור ל־Actor, replay או action encoding של CyberWorld.
- **תגמול Red:** קיים פונקציית תגמול מקומית (`reward_decoy_hits` כברירת מחדל בקונפיגורציה) ומוחזרים ערכי red/blue בנפרד; לא נבחר/הוקפא תגמול התזה ולא הוגדר metric הצלחה מאושר.
- **אינטראקציה יחד:** `CyberwheelRL.step()` תומך בשני action inputs, אך סדרו Blue ואז Red; ה־online protocol הקיים של CyberWorld מנהל Blue בלבד. לכן המערכת המבוקשת לא נוסתה.

מסקנה: **התקדמות לתפקידים ההפוכים היא ברמת ביקורת ממשקים ותכנון. אין תוקף לומד ואין מערכת Red-vs-scripted-Blue שרצה.**

## 5. שתי שאלות המחקר

### RQ1 — מדרגיות רשת

האם World Model לתוקף שומר על ביצועים ויעילות דגימות ב־15/25/50/100 מארחים?

- **נתמך בקונפיגורציה:** כל ארבעת הגדלים מופיעים ב־run/network configs. מקבילי המאמר קובעים מארחים, episode length, decoy slots/budget, graph data ותקציב אינטראקציות.
- **נבדק:** Phase 2 תיעד ריצת 15-host Vector בלבד; מסמכי smoke ישנים כוללים גם Graph ו־GNN-PPO ב־15 hosts.
- **לא נבדק:** ריצות תוקף לומד באף גודל; scale sweep מלא; baseline attacker; מדידות ASR/sample efficiency/generalization. `results/SCALE` ו־`data_n25/50/100` לא קיימים ב־runtime checkout שנבדק.
- חשוב: ה־15/25/50/100 של המאמר הם ניסויי **הגנה**. גם מתכון decoy/episode המקורי אינו בהכרח נכון לתוקף.

### RQ2 — ייצוג רשת

האם התנהגות תוקף לומד משתנה בין Vector ל־Graph?

- **קיים בקוד המקורי:** Vector per-node MLP + node ID + attention pooling; Graph מוסיף GAT עם שתי שכבות וארבעה heads על adjacency קבועה לאותו network config.
- **נבדק חלקית:** יש smoke Graph ב־15 hosts בהערות/תוצאות קודמות, אך לא הוכח שיפור policy; Phase 2 עצמו בדק Vector בלבד.
- **לא נבדק:** שום comparison ל־Red. בנוסף, graph adjacency שנוצרה מה־network config עשויה לכלול מידע שה־Red אינו יודע. לפני השוואה, יש להגדיר graph מותר/נראה לתוקף, ולשמור על אותה רשת/תצפית/תקציב/seed.
- שינוי ייצוג של אותה רשת הוא שאלה נפרדת משינוי topology/גודל.

## 6. ארכיטקטורה, קוד ושינויים

### רכיבים מקוריים שנבדקו

- World Model: [worldmodel.py](../src/models/worldmodel.py), [rssm.py](../src/models/rssm.py), [heads.py](../src/models/heads.py).
- Encoders: [obs_encoders.py](../src/models/obs_encoders.py), model factory [build.py](../src/models/build.py).
- Training/replay: [driver.py](../src/online/driver.py), [replay.py](../src/online/replay.py), [wm_step.py](../src/online/wm_step.py), [behaviour_step.py](../src/online/behaviour_step.py).
- Simulator/adapter: [env_factory.py](../src/sim/env_factory.py), [env_server.py](../src/sim/env_server.py), [CyberWheel adapter](../src/obs/adapters/cyberwheel.py).
- Config/scripts/tests: `src/configs/experiment`, `src/configs/runs`, `scripts/`, `tests/`.

### קוד ששונה או נכתב בפרויקט התזה

בשלב הדיווח הזה לא בוצע שינוי implementation. מסמכי Phase 3 ו־4 ודוחות handoff הם תיעוד חדש. ב־CyberWheel runtime checkout האחות קיימים שינויים מוקדמים: patch של ארבעה קבצים וקובצי config red/environment, המתוארים ב־README וב־[cyberwheel patch](../../../CyberWorld/CyberWorld-768Dnotzip/cyberwheel_patch/cyberwheel_6e535b5.patch). שינויים אלה נועדו לתאימות/תצורות הניסוי המקוריות ואינם מימוש תוקף World Model לתזה.

## 7. ניסויים וראיות בפועל

| ריצה | הגדרה ותפקידים | כמות | תוצאה שנשמרה | פירוש נכון |
|---|---|---|---|---|
| Smoke Vector היסטורי | 15 מארחים, 3 subnets; Blue policy לומד; Red scripted `BFSServerDowntime`; Vector | 2 prefill + 3 train = 5 episodes, 50 צעדים כל אחד, 250 סה״כ; seed 150000 | החזרות: -58,709; -4,814; -57,904; -64,104; -43,503. שלושה עדכוני WM ו־AC; loss אחרון ~9.02. | בדיקת צינור בלבד; אין הוכחת למידה. לא עבר את מדד 10-episode trailing control. תוצאה/לוג: `results/osc_smoke_ez_vector/` ו־`results/OSC/logs/smoke_ez_vector.log` ב־checkout האחות. |
| Smoke Graph היסטורי | אותה רשת/תפקידים/seed; Graph | 5×50 = 250 צעדים; 2 prefill + 3 train | החזרות: -58,709; -4,814; 85; 93; 1,190. שלושה עדכונים. | הייתה החזרה אחת מעל control 986.7, אבל רק חמישה פרקים; log מציין `never crossed` ולכן אין crossing תקף ואין ראיית למידה. תוצאה/לוג: `results/osc_smoke_ez_graph/`, `results/OSC/logs/smoke_ez_graph.log`. |
| Smoke GNN-PPO היסטורי | 15 מארחים, Blue GNN-PPO; Red scripted `ServerDowntime`; Graph encoder | 3 episodes×50 = 150 צעדים; 3 PPO updates | החזרות: -1,816; -2,005; -76,813; value loss גדל עד כ־247.9M. | wiring/smoke בלבד, אין הוכחת הצלחה. Result/log/checkpoint נמצאים ב־`results/gp_smoke_n15/`, `results/GNNPPO/logs/`, `checkpoints/phase1/` ב־checkout האחות. |
| Smoke ייחודי Phase 2 | 15 מארחים, 3 subnets, 30 observation nodes; Blue Vector learner; Red scripted `BFSServerDowntime`; 7 פעולות legal | 2 prefill + 3 train = 5×50 = 250 צעדים; seed 20261114; כ־3.35s | החזרות: -14,113; -39,106; -99,106; -99,106; -49,111. WM total losses בשלושת עדכוני האימון: 9.244, 9.260, 9.177. Peak logged GPU memory ~1,362 MB. | לא עבר control 986.7; אין 10 פרקים ולכן אין crossing metric; G3 לא נמדד; לא נשמר WM checkpoint. תוצאה: `results/phase2_audit_vector_20261114/` ב־checkout האחות. |
| בדיקות תוכנה | `test_actorcritic_inert.py`, `test_gnnppo_inert.py` | 13 + 5 = 18 checks (לפי דיווח Phase 2) | דווחו כולן עברו. | בדיקות יחידה לרכיבים, לא מבחן למידה או attacker-vs-defender. לא הורצו מחדש כעת. |

**כל הריצות המתועדות לעיל אימנו Blue, לא Red.** לא נמצאו תוצאות CSV/plots של ניסויי scalability מלאים; לא נמצאו תוצאות/seed sweeps או checkpoints של תוקף לומד. ה־GNN-PPO checkpoint ההיסטורי שייך ל־baseline של Blue.

### נושאים טכניים שנתקלו בהם והטיפול שתועד

- **תלות גרסאות PyTorch:** CyberWheel ו־modeling משתמשים בסביבות נפרדות ומתקשרים ב־JSON lines; זהו פתרון הארכיטקטורה המתועד למניעת import של stacks לא תואמים בתהליך יחיד.
- **CyberWheel red strategy/terminal handling:** runtime sibling מכיל patch מקומי לארבעה קבצים לפי README/patch (stale-name/target-pool guards ותיקון terminal reward ל־PPO handler). זה לא הוכח כאן כפתרון לכל תרחיש עתידי.
- **Graph adjacency:** Graph חייב לקבל edge list שתואם network וגם node order; טעינה שגויה אמורה להיכשל. נתוני scale לכל הגדלים לא נמצאו.
- **G3/learning:** smoke קצר מדי ו־Phase 2 ביטל G3 (`eval-every=0`); אין בסיס לטענות convergence.
- **מיקום הפרויקט:** Phase 1/2 וה־results נמצאו ב־checkout runtime אחות, לא בתיקיית הפרויקט שמוצגת ב־Explorer. מסמכי ההגשה נוצרו בתיקיית Explorer ונושאים הפניות מפורשות לנתוני האחות.
- **Provenance:** CyberWorld checkout אינו Git repository עצמאי עם remote משלו; ה־Git root הוא `/home/noayo`, עם remote בשם `akansha-gui`. לכן אין לטעון לאימות byte-for-byte מול artifact אנונימי. ה־CyberWheel runtime checkout נמצא ב־commit `6e535b5` עם שינויים מקומיים.

## 8. מצב נוכחי ומה נותר

**עובד/קיים (במובן של קוד או smoke):** World Model, RSSM, prediction heads, replay, imagined Actor-Critic; vector/graph encoders; CyberWheel runtime עם red RL interface; scripted Blue helper policies; סביבות Python מתועדות; ניסיונות 15-host smoke.

**לא אומת:** Graph smoke עדכני מול checkout המוצג; 25/50/100 data/metadata והרצות; paper reproduction; attacker observation leakage contract; רשת/מסכה של Red אחרי שינויי Blue; checkpoint transfer; baseline Red.

**לא הושלם:** Red learner, Blue script תגובתי מאושר, joint role loop, role-specific replay/model targets, attacker baseline, RQ1/RQ2, רב־seed stats/plots ותוצאות פרסום.

## 9. אבני הדרך הבאות (תכנון, לא ביצוע)

1. לקבל אישור ל־Phase 5 ולבחירת מדיניות Blue קבועה ותגמול/metric של Red.
2. לבנות smoke מבודד של שני התפקידים יחד; לבדוק observations, masks, timing, separate rewards, replay, RSSM, imagined updates, checkpoint ו־leakage.
3. להגדיר baseline model-free Red על אותו observation/action interface ועל אותו Blue script.
4. רק אחרי smoke ואישור משאבים: תכנון/הרצת scale grid; אחר כך representation factorial באותה רשת; seeds ו־held-out evaluation.
5. לנתח תוצאות עם mean/std ו־prediction/task/compute metrics; לא לטעון שימור ביצועים מראש.

## 10. סיכום קצר לפגישת ההנחיה

העבודה עד כה אימתה חלקים מצינור CyberWorld המקורי למגן ובדקה את התצורות/ממשקים הרלוונטיים. בקוד המקורי הלומד הוא Blue וה־Red scripted. ה־smokes ב־15 מארחים הפעילו את אימון Blue לזמן קצר בלבד; Graph הציג reward יחיד מעל control אך לא עבר את כלל ה־10-episode. לא הוכחה למידה ולא בוצע ניסוי תוקף. נמצא כי CyberWheel מספק עקרונית ממשק Red RL ו־Blue scripted helper, אך wrapper, action/observation schema ו־replay של CyberWorld עדיין Blue-specific. Phase 3/4 הם ביקורת ותכנון בלבד; Phase 5 עוד לא התחיל. ההמלצה היא לשמור CyberWheel, לאשר Blue scripted קבוע, להגדיר תצפית/מסכה/תגמול Red ללא ground-truth, ואז לבצע smoke משותף קצר לפני baseline/ניסויים.
