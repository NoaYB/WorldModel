# הנחיות handoff לסוכן — מוכנות ובידוד ל־Phase 5

**תאריך:** 16 בנובמבר 2026  
**מטרה:** להעביר לסוכן אחר את סקירת המוכנות, החסמים, הצעת הבידוד ותוכנית האימות ל־Phase 5.  
**סטטוס:** מסמך תכנון בלבד. אין בו אישור להתחיל מימוש.

> ## הוראת עצירה
> **אין ליצור branch/worktree, לשנות או ליצור קוד, להתקין תלויות, להריץ CyberWheel, להריץ בדיקות או להתחיל אימון בלי אישור מפורש של המשתמשת.** יש לפתור ולאשר תחילה את החלטות התכנון בסעיף 3. אין לגעת ב־CyberWheel המותקן או לשנות את תיקיות המקור/התוצאות הקיימות.

## 1. יעד המחקר ומצב נוכחי

יעד התזה הוא לבדוק התאמה של CyberWorld ל־**Red attacker לומד** באמצעות World Model/RSSM ו־imagined Actor-Critic, מול **Blue defender scripted, פעיל וקבוע**, בסימולטור CyberWheel. זהו היפוך של שני התפקידים — לא שינוי שם agent ולא היפוך סימן של reward.

המצב לפי Phase 3/4 והקוד שנסקר:

- CyberWorld המקורי עדיין מפעיל Blue כלומד ו־Red scripted.
- CyberWheel מספק ממשק Red-side בשם `RLARTAgent`/`RedObservation` וממשק משותף לקבלת פעולות של שני הצדדים. אלה ממשקי סימולטור בלבד, לא Red learner ולא pipeline מחובר.
- ב־CyberWorld קיימים Blue scripted helpers. `DeployThenStop` הוא control קבוע, אך אינו תגובתי להתנהגות תוקף. מדיניות תגובתית שנדונה ב־Phase 4 היא הצעה בלבד.
- סדר הפעולות של CyberWheel הוא **Blue ואז Red**. תגובת Blue יכולה להתבסס רק על מידע שנצפה קודם, לא על פעולת Red שעדיין לא התבצעה באותו צעד.
- ה־`info` של סביבת evaluation עשוי לכלול נתונים פנימיים. אסור להעביר אותו למדיניות. כל צד צריך לקבל רק תצפית ומסכה שאושרו עבורו.
- לא בוצעו מימוש, paired run, אימון Red או בדיקות Phase 5. Phase 4 הוא design document בלבד.
- תוצאות smoke קודמות הן של התפקידים המקוריים — Blue learner מול Red scripted — ואינן ראיה ללמידה מוצלחת או ליכולת תוקף.

מסמכי הייחוס: [Phase 3 audit](03_scalability_representation_audit.md), [Phase 4 design](04_attacker_adaptation_design.md), [דוח Phase 2](../../../CyberWorld/CyberWorld-768Dnotzip/docs/02_cyberworld_architecture.md), [דוח Phase 1](../../../CyberWorld/CyberWorld-768Dnotzip/docs/01_cluster_audit.md).

## 2. ממצאי Git ובידוד — חובה לשמר

הבדיקה read-only הצביעה על מגבלת בידוד חשובה:

- מאגר האב הוא `/home/noayo`, branch `main`, commit `4e02e319d31f1697db88c500a78347bf9b77e6d5` (`4e02e31`, `FinalReadme+ServerNotes`). `git status --short --branch` הציג `main...origin/main` ללא שינויים גלויים.
- תיקיות CyberWorld שמתחת ל־`/home/noayo/noa_t` אינן tracked במאגר האב; כלל `.gitignore` בשורה הראשונה, `/*`, מתעלם מהן. לכן סטטוס נקי במאגר האב **אינו** מבטיח שקוד CyberWorld מנוהל או ייכלל ב־branch/worktree של מאגר האב.
- תיקיית המקור: [CyberWorld-768D (1)](../README.md) בתוך ה־workspace. תיקיית ההרצה sibling היא [CyberWorld-768Dnotzip](../../../CyberWorld/CyberWorld-768Dnotzip/README.md). אלה שתי תיקיות נפרדות, אך שתיהן תחת מאגר האב שמתעלם מהן.
- CyberWheel המותקן הוא מאגר Git נפרד ב־detached HEAD. הסטטוס שלו מציג שינויים מקומיים בארבעה קובצי מקור, ובהם אסטרטגיות Red ו־`rl_handler.py`, וכן קובצי YAML מקומיים לא־tracked. שינויים אלה קיימים מלפני handoff זה ויש לשמרם.
- אין לבצע `git reset`, `git clean`, checkout כפוי, התקנה מחדש או כתיבה ל־CyberWheel. אין להניח ש־`git worktree` ממאגר האב יכיל את תיקיות CyberWorld שמתעלמים מהן.

### הצעת בידוד — לביצוע רק לאחר אישור

1. להשאיר את תיקיות המקור וה־runtime הקיימות ללא שינוי.
2. להכין עותק baseline מבודד של קובצי המקור הדרושים (קוד, configs, scripts, tests ותיעוד). לא להעתיק סביבות `.venvs`, logs, תוצאות או checkpoints קיימים לתוך working tree של המימוש החדש.
3. ליצור manifest של נתיבים ו־hashes לפני/אחרי העתקת baseline, ולוודא שתיקיות המקור, runtime והתוצאות לא השתנו.
4. לנהל את baseline בעותק Git עצמאי, ליצור commit בסיס מתועד, ורק ממנו ליצור branch ייעודי `feature/red-world-model` ו־worktree נפרד. אין ליצור אותם כעת.
5. לממש רכיבים ייעודיים בחבילה חדשה ונפרדת מתחת ל־`src/`, למשל `red_world_model`, ולהעדיף adapters וייבוא רכיבים גנריים על פני שינוי הליבה המקורית.
6. להפריד configs, run IDs, logs, checkpoints ו־results של הניסוי החדש; אין להשתמש בשמות פלט קיימים.
7. אין לשנות את CyberWheel המותקן. אם אי אפשר לבצע את הבדיקה בלי שינוי runtime, לעצור ולבקש אישור נפרד.

הצעת baseline/branch/worktree היא הצעה בלבד. יש לבקש אישור מפורש לפני יצירת קבצים או Git metadata.

## 3. החלטות פתוחות — אין להכריע בשקט

| נושא | אפשרויות | המלצה לדיון | אישור נדרש | קבצים קיימים שעשויים להיות רלוונטיים |
|---|---|---|---|---|
| תצפית Red ומסכת חוקיות | להזין נתוני environment פנימיים (לא מומלץ); או לבנות adapter המבוסס אך ורק על Red observation ו־mask. יש להגדיר unknown/padding בנפרד מערך שלילי ידוע. | חוזה Red מצומצם ומאושר; לא לקבל `env`, היסטוריה פנימית או `info`; לבדוק שכל פעולה נבחרת מול המסכה העדכנית. | **כן** — אישור גבולות המידע וייצוג unknown. | [CyberWorld env server](src/sim/env_server.py), [CyberWorld adapter](src/obs/adapters/cyberwheel.py), [CyberWheel Red observation](../../../CyberWorld/CyberWorld-768Dnotzip/cyberwheel/cyberwheel/observation/red_observation.py) |
| סנכרון מועמדי Red | להסתמך על סנכרון דרך ה־environment המלא; או לגזור מועמדים מה־API והתצפית המותרים בלבד. helper-ים קיימים עלולים לקרוא מצב מלא. | לא להשתמש ב־helper שקורא את הרשת המלאה עד ביקורת leakage; לשמור מזהה פעולה שבוצעה ולאמת מול live mask. | **כן** — לאשר מה נחשב observable למועמדים. | [CyberWheel Red adapter](../../../CyberWorld/CyberWorld-768Dnotzip/cyberwheel/cyberwheel/red_agents/rl_red_agent.py), [Red discrete action-space](../../../CyberWorld/CyberWorld-768Dnotzip/cyberwheel/cyberwheel/red_agents/action_space/red_discrete.py) |
| ייצוג פעולה ל־Red | פלט קבוע מרופד ומוסווה; מיפוי מועמדים חוקיים בכל צעד; או פעולה מובנית עם מסכה. מרחב הפעולות של Blue אינו תחליף. | לדחות בחירה עד בדיקת API מוגבלת; בכל אפשרות לשמר מזהה יציב, mask תקין ותיעוד הפעולה שבוצעה. | **כן** — משפיע על actor, RSSM ו־replay. | [Actor-Critic](src/models/actorcritic.py), [sequence builder](src/data/sequences.py), [CyberWheel action-space](../../../CyberWorld/CyberWorld-768Dnotzip/cyberwheel/cyberwheel/red_agents/action_space/red_discrete.py) |
| Native Red reward והצלחה | להשתמש ב־native Red reward כפי שהסימולטור מחזיר; או לשנות/shaping. מדד task success יכול להיות נפרד מהתגמול. | להתחיל ללא שינוי reward; להעריך task success בנפרד ב־harness בלי לחשוף תווית evaluator למדיניות. לא להשתמש ב־Blue reward או בסימנו ההפוך. | **כן** — לאשר reward map, מדד הצלחה ו־shaping אם יישקל. | [env factory/config](src/sim/env_factory.py), [CyberWheel reward adapter](../../../CyberWorld/CyberWorld-768Dnotzip/cyberwheel/cyberwheel/reward/rl_reward.py), [Phase 4 reward discussion](04_attacker_adaptation_design.md) |
| Blue scripted controller | להשתמש ב־`DeployThenStop` כ־control קבוע אך open-loop; או לבחור כלל scripted תגובתי עם budget ו־fallback חוקיים. | לדרישת התזה נדרש Blue פעיל וקבוע; לבחור מראש כלל תגובתי, budget ו־fallback, ולא לאמן אותו. אין לקבוע פרמטרים בלי אישור. | **כן** — המדיניות וה־budget הם החלטות מחקריות. | [Blue policy helpers](src/sim/blue_policies.py), [offline rollout](../../../CyberWorld/CyberWorld-768Dnotzip/src/sim/rollout.py) |
| Partial observability ו־leakage | סינון נקודתי של `info`; או allowlist נפרד לכל role. | allowlist מפורש לתצפית+mask של כל צד; `info`, network מלא, היסטוריות פנימיות ותוויות evaluator נשארים ב־harness. להוסיף בדיקות leakage. | **כן** לחוזה המידע; בדיקות leakage הן תנאי קבלה. | [env factory](src/sim/env_factory.py), [CyberWheel joint API](../../../CyberWorld/CyberWorld-768Dnotzip/cyberwheel/cyberwheel/cyberwheel_envs/cyberwheel_rl.py) |
| Blue-before-Red timing | לשמר סדר CyberWheel; או לשנות/לעטוף את הסדר (לא להניח שזה אפשרי או שקול). | לשמר את הסדר הקיים ולדווח על תגובה של Blue בפיגור של החלטה אחת. | **כן** — לאשר שזהו task timing. | [CyberWheel joint API](../../../CyberWorld/CyberWorld-768Dnotzip/cyberwheel/cyberwheel/cyberwheel_envs/cyberwheel_rl.py), [online driver](src/online/driver.py) |
| `terminated` לעומת `truncated` | לאחד לדגל `done`; או לשמור בנפרד. | לשמור בנפרד ולהשתמש ב־true termination ל־continuation target; לתעד time limits בנפרד. | לאישור בחוזה הממשק; נדרש לפני אימון. | [env server](src/sim/env_server.py), [sequence builder](src/data/sequences.py), [ContinueHead](src/models/heads.py) |
| Graph ל־Red | להשתמש ב־edge list מלאה; או לדחות/להגדיר גרף חלקי שמותר לפי תצפית Red. | לדחות Graph ב־Phase 5; להתחיל Vector ב־15 hosts. להכריע לפני RQ2 בלבד. | **כן** לפני RQ2. | [Graph encoder](src/models/obs_encoders.py), [edge exporter](src/entrypoints/edges.py), [Phase 3 audit](03_scalability_representation_audit.md) |

## 4. קבצים צפויים להיות רלוונטיים

**ברירת מחדל: להוסיף רכיבים מבודדים, ולא לשנות את מימוש המקור.** שמות הקבצים החדשים אינם קיימים עדיין; אין ליצור אותם לפני אישור.

### רכיבים חדשים מוצעים

בתוך חבילה מבודדת תחת `src/` (למשל `red_world_model`): adapter תצפית Red, paired runner/bridge, Blue scripted controller מבודד, schema ל־Red transition ו־replay adapter, אימות masks/leakage, wrapper ל־World Model, trainer/checkpoint handler, configs ו־unit/integration tests. שמות וגבולות הרכיבים ייקבעו לאחר אישור חוזי התצפית/פעולות/reward.

### מימוש קיים — שינוי רק אם adapter אינו מספיק, ורק לאחר אישור מפורש

- בניית תפקידים: [env_factory.py](src/sim/env_factory.py)
- bridge ופרוטוקול: [env_server.py](src/sim/env_server.py)
- איסוף/driver: [driver.py](src/online/driver.py)
- schema ויישור פעולות: [sequences.py](src/data/sequences.py)
- replay: [replay.py](src/online/replay.py)
- מודל גנרי/heads: [worldmodel.py](src/models/worldmodel.py), [rssm.py](src/models/rssm.py), [heads.py](src/models/heads.py)
- encoders ו־Actor-Critic: [obs_encoders.py](src/models/obs_encoders.py), [actorcritic.py](src/models/actorcritic.py), [behaviour_step.py](src/online/behaviour_step.py)
- Blue helpers: [blue_policies.py](src/sim/blue_policies.py)
- configs מקוריים: [experiment configs](src/configs/experiment), [run configs](src/configs/runs)

### Runtime CyberWheel — לקריאה בלבד

ממשקי Red וה־joint step נמצאים ב־runtime sibling: [CyberwheelRL](../../../CyberWorld/CyberWorld-768Dnotzip/cyberwheel/cyberwheel/cyberwheel_envs/cyberwheel_rl.py), [RLARTAgent](../../../CyberWorld/CyberWorld-768Dnotzip/cyberwheel/cyberwheel/red_agents/rl_red_agent.py), [RedObservation](../../../CyberWorld/CyberWorld-768Dnotzip/cyberwheel/cyberwheel/observation/red_observation.py), [Red action space](../../../CyberWorld/CyberWorld-768Dnotzip/cyberwheel/cyberwheel/red_agents/action_space/red_discrete.py). אין לשנות קבצים אלה ללא אישור נפרד.

## 5. אבני דרך וקריטריוני קבלה מוצעים

כל השלבים להלן הם **NOT STARTED**. PASS יינתן רק לאחר בדיקת הקוד ששונה, בדיקת אינטגרציה מתאימה, והרצת נתיב אמיתי ומוגבל כאשר אפשר. Import או mock לבדם אינם מספיקים.

### Milestone 5.0 — baseline ובידוד Git

- **עבודה מוצעת:** baseline מבודד, manifest/hash, branch/worktree נפרדים, source/runtime/results המקוריים נשארים שלמים.
- **בדיקות קבלה:** Git status והשוואת hashes לפני/אחרי; הבדיקה מאשרת שה־worktree מכיל מקור וקבצים נדרשים ושאינו כולל outputs או runtime שצריך להגן עליו.
- **סטטוס:** NOT STARTED; דורש אישור ליצירת Git metadata/עותק/branch/worktree.

### Milestone 5.1 — ממשקי התפקידים

- **עבודה מוצעת:** paired adapter שמחזיר תצפיות, masks ו־rewards נפרדים; שומר על סדר Blue-before-Red.
- **בדיקת קבלה:** אינטראקציה קצרה אמיתית מול CyberWheel; אימות תצפיות/מסכות לכל צד, חוקיות פעולות, שדות rewards וסדר הצעדים; בדיקת הפרדה כך שלא עוברים בין המדיניות תצפית או `info` של הצד האחר.
- **סטטוס:** NOT STARTED; תלוי באישור חוזה מידע ותזמון.

### Milestone 5.2 — Blue scripted

- **עבודה מוצעת:** controller קבוע, דטרמיניסטי, מתאפס לכל episode, פועל רק על תצפית/מסכת Blue, עם response budget ו־fallback שאושרו.
- **בדיקת קבלה:** מספר episodes קצרים; כל הפעולות חוקיות; תוצאות עקביות בתנאים זהים; state מתאפס; אין optimizer/למידה/checkpoint של Blue.
- **סטטוס:** NOT STARTED; דורש אישור Blue rule וה־budget.

### Milestone 5.3 — Red observation/replay

- **עבודה מוצעת:** Red transition schema, unknown/padding validity masks, יישור action→observation נכון, `terminated` ו־`truncated` בנפרד.
- **בדיקת קבלה:** איסוף transitions אמיתיים ושמירה/טעינה מחדש; בדיקת shapes, rewards, masks, alignment ו־episode boundaries; בדיקות NaN/Inf/leakage.
- **סטטוס:** NOT STARTED; תלוי בממשקי 5.1 ובחוזה observation/action.

### Milestone 5.4 — חיבור World Model/RSSM

- **עבודה מוצעת:** שימוש ברכיבים הגנריים עם Red observations/actions ו־native Red reward; targets של continuation/observation בהתאם לחוזה המאושר.
- **בדיקת קבלה:** forward/backward על Red transitions אמיתיים; dimensions נכונים, loss ו־gradients סופיים, אימות targets והיעדר מידע Blue/privileged; regression ל־World Model המקורי.
- **סטטוס:** NOT STARTED; תלוי ב־5.3.

### Milestone 5.5 — Actor-Critic מוגבל

- **עבודה מוצעת:** חיבור latent policy עם Red mask ו־bounded imagined rollout.
- **בדיקת קבלה:** לפחות update ממשי אחד; finite gradients, שינוי צפוי בפרמטרים, אין בחירת פעולה שאינה חוקית, checkpoint save/load תקין. אין לפרש זאת כהצלחה מדעית של policy.
- **סטטוס:** NOT STARTED; תלוי ב־5.4 ובאישור הממשק.

### Milestone 5.6 — paired end-to-end smoke ב־15 מארחים

- **עבודה מוצעת:** להריץ את ה־pipeline המוגבל: Blue script קבוע מול Red learner, איסוף, replay, WM update, AC update ושמירת checkpoint בנתיבים חדשים.
- **בדיקת קבלה:** ריצה קצרה אמיתית; אימות role separation, legality, rewards, transition alignment, leakage, replay, updates ו־checkpoint lifecycle.
- **סטטוס:** NOT STARTED; תלוי בהשלמת milestones 5.1–5.5.
- **פרשנות מחייבת:** smoke מוצלח מוכיח אינטגרציה בלבד, לא למידת מדיניות מוצלחת.

### Milestone 5.7 — regression ושימור

- **עבודה מוצעת:** להריץ בדיקת regression מוגבלת למימוש המקורי; לוודא configs מקוריים שימושיים ונתיבי output נפרדים; לבדוק diff ו־hashes.
- **בדיקת קבלה:** אין שינוי בתוצאות/checkpoints המקוריים; אין שינוי לא מתוכנן ב־CyberWheel; המימוש החדש מתועד וניתן להרצה בנפרד.
- **סטטוס:** NOT STARTED; אחרי 5.6.

בכל milestone יש לתעד את הפקודות המדויקות, exit codes, התוצאות שנצפו, failures/fixes, מגבלות, וסטטוס **PASSED / FAILED / BLOCKED / NOT VERIFIED**. אם runtime test אינו אפשרי, לסמן BLOCKED/NOT VERIFIED ולעצור שלבים תלויים.

## 6. מחוץ ל־Phase 5 הראשוני

אין להתחיל כעת baseline model-free ל־Red, Graph ל־Red, ריצות 25/50/100, training ארוך או multi-seed studies. יש להכין interfaces מבלי לממש את המחקרים האלה לפני תום ה־smoke והאישורים הנדרשים.

העבודה מוגבלת לאינטגרציה מבודדת בסימולטור ולבדיקת גבולות המידע. אין להרחיב למדיניות שמכוונת למערכות אמיתיות או להעביר יכולות מהסימולטור לסביבה מבצעית.

## 7. מה בוצע בעת הכנת handoff זה

- נקראו Phase 3 ו־Phase 4 ונבדקו דרישות הבידוד.
- בוצעו פקודות Git read-only בלבד: `status`, `rev-parse`, `log`, `ls-files --error-unmatch`, `check-ignore`.
- נמצא שה־source/runtime מוחרגים ממאגר האב, וש־CyberWheel runtime כולל שינויים וקובצי YAML מקומיים.
- **לא** נוצרו קבצים במסגרת הכנת תוכנית Phase 5 זו; לא הורצו tests, סימולציה, התקנה או אימון.

## 8. הוראות לסוכן הבא

1. לקרוא מסמך handoff זה ואת [Phase 3](03_scalability_representation_audit.md) ו־[Phase 4](04_attacker_adaptation_design.md).
2. לפני כל פעולה, לבדוק מחדש Git status, ignored/untracked paths ו־CyberWheel detached checkout; לא להשתמש ב־reset/clean.
3. להציג למשתמשת את החלטות התכנון שדורשות אישור, במיוחד Blue script/budget, Red observation/action/reward, graph visibility, ו־role timing.
4. **לעצור ולבקש אישור מפורש** לפני יצירת branch/worktree, שינוי/יצירת קבצים, התקנות או ריצות.
5. לאחר אישור, לעבוד milestone אחד בכל פעם ולבצע ולתעד בדיקות מיד לאחר כל שינוי. לא להמשיך אחרי בדיקת חובה שנכשלה או נחסמה.
6. לשמור על CyberWheel runtime read-only ללא אישור נפרד; לשמור configs, outputs ו־checkpoints של הניסוי החדש בנפרד.
