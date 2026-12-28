# דוח התקדמות לתזה — ביקורת מצב והכנה לפגישת הנחיה

**תאריך:** 16 בנובמבר 2026  
**מיועד ל:** פרופ׳ אסף שבתאי  
**היקף:** סקירת תיעוד, קוד ותוצאות קיימות בלבד. במהלך הכנת דוח זה לא שונתה תוכנה, לא הורץ ניסוי, לא הותקנה תלות ולא הופעל אימון.

> **תשובה לשאלה „אנחנו כבר ב־Phase 5?” — לא.** לפי התיעוד והקוד שנסקרו, שלבים 1–4 תועדו; Phase 4 הוא מסמך תכנון בלבד. Phase 5, שאמור לאמת אבטיפוס משותף של Red לומד ו־Blue scripted, **עדיין לא התחיל**. לא נמצאו מימוש, ריצה או תוצאות של המערכת ההפוכה.

## תקציר מנהלים

מטרת התזה היא לבדוק אם מכניקת World Model בסגנון DreamerV3 מ־CyberWorld, שפותחה עבור **מגן Blue לומד**, יכולה לשמש במחקר מבוקר של **תוקף Red לומד** מול **מגן Blue scripted פעיל**. לאחר שתוגדר ותיבדק המערכת המשותפת, שאלות המחקר הן מדרגיות ברשתות של 15, 25, 50 ו־100 מארחים והשוואת ייצוגי Vector ו־Graph.

מה הושג: נבדקו סביבת הפרויקט וקוד CyberWorld המקורי; תועדו smoke tests קצרים של המסלול המקורי; נבדקו תצורות הרשת וה־encoders; נותחו ממשקי CyberWheel והפערים הדרושים להיפוך התפקידים; ונכתב תכנון Phase 4. **לא אומן תוקף, לא הותאם pipeline לתצפית/פעולה/תגמול Red, לא נבדקה תצורת Red-versus-scripted-Blue, ולא הוכחה למידה מוצלחת.**

הראיות מתחלקות לשלוש קטגוריות שאסור לערבב: (1) קוד ותצורות שקיימים; (2) ריצות smoke מתועדות; (3) תוצאות מאמר CyberWorld המקורי, שהן תוצאות הגנה מדווחות ולא תוצאות מקומיות של התזה.

## 1. מטרת המחקר המקורית והמעבר המבוקש

CyberWorld המקורי בוחן World Model ללמידת מדיניות **הגנה** בסימולטור CyberWheel. המדיניות הלומדת היא Blue; התוקף Red הוא scripted. המוטיבציה בתזה היא לבדוק אם למידת דינמיקה חוזרת ודמיון עתידים יכולים לתמוך בלמידת מדיניות תוקף יעילה בדגימות, ולבחון אם המסקנות משתנות עם גודל הרשת ועם ייצוגה.

| תצורה | Red | Blue |
|---|---|---|
| CyberWorld המקורי וקוד ה־runtime שנבדק | תוקף scripted של CyberWheel, למשל `BFSServerDowntime` | מדיניות למידה: World Model + Actor-Critic / RL |
| יעד התזה | **תוקף לומד: World Model + RL** | **מגן scripted פעיל, קבוע ולא לומד** |
| מצב בפועל | לא מומש ולא נבדק | helper-ים קיימים, אך לא חוברה מדיניות התזה לזירת שני תפקידים |

היפוך התפקידים אינו שינוי שם agent או היפוך סימן של reward. הוא דורש חוזי תצפית, פעולות, מסכות חוקיות, תגמול, סיום פרק, replay והערכה ייעודיים ל־Red ול־Blue.

## 2. ארכיטקטורת CyberWorld שזוהתה

הצינור המקורי שנבדק הוא:

1. סביבת CyberWheel אוספת תצפיות ופעולות של Blue. במצב ה־numeric, התצפית היא לכל node וקטור בן 5 שדות: `present`, `is_decoy`, `isolated`, `alert_now`, `alert_ever`, יחד עם מסכת פעולות Blue חוקיות.
2. מתאם הסביבה מקבע סדר nodes ו־slots ל־decoys, ממפה פעולות ומונע הכנסת שדות אמת נסתרים לתצפית המקודדת.
3. האינטראקציה והתהליך הלומד מופרדים לשתי סביבות Python (CyberWheel ב־Python 3.10 ו־modeling ב־Python 3.12 בתיעוד). הם מתקשרים באמצעות JSON-lines; ההפרדה מונעת טעינת גרסאות PyTorch שאינן תואמות באותו תהליך.
4. Replay buffer שומר רצפים. Vector encoder מקודד מאפיינים לכל node ומוסיף node identity; Graph encoder משתמש באותם מאפייני node וב־edge list קבועה לאותו topology, עם message passing של GAT. ה־fusion/attention pooling מחזיר ייצוג latent בגודל קבוע.
5. RSSM מחזיק מצב latent דטרמיניסטי וסטוכסטי. ה־posterior משתמש בתצפית אמתית, וה־prior מתקדם בתנאי הפעולה הקודמת ללא תצפית חדשה. ראשי חיזוי המקור כוללים state, reward ו־continuation; קיימים בקוד גם ראשים/ערוצים נוספים, אך אין לייחס להם תוצאות smoke שלא הפעילו אותם.
6. World Model מתעדכן על רצפים מה־replay. Actor-Critic מתרגל על imagined rollouts. לפי המימוש שנבדק, הדינמיקה וה־reward בזמן imagination מחושבים תחת `no_grad`; אין להסיק מכך שהמדיניות הצליחה בסימולטור.

קוד עיקרי: [World Model](../src/models/worldmodel.py), [RSSM](../src/models/rssm.py), [prediction heads](../src/models/heads.py), [Vector/Graph encoders](../src/models/obs_encoders.py), [Actor-Critic](../src/models/actorcritic.py), [online driver](../src/online/driver.py), [replay](../src/online/replay.py), [World Model updater](../src/online/wm_step.py), [behaviour updater](../src/online/behaviour_step.py), [CyberWheel adapter](../src/obs/adapters/cyberwheel.py).

## 3. מה הושלם לפי שלב

| שלב | סטטוס | מה נעשה ומה אומת | מה לא נעשה / לא הוכח |
|---|---|---|---|
| **1 — ביקורת פרויקט ו־HPC** | **הושלם ומתועד; היסטורי** | דוח מ־14.11.2026 מתעד שני checkouts, סביבות Python, נראות GPU/Slurm, קבצים ושינויים שיש לשמר. | אין כאן בדיקה חיה/עדכנית של כללי אתר HPC. ה־audit לא הגיש job ולא אימן. |
| **2 — קריאת ארכיטקטורה ו־smoke** | **הושלם חלקית; execution smoke בלבד** | דוח מתעד מעבר import, 18 בדיקות רכיבים מדווחות כעוברות, וריצת Vector מבודדת ב־15 מארחים: 5 פרקים, 250 צעדים, 3 עדכוני WM ו־3 Actor-Critic. בנוסף נשמרו smoke ישנים של Vector/Graph ו־GNN-PPO. | לא נמדד G3, לא נוצר checkpoint של World Model ב־smoke הייחודי, לא נבדקה למידה על held-out, ולא שוחזר המאמר. |
| **3 — audit מדרגיות/ייצוג וממשקים** | **הושלם כתיעוד/ניתוח בלבד** | נסקרו תצורות 15/25/50/100, Vector/Graph, מדדי המקור, ממשקי Red/Blue, provenance ומגבלות ניסוי. | אין ריצת scale של התזה. תצורה בקובץ אינה ראיה שהיא רצה. |
| **4 — תכנון התאמה לשני תפקידים** | **הושלם כתכנון בלבד** | מסמך מתאר Red לומד מול Blue scripted, הפרדת מידע, reward Red, timing של CyberWheel, רכיבים אפשריים למחזור ותנאי smoke gate. | לא אושר/נבחר סופית כל חוזה Blue/Red, לא שונה קוד, לא רצה סימולציה. |
| **5 — אבטיפוס משותף** | **לא התחיל** | אין תוצר מימוש/בדיקה שנמצא. | אין paired runner, אין smoke של שני התפקידים ואין checkpoint תוקף. זהו השלב הבא לאחר אישור. |
| **6 — baseline model-free לתוקף** | **לא התחיל** | קיימים בספרייה baselines מקוריים למגן. | אין baseline Red תואם תחת אותם observation/action/reward ו־Blue script. |
| **7 — RQ1, scale** | **לא התחיל** | קיימים recipes/configs מקוריים לכל ארבעת הגדלים. | אין ניסויי תוקף/השוואה או הוכחת ביצועים לכל גודל. |
| **8 — RQ2, ייצוג** | **לא התחיל לתוקף** | Vector/Graph encoders קיימים למערכת ההגנה המקורית; נשמר smoke Graph ישן ב־15 hosts. | אין השוואת Vector/Graph לתוקף ואין חוזה Graph שמוכח גלוי ל־Red. |
| **9 — סטטיסטיקה ותוצאות מחקר** | **לא התחיל** | נמצאו קובצי JSON של smoke. | אין CSV/TSV של ניסויי התזה, ניתוח רב־seed, plots או מדדי תוקף. |
| **10 — הגשת מחקר** | **חלקי, תיעוד בלבד** | קיימים Phase 1–4 וחומרי handoff; דוח ואינדקס/פרומפט בגרסאות חדשות נוצרים במסמכים אלה. | אין חבילת תוצאות/קוד תוקף/מצגת סופית או טענות מחקר שנבדקו. |

## 4. מצב היפוך התפקידים — התשובות הישירות

### האם מגן scripted תוכנן או מומש?

- **קיים בקוד:** שכבת Blue scripted ללא Torch עם policies המכבדים legal-action mask, כולל `DeployThenStop` כ־rule/control קבוע.
- **מגבלה:** `DeployThenStop` הוא בעיקרו open-loop ואינו מגיב לתצפיות תוקף. hook בשם `observe()` קיים, אבל collector קיים לא מחבר אותו ללולאת תצפית-תגובה הרלוונטית.
- **תכנון בלבד:** Phase 4 מציע כלל Blue תגובתי שמסתמך רק על התראות שנצפו, לצד מגבלת תגובה ו־fallback חוקי. הוא לא נכתב, לא נבחר סופית ולא אומת. לכן לא נכון לומר שהמגן הדרוש לתזה כבר מומש.

### האם pipeline הלמידה הותאם מתפקיד מגן לתוקף?

לא. `build_env()` הנוכחי מפעיל ממשק RL של Blue ומשאיר Red scripted. ה־driver, observation adapter, action vocabulary, sequence/replay arrays ו־reward targets מתארים את Blue. לא חוברה תצפית Red או פעולה Red ל־Actor/RSSM, ולא הוגדר חוזה replay לנתוני התוקף.

### אילו ממשקי תוקף קיימים?

ב־CyberWheel runtime sibling נמצאו `RLARTAgent`, `RedObservation`, action space/mask ל־Red, ו־`CyberwheelRL.step()` שיכול לקבל פעולות משני הצדדים. אלה **ממשקי סימולטור**, לא World Model, לא policy שאומן ולא צינור תזה מאומת. קוד runtime: [Red RL adapter](../../../CyberWorld/CyberWorld-768Dnotzip/cyberwheel/cyberwheel/red_agents/rl_red_agent.py), [Red observation](../../../CyberWorld/CyberWorld-768Dnotzip/cyberwheel/cyberwheel/observation/red_observation.py), [joint CyberWheel API](../../../CyberWorld/CyberWorld-768Dnotzip/cyberwheel/cyberwheel/cyberwheel_envs/cyberwheel_rl.py).

### מה אפשר למחזר ומה מחייב התאמה?

- **מועמדים למחזור לאחר בדיקות:** עקרון RSSM prior/posterior, mechanics של רצפי replay, optimizer/update mechanics, תבנית prediction heads, Critic/imagination ו־loss components כלליים.
- **חייבים להיות מוגדרים מחדש או מותאמים:** observation adapter ו־allowlist של Red, padding/unknown masks, action indexing/embedding/mask של Red, temporal alignment, state targets, native Red reward ו־termination, replay schema, policy bridge, evaluation וה־baseline.
- **Graph:** edge list המקורית נגזרת מהטופולוגיה המלאה. אין להניח ש־Red רשאי לראות אותה. RQ2 דורשת Graph שמכיל רק מידע שנחשב מותר וגלוי לתוקף, אחרת ההשוואה אינה הוגנת.

### האם Red-vs-Blue המבוקש נבדק?

לא. CyberWheel מבצע Blue לפני Red, ולכן תגובת Blue היא לכל היותר לתצפית קודמת ולא לפעולת Red שתבוצע באותו צעד. כמו כן, `info` במצב evaluation עשוי לכלול נתוני סימולטור פנימיים; הוא אינו יכול לעבור למדיניות. הפרדת מידע ותזמון אלה נותחו אך לא נבדקו מקצה לקצה.

## 5. RQ1 — מדרגיות רשת

**שאלה:** האם World Model מכוון-תוקף שומר על ביצועים ויעילות דגימות ב־15, 25, 50 ו־100 מארחים, ביחס ל־baseline תוקף מתאים?

- **מה קיים:** קונפיגורציות מקור עבור ארבעת גדלי הרשת; לכל גודל מותאמים network YAML, מספר צעדים לפרק, decoy capacity/slots ונתוני Graph. recipe המקורי שומר בערך על תקציב 52,500 צעדי סביבה במתכוני ההגנה.
- **מה נבדק מקומית:** ריצות smoke מקוריות ב־15 hosts בלבד. Phase 2 הייחודי הוא Vector בלבד. קבצי הרשת ל־25/50/100 אינם הוכחה לריצות.
- **מה לא נבדק:** אף גודל לתוקף לומד; לא הושלמו local scale cells ב־25/50/100; לא קיימים `results/SCALE` או `data_n25`, `data_n50`, `data_n100` ב־runtime checkout לפי בדיקת Phase 3. אין baseline Red, ASR, sample efficiency או cross-size checkpoint transfer.
- **תכנון נדרש:** לקבוע budget/seeds/held-out evaluation, מדד הצלחה של המשימה לתוקף, תגמול Red, Blue script קבוע ומשאבי HPC. לדווח task success בנפרד מ־reward. מדד crossing מול `deploy_then_stop` של המאמר הוא מדד הגנה, ואינו עובר לתוקף.

לכן: התמיכה בקונפיגורציה היא **קיימת**; אימות הריצה בכל ארבעת הגדלים הוא **לא בוצע**; תוצאות RQ1 לתזה הן **לא קיימות**.

## 6. RQ2 — ייצוג רשת

**שאלה:** האם World Model מכוון-תוקף שומר על ביצועים/יעילות כאשר מחליפים Vector ב־Graph?

- **Vector המקורי:** MLP per-node + node identity embedding; tokens עוברים attention/fusion ו־pooling.
- **Graph המקורי:** אותם per-node features ו־identity, בתוספת message passing על topology edge list; הזרוע המתועדת משתמשת בשתי שכבות GAT וארבעה heads, ואחריה אותו fusion/RSSM.
- **בדיקות קיימות:** smoke ישן של Graph ב־15 hosts מול Red scripted; Phase 2 הייחודי בדק Vector בלבד. אלה לא ניסויי תוקף ולא מוכיחים יתרון של ייצוג כלשהו.
- **לא נבדק:** שום comparison של Red Vector מול Red Graph. Graph adjacency לתוקף עוד לא הוגדרה כחלק מחוזה תצפית מותר.
- **תכנון הוגן:** להשוות באותה רשת, באותם seeds, observation/action masks, Blue script, budget ו־evaluation; לשנות רק את צורת הייצוג. יש להפריד זאת משינוי host-count/topology. Cross-size transfer של checkpoint לא הוכח.

## 7. ניסויים ובדיקות שבוצעו בפועל

כל הריצות המתועדות בטבלה הן **תצורת התפקידים המקורית: Blue לומד, Red scripted**. אף אחת מהן אינה אימון תוקף.

| ריצה | הגדרה | מספר צעדים/פרקים ועדכונים | תוצאות מתועדות | מסקנה נכונה |
|---|---|---|---|---|
| Phase 2 Vector smoke ייחודי, 14.11.2026 | 15 מארחים, 3 subnets, 30 slots לייצוג כולל decoys; Red=`BFSServerDowntime`; Blue Vector learner; seed 20261114 | 2 prefill + 3 train, 5×50 = 250 צעדי סביבה; 3 עדכוני WM ו־3 Actor-Critic; ~3.35 שניות | returns: −14,113; −39,106; −99,106; −99,106; −49,111. WM total losses בשלושת עדכוני האימון: 9.244, 9.260, 9.177. control=986.7 לא הושג. G3 כבוי; אין checkpoint WM. | Pipeline smoke בלבד. losses הם train losses ולא fidelity/held-out. אין ראיית הצלחת למידה. |
| Vector smoke ישן, 31.10.2026 | 15 מארחים; Red scripted; Blue Vector learner | 5×50=250; 2 prefill + 3 train; 3 עדכונים | −58,709; −4,814; −57,904; −64,104; −43,503; loss אחרון מדווח כ־9.02 | log אומר שלא עבר control 986.7 בחמישה פרקים; לא עומד ב־trailing-10. |
| Graph smoke ישן, 31.10.2026 | אותה תצורת 15-host/roles; Blue Graph learner | 5×50=250; 3 עדכונים | −58,709; −4,814; 85; 93; 1,190 | פרק יחיד עבר 986.7, אך רק 5 פרקים; log אומר “never crossed”. אין מדד trailing-10 תקף ואין הוכחת למידה. |
| GNN-PPO smoke ישן, 31.10.2026 | 15 מארחים; Blue GNN-PPO; Red scripted `ServerDowntime` | 3×50=150 צעדים; 3 PPO updates | −1,816; −2,005; −76,813; value loss אחרון דווח ~247.9 מיליון | בדיקת חיבור בלבד, ללא held-out policy evaluation. checkpoint הוא Blue GNN-PPO, לא תוקף ולא World Model. |
| בדיקות תוכנה | `test_actorcritic_inert.py`, `test_gnnppo_inert.py` | 13 + 5 = 18 checks, לפי Phase 2 report | כולן דווחו כעברו | בדיקות רכיבים בלבד; לא בדיקת למידה ולא תצורת תזה. לא הורצו מחדש במסגרת audit זה. |

פרטי runtime/גודל VRAM במקורות מתועדים בריצות מסוימות אך אינם מדד ביצועים. בפרט, אין לפרש ירידה/עלייה ב־training loss כהוכחת מדיניות טובה. תוצאות המחבר/המאמר נשארות תוצאות של **הגנה**; הדוח לא מעתיק אותן כראיית תזה.

## 8. קשיים טכניים, פתרונות ומצבם

| קושי | טיפול/מצב | מה עדיין פתוח |
|---|---|---|
| גרסאות PyTorch שונות בסימולטור ובמודלים | נבנו/שימשו סביבות Python נפרדות וגבול JSON-lines; Phase 2 השתמש בסביבות הקיימות. | זהו פתרון למסלול המקורי; יש לשמרו ולוודא אותו לפני ניסוי חדש. אין לטעון שהתקנה נקייה אומתה בכל תנאי. |
| התקנת Graphviz/חבילות | ב־progress notes מתועדים חסר Graphviz ובעיית מקור הורדה; ההתקנות הושלמו לאחר טיפול נקודתי. | פקודת התקנת modeling המדויקת לא נשמרה; התקנה נקייה מאפס לא אומתה. |
| תקלות CyberWheel בחלק מ־Red strategies/terminal reward של PPO | runtime sibling כולל patch/config מקומיים; ה־README מסביר stale-name/target-pool guards ותיקון terminal reward retrieval. | תיקונים אלה מיועדים לתאימות הניסוי המקורי ולא מאמתים תוקף לומד או את כל מקרי הקצה. |
| כניסת מידע נסתרים | מתאם המקור שומר שדות TRUE מחוץ ל־encoder ומודל המקור מקבל observation בלבד. | יש לבנות ולבדוק allowlist נפרד ל־Red ולמגן script, במיוחד מול `info` עתיר־מידע. |
| יישור action/observation | הקוד המקורי מגדיר action שמותנה ב־RSSM כפעולה הקודמת שהובילה לתצפית הנוכחית. | צריך ליישם מחדש ולאמת את האילוץ ב־Red paired transitions וב־termination/truncation. |
| Graph דורש topology/node order תואמים | encoder בודק edge list, ומטא־נתונים נוצרים לכל גודל במקור. | האם adjacency זו מותרת/גלויה ל־Red אינו פתור; scale metadata לא נוצר/אומת לכל הגדלים. |
| smoke אינו מספיק ללמידה | הדוחות מפרידים במפורש בין pipeline execution לבין הצלחה; G3 כבוי בריצה הייחודית. | נדרש ניסוי מתוכנן ורב־seed אחרי אבטיפוס ובדיקת fidelity. |
| split checkouts ו־provenance | אינדקס זה מזהה main checkout ו־runtime sibling. | אין Git identity/hash עצמאי המאמת byte-for-byte התאמה ל־artifact הציבורי; יש לשמר שינויים לא־tracked ב־runtime. |

## 9. מצב נוכחי: עובד, קיים, לא מאומת

**קיים בקוד ושימש במסלול המקורי:** World Model/RSSM/heads, replay, Actor-Critic, Vector/Graph encoders, online collection ועדכוני optimizer; CyberWheel runtime והגדרותיו; helper-ים ל־Blue scripted; ניסויי smoke קצרים מקוריים.

**אומת תפעולית באופן מוגבל:** מסלול online Vector ל־Blue מול Red scripted ב־15-host smoke; 18 בדיקות רכיבים לפי דוח Phase 2; smoke Graph ו־GNN-PPO היסטוריים לפי JSON/logs. אלה לא אומתו מחדש בדוח הנוכחי.

**לא מאומת או חסר:** מדיניות Red לומדת; מערכת Red-vs-active-scripted-Blue; observation/action/reward/replay Red; leakage tests paired; baseline attacker; scale 25/50/100; RQ2 לתוקף; checkpoint transfer; תוצאות learning/held-out/multi-seed; CSV וגרפים מחקריים; HPC batch job scripts.

**הערת מסמך ישן:** `docs/ARCHITECTURE.md` מתחיל בטענה היסטורית ש־World Model לא נבנה. זו אינה הארכיטקטורה הנוכחית של קוד `src/models`/`src/online` ושל Phase 2; יש להציג את המסמך כהיסטורי, לא כמצב הנוכחי.

## 10. סיכום קצר לפגישה עם פרופ׳ שבתאי

CyberWorld המקורי הוא מערכת World Model ללמידת **מגן Blue** ב־CyberWheel מול Red scripted. נבדקו הארכיטקטורה וקוד ה־RSSM/Actor-Critic ונשמרו כמה smoke tests קצרים ב־15 מארחים. smoke ייחודי אחד הריץ 250 צעדים ושלושה עדכוני WM ו־Actor-Critic, אך לא עבר את control ולא מדד G3; smoke Graph קודם כלל פרק אחד מעל control, אך חמישה פרקים אינם עומדים במדד trailing-10. לכן אין ראיה שמדיניות למדה בהצלחה.

התקדמות לתזה היא כרגע **ביקורת ותכנון**: נמצאו ב־CyberWheel ממשק Red RL ו־Blue scripted helper-ים, ותועדו תנאי התאמה. ה־wrapper/learner הנוכחיים עדיין Blue-learning/Red-scripted. אין תוקף World Model, אין מדיניות Blue תגובתית מאושרת ואין ניסוי משותף. Phase 5 עדיין לא התחיל.

## 11. אבני הדרך הבאות — מתוכננות בלבד

1. לאשר עם המנחה את Blue script הפעיל והקבוע, חוזה התצפית/מסכה של Red, native Red reward ומדד task success; להחליט במפורש איזה מידע Graph מותר ל־Red לראות.
2. רק לאחר האישור, לבצע Phase 5 מוגבל ב־15 hosts: שתי תצפיות נפרדות, מסכות חוקיות, joint step ותזמון Blue-before-Red, reward Red נפרד, replay ויישור זמנים, בדיקות leakage, update/checkpoint smoke. לתייג זאת כ־execution check בלבד.
3. להגדיר ולבדוק baseline model-free **לתוקף** עם אותו ממשק Red ו־Blue script; אין להשתמש ב־Blue GNN-PPO/PPO המקורי כאילו הוא attacker baseline.
4. לקבע פרוטוקול RQ1/RQ2, seeds, held-out evaluation, budgets ואישור משאבי HPC לפני ניסויים ארוכים. להפריד scale מגודל הרשת מהשוואת Vector/Graph באותה רשת.
5. להריץ ולנתח ניסויים רק לאחר gates אלה; לדווח task success, return, sample efficiency, fidelity, יציבות, זמן ומשאבים בנפרד, ולסמן תוצאות חסרות כ־not measured.

## מקורות עיקריים

- [Phase 1 cluster audit](../../../CyberWorld/CyberWorld-768Dnotzip/docs/01_cluster_audit.md)
- [Phase 2 architecture and smoke report](../../../CyberWorld/CyberWorld-768Dnotzip/docs/02_cyberworld_architecture.md)
- [Phase 3 scalability/representation audit](03_scalability_representation_audit.md)
- [Phase 4 paired-role design](04_attacker_adaptation_design.md)
- [README וקוד CyberWorld הראשי](../README.md)
- [מאמר CyberWorld ב־arXiv](https://arxiv.org/abs/2609.31893) — תוצאות המאמר הן של המחקר המקורי על מגן, לא תוצאות תזה מקומיות.
