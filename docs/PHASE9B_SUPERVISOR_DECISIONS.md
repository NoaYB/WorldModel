# Phase 9B — Decision brief for Prof. Asaf Shabtai

**Requested decision** Review an independent evaluation protocol for the
original thesis, with the current data designated development evidence.
Phase 9B verifies methodology on generic controls. The overall recommendation
is CONDITIONAL GO for protocol review and NO-GO for beginning Phase 10.

## Thesis scope and current evidence

- **RQ1** Compare model-based and model-free reinforcement learning under
  controlled comparable conditions. PPO is a proposed comparator.
- **RQ2** Compare vector and graph representations with comparable
  topology, data, capacity and computational budget. Planned scaling
  covers 15, 25, 50 and 100 hosts.
- The 15-host prototype has bounded technical integration. The fixed Blue
  policy is the decoy-based `new-alert-decoy-v1`. Firewall and IDS extensions
  remain pending.
- On five development episodes and 250 eligible transitions, Arm B
  prior/posterior/persistence pooled MAE was .165442/.162588/.010102 at
  seed 20311119. Changed-target MAE was .730351/.691308/1.000000. There
  are 11,483 known targets, including only 64 changed and 11,124 unchanged.
  The historical A/B training comparison used one matched seed. A second
  inference draw used the same weights and gave .163231/.163226 prior and
  posterior MAE. The reconstruction bottleneck remains unresolved.
- Dataset revisions share 29/30 seeds. Four of five later historical
  test episodes appeared in earlier train/validation, and early test
  outcomes had been inspected. The first fit is invalidated for research
  inference. Current scores are development evidence. The sequence
  example verified safeguards only for its generic process.

The thesis scope remains appropriate. The immediate evidence gap concerns
independent validation and credible comparisons. The completed synthetic
program informs measurement.

## Proposed decisions awaiting approval

| Decision | Question for supervisor review |
| --- | --- |
| Claim and endpoint | Which minimum claim is needed before RQ1? Choose primary endpoints, information sets, practical thresholds and required class/event support. Treat multi-step or calibration endpoints as requirements when the eventual claim depends on them. |
| Independence and access | What provenance groups must be disjoint, what population should be represented, and who controls confirmatory evaluation access? Approve a protocol before expanding data collection, fitting or evaluation. |
| Statistical design | Which episode/group summaries and independent fits are needed to target useful precision? Prespecify negative, inconclusive and equivalence interpretations. |
| Reconstruction | Does a bounded passive diagnostic change the decision, and what could its comparator establish given an unknown conditional law? Keep proxy recoverability separate from information-loss proof. |
| PPO | Does PPO match the intended RQ and budget? Verify the original literature, baseline protocol, access and tuning rules before choosing it. |
| Defensive mechanisms | Should firewalls and IDS be required experimental conditions, optional robustness checks, or a later goal? Clarify which regimes must precede RQ1/RQ2. |
| Scope and sequencing | Agree on independent evaluation and progression criteria first. Revisit scale and representation after the 15-host comparison design is defensible. |

The table records proposals for review. It confers no approval or execution
authority. A favorable model result is unnecessary to report a rigorous
negative finding.

[Validity gate and generic results](PHASE9B_VALIDITY_GATE.md)

## הצעה לסגירת שלב 9

**שאלת הבדיקה.** האם מודל חיזוי עם משקלים קפואים מנבא שינוי בתצפית
בצעד הבא טוב יותר מבסיס חיזוי שמעתיק את התצפית הקודמת? ההערכה המוצעת
היא בדיקה פסיבית של רצפים שמורים, בסביבת 15 מארחים בלבד.

**נתוני הערכה.** לפני מדידה, מתעדים את מקור כל אפיזודה ובודקים שאין
חפיפה לפי מקור עם אפיזודות ששימשו לאימון, לכוונון או לבדיקה שכבר נצפתה.
מקפיאים את המשקלים, כללי ההכללה והמדדים לפני פתיחת התוצאות. שני החזאים
נמדדים על אותם יעדים ובאותו אופק, עם קלט שזמין בזמן החיזוי.

**מדדים מוצעים.** אם השאלה העיקרית היא חיזוי שינוי, המדד הראשי יהיה
ההפרש בשגיאה המוחלטת בין החזאים על יעדים שהשתנו, בחישוב מזווג לפי
אפיזודה. מדווחים גם את השגיאה על כלל היעדים, את מספר האפיזודות ואת
שכיחות השינויים. אפיזודות ללא שינוי נספרות בדוח הכיסוי ובמדד הכולל.
יחידת הניתוח היא אפיזודה או קבוצת מקור עצמאית, לפי מבנה האיסוף.

**החלטות לפגישה.** לאשר את אוכלוסיית הבדיקה, מי מחזיק בסט הסגור, מהו
פער השגיאה שייחשב משמעותי ומהי רמת הכיסוי והדיוק הדרושה. אם הכיסוי
או הדיוק נמוכים מהסף שייקבע, התוצאה תסווג כלא מכריעה. בדיקה של משקלים
קפואים יחידים תומכת במסקנה לגבי אותו מודל. טענה על השיטה מעבר לכך
דורשת חזרות אימון עצמאיות.

### תכנון שנקבע לפני מדידה

- **היקף.** חיזוי פסיבי לצעד אחד ברשת של 15 מארחים, עם משקלי Arm B
  קפואים. בסיס ההשוואה מעתיק את הערך הקודם.
- **כיסוי מזערי.** לפחות 30 אפיזודות ממקורות עצמאיים, מתוכן לפחות
  20 אפיזודות עם שינוי כשיר ולפחות 100 יעדים בינאריים שהשתנו בסך הכול.
  אלו ספי כיסוי מעשיים לבדיקה ראשונה. רוחב רווח הסמך יקבע את מידת הדיוק.
- **כלל החלטה.** מחשבים לכל אפיזודה את שגיאת הבסיס פחות שגיאת המודל
  על יעדים בינאריים שנצפו בשני הצעדים ושינו ערך. מדווחים ממוצע מזווג
  עם משקל שווה לכל אפיזודה כשירה ורווח סמך של 95% באתחול מחדש
  מזווג של 10,000 דגימות ברמת האפיזודה. קבוצת מקור משותפת נדגמת
  כיחידה אחת כאשר קיימת תלות בין אפיזודות.
  יתרון מעשי מוגדר מראש כירידה של 0.05 לפחות ב־MAE. אם כל רווח
  הסמך מעל 0.05, הסף הושג. אם כל הרווח מתחת ל־0.05, הסף לא הושג.
  רווח שחוצה את הסף או כיסוי חסר מובילים לתוצאה לא מכריעה.
- **דוח משלים.** מדווחים שגיאה כוללת, שגיאה על יעדים יציבים,
  כיסוי לפי אפיזודה והפרשני המדד הראשי לכל אפיזודה כשירה.
- **מצב הנתונים.** החיפוש בתוצרי הפרויקט מצא חלוקות פיתוח היסטוריות
  וקובצי הרצת אינטגרציה. טרם זוהה סט עצמאי עם מקור מתועד שעומד בתנאים.
