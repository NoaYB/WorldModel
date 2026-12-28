# RQ1 — העלאת הרשאות כאשר הרשת גדלה

## שאלת המחקר

כיצד משתנים שיעור הצלחת העלאת ההרשאות ויעילות האימון של תוקף World Model, תוקף GNN-PPO ותוקף PPO כאשר מספר המחשבים ברשת הסימולציה גדל, מול אותו סוג של מגן Blue מתוסרט?

## מה כבר הורץ

הרצת RQ1 הקיימת היא **נקודת בסיס של 15 מחשבים**. היא משווה את שלושת התוקפים בתקציבי אימון שונים מול מגן Blue שמציב decoys. מדד ההצלחה הראשי הוא הופעת דגל `escalated` במחשב כלשהו. תוצאות זו **אינן** בודקות עדיין את השפעת הגדלת הרשת, ואינן מוכיחות הכללה לרשתות גדולות יותר.

- תוצאות ודוח: [`../outputs/rq1_fresh_seed_validation_20261225/`](../outputs/rq1_fresh_seed_validation_20261225/)
- פרוטוקול ותיאור: [`../docs/RQ1_FRESH_SEED_VALIDATION_PROTOCOL_HE.md`](../docs/RQ1_FRESH_SEED_VALIDATION_PROTOCOL_HE.md)
- ביקורת תוצאות: [`../docs/RQ1_RESULT_INTEGRITY_AUDIT_HE.md`](../docs/RQ1_RESULT_INTEGRITY_AUDIT_HE.md)
- בדיקת חיבור לסימולטור: [`../outputs/integration_check_20261228/cyberwheel_connection.log`](../outputs/integration_check_20261228/cyberwheel_connection.log)

**קוד ניסוי 15 המחשבים:** [`experiment_1_15_hosts/`](experiment_1_15_hosts/) מכילה את פקודת השחזור, צילום תצורת הרשת ותיעוד הקישורים לתוצאות. קוד תיאום הריצות והניתוח הועבר ל־[`code/`](code/). הקבצים ב־`src/red_world_model/` בעלי שמות זהים נשארו כמתאמי תאימות לפקודות הישנות ולבדיקות.

## הפרדת תשתית המחקר מהניסויים

קוד הסוכנים, המגן והחיבור לסימולטור נשאר **משותף לשאלות מחקר נוספות**. אין לשכפל אותו לכל ניסוי: הניסויים ב־`RQ1/` יפנו אליו ויקבעו תצורה, זרעים, תקציבים, גודל רשת ונתיבי פלט משלהם.

| תשתית משותפת | מיקום |
| --- | --- |
| World Model, GNN-PPO ו־PPO | [`../src/attackers/`](../src/attackers/) |
| המגן המתוסרט | [`../src/defenders/scripted/`](../src/defenders/scripted/) |
| תצפיות Red, לקוח הסימולטור ומדדי הצלחה | [`../src/red_world_model/`](../src/red_world_model/) |
| ממשק הצעדים המשותף ל־Red ול־Blue | [`../src/sim/paired_roles.py`](../src/sim/paired_roles.py) |
| יצירת סביבת CyberWheel | [`../src/sim/env_factory.py`](../src/sim/env_factory.py) |
| התקנת CyberWheel החיצונית | `/home/noayo/noa_t/CyberWorld/CyberWorld-768Dnotzip/cyberwheel/` |
| קוד CyberWorld המקומי ששימש בסיס | `/home/noayo/noa_t/CyberWorld/CyberWorld-768Dnotzip/` |

כל ריצה עתידית של RQ1 תקבל תיקיית ניסוי נפרדת בתיקייה זו, עם תצורה, פקודת הרצה, נתיב תוצאות והפניה לגרסת הקוד ששימשה אותה. תוצאות הריצה שכבר בוצעה נשארות ב־`outputs/` כדי לא לשבור הפניות או hashes שמורים; כאן נשמר קישור אליהן.

## לפני הסקת מסקנה על גודל הרשת

יש להריץ את שלושת הסוכנים על יותר מגודל רשת אחד, עם אותו פרוטוקול הערכה ועם תיעוד גודל הרשת בכל ריצה. יש להבחין בין העלאת הרשאות במחשב כלשהו לבין העלאת הרשאות בשרת יעד והשלמת יעד התקיפה.
