# ניסוי 1 — השוואת שלושה תוקפים ברשת של 15 מחשבים

זהו ניסוי הבסיס של RQ1. שלושת התוקפים הם Red World Model,‏ Red GNN-PPO ו־Red PPO; המגן הוא Blue מתוסרט שמציב decoys. הצלחה ראשית: דגל `escalated` במחשב כלשהו.

## קוד ותצורה

- קוד תיאום האימון וההערכה: [`../code/rq1_learning_curve.py`](../code/rq1_learning_curve.py).
- פקודת שחזור עם אותם זרעים ותקציבים: [`run.sh`](run.sh). יש לתת לה תיקיית פלט **חדשה**; היא אינה כותבת על תוצאות העבר.
- צילום תצורת רשת 15 המחשבים: [`15-host-network.reference.yaml`](15-host-network.reference.yaml), SHA256 `9745f0d05353fec5af606072e1450fdd54c4696f14ee53e8a602dd93efbeab48`. זהו עותק זהה לקובץ שבהתקנת CyberWheel, לצורכי תיעוד. בזמן הריצה, `environment.py` עדיין טוען את `15-host-network.yaml` מן החבילה המותקנת של CyberWheel.
- קוד התוקפים נמצא תחת [`../../src/attackers/`](../../src/attackers/), המגן תחת [`../../src/defenders/scripted/`](../../src/defenders/scripted/), וחיבור הסימולטור תחת [`../../src/red_world_model/`](../../src/red_world_model/) ו־[`../../src/sim/`](../../src/sim/). זוהי תשתית משותפת לניסויים נוספים.
- פרוטוקול הריצה המקורי: [`../../docs/RQ1_FRESH_SEED_VALIDATION_PROTOCOL_HE.md`](../../docs/RQ1_FRESH_SEED_VALIDATION_PROTOCOL_HE.md).
- תוצאות מקוריות ו־72 checkpoints: [`../../outputs/rq1_fresh_seed_validation_20261225/`](../../outputs/rq1_fresh_seed_validation_20261225/). אין להעבירן מכאן: ה־provenance שלהן כולל נתיבים ו־hashes.

הריצה הזאת משתמשת בגודל רשת אחד בלבד. כדי לענות על שאלת RQ1 לגבי רשתות גדולות יותר נדרשות ריצות נוספות, עם תיעוד נפרד לכל גודל רשת.

לאחר העברת הקוד ל־`RQ1/` בוצעה [בדיקת אינטגרציה קצרה](integration_smoke_20261228/STATUS_HE.md) שבה שלושת התוקפים והמגן השלימו אימון והערכה. הרצה מלאה חוזרת של פרוטוקול 8 הזרעים טרם בוצעה במיקום החדש, משום ש־CUDA אינו זמין בסביבת העבודה הנוכחית.
