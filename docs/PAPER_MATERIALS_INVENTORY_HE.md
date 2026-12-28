# מפת חומרים לכתיבת מאמר — CyberWorld, CyberWheel וניסוי RQ1

**נבדק:** 28 בדצמבר 2026  
**תיקיית הניסוי:** `/home/noayo/noa_t/phase5_isolated/CyberWorld-red-wm-feature`

## תשובה קצרה

**לא. תיקיית הניסוי אינה מכילה את כל חומרי המאמר המקורי ואינה חבילה עצמאית של CyberWheel.** היא מכילה את קוד פרויקט CyberWorld, תוספת קוד לניסוי Red, תיקוני CyberWheel, דרישות Python ותוצרי RQ1. הסימולטור המלא וסביבת Python שלו נמצאים בתיקייה אחרת. מסמך המאמר המקורי ותוצרי הניסוי הכחול המלאים אינם נמצאים בתיקיית הניסוי.

חשוב להפריד בין שני מקורות:

1. **CyberWorld: World Models for Sample-Efficient Autonomous Cyber Defense** — המאמר שנתן השראה למחקר. הוא חוקר בעיקר World Model **בתפקיד Blue** על גבי CyberWheel. [עמוד המאמר ב־arXiv](https://arxiv.org/abs/2609.31893).
2. **CyberWheel** — הסימולטור החיצוני שבו שתי העבודות משתמשות. [מאגר הקוד הרשמי של ORNL](https://github.com/ORNL/cyberwheel).

## מה נמצא בתיקיית הניסוי

| חומר | מיקום | מצב |
| --- | --- | --- |
| קוד CyberWorld הבסיסי ותוספת Red RQ1 | `src/`, `scripts/`, `README.md` | קיים |
| תצורות של ניסויי CyberWorld | `src/configs/` | קיימות |
| תיקוני CyberWheel ותצורות שהפרויקט מוסיף | `cyberwheel_patch/` | קיימים; אינם הסימולטור המלא |
| דרישות Python | `requirements/cyberwheel.txt`, `requirements/modeling.txt` | קיימות |
| בדיקות ומסמכי פיתוח | `tests/`, `docs/` | קיימים |
| תוצרי ניסוי Red RQ1 | `outputs/rq1_fresh_seed_validation_20261225/` | קיימים: 72 checkpoints, דוח 14,400 אפיזודות, ניתוח, מניפסט hashes, ארכיון קוד ואקסל |
| תיקיית קוד CyberWheel מלאה | `cyberwheel/` | **אינה קיימת כאן** |
| סביבות Python של הפרויקט המקורי | `.venvs/` | **אינן קיימות כאן** |
| נתוני bootstrap של הניסוי הכחול המקורי | `data/` | **אינם קיימים כאן** |
| טבלאות וגרפים של המאמר המקורי | `results/FINAL/` | **אינם קיימים כאן** |
| PDF / קובצי BibTeX / קובצי מקור מאמר | בתיקיית הניסוי | **לא נמצאו** בבדיקת קובצי PDF,‏ BibTeX ו־TeX |

## מה נמצא מחוץ לתיקיית הניסוי

התיקייה `/home/noayo/noa_t/CyberWorld/CyberWorld-768Dnotzip/` מכילה התקנת CyberWheel תחת `cyberwheel/`, סביבת Python תחת `.venvs/cyberwheel/`, וכן `data/` ו־`checkpoints/`. מאגר CyberWheel המקומי נמצא ב־commit `6e535b50eea991ed48bb9eeb46b4b267090cc897`, עם ארבעה קובצי קוד ששונו ותצורות YAML נוספות. סקריפט `scripts/install_cyberwheel.sh` בתיקיית הניסוי מצהיר על אותו commit ועל תיקון מקומי מתוך `cyberwheel_patch/`.

גם בתיקיית CyberWorld הישנה הזו **לא נמצאה** `results/FINAL/`; תחת `results/` נמצאו שבעה קובצי תוצאות בלבד, בעיקר בדיקות smoke/audit. אין בכך הוכחה שכל תוצרי המחברים המקוריים היו זמינים במקום אחר; זו רק תמונת המצב של האחסון המקומי שנבדק.

## משמעות לשחזור ולכתיבת מאמר

הפרדת המקור והקוד החדש מתועדת ב־`research_sources/README_HE.md`. קוד CyberWorld המקומי והארכיון הקפוא שלו נמצאים מחוץ לפרויקט הניסוי, תחת `/home/noayo/noa_t/CyberWorld/CyberWorld-768Dnotzip/` ו־`/home/noayo/noa_t/research_reference/cyberworld_paper_code/`. המאמר מקשר למאגר אנונימי, אך טרם הושלמה השוואת כל קבצי המאגר המקוון לעותק המקומי.

- **לשחזור ניסוי RQ1:** הנתונים, ה־checkpoints וקוד הפרויקט נשמרו, אך ארכיון הקוד של RQ1 **אינו כולל את התקנת CyberWheel החיצונית**. יש לציין במתודולוגיה את commit הסימולטור, התיקון המקומי, תצורות הרשת, גרסאות סביבת Python ופקודת ההרצה.
- **להשוואה מול CyberWorld המקורי:** אין להציג את תוצרי RQ1 כאילו הם נתוני הניסוי הכחול המקורי. הם ניסוי חדש שבו שלושה תוקפי Red פועלים מול מגן Blue מתוסרט.
- **לתיאור התוצאה:** המדד הראשי ב־RQ1 הוא העלאת הרשאות במחשב כלשהו, לא בשרת יעד; גודל המודלים אינו תואם. פירוט ב־`docs/RQ1_RESULT_INTEGRITY_AUDIT_HE.md`.
- **לשלמות חומרי המקור:** לא ניתן לקבוע שכל קובץ ששימש את מחברי CyberWorld פורסם או קיים מקומית רק מתוך שתי התיקיות האלה. יש לצטט את גרסת המאמר ואת מאגר CyberWheel הרשמי ולשמור עותק מוסדר של המקורות שנבחרו למאמר החדש.
