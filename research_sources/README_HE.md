# הפרדת מקורות הקוד של המחקר

**נבדק:** 28 בדצמבר 2026

## שלושה רכיבים שונים

| רכיב | מיקום | מקור ומעמד |
| --- | --- | --- |
| בסיס CyberWorld המקומי | `/home/noayo/noa_t/CyberWorld/CyberWorld-768Dnotzip/`; צילום קפוא ב־`/home/noayo/noa_t/research_reference/cyberworld_paper_code/` | קוד הבסיס נמצא מחוץ לפרויקט הניסוי. הצילום הוא של commit מקומי `5dd329249e1ec8a0565239acf65b687d0ca0d71b`. המאמר מפנה אל `https://anonymous.4open.science/r/CyberWorld-768D/README.md`, אך לא הושלמה השוואת כל הקבצים בין האתר לעותק המקומי. |
| CyberWheel | `/home/noayo/noa_t/CyberWorld/CyberWorld-768Dnotzip/cyberwheel/` | סימולטור צד שלישי של ORNL, ממאגר `https://github.com/ORNL/cyberwheel`, ב־commit `6e535b50eea991ed48bb9eeb46b4b267090cc897`. ההתקנה המקומית כוללת שינויים; הוראות התיקון ב־`scripts/install_cyberwheel.sh` ו־`cyberwheel_patch/`. הסימולטור אינו כלול בארכיון הבסיס. |
| ניסוי RQ1 שלנו | [`our_rq1/`](our_rq1/), `RQ1/`, `src/attackers/`, `src/defenders/` ותשתית משותפת ב־`src/` | הרחבת Red: תוקף World Model, תוקף GNN-PPO, תוקף PPO, מגן Blue מתוסרט, מדדים והרצות. |

המאמר *CyberWorld: World Models for Sample-Efficient Autonomous Cyber Defense* זמין ב־<https://arxiv.org/abs/2609.31893>. במחקר שלנו נעשה שימוש במבנה הקוד המקומי ובמודולי World Model/PPO שלו, אבל תפקיד הסוכן והניסוי שונים: המאמר עוסק בעיקר ב־Blue, ואצלנו משווים תוקפי Red מול Blue מתוסרט.

## גבול הקוד

- **בסיס שלא שונה בניסוי Red:** בין היתר `src/models/actorcritic.py`, `src/models/heads.py`, `src/models/ppo_agent.py`, `src/online/wm_step.py`, ותצורות הבסיס. אלה קיימים בארכיון הבסיס ומיובאים בקוד Red.
- **קוד בסיס שעבר התאמה אצלנו:** `src/models/rssm.py` ו־`src/sim/env_factory.py`. הגרסאות המקוריות שמורות בארכיון הבסיס; הגרסאות הפעילות הן שלנו.
- **קוד חדש שלנו:** `src/attackers/`, `src/defenders/`, `src/red_world_model/`, `src/sim/paired_roles.py`, מודולי RQ1 ב־`RQ1/`, `evaluation_methodology/`, `synthetic_gnnppo/`, בדיקות ודוחות RQ1. המיפוי המלא ב־[`our_rq1/README_HE.md`](our_rq1/README_HE.md).

הקוד הפעיל נשאר במקומו כדי לשמור על הייבואים ועל אפשרות ההרצה. הארכיון הקפוא נמצא מחוץ לפרויקט הניסוי; הוא בסיס השוואה מקומי ואינו אימות בפני עצמו להתאמה מלאה למאגר המחברים.
