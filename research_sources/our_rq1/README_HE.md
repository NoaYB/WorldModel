# קוד ניסוי RQ1 שלנו

## מימוש פעיל

| רכיב | נתיב יחסי לשורש הפרויקט | תפקיד |
| --- | --- | --- |
| Red World Model / Dreamer-inspired | `src/attackers/world_model/` | מודל, למידה, אימון והערכה. אין להציגו כהעתק מאומת של DreamerV3 הרשמי. |
| Red GNN-PPO | `src/attackers/gnn_ppo/` | מדיניות גרפית; משתמש ב־`src/models/ppo_agent.py` מהבסיס. |
| Red PPO | `src/attackers/ppo/` | בסיס השוואה וקטורי. |
| מגן Blue מתוסרט | `src/defenders/scripted/blue.py` | הצבת decoys בתגובה להתרעות. |
| חיבור סימולציה ומדד | `src/red_world_model/environment.py`, `client.py`, `outcomes.py`, `legal.py`, `src/sim/paired_roles.py` | חיבור Red/Blue, פעולות חוקיות והצלחת העלאת הרשאות. |
| התאמות בקוד משותף | `src/models/rssm.py`, `src/sim/env_factory.py` | קבצי בסיס ששונו עבור הניסוי; להשוואה מול הארכיון של הבסיס. |
| דיווח ושחזור | `evaluation_methodology/`, `scripts/export_rq1_results_xlsx.py`, `docs/RQ1_*`, `outputs/rq1_fresh_seed_validation_20261225/` | פרוטוקול, מדדים, בדיקות, תוצאות ו־checkpoints. |

כל `src/attackers/`, `src/defenders/`, `src/red_world_model/` ו־`src/sim/paired_roles.py` אינם קיימים ב־commit הבסיס `5dd3292`; הם תוספות למחקר שלנו. חלק מהקבצים הישנים תחת `src/red_world_model/` הם מתאמי תאימות שמפנים למימושים בנתיבים החדשים. אין לייחס אותם למאמר CyberWorld. קובצי `src/models/rssm.py` ו־`src/sim/env_factory.py` קיימים בבסיס אבל שונים בגרסה הפעילה. תוצרי `outputs/` שייכים לניסוי שלנו ואינם תוצאות המאמר המקורי.

לביקורת מקור: `git diff 5dd329249e1ec8a0565239acf65b687d0ca0d71b -- src/models/rssm.py src/sim/env_factory.py src/red_world_model src/sim/paired_roles.py` מציג שינויים עוקבים; קבצים לא־מנוהלים ב־Git נבדקים ישירות במערכת הקבצים.
