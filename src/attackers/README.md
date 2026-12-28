# מימושי תוקפי Red — תשתית משותפת למחקר

| תוקף | קוד ראשי | שימוש |
| --- | --- | --- |
| World Model | [`world_model/`](world_model/) | `model.py`, `learner.py`, `train_policy.py`, `evaluate.py`, `wm_training.py` |
| GNN-PPO | [`gnn_ppo/`](gnn_ppo/) | `gnn_ppo.py`, `graph_input.py` |
| PPO | [`ppo/`](ppo/) | `ppo.py` |

קוד RQ1 ב־`../../RQ1/code/` מתאם את שלושת התוקפים. חיבור הסימולטור, קידוד תצפית Red ומדדי התוצאה נשארים תחת `../red_world_model/`, מפני ששלושת התוקפים משתמשים בהם ושאלות מחקר נוספות יוכלו להשתמש בהם.

המודולים הישנים תחת `../red_world_model/` בעלי אותם שמות נשארו כמתאמי תאימות. קוד חדש צריך לייבא מן התיקיות שכאן.
