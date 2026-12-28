"""CLI shim for gate G5. RUNS IN .venvs/cyberwheel.

`bash scripts/wm.sh g5 --wm-ckpt ... --ac-ckpt ... --ppo-ckpt ...`

The implementation lives in `eval/policy_eval.py` alongside the other scoring
code; this file exists only so the stage is reachable through the same
`entrypoints.<stage>` dispatch every other stage uses (scripts/wm.sh:44).
"""

from __future__ import annotations

import sys

from eval.policy_eval import main

if __name__ == "__main__":
    sys.exit(main())
