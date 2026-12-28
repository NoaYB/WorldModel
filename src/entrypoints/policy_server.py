"""CLI shim for the G5 world-model policy server. RUNS IN .venvs/modeling.

Spawned by eval/policy_eval.py from the cyberwheel venv; not usually run by hand.
The implementation lives in eval/policy_server.py.
"""

from __future__ import annotations

import sys

from eval.policy_server import main

if __name__ == "__main__":
    sys.exit(main())
