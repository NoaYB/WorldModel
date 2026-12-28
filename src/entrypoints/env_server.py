"""CLI shim for the Cyberwheel env server. RUNS IN .venvs/cyberwheel.

Spawned by `online/driver.py` from the modeling venv; not usually run by hand.
The implementation lives in `sim/env_server.py`.
"""

from __future__ import annotations

import sys

from sim.env_server import main

if __name__ == "__main__":
    sys.exit(main())
