#!/usr/bin/env bash
# .venvs/cyberwheel: Python 3.10, the pinned Cyberwheel dependency set, Cyberwheel installed editable.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
command -v uv >/dev/null || { echo "uv is required: https://docs.astral.sh/uv/" >&2; exit 1; }
[ -d cyberwheel ] || { echo "run scripts/install_cyberwheel.sh first" >&2; exit 1; }
uv venv --python 3.10 .venvs/cyberwheel
PY=.venvs/cyberwheel/bin/python
uv pip install --python "$PY" -r requirements/cyberwheel.txt
uv pip install --python "$PY" --no-deps -e cyberwheel
"$PY" -c "import cyberwheel.utils; from cyberwheel.cyberwheel_envs import CyberwheelRL; import gymnasium, pydantic, torch; print('cyberwheel venv ok: gymnasium', gymnasium.__version__, 'pydantic', pydantic.VERSION, 'torch', torch.__version__)"
