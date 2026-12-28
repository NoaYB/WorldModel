#!/usr/bin/env bash
# .venvs/modeling: Python 3.12, torch cu126, torch-geometric, transformers. Never imports cyberwheel.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
command -v uv >/dev/null || { echo "uv is required: https://docs.astral.sh/uv/" >&2; exit 1; }
uv venv --python 3.12 .venvs/modeling
PY=.venvs/modeling/bin/python
uv pip install --python "$PY" -r requirements/modeling.txt
"$PY" -c "import torch, torch_geometric, transformers; print('modeling venv ok: torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'transformers', transformers.__version__)"
