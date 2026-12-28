#!/usr/bin/env bash
# Stage -> venv dispatcher. Every stage runs in exactly one venv:
#   dreamer      modeling    online world-model loop (spawns env_server in the cyberwheel venv)
#   g5           cyberwheel  deploy_then_stop controls / scoring of saved PPO checkpoints
#   env_server   cyberwheel  the environment child process (used by dreamer / gnnppo)
#   edges        cyberwheel  host graph -> <data_dir>/phase1/edges.json
#   scale_meta   cyberwheel  <data_dir>/phase1/{meta.json,arrays.npz,edges.json} for one network size
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONPATH=src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

stage="${1:?stage required: dreamer|g5|env_server|edges|scale_meta}"; shift || true
case "$stage" in
  dreamer)    venv=modeling;   entry=dreamer ;;
  g5)         venv=cyberwheel; entry=policy_eval ;;
  env_server) venv=cyberwheel; entry=env_server ;;
  edges)      venv=cyberwheel; entry=edges ;;
  scale_meta) venv=cyberwheel; entry=scale_meta ;;
  *)          echo "unknown stage: $stage" >&2; exit 2 ;;
esac
py=".venvs/$venv/bin/python"
[ -x "$py" ] || { echo "missing venv: $py (run scripts/env_setup_$venv.sh)" >&2; exit 2; }
exec "$py" -m "entrypoints.$entry" --stage "$stage" "$@"
