#!/usr/bin/env bash
# Clone upstream Cyberwheel at the pinned commit, apply our patch, install the config overlay.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
COMMIT=6e535b50eea991ed48bb9eeb46b4b267090cc897
[ -d cyberwheel/.git ] || git clone https://github.com/ORNL/cyberwheel.git cyberwheel
git -C cyberwheel checkout -q "$COMMIT"
PATCH=$PWD/cyberwheel_patch/cyberwheel_6e535b5.patch
if git -C cyberwheel apply --check "$PATCH" 2>/dev/null; then git -C cyberwheel apply "$PATCH"; echo "patch applied"
elif git -C cyberwheel apply --reverse --check "$PATCH" 2>/dev/null; then echo "patch already applied"
else echo "patch does not apply cleanly; inspect cyberwheel/ manually" >&2; exit 1; fi
cp cyberwheel_patch/configs/environment/*.yaml cyberwheel/cyberwheel/data/configs/environment/
cp cyberwheel_patch/configs/red_agent/*.yaml cyberwheel/cyberwheel/data/configs/red_agent/
echo "cyberwheel ready at $COMMIT with $(ls cyberwheel_patch/configs/environment | wc -l) env configs + $(ls cyberwheel_patch/configs/red_agent | wc -l) red-agent configs"
