#!/usr/bin/env bash
set -euo pipefail
PYTHON_BIN="${PYTHON_BIN:-python}"
cd "$(dirname "$0")"
"$PYTHON_BIN" - <<'PY'
import sys
print("Installing into:", sys.executable)
PY
"$PYTHON_BIN" -m pip install -r requirements-sac.txt
"$PYTHON_BIN" - <<'PY'
import mujoco, gymnasium, stable_baselines3, torch
print("MuJoCo:", mujoco.__version__)
print("Gymnasium:", gymnasium.__version__)
print("Stable-Baselines3:", stable_baselines3.__version__)
print("PyTorch:", torch.__version__)
PY
