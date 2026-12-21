#!/usr/bin/env bash
set -euo pipefail

# Dedicated Raspberry Pi ARM64 launcher for ARGUS REACH.
# Retains the laptop launcher (scripts/launch_final_integration_test.sh) unchanged.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

VENV_PY="${ARGUS_PI_VENV:-$ROOT_DIR/.venv_pi/bin/python}"
if [[ ! -x "$VENV_PY" ]]; then
  VENV_PY="$ROOT_DIR/.venv/bin/python"
fi

if [[ ! -x "$VENV_PY" ]]; then
  echo "[ARGUS PI] Missing virtual environment (.venv_pi or .venv). Run scripts/install_raspberry_pi.sh first." >&2
  exit 1
fi

export QT_QPA_PLATFORM="${QT_QPA_PLATFORM:-xcb}"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-2}"

exec "$VENV_PY" "$ROOT_DIR/app.py" --final-integration --enable-lan "$@"
