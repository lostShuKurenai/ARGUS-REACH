#!/usr/bin/env bash
set -euo pipefail

# Hardware Integration V2 Launcher (starts disarmed in Simulation mode by default).
# Preserves scripts/launch_final_integration_test.sh unchanged.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

export QT_QPA_PLATFORM="${QT_QPA_PLATFORM:-xcb}"
export PYTHONDONTWRITEBYTECODE=1

exec "$ROOT_DIR/.venv/bin/python" "$ROOT_DIR/app.py" --final-integration --enable-lan "$@"
