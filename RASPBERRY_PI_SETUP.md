# ARGUS REACH — Raspberry Pi ARM64 Deployment Guide

> **Note:** Confirm exact Raspberry Pi model, RAM, and OS before locking platform-specific wheel versions. Laptop `x86_64` execution (`bash scripts/launch_final_integration_test.sh`) remains unchanged.

## 1. Environment & Dependencies (`requirements_pi.txt`)
```bash
sudo apt-get update && sudo apt-get install -y python3-venv python3-tk v4l-utils git-lfs
git lfs install --local && git lfs pull
python3 -m venv .venv_pi
.venv_pi/bin/pip install --upgrade pip
.venv_pi/bin/pip install -r requirements_pi.txt
```

## 2. Launch on Raspberry Pi
```bash
bash scripts/launch_argus_pi.sh
```
- Uses `.venv_pi/bin/python` (falling back to `.venv/bin/python`), sets `OMP_NUM_THREADS=2` / `OPENBLAS_NUM_THREADS=2`, enables `--final-integration --enable-lan`, and starts **disarmed**.
- Do not claim Raspberry Pi FPS/latency until measured directly on the physical Pi hardware.
