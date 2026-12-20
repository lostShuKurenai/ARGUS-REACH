# ARGUS REACH — Backup and Restore Guide

## 1. Launch Command
```bash
bash scripts/launch_final_integration_test.sh
```

## 2. Private GitHub Repository Backup
- **Repository:** `https://github.com/lostShuKurenai/ARGUS-REACH` (**PRIVATE**)
- **Branch:** `upgrade/final-gaze-precision`
- **Release Tag:** `argus-reach-v1.0-prototype` (preserved)
- **Active Runtime Models (Git LFS):**
  - `models/gaze_net/ds_cnn_full/argus_gazenet_best.onnx`
  - `models/eye/face_landmarker.task`
  - `models/hand/hand_landmarker.task`
  - `models/hand/hand_mlp_v2_selected.npz`
  - `models/hand/hand_mlp_v2_selected.json` (standard Git)

### Excluded Private Artifacts (Local Only)
These files are intentionally excluded from GitHub via `.gitignore` and preserved only in local `_safe_backups/`:
- `models/gaze/registry/` & `models/gaze/backups/` (participant calibration profiles)
- `reports/demo_sessions/`, `*.db`, `*.sqlite` (local Care SQLite databases)
- `.venv/`, logs, and training-only checkpoints

## 3. Local Verified Backups
Located under `/home/dipesh/Documents/Raghav/NRL_ARGUS_REACH_FINAL/_safe_backups/`:
- `ARGUS_FINAL_WORKING_RELEASE_20261220`
- `ARGUS_FINAL_WORKING_RELEASE_20261220_FROZEN`
- `ARGUS_BEFORE_DIRECT4_STARTUP_FIX_20261220_210300`
- `ARGUS_BEFORE_GITHUB_BACKUP_20261220_211800`

## 4. Restore from GitHub
```bash
git lfs install
git clone https://github.com/lostShuKurenai/ARGUS-REACH.git
cd ARGUS-REACH
git checkout upgrade/final-gaze-precision
git lfs pull
cp -n configs/desktop_ui_settings.example.json configs/desktop_ui_settings.json
```
Verify protected model hashes against `MODEL_MANIFEST.md`, then run:
```bash
bash scripts/launch_final_integration_test.sh
```
