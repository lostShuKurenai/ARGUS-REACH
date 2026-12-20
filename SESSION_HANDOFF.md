# ARGUS REACH — Session Handoff (Private GitHub Backup & Model Preservation)

- **Timestamp:** `2026-12-20T21:25:00+05:30`
- **Active Directory:** `/home/dipesh/Documents/Raghav/NRL_ARGUS_REACH_FINAL/integration_staging`
- **Private GitHub Repository:** `https://github.com/lostShuKurenai/ARGUS-REACH` (`PRIVATE`)
- **Uploaded Branch:** `upgrade/final-gaze-precision`
- **Release Tag Preserved:** `argus-reach-v1.0-prototype`
- **Pre-Upload Local Backup:** `_safe_backups/ARGUS_BEFORE_GITHUB_BACKUP_20261220_211800` (`CHECKSUM_VERIFY=OK`, preserves operator's local calibration & settings)
- **Previous Backups Preserved:** `ARGUS_FINAL_WORKING_RELEASE_20261220`, `ARGUS_FINAL_WORKING_RELEASE_20261220_FROZEN`, `ARGUS_BEFORE_DIRECT4_STARTUP_FIX_20261220_210300`
- **Motor Safety:** Physical motor output locked to `STOP`.

## Active Runtime Models (Git LFS + SHA-256 Verified)
- `models/gaze_net/ds_cnn_full/argus_gazenet_best.onnx` (`420,446 B`): `78fe9393e6b095b815a7cfe7a72a32a1971d8c36d4238535365b66f651b7ad8f`
- `models/eye/face_landmarker.task` (`3,758,596 B`): `64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff`
- `models/hand/hand_landmarker.task` (`7,819,105 B`): `fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1`
- `models/hand/hand_mlp_v2_selected.npz` (`91,372 B`): `97b78787c37de9e5ca9ddbef08e5979af16117a049921b4320eeea028527ccec`
- `models/hand/hand_mlp_v2_selected.json` (`491 B`): `c70f3721a3efbff37bf9c9c31fc123e551a712a5c419b76d5a8940b1f436d767`

## Excluded Private Artifacts
- `models/gaze/registry/`, `models/gaze/backups/` (participant calibration profiles)
- `reports/demo_sessions/`, `*.db`, `*.sqlite` (Care SQLite databases)
- `.venv/`, logs, and training-only checkpoints

## Independent Clone Verification
- Fresh clone to `/tmp/argus_clone_verify_*` with `git lfs install --local && git lfs pull`:
  - All 5 model/metadata SHA-256 checksums matched 100%.
  - `app.py`, `scripts/launch_final_integration_test.sh`, `assets/`, and docs verified present; `0` sensitive DB/env/calibration files present.
  - Smoke test `python app.py --final-integration --no-camera --headless --smoke` passed (`Motors=DISABLED`).

## Launch Command
```bash
bash scripts/launch_final_integration_test.sh
```
