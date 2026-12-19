# P26.2 Critical Functional Recovery Report

**Date:** 2026-12-09  
**Status:** **`LIVE VALIDATION PENDING`** (Automated & integration checks pass; awaiting live operator webcam walkthrough)  
**Backup Created:** `/home/dipesh/Documents/Dipesh/NRL_Backups/ARGUS_P26_1_PRE_P26_2_20261209.tar.gz` (30 MB)  
**Physical Motor Output:** Strictly `STOP`

---

## 1. Confirmed Root Causes (Phase A & Phase B)

1. **16-Point `[C]` Calibration Skipped Discrete 4-Target Classifier (`scripts/run_argus.py` lines 1276 & 1305):**
   - `if cal_four_target_mode and ...:` skipped `select_and_evaluate_four_target_classifiers` whenever the user ran 16-point `[C]` calibration (`cal_four_target_mode=False`).
   - Meanwhile, `if reach_cal or cal_four_target_mode:` forced `LinearRidgeScreenCalibrator(alpha=0.25)` instead of `compare_screen_calibrators`, which failed `REACH_2D_BOUNDS` with GazeNet V4 ONNX (`vertical_rmse_norm = 0.22–0.25`), leaving `d4_clf=NONE`, `reach4=False`, and `GAZE BLOCKED: 4-option gaze blocked (calibration insufficient)`.
2. **Uncalibrated Moving Yellow Cursor Rendered While `GAZE BLOCKED` (`scripts/run_argus.py` line 1647):**
   - Uncalibrated `yp` fallback coordinates were passed to `cursor_for_ui` even when `allow_gaze_selection=False`, rendering a moving yellow cursor inside `Food`/`Water`/`Washroom`/`Next` while `step_cursor` immediately blocked all focus and dwell.
3. **No Visual-Only Diagnostic Dwell Mode (`src/iot/patient_ui.py`):**
   - There was no way to isolate cursor/hit-testing/dwell from IoT dispatch when unapproved.
4. **Comparison with P14.1 / P20 Backups (`ARGUS_P14_1_20261208_103419.tar.gz`, `ARGUS_P20_20261208_161840.tar.gz`):**
   - P14.1/P20 used `compare_screen_calibrators` (`gazenet_ds_cnn_onnx` V1 achieved `100%` quadrant accuracy and `0.0339` H-RMSE in `p001` registry) without skipping `compare_screen_calibrators` on 16-point calibration.

---

## 2. Implemented Fixes (Phases C–F)

- **Enabled `compare_screen_calibrators` & `select_and_evaluate_four_target_classifiers` for 16-Point `[C]` Calibration (`scripts/run_argus.py`):**
  - Both `[C]` (16-point) and `[4]` (quick 4-target) now evaluate discrete 4-target classifiers (including `GeometricOnlyHVFourTargetClassifier` under the `>=90%` per-target held-out gate).
  - 16-point `reach3` calibration now runs `compare_screen_calibrators` rather than forcing a single `LinearRidgeScreenCalibrator`.
- **Gated Uncalibrated Cursor & Added Visual-Only Diagnostic Dwell (`scripts/run_argus.py`, `src/iot/patient_ui.py`):**
  - Normal unapproved mode (`allow_gaze_selection=False`, `diag_overlay_on=False`) no longer renders a misleading uncalibrated yellow cursor inside tiles.
  - Pressing `[I]` enables Diagnostic Gaze Mode (`diagnostic_sim_dwell=True`), permitting visual tile highlight and simulated dwell progress (`SIMULATED DIAG SELECT: <tile> (no IoT dispatch)`) with zero caregiver notifications.
- **Regression Test (`tests/test_p25_reliability.py`):**
  - Added `test_diagnostic_sim_dwell_highlights_without_dispatching_iot`.

---

## 3. Selected Gaze Backend & Launch Commands

- Default Assist command: `bash scripts/launch_argus.sh assist` (`gazenet_v4_onnx` with `GeometricOnlyHVFourTargetClassifier` fallback inside `select_and_evaluate_four_target_classifiers`, `--calib-points 16`, `--dwell-seconds 1.5`, `--layout reach3`, `--communication-only`).
- Explicit V1 comparison command: `bash scripts/launch_argus.sh assist --gaze-backend gazenet_ds_cnn_onnx` (preserves V1 DS-CNN ONNX where `p001` previously recorded `100%` quadrant accuracy).
- Drive command preserved untouched: `bash scripts/launch_argus.sh drive`.
- GUI launcher (`bash scripts/launch_argus.sh gui`) `assist` card matches CLI `assist`.

---

## 4. Verification & Live Acceptance Status

- `compileall`, `bash -n`, and full `unittest` suite executed after final edit (see `SESSION_CHECKPOINT.md`).
- **Live Validation Status:** **`LIVE VALIDATION PENDING`** — paused for operator webcam walkthrough (`Water` → highlight → 1.5s dwell → Confirm → 1 smartphone notification → caregiver acknowledgement).
