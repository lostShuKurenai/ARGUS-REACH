# ARGUS REACH — Session Handoff (Classic Pro Final — Intelligence, Accuracy, Settings & Performance)

- **Timestamp:** `2026-12-20T18:10:00+05:30`
- **Active Directory:** `/home/dipesh/Documents/Raghav/NRL_ARGUS_REACH_FINAL/integration_staging`
- **Verified Upgrade Branch:** `upgrade/classic-pro-intelligence-final` (base: `f6a37f0`)
- **Verified Independent Backups:**
  - `ARGUS_WORKING_BEFORE_FINAL_UPGRADE_20261220_120111`
  - `ARGUS_CLASSIC_PRO_BEFORE_GAZE_FIX_20261220_133142`
  - `ARGUS_CLASSIC_PRO_WORKING_BEFORE_FINAL_INTELLIGENCE_UPGRADE_20261220_175540` (`CHECKSUM_VERIFY=OK`)
- **Historical Baseline (Untouched):** `/home/dipesh/Documents/Raghav/NRL_ARGUS_REACH_FINAL/candidates/dec09_p28_v4` (`3ae951b`)
- **Release Promotion:** NOT promoted to `restored_app` (awaiting operator physical sign-off).
- **Motor Safety:** Physical motor output disabled (`STOP`).

## Completed Upgrades
1. **Four-Card Gaze & Vertical Accuracy (`src/gaze/screen_calibration.py`, `src/gaze/calibration_guard.py`, `src/runtime/live_gaze_controller.py`):**
   - Identified root cause of `91.7%` horizontal vs `62.5%` quadrant (`RMSE 0.337`) as quadratic overfitting of 15 parameters onto low-SNR vertical features + downward-gaze EAR threshold (`0.20`) + false `focus4` approval on `y=0.50` horizontal validation targets.
   - Added `VerticalCompensatedRidgeCalibrator` (`vertical_compensated_ridge`) into `grouped_visit_cv_select()`, fixed `evaluate_four_quadrant_reliability()` 2D boundary checks, added dedicated 10-FIT/9-VAL `four_target` calibration aligned with 2×2 card centers + neutral center, adapted blink EAR baseline (`calibrate_ear_baseline`), and recorded balanced accuracy, per-card precision/recall, confusion matrix, neutral false activation, and rejection rate.
2. **Guided Four-Card Fallback & Settings Audit (`src/runtime/unified_app.py`, `src/ui/desktop_app.py`):**
   - Implemented 2-step horizontal **Guided Four Cards** (`guided4`: Stage 1 Left=Top Row / Right=Bottom Row -> release -> Stage 2 Left/Right card -> Confirmation) with Stage 2 `12s` timeout & tracking-loss reset.
   - Audited and fixed Settings: honest `Req` vs `Eff` layout display, `Recalibrate 4-Card [4]` button, `font_small` text scaling, offline camera preview label, `requested_layout` / `guided_four_card_enabled` persistence, and safe `Defaults` reset preserving calibration.
3. **Performance & P10 Legacy Test Fixes:**
   - Removed redundant `np.ascontiguousarray` wrapper in `src/eye/mediapipe_face_landmarker.py`, verified `face_init_count==1` & `gaze_init_count==1`, measured `332.3 ms` startup and `15.33 ms` landmark / `1.85 ms` V4 ONNX latency (`24.40 FPS` settled `/dev/video0`), fixed `args.filter_profile` compatibility in `scripts/run_eye_diagnostic.py`, and documented external dataset skip in `tests/test_p16_ai_and_safety.py`.

## Latest Verification
- `compileall`, `bash -n`, and all 7 protected model SHA-256 hashes verified unchanged.
- Targeted 10-module Classic Pro / Intelligence / Milestone suite: **`39/39` passed (`18.507s`)**.
- Full repository suite (`unittest discover -s tests`): **`312/314` passed, `1` skipped (`data/hand_landmarks` absent), `1` legacy assertion (`test_p12_adaptive_intelligence_and_loops.py:585` missing deprecated `models/gaze/gaze_calibration.json`)** in `150.655s`.
- Reports written under `_recovery/antigravity/`:
  - `FOUR_CARD_GAZE_ACCURACY_REPORT.md`
  - `SETTINGS_FUNCTIONALITY_AUDIT.md`
  - `PERFORMANCE_OPTIMIZATION_REPORT.md`
  - `FINAL_SYSTEM_VALIDATION.md`

## Manual Demonstration Commands (Run from `integration_staging`)
1. **Eye Gaze + Classic Pro UI + Brave Caregiver Dashboard:**
   ```bash
   bash scripts/launch_eye_demo.sh
   ```
2. **Hand Gesture + Classic Pro UI + Virtual Wheelchair Simulation:**
   ```bash
   bash scripts/launch_hand_demo.sh
   ```
