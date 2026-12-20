# ARGUS REACH — Release Notes (`argus-reach-v1.0-prototype`)

## Release Overview
Software freeze checkpoint (`argus-reach-v1.0-prototype` + permanent Direct Four Cards startup fix) delivering unified live Eye Gaze communication (`ASK`), Hand V2 wheelchair simulation (`DRIVE`, physical motors locked to `STOP`), LAN-authenticated Caregiver IoT dashboard (`CARE`), and `SETTINGS`.

## Key Highlights
- **Verified Gaze Baseline:** Preserved GazeNet V4 DS-CNN ONNX + 7D hybrid features + `VerticalCompensatedRidgeCalibrator` (operator live session: `100%` horizontal accuracy, `100%` quadrant accuracy, `0.183` RMSE, `26.4 FPS`, `18.1 ms` gaze latency).
- **Direct Four Cards & Guided Four Cards:**
  - Direct Four Cards (`reach3`, `horizontal_only=False`) activates automatically when qualified calibration is restored on startup.
  - Guided Four Cards (`guided4`) displays a single unified Stage 1 row highlight/progress/ring and single-card Stage 2 selection.
  - Added temporary non-dispatching `Diagnostic 2D Test [T]` for unconstrained X/Y cursor inspection.
- **Cursor Stabilization:** Five selectable profiles (`Original`, `Balanced`, `Stable`, `Smooth`, `Responsive`) with 3-frame post-blink/tracking-loss recovery ramp and downward-gaze EAR separation.
- **Hand V2 Simulation (`~20.8 FPS`):** 104D NumPy MLP (`no PyTorch required`), strict single-hand acceptance, multi-hand rejection, closed-fist E-STOP latch, and automatic `STOP` on section switch.
- **Factory Defaults:** `requested_layout="reach3"`, `filter_profile="Responsive"`, `dwell_seconds=2.5`, `theme="light"`, `language="en_hi"`, `text_scale_pct=100`, `simple_mode=True`, `camera_preview_enabled=False`, `tts_enabled=True`, `auto_scan_enabled=False`.

## Known Limitations & Test Notes
- **Calibration Sensitivity:** If a calibration session has poor vertical separation (`focus4_approved=False`), the system safely retains `Guided Four Cards` / `Horizontal Two Cards` fallback without overwriting `requested_layout="reach3"`.
- **Full Suite Status (prior freeze run, 341 tests):** `337` passed, `1` skipped (`data/hand_landmarks` dataset absent), `3` failures:
  1. `test_p12_adaptive_intelligence_and_loops.py:585` (legacy check for removed `models/gaze/gaze_calibration.json`).
  2. `test_final_intelligence_upgrade.py:290` (legacy assertion expecting old `1.5s` reset default instead of `2.5s`).
  3. `test_classic_pro_gaze_recovery.py:214` (transient Tk canvas configure timing race under full-suite load; passes `5/5` standalone).
- **Targeted Startup & Regression Suite (latest):** `16/16` passed (`tests.test_final_release_restart`, `tests.test_direct_four_card_fix`, `tests.test_final_gaze_precision`, `tests.test_classic_pro_gaze_recovery`) + bounded real-launcher startup verification (`HorizontalOnly=False`, `Effective=reach3 (LIVE_FOUR_CARD)`, `Filter=Responsive`, `CAMERA_FREE`).
