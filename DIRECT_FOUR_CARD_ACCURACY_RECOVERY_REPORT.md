# ARGUS REACH — Direct Four-Card Accuracy Recovery Report

- **Branch:** `fix/direct-four-card-accuracy-recovery` (branched from `59374c709cd6b5454c7e56ef36005e7a180db11c`)
- **Verified Pre-Repair Backup:** `_safe_backups/ARGUS_BEFORE_DIRECT4_ACCURACY_RECOVERY_20261221_1251` (`sha256sum -c`: all 14 protected assets OK)
- **Preserved History & Backups:** `argus-reach-v1.0-prototype`, `upgrade/final-gaze-precision` (`496f25b`), `feature/physical-robotics-integration` (`17d2329`), `feature/hardware-integration-v2` (`8df975c`), `fix/hardware-v2-gaze-camera-recovery` (`59374c7`), and `_safe_backups/ARGUS_FINAL_WORKING_RELEASE_20261220_FROZEN`
- **Motor Safety:** Physical motor output remains locked to `STOP`; `ARGUS_HARDWARE_VERIFIED` remains `0`.

## P1 — Root Cause Forensics (Why Logitech C930e Failed Vertical Separation)
Comparing the working Dec 20/21 internal webcam calibration (`device_ff87da5b3519eb27042fac8e`, `linear_ridge`, `RMSE=0.087`, `Horiz=100%`, `Quad=100%`, `neutral_false_activation=0.0`) against the Logitech C930e calibration (`device_9620db6e87f50d706d3a23f3`, `RMSE=0.2637`, `Horiz=100%`, `Quad=78.12%`, `neutral_false_activation=1.0`, `TL->BL: 8/16`, `TR->BR: 4/16`) identified three software bugs — **not** missing vertical camera signal (`v4_pitch` std was `0.0617` on C930e vs `0.0408` on internal webcam):

1. **Quadratic Parabola Overfitting on 5-Target `four_target` Calibration ([calibration_guard.py](file:///home/dipesh/Documents/Raghav/NRL_ARGUS_REACH_FINAL/integration_staging/src/gaze/calibration_guard.py), [screen_calibration.py](file:///home/dipesh/Documents/Raghav/NRL_ARGUS_REACH_FINAL/integration_staging/src/gaze/screen_calibration.py)):**
   - `grouped_visit_cv_select()` allowed 15-feature quadratic polynomial regressors (`IndependentXYRidgeCalibrator` with `poly_x=True, poly_y=True`, `ridge_regression`, `robust_regression`) on `four_target` calibration containing only **5 unique target coordinates** (`NEUTRAL_CENTER`, `TL`, `TR`, `BL`, `BR`) visited twice.
   - `IndependentXYRidgeCalibrator` fitted massive non-monotonic quadratic weights (`v4_pitch^2 = +0.1423`, `head_roll^2 = +0.1001`, `v4_yaw^2 = -0.0878`, `iris_y^2 = +0.0628`) while suppressing linear `v4_pitch` (`+0.0132`), creating a parabolic bowl that pushed both center and upper gaze downward (`TL->BL` and `neutral_false_activation=1.0`).
2. **Calibration Target Center & HUD Alignment ([live_gaze_controller.py](file:///home/dipesh/Documents/Raghav/NRL_ARGUS_REACH_FINAL/integration_staging/src/runtime/live_gaze_controller.py), [desktop_app.py](file:///home/dipesh/Documents/Raghav/NRL_ARGUS_REACH_FINAL/integration_staging/src/ui/desktop_app.py)):**
   - `four_target` calibration corner coordinates were `(0.25/0.75, 0.28/0.72)` instead of exact 2x2 Direct Four Card centers `(0.25/0.75, 0.25/0.75)`, and the top calibration banner could overlap upper-row targets (`y < 0.45`).
3. **1D Horizontal Qualification Guard Leak ([screen_calibration.py](file:///home/dipesh/Documents/Raghav/NRL_ARGUS_REACH_FINAL/integration_staging/src/gaze/screen_calibration.py), [live_gaze_controller.py](file:///home/dipesh/Documents/Raghav/NRL_ARGUS_REACH_FINAL/integration_staging/src/runtime/live_gaze_controller.py)):**
   - `evaluate_calibration_layout_matrix()` allowed `recommended_mode == "CONTINUOUS_CURSOR"` on horizontal-only targets (`Y=0.50`) where combined Euclidean RMSE `< 0.070` came purely from trivial `Y=0.50` matching. Requiring `has_2d_gt` and `std(preds[:, 1]) >= 0.03` prevents horizontal calibration from ever unlocking `focus4` or `continuous_2d`.

## P2–P5 — Implemented Repairs
- **P2 Camera A/B Option ([opencv_camera.py](file:///home/dipesh/Documents/Raghav/NRL_ARGUS_REACH_FINAL/integration_staging/src/camera/opencv_camera.py), [run_argus_unified.py](file:///home/dipesh/Documents/Raghav/NRL_ARGUS_REACH_FINAL/integration_staging/scripts/run_argus_unified.py)):** Added `prefer_external: bool = True` to `OpenCVCamera` and `--prefer-internal-camera` CLI flag (default remains Logitech C930e priority).
- **P3 Calibration & Vertical Consistency Recovery:**
  - `IndependentXYRidgeCalibrator` disables `poly` automatically unless `unique_targets >= 9` (preserving explicit `allow_poly` override).
  - `grouped_visit_cv_select()` excludes quadratic 15D mappers when `unique_targets < 9`, adds OOF 2D quadrant accuracy ranking + linear/vertical-compensated preference, and keeps strict `>= 90%` qualification thresholds untouched.
  - `VerticalCompensatedRidgeCalibrator` searches `(0.05, 0.15, 0.35, 0.85, 2.0)` alpha values.
  - Aligned `four_target` calibration targets to `(0.25/0.75, 0.25/0.75)`, added `weak_regions` refinement mode (`[W]` / Tools `Weak [W]`), non-occluding top/bottom calibration HUD placement, and `y_saturated` failure tracking.
- **P5 Non-Dispatching 4-Card Interactive Accuracy Validation ([four_card_validator.py](file:///home/dipesh/Documents/Raghav/NRL_ARGUS_REACH_FINAL/integration_staging/src/runtime/four_card_validator.py), [desktop_app.py](file:///home/dipesh/Documents/Raghav/NRL_ARGUS_REACH_FINAL/integration_staging/src/ui/desktop_app.py)):**
  - Added randomized balanced 40-visit validation (`10` visits per quadrant `TL/TR/BL/BR`, hotkey `[V]` or Settings `Val [V]`), measuring overall & per-quadrant accuracy, 4x4 confusion matrix, false selections, timeouts, median selection time, H/V separation, jitter, RMSE, weakest quadrant, and mechanism diagnosis while never dispatching Care requests or arming motors.
- **Settings Restored ([configs/desktop_ui_settings.json](file:///home/dipesh/Documents/Raghav/NRL_ARGUS_REACH_FINAL/integration_staging/configs/desktop_ui_settings.json)):** `requested_layout="reach3"`, `filter_profile="Responsive"`, `dwell_seconds=2.5`, `guided_four_card_enabled=True`, `camera_preview_enabled=False`.

## Verification Results (Observed After Final Edit)
- `.venv/bin/python -m compileall -q src scripts tests main.py`: PASS.
- `bash -n scripts/launch_hardware_integration.sh` & `bash -n scripts/launch_final_integration_test.sh`: PASS.
- Regression + GUI suite (**46/46 PASS**, `29.130s` under `DISPLAY=:1`): `test_direct_four_card_accuracy_recovery` (5), `test_camera_gaze_recovery` (3), `test_final_release_restart` (1), `test_hardware_integration_v2` (11), `test_final_stabilization_p6` (5), `test_direct_four_card_fix` (3), `test_final_gaze_precision` (7), `test_milestone6_runtime_and_sticky` (7), `test_p13_1_calib_and_horiz` (4).
  - Note: Legacy `test_final_intelligence_upgrade.test_complete_settings_audit_persistence_and_safe_reset_defaults` still asserts pre-freeze `dwell_seconds == 1.5` instead of current release default `2.5` (`test_final_release_restart` verifies `2.5`).
- Smoke runs: `run_argus_unified.py --smoke --no-camera --enable-lan --final-integration` (`RAM=316.3MB`, `Filter=Responsive`, `Motors=DISABLED`) and `--smoke --no-camera --prefer-internal-camera` (`RAM=315.8MB`, `Filter=Responsive`, `Motors=DISABLED`) both PASS.
- Protected model SHA-256 checksums (`face_landmarker.task`, `argus_gazenet_best.onnx`, `hand_landmarker.task`, `hand_mlp_v2_selected.npz`, `hand_mlp_v2_selected.json`): verified identical.
- Live hardware observation: `/dev/video1` (`Logitech Webcam C930e`) was held by desktop `pipewire` (`PID 803`) and no internal `/dev/video0` node was present during automated checks; physical operator webcam calibration & 40-visit validation are pending manual execution.

## Manual Acceptance Commands
1. Default Logitech C930e session (press `[4]` to run 4-Card calibration, then `[V]` for non-dispatching 40-visit 4-Card accuracy validation):
   `bash scripts/launch_hardware_integration.sh`
2. Internal laptop webcam A/B comparison (when internal `/dev/video*` is attached):
   `bash scripts/launch_hardware_integration.sh --prefer-internal-camera`
