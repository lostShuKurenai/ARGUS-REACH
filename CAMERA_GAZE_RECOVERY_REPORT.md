# ARGUS REACH — Camera & Gaze Recovery Report

**Date:** 2026-12-21
**Branch:** `fix/hardware-v2-gaze-camera-recovery` (branched from `feature/hardware-integration-v2` at `8df975c1485fb3aad9056deaab52fc87d423c824`)
**Pre-Repair Verified Backup:** `/home/dipesh/Documents/Raghav/NRL_ARGUS_REACH_FINAL/_safe_backups/ARGUS_BEFORE_CAMERA_GAZE_REPAIR` (`CHECKSUM_VERIFY=OK`)
**Preserved Software Baseline:** `upgrade/final-gaze-precision` (`496f25b149a39f5c0df2424d5ae6e2d31e88d12c`) & tag `argus-reach-v1.0-prototype`

---

## 1. Confirmed Root Causes (P1, P3, P5)

1. **Why `Guided Four Cards` / `HorizontalOnly=True` / `RMSE=0.3240` Appeared:**
   - Inspection of `models/gaze/registry/p001/` confirmed two separate camera-specific profiles:
     - **Internal Webcam (`640x480_MJPG_device_ff87da5b3519eb27042fac8e`):** `ts=2026-12-21T03:52:48Z`, `RMSE=0.087`, `Horiz=100%`, `Quad=100%`, **`focus4_approved=True`**.
     - **Logitech Webcam C930e (`640x480_MJPG_device_9620db6e87f50d706d3a23f3`):** `ts=2026-12-21T06:48:01Z`, `RMSE=0.2637` (and backup `20261221_064801` at `0.324`), `Horiz=100%`, `Quad=78.12%` (weak regions `BL=0.3112`, `TL=0.2824`, `BR=0.2407`, `TR=0.209`), **`focus4_approved=False`**, `recommended_layout=horizontal2`.
   - When switching to the Logitech C930e, `CalibrationRegistry` properly refused to reuse the internal webcam calibration and loaded the Logitech profile (`focus4_approved=False`), causing `effective_ask_layout()` to safely fall back to `guided4` (`HorizontalOnly=True`).
   - Additionally, `configs/desktop_ui_settings.json` had accumulated `filter_profile="Stable"` and `camera_preview_enabled=True` from prior operator session state.
2. **Why `VIDIOC_REQBUFS: errno=19 (No such device)` Occurred on Logitech C930e:**
   - `OpenCVCamera._open_selected(reopen=True)` previously forced `choose_camera(None, self.device.source)` on reconnect, failing on a stale `/dev/v4l/by-id/...` symlink after USB disconnect/re-enumeration and refusing automatic fallback to the internal webcam.
   - `OpenCVCamera._on_read_failure()` waited 3 failures before closing the dead file descriptor on `errno=19` (`No such device`).
   - `scripts/run_argus_unified.py` did not monitor `capture_signature(...)` changes on reconnect to call `gaze_ctrl.handle_camera_switch(new_sig)` and disarm drive/hardware.
3. **Non-Atomic Calibration Writes:**
   - `save_screen_calibration()` in `src/gaze/screen_calibration.py` wrote directly via `write_text()` instead of atomic temp-file + `os.replace()`.

---

## 2. Files Changed
- [configs/desktop_ui_settings.json](file:///home/dipesh/Documents/Raghav/NRL_ARGUS_REACH_FINAL/integration_staging/configs/desktop_ui_settings.json): Restored operator defaults (`requested_layout="reach3"`, `filter_profile="Responsive"`, `dwell_seconds=2.5`, `camera_preview_enabled=False`, `guided_four_card_enabled=True`, `simple_mode=True`).
- [src/camera/opencv_camera.py](file:///home/dipesh/Documents/Raghav/NRL_ARGUS_REACH_FINAL/integration_staging/src/camera/opencv_camera.py): Re-enumerate via `choose_camera(None, None)` on auto-mode reconnect (`reopen=True`), immediately close dead fd on `errno=19` (`No such device`), and keep explicit `--camera-index` / `--camera-device` overrides strictly pinned.
- [src/gaze/screen_calibration.py](file:///home/dipesh/Documents/Raghav/NRL_ARGUS_REACH_FINAL/integration_staging/src/gaze/screen_calibration.py): Atomic temp-file + `os.replace()` in `save_screen_calibration()`.
- [scripts/run_argus_unified.py](file:///home/dipesh/Documents/Raghav/NRL_ARGUS_REACH_FINAL/integration_staging/scripts/run_argus_unified.py): Detect runtime camera signature switches on reconnect, disarm drive/hardware (`invalidate_drive_on_camera_failure`), and reload camera-specific calibration via `gaze_ctrl.handle_camera_switch(cur_sig)`.
- [tests/test_camera_gaze_recovery.py](file:///home/dipesh/Documents/Raghav/NRL_ARGUS_REACH_FINAL/integration_staging/tests/test_camera_gaze_recovery.py): Added targeted regression tests for `errno=19` close/re-enumeration/fallback, atomic calibration save, settings isolation, and `requested_layout="reach3"` preservation on fallback.

---

## 3. Verification Results
- **Compile & Syntax (`compileall -q src scripts tests main.py`, `bash -n` on `launch_hardware_integration.sh` & `launch_final_integration_test.sh`):** **PASS**.
- **Protected Model Checksums (`sha256sum`):** Verified unchanged (`face_landmarker.task`, `argus_gazenet_best.onnx`, `hand_landmarker.task`, `hand_mlp_v2_selected.npz`, `hand_mlp_v2_selected.json`).
- **Targeted Recovery & Regression Bundle** (`test_camera_gaze_recovery`, `test_final_release_restart`, `test_hardware_integration_v2`, `test_final_stabilization_p6`, `test_direct_four_card_fix`, `test_final_gaze_precision`, `test_classic_pro_gaze_recovery`): **36/36 PASS** (`21.464s`).
- **Launcher 3-Cycle Smoke Checks (`launch_hardware_integration.sh` & `launch_final_integration_test.sh`):** Startup printed `[ARGUS UNIFIED OK] Section=ASK | ... | Motors=DISABLED | Filter=Responsive | RAM=314.8MB`, `CAMERA_FREE`.

---

## 4. Pending Manual Acceptance Step
Because the existing Logitech C930e (`046d:0843`) calibration profile in `models/gaze/registry/p001/` currently has `Quad=78.12%` (`focus4_approved=False`), `Direct Four Cards` will remain safely gated to `Guided Four Cards` fallback (while preserving `Requested=reach3`) on Logitech until the operator runs a fresh 4-card calibration (`[4]` or `[C]`) with the Logitech C930e connected and physically seated in front of the screen.

## 5. Rollback
```bash
cd /home/dipesh/Documents/Raghav/NRL_ARGUS_REACH_FINAL/integration_staging
git checkout feature/hardware-integration-v2
```
Or restore `_safe_backups/ARGUS_BEFORE_CAMERA_GAZE_REPAIR`.
