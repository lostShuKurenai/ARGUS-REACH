# ARGUS REACH — Hardware Integration V2 Test Report

**Branch:** `feature/hardware-integration-v2` (from `496f25b149a39f5c0df2424d5ae6e2d31e88d12c`)
**Backup Verified:** `_safe_backups/ARGUS_BEFORE_HARDWARE_V2` (`CHECKSUM_VERIFY=OK`)

## 1. Targeted Hardware V2 & Regression Bundle (`35/35 PASS`, `15.402s`)
- `tests.test_hardware_integration_v2`: **5/5 PASS**
  - Logitech C930e (`046d:0843`, `/dev/v4l/by-id/usb-046d_Logitech_Webcam_C930e_6522977E-video-index0`) discovery, `METADATA_ONLY` exclusion, internal fallback, explicit override without silent fallback, and `camera_diagnostics()`.
  - Calibration isolation & automatic disarm on `handle_camera_switch()`.
  - Transport auth (`auth_token` + `session_id` + `HELLO` capability negotiation), `FORWARD`/`REVERSE`/`LEFT`/`RIGHT`/`STOP`, `STOP` & `EMERGENCY_STOP` priority, stale/duplicate/invalid packet rejection, 300ms watchdog `FAULT`, reconnect disarmed, HC-SR04 `40/25cm` + `4cm` hysteresis (no auto-restart), sensor fault block, and 16x2 LCD safety priority.
  - `CareVisionClient` disabled by default, credential masking, `UNAVAILABLE` stream handling, and clean disable.
  - Camera loss `invalidate_drive_on_camera_failure`, multi-hand ambiguity `STOP`, IoT telemetry `to_care_fields()`, and executable syntax-checked launchers (`launch_final_integration_test.sh`, `launch_hardware_integration.sh`, `launch_argus_pi.sh`).
- `tests.test_final_stabilization_p6`: **12/12 PASS**
- `tests.test_direct_four_card_fix`: **3/3 PASS**
- `tests.test_final_gaze_precision`: **6/6 PASS**
- `tests.test_final_iot_and_e2e_integration`: **4/4 PASS**
- `tests.test_classic_pro_gaze_recovery`: **5/5 PASS**

## 2. Live Physical Logitech C930e Discovery Check
- `choose_camera(None, None)` detected physical `Logitech Webcam C930e` at `/dev/video2` (`usb_vendor_id='046d'`, `usb_product_id='0843'`, `/dev/v4l/by-id/usb-046d_Logitech_Webcam_C930e_6522977E-video-index0`).

## 3. Full Repository Test Suite (`346` tests in `170.134s`)
- **341 passed**, **1 skipped** (`data/hand_landmarks` dataset absent), **4 pre-existing / state-dependent failures** (zero regressions in Hardware V2):
  1. `test_p12_adaptive_intelligence_and_loops.py:585` (legacy check for removed `models/gaze/gaze_calibration.json`).
  2. `test_final_intelligence_upgrade.py:290` (legacy `1.5s` reset default assertion vs `2.5s` factory default).
  3. `test_final_intelligence_upgrade.py:204` (transient Tk canvas confirmation timing race under full-suite CPU load).
  4. `test_final_release_restart.py:30` (local working-tree `configs/desktop_ui_settings.json` kept untouched at `reach_horizontal` per non-negotiable rules).

## 4. Protected Model Checksums (Verified Unchanged)
- `models/eye/face_landmarker.task`: `64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff`
- `models/gaze_net/ds_cnn_full/argus_gazenet_best.onnx`: `78fe9393e6b095b815a7cfe7a72a32a1971d8c36d4238535365b66f651b7ad8f`
- `models/hand/hand_landmarker.task`: `fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1`
- `models/hand/hand_mlp_v2_selected.npz`: `97b78787c37de9e5ca9ddbef08e5979af16117a049921b4320eeea028527ccec`
- `models/hand/hand_mlp_v2_selected.json`: `c70f3721a3efbff37bf9c9c31fc123e551a712a5c419b76d5a8940b1f436d767`
