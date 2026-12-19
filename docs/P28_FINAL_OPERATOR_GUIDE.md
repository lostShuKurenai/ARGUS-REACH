# ARGUS P28 operator guide

## Guided validation

Connect the C930e, leave the patient window in a fixed position, close any other camera app, and run from the project root:

```bash
bash scripts/launch_argus.sh validate
```

The comparison proposes a backend only if it passes held-out validation. Assist calibrates separately and keeps that profile for the session. Follow the terminal's ten-attempt sequence, make one Cancel attempt, and leave the approved session running about five minutes. Briefly look away and check that focus and dwell return. Press **J** if input stops, retain the trace path printed at exit, then press **Q** to record observed outcomes. Repeat the basic Food workflow with a separate participant using `bash scripts/launch_argus.sh validate --patient-profile p002`.

## Assist and Care

```bash
bash scripts/launch_argus.sh assist
```

Consent to camera use. Open the printed Care URL on a phone on the same Wi-Fi, authenticate locally, and leave the Care page open. Press **4** for quick calibration and **Enter** when approved. **P** pauses sampling, **T** retries weak targets from the summary, and **C** runs the full 16-point wizard. If four targets keep failing, press **H** and apply **HORIZONTAL MODE READY** with **Enter**.

Dwell on **Food** for 1.5 seconds. Four-target mode puts **Confirm** on the lower left. Horizontal mode puts it on the right. Dwell there and check for one card. Tap **Acknowledge** and verify that Assist reflects it. Next and Home navigate. **D** changes the dwell preset. **X** clears temporary gaze state. **O** opens controls and **Z** pauses. **Space** or a validated Resume tile resumes selection.

If the window moved or camera changed, return it to its normal position and calibrate again. A blink or brief lost track should recover with reacquisition. **M** explicitly enters mouse mode. For a synchronous comparison with the same approved profile and window placement, use `bash scripts/launch_argus.sh validate --skip-comparison --sync-gaze`. **J** prints a bounded history even in a normal Assist session.

Use `--camera-device /dev/v4l/by-id/usb-046d_Logitech_Webcam_C930e_6522977E-video-index0` if you need to pin that exact camera. Select the integrated webcam explicitly by its reported device. `--gaze-backend gazenet_ds_cnn_onnx`, `gazenet_v4_onnx`, or `geometric` chooses the backend. For a local reference rehearsal with no Care session, add `--gaze-reference` to Assist. It uses synchronous inference and temporary calibration.

## Drive

```bash
bash scripts/launch_argus.sh drive
```

The simulator starts disarmed. Arm locally only for simulation. Physical motor output stays STOP.

## Raspberry Pi 4B

Use the staged packaging rehearsal for a dry-run check. Only label a final deployment after the desktop acceptance run has selected an actual backend. On the Pi with ARM64 Raspberry Pi OS, attach a display and supported USB camera, then run from the bundle:

```bash
bash scripts/install_raspberry_pi.sh
bash scripts/launch_argus.sh assist
```

Run the guided acceptance again on the Pi. Hardware performance and caregiver Wi-Fi delivery require physical verification.
