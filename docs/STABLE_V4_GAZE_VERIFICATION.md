# Stable V4 webcam verification

The P28 V4 model, eye/face preprocessing, feature order, camera capture and default cursor filter are the physically tested baseline. Selection changes are in the patient UI and the Assist and Eye Lab entry points. All commands use the existing desktop Python and V4 ONNX. Physical motor output remains STOP.

## Rehearse with Eye Lab

Run this from the graphical session. Choose the same stable video capture path used for the successful run.

```bash
cd /home/dipesh/Documents/Raghav/NRL_ARGUS_REACH_FINAL/candidates/dec09_p28_v4
export ARGUS_PYTHON=/home/dipesh/Documents/Dipesh/NRL_Project/.venv/bin/python
export PYTHONDONTWRITEBYTECODE=1
export QT_QPA_PLATFORM=xcb
bash scripts/launch_argus.sh cameras
read -r -p 'Capture device path: ' CAM
bash scripts/launch_argus.sh eye-lab --camera-device "$CAM" --require-camera \
  --gaze-backend gazenet_v4_onnx --layout reach3 --fullscreen --simulate-gaze-selection
```

The window says **SIMULATION ONLY - NO CARE REQUESTS**. You can press **C** to fit a temporary mapping. Eye Lab can display a diagnostic fit even when independent validation rejects it. The simulation tests selection without opening Care or promoting the fit. The software records simulated confirmation in memory for this session. Press **L** to switch between four targets and the horizontal layout.

1. Hold a communication tile until the 1.5-second progress bar fills. The Confirm and Cancel targets appear.
2. Keep looking at the old tile briefly. The confirmation dwell must stay at zero. Move to the new row, then hold Confirm for a separate 1.5 seconds. In the horizontal layout, leave the original tile, then select Confirm on the right or Cancel on the left.
3. Keep looking at the final location. The interaction should show one simulated confirmation. Repeat with Cancel, an interrupted dwell, or a look away from the camera. The pending selection should clear on tracking loss. Waiting eight seconds without completing confirmation also clears it. **Esc** cancels a pending request.
4. Check that the observed cursor direction still matches the baseline. Try `--cursor-smoothing steady` in a separate run only if you want to compare stationary jitter and motion lag. Use the same position and calibration procedure. The default `baseline` setting runs the original filter.

## Validate and test in Assist

This command starts the existing Care server on loopback. Once calibration approves the layout and a two-stage gaze selection completes, a request can appear in Care. Use Eye Lab simulation for a no-dispatch rehearsal.

```bash
"$ARGUS_PYTHON" scripts/run_argus.py --camera-consent --camera-device "$CAM" \
  --gaze-backend gazenet_v4_onnx --threads 2 --mode communication --communication-only \
  --layout reach3 --calib-points 16 --dwell-seconds 1.5 --no-auto-scan --fullscreen
```

Press **C** for the full fit and independent validation. Press **Enter** to apply an approved layout. If only horizontal movement is reliable, restart with `--layout reach_horizontal` in place of `--layout reach3` and press **H** for dedicated horizontal validation. This keeps the left/right and Resume checks. After validation, confirm one intentional request, acknowledge it in the Care window at the address printed by Assist, and check that acknowledgement appears in Assist. Then test Cancel and tracking loss with the Care request count visible.

To rehearse the same Assist UI without dispatch, append `--simulate-gaze-selection` to the Assist command. This uses a temporary calibration session and disables the Care dashboard and MQTT. Simulation remains isolated even if the current fit passes validation.

## Calibration and camera

The reported H/V RMSE of 0.0883/0.2712 implies a combined normalized RMSE of about 0.285. The continuous cursor gate is 0.070. The horizontal RMSE is within its 0.12 limit, but horizontal validation also needs at least 90% left/right accuracy and Reach-specific target and Resume hits. Tracking confidence measures the observation quality and cannot substitute for held-out target accuracy.

Center the camera above the screen near eye level. Use diffuse light from the front, avoid a bright background or glare on glasses, and keep both eyes visible. Sit at a comfortable fixed distance throughout fit and validation. Wait for each dot to settle, then look at it without tilting your head. Keep the window and camera format fixed. If vertical validation still fails, compare the new Eye Lab top and bottom expected/predicted mean Y and the region errors. A small gap between the two predicted means suggests compressed vertical range. A similar shift in both means suggests an offset. These diagnostics do not change calibration or approval.

The optional `steady` preset changes only the post-mapping One Euro filter parameters. On a synthetic 21 Hz X-axis fixture at confidence 0.90, static normalized RMS was 0.001688 with baseline and 0.001242 with steady. Both reached 90% of the scripted step after about 95 ms at that sample rate. Check the actual motion and latency with the webcam before adopting it.

## Baseline evidence

- Git checkpoint `0f6dca39d84dc47e0134fa41f239cf766b1a9902` on `stable-v4`.
- Complete pre-edit backup `../../_recovery/codex/p28-before-enhancement.818Rz0gF/dec09_p28_v4.tar.gz` relative to the candidate root.
- Backup SHA-256 `99663af3c2a0a10acc7699b1f867d65f10279984af505b303a3e0019bd185b41`.

## Automated verification

- All seven new device-free tests passed. They cover both dwells, release-before-confirm, acknowledgement, cancellation, look-away, tracking loss, timeout, duplicate prevention, rejected calibration, and horizontal no-dispatch rehearsal.
- The final suite passed 250 of 269 tests. All 19 remaining results matched the untouched backup. The sandbox blocked 17 localhost socket tests. Two legacy tests expected a historical geometric calibration file or the 4,200-record hand dataset, neither of which was part of this candidate.
- The inherited suite includes a disposable random-data trainer smoke test. The V4, V1 and Hand V2 deployment weights remained byte-for-byte identical to the backup.
- Python compilation, launcher syntax checks and the headless V4 Eye Lab and Assist launches passed. The Assist smoke reported Care disabled, communication-only and physical output STOP. There was no webcam device in this environment.

## Milestone 4A boundary and camera check

The visual cursor follows the current target grid. The renderer insets it by its full stroke and dwell-ring radius. Confirm/Cancel, horizontal mode, and the separate Controls tile supply their own active bounds. A warning-colored cursor can be held against a visual boundary while gaze is outside the target region. The target hit test uses the measured and filtered gaze separately from this rendering. Non-finite coordinates, saturated screen edges, stale captures, and invalid tracking contribute no dwell. Eye Lab and Assist diagnostics still show the mapped coordinates and raw angles. The historical Ridge mapping retains its own output clipping.

A reproducible Eye Lab reporting fault left the Reach screen's camera flag at its default even when frames were arriving. Fresh capture now shows **CAMERA ACTIVE** independently of face tracking. An open stream without current frames shows **CAMERA WAITING**. A failed capture shows **CAMERA OFFLINE**. A no-camera launch shows **CAMERA DISABLED**. The underlying camera capture and reconnect logic is unchanged.

Use the simulation launch above and check these cases on the same webcam:

1. Look above, below, and beyond the grid. Verify the cursor and dwell ring stay within the active region and edge holds do not fill dwell unless the measured gaze is genuinely inside a target.
2. Open confirmation, look away from the original target, and complete a separate dwell. Watch the displayed time remaining. The eight-second timeout and 1.5-second dwells are unchanged. Repeat with the horizontal layout, then resize or switch fullscreen and accept a fresh calibration if prompted.
3. Look away until face tracking disappears. If images are still arriving, the badge should remain **CAMERA ACTIVE** while the gaze cursor disappears. If you retry with the camera disconnected or open the app without a camera, check that the badge reflects that state.
4. If you want a jitter comparison, rerun the same test with the existing `--cursor-smoothing steady` option. The default is still the historical filter. Intermittent confirmation timeouts still need a live reproduction to identify their trigger.

Milestone 4A verification passed 33 targeted tests, including rendered bounds, saturated and stale gaze, live camera status during face loss, simulated confirmation, and the existing P28 Assist recovery cases. Python compilation, launcher syntax checks, and headless V4 Eye Lab and Assist startup passed. All 27 restored model and task artifacts matched the recovery manifest. No webcam device was available for this run.
