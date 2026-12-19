# P27 operator guide

## Compare the backends

Close Assist. From the project root, connect the C930e and run:

```bash
.venv/bin/python scripts/run_live_gaze_comparison.py --camera-consent
```

Keep the camera and window in the same position as Assist. Follow each dot. Press **P** for a break and **Enter** to resume. Check `selected_on_fit`, `selected_passed_validation` and the held-out table. A rejected run calls for another calibration or approved horizontal operation. A different candidate's descriptive validation score does not override the selected result. To keep the aggregate JSON, add `--output /tmp/p27-gaze.json` using a new filename.

## Accept one Food request

```bash
bash scripts/launch_argus.sh assist
```

1. Consent to camera use and open the Care URL printed by Assist on a phone on the same Wi-Fi. Keep Care open in the foreground.
2. Press **4**, follow the dots, and press **Enter** when **FOUR-TARGET READY** appears. If rejected, use **T** from the summary for weak targets. **C** remains the full 16-point option. Use **H**, then explicitly press **Enter** at **HORIZONTAL MODE READY**, if four-target validation remains unreliable.
3. Look at **Food** and check the highlight and dwell progress. Four-target mode shows **Confirm** on the lower left. Horizontal mode shows **Confirm** on the right. Move directly to the displayed Confirm tile and dwell again.
4. Check for exactly one Food card on the phone. Tap **Acknowledge** and check the feedback in Assist.

After Food passes, test Next and Home on all three pages. In horizontal mode, use **Next** to advance through the nine requests and the **Controls** item. Test Pause and Resume and one Cancel with zero extra Care cards. Repeat with a second consenting participant using `bash scripts/launch_argus.sh assist --patient-profile p002`. Report correct highlights, false highlights, rejected selections and whether each phone acknowledgement reached Assist.

V1 can be selected with `--gaze-backend gazenet_ds_cnn_onnx`, V4 with `--gaze-backend gazenet_v4_onnx`, and geometry with `--gaze-backend geometric`. Each backend needs its own calibration. For a fusion result, use the corresponding V1 or V4 backend. Assist chooses its own classifier during calibration.
