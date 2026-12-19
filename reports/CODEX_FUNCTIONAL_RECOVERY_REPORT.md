# ARGUS Reach functional recovery

**Status:** synthetic Food-to-Care replay passed through the normal application control loop, patient UI controller, local request store and Care handlers. Live gaze selection and smartphone delivery remain pending. Physical motor output stayed STOP.

## What changed

- `scripts/run_argus.py`, `src/gaze/discrete_four_target.py`. Fixed distinct target counting, recorded explicit FIT/VAL episode IDs, kept fresh validation after targeted recovery, fixed fallback application and kept quick Reach's auxiliary mapper linear. Full Reach retains the concurrent P26.2 full-calibration candidates, selects within FIT and approves on untouched VAL. The independently validated four-target classifier remains available when the continuous mapper misses the Reach targets. Diagnostics include per-target accuracy and coverage.
- `src/runtime/{async_gaze,app_state,pi_runtime}.py`, `src/iot/patient_ui.py`. One observation clock, capture-age checks, nonconsuming async slot inspection, explicit rejection and tracking-loss behavior, and cancellation/rearm handling with a neutral lower row for four-way confirmation. Removed silent mouse selection on a camera fault and stopped grafting classifier confidence onto eye confidence.
- `scripts/launch_argus.sh`, `scripts/run_argus_launcher.py`. Assist defaults to the C930e, a 16-point full wizard, the Reach interface, an integrated fresh Care session and communication-only mode through the standard launcher. The terminal and GUI use V4 ONNX by default on x86 and DS-CNN ONNX on ARM64 unless explicitly overridden. The Drive invocation remains Hand V2 plus Motion V4.
- `tests/test_codex_assist_recovery.py`. Synthetic timestamped production-loop tests exercise quick rejection, T recovery, separate confirmation, a single Food request and Care acknowledgement, the full 16-point wizard, and the H-to-Enter fallback. Controller replays cover duplicate timestamps, natural-blink pause, ambiguous observations, disconnect cancellation, Next/Home, Cancel and pause/reset/resume. A capture test uses a changed video index under the same persistent camera alias. The application-loop tests inject landmark observations, run the actual calibration and interaction logic, replace painting and camera/GUI transport, and use real Care HTTP handlers over in-memory streams.

## Measured results

| Check | Before | After |
|---|---|---|
| Fresh quick FIT target coverage | 4 distinct targets / 8 scheduled visits, 50%, rejected | 4 / 4 intended locations, 100%; gate passed on the synthetic run |
| One observation reused for 30 further UI updates | Dwell advanced 0.180 s | Dwell advanced 0.000 s |
| Simulated bottom-left misses | Reported earlier human trial 4/6 and rejected. A different synthetic run in the patched loop deliberately rejected bottom-left. | Fresh synthetic recovery passed eight validation visits with 100% frame accuracy/coverage. Synthetic result only. |
| Food held through overlap | Prior controller expected a release but treated missing samples as release time | Zero requests while holding Food, one after accepted departure and separate Confirm dwell, acknowledged in Care handler |
| Real camera pipeline | Historical two-thread P25 report, 30.1 FPS, 26.7 Hz unique gaze, 46.4/63.4 ms median/p95 observation age, 1.36 ms median render, 449.1 MB peak RSS | No new live camera, performance or CPU/RAM data. Synthetic model-only results are in the model comparison. |

Executed `.venv/bin/python -m compileall -q src scripts tests main.py`, shell syntax checks, Git whitespace check, full `unittest` discovery, six focused recovery tests, Assist camera discovery and a no-camera/no-dashboard start, GUI dry run Drive no-camera smoke, and a 1200×900 production raster smoke showing focus, partial dwell and the confirmation view in Hindi mode. The pre-edit suite completed 247 tests with 230 successful and 17 blocked by socket creation (`EPERM`). The latest full discovery completed 251 tests with 234 successful and the exact same 17 socket failures. That run preceded the added camera reconnect test and the final wizard state reset. The six focused recovery tests passed separately on the final tree. Logs live in `/tmp/codex-argus-tests.kGPHym`. The sandbox exposes no V4L2 nodes and blocks Internet-family sockets, including localhost. Genuine camera reconnect, foreground phone alert, LAN latency, full-scale gaze control usability and Pi load remain open. Quick four-target calibration validates the four tiles. The small Controls header is gaze-accessible when a full continuous mapping independently validates that rectangle. A four-target profile cannot represent the header. Horizontal mode exposes Controls within its two-choice sequence. Approved profiles are scoped to participant, backend, model, camera and screen.

## Concurrent P26.2 edits

The working tree gained an independent P26.2 edit during the audit. It restored full-wizard continuous and discrete candidates and added a visual-only unapproved gaze diagnostic. The merge preserves both behaviors, leaves ordinary unapproved input hidden, requires untouched validation for approved selection and prevents diagnostic dwell from changing pages or sending requests. The original P26.2 report and archive were preserved.

## First operator test

Run `bash scripts/launch_argus.sh assist`, consent to camera use, and open the printed Care URL on a phone on the same trusted Wi-Fi. Keep Care open in the foreground. Press **4**, follow the calibration dots, then press **Enter** when approved. Look at **Food** until its confirmation opens. Look briefly at the lower-left tile position to release Food, then dwell on **Confirm**. Verify **one** Food card on the phone, tap **Acknowledge**, and check Assist reflects it. If quick calibration rejects, use **T** from its summary for the weak region, or **H** then **Enter** for validated left/right selection. In left/right mode, look briefly right to release Food, then return left to Confirm before Cancel dwell completes.

After Food passes, repeat the live measurements with two consenting participants using separate profiles. Record selection and confirmation success, time to selection, false activations and rejected observations. Keep the original launch commands for Assist, Drive and GUI.
