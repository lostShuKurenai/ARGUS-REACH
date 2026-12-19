# P28 functional recovery

**Status: FUNCTIONAL RECOVERY IN PROGRESS. Human acceptance and prototype freeze are pending.**

## Intermittent faults isolated

| Reproduced fault or verified code path | Correction |
|---|---|
| An unavailable compositor query returned the configured width and height. Two such readings could resemble a resize and discard an otherwise valid mapping. Moving a same-size window also went unnoticed. | Use measured image rectangles and ignore missing measurements. Suspend gaze during a measured change, then invalidate after a matching second reading. Position and size identify new calibration profiles. Old size-only profiles require a fresh calibration when the image rectangle is available. [Display query](../src/camera/display.py#L242) · [Assist context check](../scripts/run_argus.py#L1063) |
| An exception in face/eye inference stopped the async worker and left no recovery path. | Clear old data, expose worker error type, and retry on a new capture. Synchronous and asynchronous paths now use the same one-frame inference function and capture timestamp. [Shared observation](../src/runtime/async_gaze.py#L29) · [Worker recovery](../src/runtime/async_gaze.py#L134) |
| An invalid captured frame could be consumed before the UI saw it, leaving a previous result eligible during the freshness window. Capture-FPS reads could also race with a reconnect clearing timestamp history. | Preserve the last invalid capture timestamp independently of slot consumption. Reject every older inference result and snapshot FPS timestamps before indexing. [Capture slot](../src/runtime/pi_runtime.py#L252) · [FPS snapshot](../src/camera/opencv_camera.py#L96) |

These are reproducible software failure paths. The original operator interruption has no transition recording, so its cause remains unconfirmed. Use **J** in Assist, or the private trace produced by `validate`, to capture the first post-focus block and bounded preceding history. A camera identity, display placement, or profile change still requires a compatible calibration. Ordinary blinks, loss and reacquisition keep the approved profile while clearing unsafe pending interaction. [Transition recorder](../src/runtime/gaze_diagnostics.py)

## Engine selection and history

P14.1 and P20 gaze sources were run in isolated directories using the same V1 ONNX model and deterministic prepared tensors. Both archives and the current checkout gave identical model outputs and identical held-out linear-ridge mapping on the clean synthetic fixation fixture. The async and synchronous paths also produced the same features and capture time on the paired worker test. These runs isolate model and mapping behavior. They do not rank human accuracy or camera-to-UI timing.

`assist --gaze-reference` exercises the simpler synchronous path with temporary calibration, V1/V4/geometric overrides, the same approved targets and confirmation, and no Care request destination. The historical synchronous structure is reused through the shared frame-processing function. Neither an archive nor synthetic accuracy justifies promoting a backend. The current desktop V4/async and Pi V1 defaults remain provisional. Try sync on the same approved profile and fixed viewport with `validate --skip-comparison --sync-gaze` to compare real behavior.

## Verification and staging

Automated Assist runs exercised quick, full 16-point and horizontal calibration, opposite-row or separate-column confirmation, acknowledgement via the actual Care HTTP handler in memory, repeated requests, stale and missing inputs, blinks, a simulated five-minute clock gap, profile switching, temporary compositor-query failures and genuine window movement. The short run confirmed and acknowledged 10 requests across 1,406 synthetic frames. The extended run confirmed and acknowledged 40 across 3,806 frames. It used 7.28 CPU seconds and added 6 MiB to process peak RSS after the first acknowledgement. These test measurements omit live rendering, camera inference and network latency. The endpoint remained local to the test process. Drive's headless smoke reported STOP, and all archived model and Drive hashes matched.

The separate Pi packaging rehearsal includes V1 and V4, face/hand task assets, Hand V2, current Assist/Care and Drive, diagnostics and the guided entry point. It excludes patient calibration, Care databases, training data and credentials. All 143 packaged files matched the manifest. Installer dry run and desktop import and launcher checks ran. Physical ARM64, FPS, RAM and Wi-Fi delivery remain untested. Final backend selection and the release bundle gate remain open.

Final regression executed **262** tests. **245 passed**, **17 were environment-blocked** by the same socket restriction as P27, **0 failed for other reasons**, and **0 were skipped**. Python and shell syntax checks passed.

## Live blocker

The sandbox exposed no V4L2 devices and returned EPERM on localhost socket creation. No five-minute human trace, set of ten intentional gaze attempts, phone notification, or second-participant result was observed here. Run `bash scripts/launch_argus.sh validate` on the camera-equipped desktop. If desired, rerun the network tests on the host with `.venv/bin/python -m unittest discover -s tests -v`.
