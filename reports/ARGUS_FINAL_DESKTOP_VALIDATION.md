# ARGUS Reach final desktop validation

The starting checkout was clean at `e0c66d53c9efade6f46d5dd2929e32216e009724`. Both demo scripts execute `app.py`, which defaults to the Tkinter desktop frontend in `scripts/run_argus_unified.py`. The two-card layout came from combining visual layout and gaze qualification in the Canvas host. Its forced minimum drawing size also made drawn bounds and pointer coordinates disagree in smaller windows.

## Interaction

- The eye launcher shows the six-page four-card preview when no calibration is qualified. The preview uses mouse and keyboard and shows a simulated confirmation without sending a request. **4-card preview** and **Use live mode** switch between the preview and the applicable live layout.
- Direct four-card gaze selection requires a vertically qualified layout. Horizontal qualification produces two choices with the same visual design. Confirm and Cancel accept horizontal gaze. The desktop waits for gaze to leave the previous selection region before it exposes the next set of dwell targets. Optional row scanning was deferred.
- Drive uses the existing Hand V2 predictions and 21-point skeleton. The desktop requires **Arm simulation** to show permitted movement. Reset returns it to disarmed. The detected gesture remains visible independently of E-STOP. The physical motor output remains STOP.
- Care shows the local URL, server and device heartbeat status, recent requests and the Brave action. Authentication stays in the existing dashboard. A configured sign-in token can be copied without displaying it in the desktop window.

## Care request repair

The desktop pages use the caregiver protocol registry to resolve request identifiers. Outside, Garden, Rest, Discomfort, Caregiver, Music, Television and Conversation are distinct request types. Washroom retains its display label and established Toilet canonical type. Next, Cancel, Rest Eyes and Repeat do not create caregiver notifications. The store publishes a request only after SQLite commits it. The desktop runs request dispatch off the Tk thread, reports failed writes and duplicate pending requests, and keeps tracking and rendering active.

## Protected components

The Git diff against the starting checkout is empty for the models and configuration trees, gaze and hand recognition, camera acquisition, calibration and gaze filtering, sticky focus, safety and simulator source. The existing gaze controller and dwell implementation have zero source diff. Local models ignored by Git were verified separately by SHA-256. The historical candidates and release checkout were outside this change.

| Model file | SHA-256 |
| --- | --- |
| DS-CNN ONNX | `78fe9393e6b095b815a7cfe7a72a32a1971d8c36d4238535365b66f651b7ad8f` |
| GazeNet V4 ONNX | `073708f67a79d1e84fbd02438cf3b701c4cdf519e83d6305a120788f271abfe4` |
| Hand V2 PyTorch | `0a899e32140b61bc49bedfebe96a96e8a05cfa7f9de3135575bec53d2e74144b` |
| Hand V2 live NumPy bundle | `97b78787c37de9e5ca9ddbef08e5979af16117a049921b4320eeea028527ccec` |

## Desktop captures

The actual Tk application was captured at its 1280×840 launch size on a 1920×1080 display. The horizontal and confirmation screenshots use replayed gaze state, the Drive screenshot uses synthetic landmarks, and the Care screenshot uses simulated requests with an isolated temporary SQLite store. No authentication token appears in the captures.

- [ASK four-card preview](argus_final_ui/ask-four-card-preview.png)
- [ASK horizontal](argus_final_ui/ask-horizontal-simulated.png)
- [Confirmation](argus_final_ui/confirmation-simulated.png)
- [Drive with a recognized gesture and latched E-STOP](argus_final_ui/drive-simulated-estop.png)
- [Care](argus_final_ui/care-simulated.png)
- [Settings](argus_final_ui/settings-simulated.png)

## Timing

An offline replay exercised the same 1280×840 four-card ASK view with the same synthetic cursor and dwell changes on the same display. It measured the Canvas update and idle paint over 400 samples per trial after 40 warm-up samples. The three baseline medians were 11.26–11.40 ms and the redesigned medians were 1.54–1.61 ms. Across the same trials, p95 was 13.12–13.28 ms before and 4.38–5.14 ms after. These measurements cover UI work. Live gaze and hand inference throughput and physical operator acceptance remain unmeasured in this pass.

## Regression and release checks

- Full regression suite with X11 and loopback access ran 299 tests in 148.891 seconds. 294 passed. The same five tests also failed at the starting checkout. Four legacy Eye Lab test fixtures omit the required `filter_profile` argument. The historical hand dataset audit found 0 of the expected 4,200 records.
- Python compilation, JavaScript syntax and all three shell launcher syntax checks passed. Both unified startup smoke runs reported physical motors disabled. The Intel synthetic Reach walkthrough ended disarmed and returned physical STOP.
- Intel model diagnostics completed the Hand V2 and DS-CNN synthetic inference assertions, then stopped because the saved DS-CNN 1200×900 calibration failed its integrity check. That check and the protected calibration registries were outside the redesign.
- Both actual demo launch scripts mapped the redesigned Tk window with the camera disabled. Care returned all 17 distinct caregiver request types over loopback HTTP, including Outside with its own canonical type and Hindi label.
- The six new desktop request regressions passed on the final code, including stalled SQLite dispatch, release and reacquisition, preview isolation and disarm after E-STOP reset.
- The final milestone rerun passed all 18 tests, including the revised demo calibration gate and the existing Hand V2 and E-STOP checks.
