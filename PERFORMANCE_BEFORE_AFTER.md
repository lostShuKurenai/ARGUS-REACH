# ARGUS REACH — Performance Before & After Hardware V2

- **Baseline Eye Gaze & Hand V2 (from `FINAL_RELEASE_REPORT.md` / `FINAL_STABILIZATION_REPORT.md`):**
  - Eye Gaze live: `26.4 FPS`, `18.1 ms` gaze latency.
  - Hand V2 live: `20.81 FPS` (`29.21 ms` median inference).
  - ASK idle redraw: `0.05 ms` | DRIVE view update: `0.14 ms`.
- **Hardware V2 Overhead When Optional Modules Disabled (Default):**
  - `CareVisionClient` stays `DISABLED` with **zero worker threads** and **0% CPU/decode overhead**.
  - `RoboticsHardwareBridge` stays `DISCONNECTED` in `SIMULATION` mode with **zero socket I/O**.
  - When enabled in `SIMULATION` or `PHYSICAL` mode, `connect_async()` and `CareVisionClient._worker_loop()` run on bounded daemon threads off the Tkinter GUI loop and off the Eye/Hand inference path.
- **Raspberry Pi ARM64 Performance:** Not claimed; pending physical Pi measurement.
