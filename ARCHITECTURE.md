# ARGUS REACH — System Architecture

## 1. Module Boundaries
- **`src/camera/`** — `OpenCVCamera`, `CameraFrame`, and latest-frame capture ownership (`640×480` MJPG, single shared camera across sections).
- **`src/eye/`** — `MediaPipeFaceLandmarker` (478 landmarks + iris) and `TimestampBlinkDetector` (with bounded downward-gaze EAR separation and personalized baseline calibration).
- **`src/gaze/`** — `GazeInferenceEngine` (`gazenet_v4_onnx` DS-CNN ONNX), 7D hybrid feature extraction (`v4_yaw, v4_pitch, iris_x, iris_y, head_yaw, head_pitch, head_roll`), `VerticalCompensatedRidgeCalibrator`, `CalibrationRegistry`, and qualification gating.
- **`src/hand/`** — `HandGestureEngine` (`hand_landmarker.task` + `hand_mlp_v2_selected.npz` NumPy MLP, 104D feature contract, strict single-hand acceptance, multi-hand ambiguity rejection, closed-fist E-STOP latch).
- **`src/runtime/`** — `ArgusUnifiedApp` (shared state, SQLite/IoT orchestration, settings persistence), `LiveGazeController` (7D inference, calibration lifecycle, dwell/release), `GazeStabilizationBoundary` (`Original`, `Balanced`, `Stable`, `Smooth`, `Responsive` profiles + 3-frame blink/loss recovery ramp), and `StickyFocusController`.
- **`src/sim/` & `src/hardware/`** — `DifferentialDriveSimulator`, `SafetyController`, and `DryRunMotorDriver` (physical motor output unconditionally locked to `STOP`).
- **`src/iot/`** — `LocalIoTStateStore` (isolated SQLite), `CaregiverDashboardServer` (loopback + optional authenticated LAN access, `/api/health`, `/api/state`, `/ack`, `/resolve`, `/reply`), and Brave launcher (`care_launcher.py`).
- **`src/ui/`** — `ArgusDesktopApp` (Classic Pro Tkinter/PIL Canvas UI with `ASK`, `DRIVE`, `CARE`, `SETTINGS`, 6-page bilingual cards, Confirm/Cancel flow, and non-dispatching `Diagnostic 2D Test [T]`).

## 2. Live Gaze & Interaction Pipeline
```
OpenCVCamera (CameraFrame)
  -> MediaPipeFaceLandmarker + TimestampBlinkDetector
  -> GazeNet V4 ONNX (64x96 eye crops + 8D face geom)
  -> 7D Hybrid Feature Vector
  -> VerticalCompensatedRidgeCalibrator (screen X, Y)
  -> GazeStabilizationBoundary (One Euro + outlier/ramp, horizontal_only for Guided/Horiz)
  -> StickyFocusController (hysteresis + display-only visual_xy)
  -> Dwell Timer -> Gaze Release -> Confirm (Left) / Cancel (Right)
  -> LocalIoTStateStore -> CaregiverDashboardServer -> Brave Caregiver UI
```

## 3. Four ASK Modes
1. **Direct Four Cards (`reach3`):** Qualified 2D gaze (`horizontal_only=False`), 2×2 cards (`3 options + permanent Next`).
2. **Guided Four Cards (`guided4`):** Two-step horizontal selection (`Stage 1: Top/Bottom Row` with single unified row dwell -> `Stage 2: Left/Right Card`, `horizontal_only=True`).
3. **Horizontal Two Cards (`reach_horizontal`):** Reliable 2-target horizontal fallback (`horizontal_only=True`).
4. **UI Preview (`Mouse/KB Only`):** Explicit visual/mouse/keyboard preview; live gaze selection disabled.
*(Plus non-dispatching **Diagnostic 2D Test `[T]`** for unconstrained X/Y inspection without Caregiver dispatch.)*
