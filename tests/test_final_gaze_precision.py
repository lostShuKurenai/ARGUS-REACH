"""Targeted regression tests for Final Gaze Precision & Cursor Stabilization (P1-P6)."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.camera.opencv_camera import CameraFrame
from src.eye.base import EyeState
from src.eye.blink_detector import TimestampBlinkDetector
from src.eye.features import EyeGeometryFeatures
from src.eye.mediapipe_face_landmarker import FaceLandmarkResult
from src.gaze.base import GazeDirection
from src.gaze.inference import GazeInferenceResult
from src.gaze.calibration_registry import CalibrationRegistry
from src.gaze.screen_calibration import VerticalCompensatedRidgeCalibrator, compute_four_card_diagnostics
from src.runtime.gaze_boundary import (
    FILTER_PROFILES,
    GazeStabilizationBoundary,
    GazeStabilizationConfig,
    benchmark_filter_profiles,
)
from src.runtime.live_gaze_controller import LiveGazeController
from src.runtime.unified_app import ArgusUnifiedApp
from src.ui.desktop_app import ArgusDesktopApp


class _StubFaceLM:
    last_raw_landmarks = None

    def __init__(self, geom: EyeGeometryFeatures) -> None:
        self.geom = geom

    def initialize(self) -> bool:
        return True

    def close(self) -> None:
        return None

    def process_frame(self, cf: CameraFrame) -> FaceLandmarkResult:
        return FaceLandmarkResult(
            valid=True,
            face_detected=True,
            eye_geometry=self.geom,
            timestamp_ms=int(cf.timestamp_s * 1000),
            inference_latency_ms=2.0,
        )


class _StubGazeEng:
    active_backend = "gazenet_v4_onnx"
    checkpoint_sha256 = "stub_sha"

    def __init__(self, yaw: float = 0.05, pitch: float = -0.18) -> None:
        self.yaw = yaw
        self.pitch = pitch

    def initialize(self) -> bool:
        return True

    def predict(self, frame_bgr, face_result, *, timestamp_s=0.0, eye_state=EyeState.OPEN, raw_face_landmarks=None) -> GazeInferenceResult:
        if eye_state != EyeState.OPEN:
            return GazeInferenceResult(
                valid=False,
                yaw_rad=None,
                pitch_rad=None,
                discrete_direction=GazeDirection.UNKNOWN,
                confidence=0.0,
                backend_used="gazenet_v4_onnx",
            )
        return GazeInferenceResult(
            valid=True,
            yaw_rad=self.yaw,
            pitch_rad=self.pitch,
            discrete_direction=GazeDirection.CENTER,
            confidence=0.92,
            backend_used="gazenet_v4_onnx",
            inference_latency_ms=1.5,
        )


class FinalGazePrecisionTests(unittest.TestCase):
    def test_filter_profiles_include_smooth_and_reduce_jitter_without_stacking(self) -> None:
        self.assertIn("Smooth", FILTER_PROFILES)
        rng = np.random.default_rng(7)
        pts = []
        t = 0.0
        for i in range(100):
            t += 0.04
            bx = 0.25 if i < 45 else 0.75
            by = 0.30 if i < 45 else 0.75
            jx = float(rng.normal(0.0, 0.012)) + (0.30 if i in (18, 70) else 0.0)
            jy = float(rng.normal(0.0, 0.015)) - (0.30 if i in (18, 70) else 0.0)
            pts.append({"t": t, "x": max(0.01, min(0.99, bx + jx)), "y": max(0.01, min(0.99, by + jy)), "conf": 0.9})

        res = benchmark_filter_profiles(pts, profiles=("Original", "Balanced", "Stable", "Smooth", "Responsive"))
        self.assertEqual(set(res.keys()), {"Original", "Balanced", "Stable", "Smooth", "Responsive"})
        self.assertLess(res["Smooth"]["fixation_jitter_rms"], res["Original"]["fixation_jitter_rms"] * 0.25)
        self.assertLess(res["Smooth"]["fixation_jitter_rms"], res["Balanced"]["fixation_jitter_rms"])

    def test_blink_detector_allows_downward_gaze_but_rejects_closed_eyes(self) -> None:
        det = TimestampBlinkDetector()
        # Downward gaze: iris_rel_y > 0.56 with EAR 0.185 stays OPEN
        down_geom = EyeGeometryFeatures(
            valid=True,
            left_ear=0.185,
            right_ear=0.185,
            mean_ear=0.185,
            iris_rel_x=0.50,
            iris_rel_y=0.66,
            head_yaw_rad=0.0,
            head_pitch_rad=-0.05,
            partial_occlusion=False,
            confidence=0.95,
        )
        m_down = det.update_from_face_result(
            FaceLandmarkResult(valid=True, face_detected=True, eye_geometry=down_geom, timestamp_ms=1000, inference_latency_ms=2.0),
            timestamp_s=1.0,
        )
        self.assertEqual(m_down.state, EyeState.OPEN)

        # Genuine closed eye (EAR 0.10) still strictly triggers CLOSED
        closed_geom = EyeGeometryFeatures(
            valid=True,
            left_ear=0.10,
            right_ear=0.10,
            mean_ear=0.10,
            iris_rel_x=0.50,
            iris_rel_y=0.66,
            head_yaw_rad=0.0,
            head_pitch_rad=-0.05,
            partial_occlusion=False,
            confidence=0.95,
        )
        m_closed = det.update_from_face_result(
            FaceLandmarkResult(valid=True, face_detected=True, eye_geometry=closed_geom, timestamp_ms=1050, inference_latency_ms=2.0),
            timestamp_s=1.05,
        )
        self.assertEqual(m_closed.state, EyeState.CLOSED)

    def test_tracking_loss_and_blink_recovery_reset_filter_and_ramp(self) -> None:
        b = GazeStabilizationBoundary(GazeStabilizationConfig(filter_profile="Smooth"))
        fx1, fy1 = b.apply_boundary(0.25, 0.30, confidence=0.9, timestamp_s=1.0)
        self.assertIsNotNone(fx1)
        # Tracking loss resets filter and arms 3-frame recovery ramp
        fx_lost, fy_lost = b.apply_boundary(None, None, confidence=0.0, timestamp_s=1.04)
        self.assertIsNone(fx_lost)
        self.assertIsNone(fy_lost)
        self.assertEqual(b._recovery_frames, 3)
        fx2, fy2 = b.apply_boundary(0.75, 0.70, confidence=0.9, timestamp_s=1.10)
        self.assertIsNotNone(fx2)
        self.assertEqual(b._recovery_frames, 2)

    def test_diagnostic_coordinates_separate_2d_gaze_from_guided_y_050(self) -> None:
        with tempfile.TemporaryDirectory(prefix="argus_gp_diag_") as tmp:
            app = ArgusUnifiedApp(
                db_path=Path(tmp) / "gp.db",
                settings_path=Path(tmp) / "settings.json",
                start_care_server=False,
                demo_mode=True,
            )
            try:
                geom = EyeGeometryFeatures(
                    valid=True,
                    left_ear=0.28,
                    right_ear=0.28,
                    mean_ear=0.28,
                    iris_rel_x=0.45,
                    iris_rel_y=0.68,
                    head_yaw_rad=0.0,
                    head_pitch_rad=-0.05,
                    partial_occlusion=False,
                    confidence=0.95,
                    head_roll_rad=0.0,
                )
                ctrl = LiveGazeController(app, camera_signature="sig_gp", screen_geometry="1280x840")
                ctrl.registry = CalibrationRegistry(Path(tmp) / "reg")
                ctrl.face_lm = _StubFaceLM(geom)  # type: ignore[assignment]
                ctrl.gaze_eng = _StubGazeEng(yaw=-0.05, pitch=-0.20)  # type: ignore[assignment]
                app.set_gaze_qualification(qualified=True, layouts=("reach_horizontal",))
                app.select_ask_layout("guided4")

                cf = CameraFrame(
                    frame_id=1,
                    timestamp_s=10.0,
                    data=np.zeros((120, 160, 3), dtype=np.uint8),
                    width=160,
                    height=120,
                )
                st = ctrl.process_frame(cf, targets=(), paused=False, confirming=False)
                self.assertEqual(st.tracking_state, "ACTIVE")
                # Interaction coordinate is constrained to Y=0.50 in guided4...
                self.assertAlmostEqual(st.filtered_xy[1], 0.50, places=4)
                # ...while calibrated_xy and unconstrained_filtered_xy preserve 2D vertical prediction!
                self.assertIsNotNone(st.calibrated_xy)
                self.assertIsNotNone(st.unconstrained_filtered_xy)
                self.assertNotAlmostEqual(st.unconstrained_filtered_xy[1], 0.50, places=2)
            finally:
                app.shutdown()

    def test_filter_profile_persists_and_ui_modes_clearly_distinguished(self) -> None:
        with tempfile.TemporaryDirectory(prefix="argus_gp_ui_") as tmp:
            tmp_p = Path(tmp)
            app = ArgusUnifiedApp(
                db_path=tmp_p / "ui.db",
                settings_path=tmp_p / "settings.json",
                start_care_server=False,
                demo_mode=True,
            )
            ctrl = LiveGazeController(app, camera_signature="sig_ui", screen_geometry="1280x840")
            ctrl.registry = CalibrationRegistry(tmp_p / "reg")
            gui = ArgusDesktopApp(app, gaze_controller=ctrl, preview_if_unqualified=False)
            try:
                gui._set_filter_profile("Smooth")
                self.assertEqual(app.settings.filter_profile, "Smooth")
                self.assertEqual(app.gaze_boundary.filter_profile, "Smooth")

                app.set_gaze_qualification(qualified=True, layouts=("reach_horizontal",))
                app.select_ask_layout("guided4")
                self.assertEqual(gui._interaction_mode(), "Guided Four Cards")

                app.select_ask_layout("reach_horizontal")
                self.assertEqual(gui._interaction_mode(), "Horizontal Two Cards")

                app.set_gaze_qualification(qualified=True, layouts=("reach3", "reach_horizontal"))
                app.select_ask_layout("reach3")
                self.assertEqual(gui._interaction_mode(), "Direct Four Cards")

                gui._toggle_mouse_preview()
                self.assertEqual(gui._interaction_mode(), "UI Preview (Mouse/KB Only)")
                self.assertEqual(gui._preview_button.itemcget("caption", "text"), "Exit UI Preview")
            finally:
                gui.close()

            reloaded = ArgusUnifiedApp(
                db_path=tmp_p / "ui.db",
                settings_path=tmp_p / "settings.json",
                start_care_server=False,
                demo_mode=True,
            )
            try:
                self.assertEqual(reloaded.settings.filter_profile, "Smooth")
                self.assertEqual(reloaded.gaze_boundary.filter_profile, "Smooth")
            finally:
                reloaded.shutdown()

    def test_vertical_compensated_ridge_independent_visit_validation(self) -> None:
        rng = np.random.default_rng(123)
        targets = [
            (0.20, 0.20),
            (0.80, 0.20),
            (0.20, 0.80),
            (0.80, 0.80),
            (0.50, 0.50),
        ]
        X_fit, Y_fit, grp = [], [], []
        X_val, Y_val = [], []
        for idx, (tx, ty) in enumerate(targets):
            for visit in range(2):
                for _ in range(10):
                    feat = np.array(
                        [
                            (tx - 0.5) * 0.45 + rng.normal(0.0, 0.015),
                            -(ty - 0.5) * 0.35 + rng.normal(0.0, 0.015),
                            0.5 + (tx - 0.5) * 0.25 + rng.normal(0.0, 0.010),
                            0.5 + (ty - 0.5) * 0.22 + rng.normal(0.0, 0.010),
                            rng.normal(0.0, 0.03),
                            (ty - 0.5) * 0.08 + rng.normal(0.0, 0.01),
                            rng.normal(0.0, 0.01),
                        ],
                        dtype=np.float32,
                    )
                    if visit == 0:
                        X_fit.append(feat)
                        Y_fit.append((tx, ty))
                        grp.append(idx)
                    elif idx < 4:
                        X_val.append(feat)
                        Y_val.append((tx, ty))

        cal = VerticalCompensatedRidgeCalibrator().fit(
            np.asarray(X_fit, dtype=np.float32),
            np.asarray(Y_fit, dtype=np.float32),
            groups=grp,
        )
        diag = compute_four_card_diagnostics(
            cal,
            np.asarray(X_val, dtype=np.float32),
            np.asarray(Y_val, dtype=np.float32),
        )
        self.assertGreaterEqual(diag["vertical_accuracy"], 0.95)
        self.assertGreaterEqual(diag["quadrant_balanced_accuracy"], 0.95)


if __name__ == "__main__":
    unittest.main()
