"""Regression tests for Direct Four-Card Vertical Movement Fix & Diagnostic 2D Mode."""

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
from src.eye.features import EyeGeometryFeatures
from src.eye.mediapipe_face_landmarker import FaceLandmarkResult
from src.gaze.base import GazeDirection
from src.gaze.calibration_registry import CalibrationRegistry
from src.gaze.inference import GazeInferenceResult
from src.gaze.screen_calibration import VerticalCompensatedRidgeCalibrator, compute_four_card_diagnostics
from src.runtime.live_gaze_controller import LiveGazeController
from src.runtime.unified_app import ArgusUnifiedApp
from src.ui.desktop_app import ArgusDesktopApp


class _DynamicFaceLM:
    last_raw_landmarks = None

    def __init__(self) -> None:
        self.iris_x = 0.50
        self.iris_y = 0.50
        self.head_pitch = 0.0

    def initialize(self) -> bool:
        return True

    def close(self) -> None:
        return None

    def process_frame(self, cf: CameraFrame) -> FaceLandmarkResult:
        geom = EyeGeometryFeatures(
            valid=True,
            left_ear=0.28,
            right_ear=0.28,
            mean_ear=0.28,
            iris_rel_x=self.iris_x,
            iris_rel_y=self.iris_y,
            head_yaw_rad=0.0,
            head_pitch_rad=self.head_pitch,
            partial_occlusion=False,
            confidence=0.95,
            head_roll_rad=0.0,
        )
        return FaceLandmarkResult(
            valid=True,
            face_detected=True,
            eye_geometry=geom,
            timestamp_ms=int(cf.timestamp_s * 1000),
            inference_latency_ms=2.0,
        )


class _DynamicGazeEng:
    active_backend = "gazenet_v4_onnx"
    checkpoint_sha256 = "stub_sha"

    def __init__(self) -> None:
        self.yaw = 0.0
        self.pitch = 0.0

    def initialize(self) -> bool:
        return True

    def predict(self, frame_bgr, face_result, *, timestamp_s=0.0, eye_state=EyeState.OPEN, raw_face_landmarks=None) -> GazeInferenceResult:
        return GazeInferenceResult(
            valid=True,
            yaw_rad=self.yaw,
            pitch_rad=self.pitch,
            discrete_direction=GazeDirection.CENTER,
            confidence=0.95,
            backend_used="gazenet_v4_onnx",
            inference_latency_ms=1.5,
        )


def _fit_2d_calibrator() -> tuple[VerticalCompensatedRidgeCalibrator, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(77)
    targets = [(0.20, 0.20), (0.80, 0.20), (0.20, 0.80), (0.80, 0.80), (0.50, 0.50)]
    X_fit, Y_fit, grp = [], [], []
    X_val, Y_val = [], []
    for idx, (tx, ty) in enumerate(targets):
        for visit in range(2):
            for _ in range(8):
                feat = np.array(
                    [
                        (tx - 0.5) * 0.45 + rng.normal(0.0, 0.012),
                        -(ty - 0.5) * 0.35 + rng.normal(0.0, 0.012),
                        0.5 + (tx - 0.5) * 0.25 + rng.normal(0.0, 0.008),
                        0.5 + (ty - 0.5) * 0.22 + rng.normal(0.0, 0.008),
                        rng.normal(0.0, 0.02),
                        (ty - 0.5) * 0.08 + rng.normal(0.0, 0.008),
                        rng.normal(0.0, 0.008),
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
    return cal, np.asarray(X_val, dtype=np.float32), np.asarray(Y_val, dtype=np.float32)


class DirectFourCardFixTests(unittest.TestCase):
    def _cf(self, ts: float, fid: int = 1) -> CameraFrame:
        return CameraFrame(
            frame_id=fid,
            timestamp_s=ts,
            data=np.zeros((120, 160, 3), dtype=np.uint8),
            width=160,
            height=120,
        )

    def test_guided_to_direct_transition_clears_horizontal_lock_and_stale_y(self) -> None:
        with tempfile.TemporaryDirectory(prefix="argus_d4_1_") as tmp:
            app = ArgusUnifiedApp(db_path=Path(tmp) / "d4.db", start_care_server=False, demo_mode=True)
            try:
                cal, X_val, Y_val = _fit_2d_calibrator()
                diag = compute_four_card_diagnostics(cal, X_val, Y_val)
                self.assertGreaterEqual(diag["vertical_accuracy"], 0.95)

                face_lm = _DynamicFaceLM()
                gaze_eng = _DynamicGazeEng()
                ctrl = LiveGazeController(app, camera_signature="sig_d4", screen_geometry="1280x840")
                ctrl.registry = CalibrationRegistry(Path(tmp) / "reg")
                ctrl.face_lm = face_lm  # type: ignore[assignment]
                ctrl.gaze_eng = gaze_eng  # type: ignore[assignment]
                ctrl.calibrator = cal

                # Start in Guided Four Cards -> horizontal_only=True pins Y=0.50
                app.set_gaze_qualification(qualified=True, layouts=("reach3", "reach_horizontal"))
                app.select_ask_layout("guided4")
                self.assertTrue(app.gaze_boundary.config.horizontal_only)

                face_lm.iris_x, face_lm.iris_y = 0.42, 0.38
                gaze_eng.yaw, gaze_eng.pitch = -0.14, 0.11
                st_guided = ctrl.process_frame(self._cf(1.0, 1), targets=(), paused=False, confirming=False)
                self.assertAlmostEqual(st_guided.filtered_xy[1], 0.50, places=4)

                # Switch from Guided to Direct Four Cards -> horizontal_only must become False & reset stale Y=0.50
                self.assertTrue(app.select_ask_layout("reach3"))
                self.assertEqual(app.settings.active_layout, "reach3")
                self.assertFalse(app.gaze_boundary.config.horizontal_only)

                # Independent Up, Center, Down movement in Direct Four Cards (4 frames per fixation)
                app.set_filter_profile("Smooth")
                ys = []
                fid = 2
                for iy, pitch, hp in [(0.39, 0.11, -0.025), (0.50, 0.0, 0.0), (0.61, -0.11, 0.025)]:
                    face_lm.iris_x, face_lm.iris_y, face_lm.head_pitch = 0.42, iy, hp
                    gaze_eng.yaw, gaze_eng.pitch = -0.14, pitch
                    st = None
                    for _ in range(5):
                        st = ctrl.process_frame(self._cf(1.0 + fid * 0.04, fid), targets=(), paused=False, confirming=False)
                        fid += 1
                    assert st is not None
                    ys.append(st.filtered_xy[1])
                self.assertLess(ys[0], 0.35)
                self.assertGreater(ys[2], 0.65)
                self.assertGreater(ys[2] - ys[0], 0.35)
            finally:
                app.shutdown()

    def test_diagnostic_2d_mode_unconstrained_non_dispatching_and_preserves_ui_preview(self) -> None:
        with tempfile.TemporaryDirectory(prefix="argus_d4_2_") as tmp:
            app = ArgusUnifiedApp(db_path=Path(tmp) / "diag2d.db", start_care_server=False, demo_mode=True)
            face_lm = _DynamicFaceLM()
            gaze_eng = _DynamicGazeEng()
            ctrl = LiveGazeController(app, camera_signature="sig_d2", screen_geometry="1280x840")
            ctrl.registry = CalibrationRegistry(Path(tmp) / "reg")
            ctrl.face_lm = face_lm  # type: ignore[assignment]
            ctrl.gaze_eng = gaze_eng  # type: ignore[assignment]
            gui = ArgusDesktopApp(app, gaze_controller=ctrl, preview_if_unqualified=False)
            try:
                # Even when unqualified/horizontal fallback, Diagnostic 2D Test unlocks unconstrained X/Y
                app.set_gaze_qualification(qualified=True, layouts=("reach_horizontal",))
                app.select_ask_layout("guided4")
                gui._toggle_diagnostic_2d()
                self.assertTrue(gui.diagnostic_2d_mode)
                self.assertTrue(ctrl.diagnostic_2d_mode)
                self.assertFalse(gui.mouse_preview_four_card)
                self.assertEqual(gui._interaction_mode(), "Diagnostic 2D Test (No Dispatch)")

                # Targets suppressed so dwell dispatch is impossible
                _rev, targets, _conf = gui.gaze_input()
                self.assertEqual(targets, ())
                gui.begin_confirmation("Water", source="gaze")
                self.assertIsNone(gui.confirmation_target)

                # Downward gaze moves Y freely off 0.50 with trigger_label=None
                face_lm.iris_x, face_lm.iris_y = 0.58, 0.65
                gaze_eng.yaw, gaze_eng.pitch = 0.10, -0.18
                st = ctrl.process_frame(self._cf(2.0, 1), targets=targets, paused=False, confirming=False)
                self.assertGreater(st.filtered_xy[1], 0.55)
                self.assertIsNone(st.trigger_label)
                self.assertEqual(len(app.store.filter_requests()), 0)

                # Exiting Diagnostic 2D restores Guided 4-Card horizontal constraint
                gui._toggle_diagnostic_2d()
                self.assertFalse(gui.diagnostic_2d_mode)
                st_back = ctrl.process_frame(self._cf(2.1, 2), targets=(), paused=False, confirming=False)
                self.assertAlmostEqual(st_back.filtered_xy[1], 0.50, places=4)
            finally:
                gui.close()

    def test_horizontal_fallback_preserved_when_four_card_unqualified(self) -> None:
        with tempfile.TemporaryDirectory(prefix="argus_d4_3_") as tmp:
            app = ArgusUnifiedApp(db_path=Path(tmp) / "fb.db", start_care_server=False, demo_mode=True)
            try:
                app.set_gaze_qualification(qualified=True, layouts=("reach_horizontal",))
                self.assertFalse(app.select_ask_layout("reach3"))
                eff, kind, _ = app.effective_ask_layout()
                self.assertEqual(eff, "reach_horizontal")
                self.assertEqual(kind, "LIVE_HORIZONTAL")
                self.assertTrue(app.gaze_boundary.config.horizontal_only)

                app.settings.guided_four_card_enabled = True
                eff_g, kind_g, _ = app.sync_effective_layout()
                self.assertEqual(eff_g, "guided4")
                self.assertEqual(kind_g, "GUIDED_FOUR_CARD")
                self.assertTrue(app.gaze_boundary.config.horizontal_only)
            finally:
                app.shutdown()


if __name__ == "__main__":
    unittest.main()
