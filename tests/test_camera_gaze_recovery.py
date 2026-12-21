"""Regression tests for Camera & Gaze Recovery (P2-P8): errno=19, re-enumeration, fallback, and settings."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.camera.devices import CameraDevice
from src.camera.opencv_camera import OpenCVCamera
from src.gaze.calibration_registry import CalibrationRegistry
from src.gaze.screen_calibration import LinearRidgeScreenCalibrator, save_screen_calibration
from src.runtime.live_gaze_controller import LiveGazeController
from src.runtime.unified_app import ArgusUnifiedApp


class _StubGazeEng:
    active_backend = "gazenet_v4_onnx"
    checkpoint_sha256 = "stub_ckpt"

    def initialize(self) -> bool:
        return True


class TestCameraGazeRecovery(unittest.TestCase):
    def test_errno19_disconnect_closes_and_reenumerates_with_internal_fallback(self) -> None:
        c930e = CameraDevice(2, "/dev/video2", "Logitech Webcam C930e", "/dev/v4l/by-id/c930e0", "usb2", "CAPTURE", "046d", "0843")
        internal = CameraDevice(0, "/dev/video0", "HP TrueVision HD Camera", "/dev/v4l/by-id/hp0", "usb0", "CAPTURE", "04f2", "b6f1")

        class _Err19Cap:
            def __init__(self) -> None:
                self.released = False

            def isOpened(self) -> bool:
                return not self.released

            def get(self, _p: int) -> float:
                return 0.0

            def set(self, _p: int, _v: float) -> bool:
                return True

            def read(self):
                raise OSError("VIDIOC_REQBUFS: errno=19 (No such device)")

            def release(self) -> None:
                self.released = True

        class _GoodCap:
            def isOpened(self) -> bool:
                return True

            def get(self, _p: int) -> float:
                return 30.0

            def set(self, _p: int, _v: float) -> bool:
                return True

            def read(self):
                return True, np.zeros((480, 640, 3), dtype=np.uint8)

            def release(self) -> None:
                return None

        err_cap = _Err19Cap()
        good_cap = _GoodCap()
        cam = OpenCVCamera(camera_index=None, width=640, height=480, target_fps=30, reconnect_interval_s=0.2)
        with patch("src.camera.opencv_camera.choose_camera", side_effect=[c930e, internal]), patch(
            "cv2.VideoCapture", side_effect=[err_cap, good_cap]
        ):
            self.assertTrue(cam.open())
            self.assertEqual(cam.device, c930e)
            cf_bad = cam.read()
            self.assertFalse(cf_bad.is_valid)
            # Immediate close on errno=19 instead of holding dead fd
            self.assertTrue(err_cap.released)
            # After backoff, re-enumerates and falls back to internal webcam
            cam._retry_at = 0.0
            cf_ok = cam.read()
            self.assertTrue(cf_ok.is_valid)
            self.assertEqual(cam.device, internal)
            cam.release()

    def test_atomic_calibration_save_and_camera_profile_isolation(self) -> None:
        with tempfile.TemporaryDirectory(prefix="argus_atom_") as tmp:
            cal = LinearRidgeScreenCalibrator().fit(
                np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype=np.float32),
                np.array([[0.15, 0.15], [0.85, 0.15], [0.15, 0.85], [0.85, 0.85]], dtype=np.float32),
            )
            dest = Path(tmp) / "cal.json"
            save_screen_calibration(dest, cal, recommended_mode="DISCRETE_4_QUADRANT", validation_rmse_norm=0.08, validation_ang_deg=2.0)
            self.assertTrue(dest.is_file())
            self.assertEqual(list(Path(tmp).glob("*.tmp")), [])
            parsed = json.loads(dest.read_text(encoding="utf-8"))
            self.assertEqual(parsed["recommended_mode"], "DISCRETE_4_QUADRANT")

    def test_temp_db_tests_do_not_modify_real_settings_and_fallback_preserves_reach3(self) -> None:
        real_cfg = REPO_ROOT / "configs" / "desktop_ui_settings.json"
        before_txt = real_cfg.read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory(prefix="argus_iso_") as tmp:
            app = ArgusUnifiedApp(db_path=Path(tmp) / "iso.db", start_care_server=False, demo_mode=True)
            try:
                app.set_filter_profile("Original")
                app.select_ask_layout("reach_horizontal")
                app.save_settings()
            finally:
                app.shutdown()
        self.assertEqual(real_cfg.read_text(encoding="utf-8"), before_txt)

        # Unqualified Logitech fallback keeps requested_layout == 'reach3'
        with tempfile.TemporaryDirectory(prefix="argus_req_") as tmp:
            app = ArgusUnifiedApp(
                db_path=Path(tmp) / "req.db",
                settings_path=real_cfg,
                start_care_server=False,
                demo_mode=True,
            )
            try:
                ctrl = LiveGazeController(app, camera_signature="640x480_MJPG_logitech_unqualified", screen_geometry="1280x840")
                ctrl.registry = CalibrationRegistry(Path(tmp) / "reg")
                ctrl.gaze_eng = _StubGazeEng()  # type: ignore[assignment]
                app.set_gaze_qualification(qualified=True, layouts=("reach_horizontal",))
                eff, kind, _ = app.effective_ask_layout()
                self.assertEqual(eff, "guided4")
                self.assertEqual(kind, "GUIDED_FOUR_CARD")
                self.assertEqual(app.settings.requested_layout, "reach3")
            finally:
                app.shutdown()


if __name__ == "__main__":
    unittest.main()
