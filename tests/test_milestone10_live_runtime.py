"""Real-runtime integration tests for LiveGazeController, in-app calibration, Canvas UI, and demo isolation."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile
import time
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.eye.base import EyeState
from src.eye.mediapipe_face_landmarker import EyeGeometryFeatures
from src.runtime.live_gaze_controller import LiveGazeController, LiveGazeFrameState
from src.runtime.unified_app import ArgusUnifiedApp
from src.ui.desktop_app import ArgusDesktopApp


@unittest.skipUnless(bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")), "GUI display required")
class TestMilestone10LiveRuntime(unittest.TestCase):
    def test_canvas_ui_dwell_confirmation_calibration_and_telemetry(self) -> None:
        with tempfile.TemporaryDirectory(prefix="argus_m10_") as tmp:
            app = ArgusUnifiedApp(db_path=Path(tmp) / "eye_demo_care.db", start_care_server=True, demo_mode=True)
            gaze_ctrl = LiveGazeController(app)
            self.assertTrue(gaze_ctrl.initialize(), gaze_ctrl.init_error)
            gui = ArgusDesktopApp(app, gaze_controller=gaze_ctrl)
            try:
                # 1. Verify ASK has clean patient footer and SETTINGS displays live FPS and RAM > 0
                app.refresh_telemetry(fps=28.5, gaze_latency_ms=4.2)
                gui._refresh_footer()
                ask_footer = gui.footer_lbl.cget("text")
                self.assertIn("Page 1 of", ask_footer)
                self.assertIn("Demo mode", gui.footer_right_lbl.cget("text"))
                self.assertNotIn("FPS:", ask_footer)
                gui.select_section("SETTINGS")
                gui._refresh_footer()
                settings_footer = gui.footer_lbl.cget("text")
                self.assertIn("FPS: 28.5", settings_footer)
                self.assertNotIn("RAM: 0.0 MB", settings_footer)
                gui.select_section("ASK")

                # 2. Verify rounded Canvas cards & calibration controls are rendered
                rects = gui.compute_card_rects()
                self.assertEqual(len(rects), 2)
                self.assertEqual(rects[1].label, "Next")

                # Unqualified demo gaze must still honor the existing calibration gate.
                self.assertFalse(app.dispatch_ask_card("Water", source="gaze"))
                app.set_gaze_qualification(qualified=True, layouts=("horizontal2",))
                self.assertTrue(app.select_ask_layout("horizontal2"))

                # 3. Simulate gaze-driven dwell trigger -> opens Confirmation (Confirm LEFT, Cancel RIGHT)
                gui.set_gaze_state(LiveGazeFrameState(
                    face_detected=True, eyes_open=True, tracking_state="ACTIVE",
                    confidence=0.95, visual_xy=(0.25, 0.45), active_target="Water",
                    dwell_progress=1.0, trigger_label="Water", gaze_latency_ms=4.2,
                ))
                gui.begin_confirmation("Water")
                crects = gui.compute_card_rects()
                self.assertEqual([r.label for r in crects], ["Confirm", "Cancel"])
                self.assertLess(crects[0].x2, crects[1].x1)

                # 4. Confirm via gaze in demo mode dispatches exactly once to isolated demo DB
                self.assertTrue(gui.confirm_pending(source="gaze"))
                self.assertEqual(len(app.get_care_history()), 1)
                self.assertEqual(app.get_care_history()[0]["request_type"], "Water")

                # 5. Start & cancel in-app calibration wizard on Canvas
                gui.start_calibration("horizontal")
                self.assertTrue(gaze_ctrl.cal_state.active)
                gui._redraw_ask_canvas()
                gaze_ctrl.cancel_calibration()
                self.assertFalse(gaze_ctrl.cal_state.active)
            finally:
                gui.close()
                gaze_ctrl.close()
                app.shutdown()

    def test_calibration_step_quality_and_7d_fit_lifecycle(self) -> None:
        class _DummyLM:
            def __init__(self, geom: EyeGeometryFeatures) -> None:
                self.eye_geometry = geom

        with tempfile.TemporaryDirectory(prefix="argus_m10_cal_") as tmp:
            app = ArgusUnifiedApp(db_path=Path(tmp) / "care.db", start_care_server=False, demo_mode=True)
            gaze_ctrl = LiveGazeController(app, screen_geometry="1280x840")
            gaze_ctrl.registry.root_dir = Path(tmp) / "cal_reg"
            try:
                gaze_ctrl.start_calibration("horizontal")
                step_idx = 0
                while gaze_ctrl.cal_state.active and step_idx < 200:
                    tx, _ty = gaze_ctrl.cal_state.target_xy
                    iris_x = -0.18 if tx < 0.5 else 0.18
                    geom = EyeGeometryFeatures(
                        valid=True,
                        left_ear=0.29,
                        right_ear=0.29,
                        mean_ear=0.29,
                        iris_rel_x=iris_x + (step_idx % 5) * 0.005,
                        iris_rel_y=0.01 * ((step_idx % 3) - 1),
                        head_yaw_rad=0.02 * ((step_idx % 3) - 1),
                        head_pitch_rad=0.01,
                        head_roll_rad=0.0,
                        partial_occlusion=False,
                        confidence=0.95,
                    )
                    feat_7d = np.array([
                        geom.iris_rel_x, geom.iris_rel_y,
                        0.5 + iris_x * 0.4, 0.5,
                        geom.head_yaw_rad, geom.head_pitch_rad, 0.0,
                    ], dtype=np.float32)
                    gaze_ctrl._settle_until_s = time.monotonic() - 0.1
                    gaze_ctrl._next_sample_s = time.monotonic() - 0.1
                    gaze_ctrl._step_calibration(feat_7d, _DummyLM(geom), EyeState.OPEN)
                    step_idx += 1

                self.assertFalse(gaze_ctrl.cal_state.active)
                self.assertGreaterEqual(len(gaze_ctrl._fit_feats), 16)
                self.assertEqual(len(gaze_ctrl._fit_feats[0]), 7)
                self.assertIn(gaze_ctrl.cal_state.status_text.split(":")[0], ("Calibration saved", "Calibration rejected", "Calibration failed"))
                self.assertTrue(app.settings.gaze_qualified)
            finally:
                app.shutdown()


if __name__ == "__main__":
    unittest.main()
