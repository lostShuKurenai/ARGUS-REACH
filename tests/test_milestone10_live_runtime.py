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
                # 1. Verify live telemetry refreshes FPS and RAM > 0
                app.refresh_telemetry(fps=28.5, gaze_latency_ms=4.2)
                gui._refresh_footer()
                footer_txt = gui.footer_lbl.cget("text")
                self.assertIn("FPS: 28.5", footer_txt)
                self.assertNotIn("RAM: 0.0 MB", footer_txt)

                # 2. Verify rounded Canvas cards & calibration controls are rendered
                rects = gui.compute_card_rects()
                self.assertEqual(len(rects), 2)
                self.assertEqual(rects[1].label, "Next")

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


if __name__ == "__main__":
    unittest.main()
