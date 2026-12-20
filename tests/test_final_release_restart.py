"""Final release 3-cycle restart, factory defaults, and calibration restoration tests."""

from __future__ import annotations

import http.client
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.gaze.v4_release import V4_PREPROCESSING
from src.hand.hand_v2_numpy import HandGestureEngine
from src.runtime.live_gaze_controller import LiveGazeController
from src.runtime.unified_app import ArgusUnifiedApp
from src.ui.desktop_app import ArgusDesktopApp


class FinalReleaseRestartTests(unittest.TestCase):
    def test_three_clean_restart_cycles_restore_calibration_defaults_iot_and_hand(self) -> None:
        real_settings = REPO_ROOT / "configs" / "desktop_ui_settings.json"
        self.assertTrue(real_settings.is_file())
        saved_cfg = json.loads(real_settings.read_text(encoding="utf-8"))
        self.assertEqual(saved_cfg["requested_layout"], "reach3")
        self.assertEqual(saved_cfg["filter_profile"], "Responsive")
        self.assertAlmostEqual(float(saved_cfg["dwell_seconds"]), 2.5, places=3)

        reg_dir = REPO_ROOT / "models" / "gaze" / "registry"
        profiles = list((reg_dir / "p001").glob("*.json"))
        self.assertGreater(len(profiles), 0, "Saved p001 calibration profile must exist")
        prof_meta = json.loads(profiles[0].read_text(encoding="utf-8"))
        cam_sig = str(prof_meta["camera_signature"])
        screen_geom = str(prof_meta["screen_geometry"])

        for cycle in range(3):
            with tempfile.TemporaryDirectory(prefix=f"argus_rel_c{cycle}_") as tmp:
                tmp_p = Path(tmp)
                app = ArgusUnifiedApp(
                    db_path=tmp_p / "care.db",
                    settings_path=real_settings,
                    start_care_server=True,
                    demo_mode=True,
                )
                ctrl = LiveGazeController(app, camera_signature=cam_sig, screen_geometry=screen_geom)
                gui = None
                try:
                    self.assertTrue(ctrl.initialize(), f"Cycle {cycle}: {ctrl.init_error}")
                    self.assertIsNotNone(ctrl.calibrator, f"Cycle {cycle}: calibration must auto-restore")
                    self.assertTrue(bool(ctrl.loaded_profile["layout_approvals"]["focus4_approved"]))
                    self.assertEqual(app.settings.requested_layout, "reach3")
                    self.assertEqual(app.settings.active_layout, "reach3")
                    self.assertFalse(app.gaze_boundary.config.horizontal_only)
                    self.assertEqual(app.settings.filter_profile, "Responsive")
                    self.assertEqual(app.gaze_boundary.filter_profile, "Responsive")
                    self.assertAlmostEqual(app.settings.dwell_seconds, 2.5, places=3)
                    self.assertEqual(app.settings.theme, "light")
                    self.assertEqual(app.settings.language, "en_hi")
                    self.assertEqual(app.settings.text_scale_pct, 100)
                    self.assertTrue(app.settings.simple_mode)
                    self.assertFalse(app.settings.camera_preview_enabled)
                    self.assertTrue(app.settings.tts_enabled)
                    self.assertFalse(app.settings.auto_scan_enabled)

                    gui = ArgusDesktopApp(app, gaze_controller=ctrl, preview_if_unqualified=False)
                    gui.root.update_idletasks()
                    gui.root.update()
                    self.assertFalse(gui._previewing())
                    self.assertFalse(gui.diagnostic_2d_mode)
                    self.assertFalse(gui._diagnostics_enabled)
                    self.assertEqual(gui._interaction_mode(), "Direct Four Cards")

                    # Dwell/confirm intact & motor STOP locked
                    app.settings.tts_enabled = False
                    gui.begin_confirmation("Water", source="gaze")
                    self.assertEqual(gui.confirmation_target, "Water")
                    self.assertTrue(gui.confirm_pending(source="gaze"))
                    self.assertEqual(app.motor_driver.current_command.value, "STOP")

                    # IoT server health OK
                    assert app.care_server is not None
                    conn = http.client.HTTPConnection("127.0.0.1", app.care_server.port, timeout=2.0)
                    try:
                        conn.request("GET", "/api/health")
                        resp = conn.getresponse()
                        self.assertEqual(resp.status, 200)
                    finally:
                        conn.close()

                    # Hand Gesture V2 functional
                    hand_eng = HandGestureEngine()
                    pred = hand_eng.process_frame(np.zeros((120, 160, 3), dtype=np.uint8), timestamp_ms=1000)
                    self.assertEqual(pred.command_intent, "STOP")
                finally:
                    if gui is not None:
                        gui.close()
                    ctrl.close()
                    app.shutdown()

    def test_unqualified_fallback_preserves_direct_four_card_preference(self) -> None:
        with tempfile.TemporaryDirectory(prefix="argus_rel_fb_") as tmp:
            app = ArgusUnifiedApp(
                db_path=Path(tmp) / "fb.db",
                settings_path=Path(tmp) / "settings.json",
                start_care_server=False,
                demo_mode=True,
            )
            try:
                app.reset_settings_to_defaults()
                self.assertEqual(app.settings.requested_layout, "reach3")
                self.assertEqual(app.settings.filter_profile, "Responsive")
                self.assertAlmostEqual(app.settings.dwell_seconds, 2.5, places=3)

                app.set_gaze_qualification(qualified=True, layouts=("reach_horizontal",))
                eff, kind, _ = app.sync_effective_layout()
                self.assertEqual(eff, "guided4")
                self.assertEqual(kind, "GUIDED_FOUR_CARD")
                self.assertTrue(app.gaze_boundary.config.horizontal_only)
                # Requested Direct Four Cards preference is NOT overwritten during fallback
                self.assertEqual(app.settings.requested_layout, "reach3")
            finally:
                app.shutdown()


if __name__ == "__main__":
    unittest.main()
