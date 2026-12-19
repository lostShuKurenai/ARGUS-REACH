"""Automated regression suite for Milestone 4B unified application, Hand V2 NumPy, and IoT."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.control import WheelchairCommand
from src.hand.hand_v2_numpy import HandGestureEngine, compute_104d_flex_geometry_features
from src.runtime.gaze_boundary import GazeStabilizationBoundary, GazeStabilizationConfig, benchmark_filter_profiles
from src.runtime.unified_app import ASK_CARD_CATALOG, SECTIONS, ArgusUnifiedApp
from tools.run_system_tests import run_integrated_test, run_iot_test


def _synthetic_hand_landmarks(*, open_palm: bool = True) -> np.ndarray:
    pts = np.zeros((21, 3), dtype=np.float32)
    pts[0] = [0.50, 0.70, 0.0]
    for base, x in ((1, 0.42), (5, 0.46), (9, 0.50), (13, 0.54), (17, 0.58)):
        pts[base] = [x, 0.55, 0.0]
        for j in range(1, 4):
            y = 0.55 - j * (0.08 if open_palm else 0.01)
            pts[base + j] = [x, y, 0.0]
    return pts


class TestMilestone4BUnified(unittest.TestCase):
    def test_gaze_boundary_clamps_and_switches_profile(self) -> None:
        b = GazeStabilizationBoundary(GazeStabilizationConfig(filter_profile="Original"))
        x, y = b.apply_boundary(1.25, -0.10, confidence=0.9, timestamp_s=1.0)
        self.assertEqual((x, y), (0.999, 0.001))
        for prof in ("Balanced", "Stable", "Responsive", "Original"):
            self.assertEqual(b.set_filter_profile(prof), prof)
        with self.assertRaises(ValueError):
            b.set_filter_profile("invalid")
        rep = benchmark_filter_profiles([{"t": i * 0.04, "x": 0.3, "y": 0.4, "conf": 0.9} for i in range(20)])
        self.assertEqual(set(rep.keys()), {"Original", "Balanced", "Stable", "Responsive"})

    def test_hand_v2_numpy_104d_and_safety_gating(self) -> None:
        pts = _synthetic_hand_landmarks(open_palm=True)
        feat = compute_104d_flex_geometry_features(pts)
        self.assertEqual(feat.shape, (104,))
        self.assertTrue(np.all(np.isfinite(feat)))

        eng = HandGestureEngine()
        try:
            pred = eng.predict_from_landmarks(pts)
            self.assertTrue(pred.hand_detected)
            self.assertEqual(pred.landmarks_norm.shape, (21, 3))
            # Out-of-distribution tiny palm span must reject
            tiny = pts * 0.05 + 0.5
            ood = eng.predict_from_landmarks(tiny)
            self.assertFalse(ood.valid)
            self.assertTrue((ood.rejected_reason or "").startswith("ood_palm_span"))
        finally:
            eng.close()

    def test_unified_app_sections_ask_drive_care_settings(self) -> None:
        with tempfile.TemporaryDirectory(prefix="argus_m4b_") as tmp:
            app = ArgusUnifiedApp(
                db_path=Path(tmp) / "care.db",
                enable_lan=True,
                auth_token="secret-9876",
                start_care_server=True,
            )
            try:
                self.assertEqual(SECTIONS, ("ASK", "DRIVE", "CARE", "SETTINGS"))
                self.assertIn("Essentials", ASK_CARD_CATALOG)
                self.assertIn("Activities", ASK_CARD_CATALOG)
                self.assertIn("Responses", ASK_CARD_CATALOG)

                # Unqualified gaze cannot dispatch ASK card
                self.assertFalse(app.dispatch_ask_card("Water", source="gaze"))
                # Qualified gaze can dispatch
                app.set_gaze_qualification(qualified=True, layouts=("reach3", "horizontal2"))
                self.assertTrue(app.select_ask_layout("reach3"))
                self.assertFalse(app.select_ask_layout("paginated9"))
                self.assertTrue(app.dispatch_ask_card("Water", source="gaze"))
                self.assertEqual(len(app.get_care_history()), 1)

                # CARE token masking & toggle
                self.assertEqual(app.care_view.masked_token(), "*******9876")
                app.toggle_care_token_visibility()
                self.assertEqual(app.care_view.masked_token(), "secret-9876")

                # DRIVE section E-STOP latch across sections
                app.switch_section("DRIVE")
                app.trigger_emergency_stop("test_estop")
                self.assertTrue(app.estop_latched)
                self.assertEqual(app.drive_command, WheelchairCommand.STOP)
                app.switch_section("ASK")
                self.assertTrue(app.estop_latched)
                app.reset_emergency_stop()
                self.assertFalse(app.estop_latched)
            finally:
                app.shutdown()

    def test_iot_and_integrated_system_launcher(self) -> None:
        iot_res = run_iot_test()
        self.assertEqual(iot_res["status"], "PASSED", iot_res)
        int_res = run_integrated_test(dry_run=True)
        self.assertEqual(int_res["status"], "PASSED", int_res)


if __name__ == "__main__":
    unittest.main()
