"""Comprehensive Classic Pro UI, assets, simulator, Settings persistence, and protected checksum tests."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.control import WheelchairCommand
from src.hand.hand_v2_numpy import HandGesturePrediction
from src.iot.protocol import resolve_canonical_request_type
from src.runtime.unified_app import ASK_SIX_PAGES, ArgusUnifiedApp
from src.ui.desktop_app import ArgusDesktopApp, CARD_PHOTO_SLUGS


class ClassicProAssetsAndChecksumsTests(unittest.TestCase):
    def test_classic_pro_local_photographic_assets_and_logo_present(self) -> None:
        asset_dir = REPO_ROOT / "assets" / "ui" / "classic_pro"
        self.assertTrue((asset_dir / "argus_logo.png").is_file())
        for label, slug in CARD_PHOTO_SLUGS.items():
            self.assertTrue((asset_dir / f"{slug}.jpg").is_file(), f"Missing asset for {label}: {slug}.jpg")

    def test_protected_gaze_and_hand_models_unchanged_against_backup(self) -> None:
        expected = {
            "models/eye/face_landmarker.task": "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
            "models/gaze_net/ds_cnn_full/argus_gazenet_best.onnx": "78fe9393e6b095b815a7cfe7a72a32a1971d8c36d4238535365b66f651b7ad8f",
            "models/hand/hand_landmarker.task": "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1",
            "models/hand/hand_mlp_v2_selected.npz": "97b78787c37de9e5ca9ddbef08e5979af16117a049921b4320eeea028527ccec",
        }
        for rel, sha in expected.items():
            actual = hashlib.sha256((REPO_ROOT / rel).read_bytes()).hexdigest()
            self.assertEqual(actual, sha, rel)

    def test_canonical_request_coverage_for_all_pages(self) -> None:
        expected_pages = (
            ("Water", "Food", "Medicine", "Next"),
            ("Washroom", "Rest", "Pain", "Next"),
            ("Family", "Help", "Caregiver", "Next"),
            ("Garden", "Outside", "Bed", "Next"),
            ("Yes", "No", "Repeat", "Next"),
            ("Music", "Television", "Rest Eyes", "Next"),
        )
        self.assertEqual(ASK_SIX_PAGES, expected_pages)
        for page in ASK_SIX_PAGES:
            for item in page:
                if item not in ("Next", "Repeat", "Rest Eyes"):
                    canonical, display = resolve_canonical_request_type(item)
                    self.assertTrue(canonical and display)


@unittest.skipUnless(bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")), "GUI display required")
class ClassicProGUISystemTests(unittest.TestCase):
    def test_themes_text_scaling_persistence_simulator_and_multi_hand_stop(self) -> None:
        with tempfile.TemporaryDirectory(prefix="argus_cp_") as tmp:
            settings_file = Path(tmp) / "ui_settings.json"
            app = ArgusUnifiedApp(db_path=Path(tmp) / "cp.db", start_care_server=True, demo_mode=True, settings_path=settings_file)
            gui = ArgusDesktopApp(app)
            try:
                # 1. Preloaded logo + card photographs loaded offline
                self.assertIsNotNone(gui._logo_photo)
                self.assertIn("Water", gui._raw_card_images)
                self.assertEqual(gui.theme_name, "light")

                # 2. Switch to Settings -> change Theme, Text size, Dwell -> persisted cleanly
                gui.select_section("SETTINGS")
                gui._set_theme("dark")
                gui._set_text_scale(130)
                gui._set_dwell(2.5)
                gui._set_language("hi")
                self.assertEqual(app.settings.theme, "dark")
                self.assertEqual(app.settings.text_scale_pct, 130)
                self.assertEqual(app.settings.dwell_seconds, 2.5)

                # Reload settings into a second app instance to verify persistence
                app2 = ArgusUnifiedApp(db_path=Path(tmp) / "cp2.db", start_care_server=False, settings_path=settings_file)
                try:
                    self.assertEqual(app2.settings.theme, "dark")
                    self.assertEqual(app2.settings.text_scale_pct, 130)
                    self.assertEqual(app2.settings.dwell_seconds, 2.5)
                    self.assertEqual(app2.settings.language, "hi")
                finally:
                    app2.shutdown()

                # 3. Verify DRIVE simulator room obstacles, Arm/Disarm, multi-hand STOP & E-STOP latch
                gui.select_section("DRIVE")
                gui.set_camera_status("CAMERA ACTIVE")
                self.assertEqual(len(app.simulator.obstacles), 4)
                gui._toggle_drive_arm()
                self.assertTrue(app.drive_armed)

                multi_pred = HandGesturePrediction(
                    valid=False, hand_detected=True, raw_label="unknown", stable_label="unknown",
                    command_intent="STOP", emergency_stop=False, confidence=0.0, margin=0.0,
                    handedness="UNKNOWN", handedness_score=0.0, geometric_label="unknown",
                    landmark_ms=2.0, infer_ms=0.0, rejected_reason="multi_hand_ambiguity",
                )
                cmd = app.step_drive_hand(multi_pred)
                self.assertEqual(cmd, WheelchairCommand.STOP)

                fist_pred = HandGesturePrediction(
                    valid=True, hand_detected=True, raw_label="closed_fist", stable_label="closed_fist",
                    command_intent="EMERGENCY_STOP", emergency_stop=True, confidence=0.95, margin=0.8,
                    handedness="Left", handedness_score=0.95, geometric_label="closed_fist",
                    landmark_ms=2.0, infer_ms=0.3,
                )
                app.step_drive_hand(fist_pred)
                self.assertTrue(app.estop_latched)
                self.assertFalse(app.drive_armed)

                gui._reset_drive()
                self.assertFalse(app.estop_latched)
                self.assertFalse(app.drive_armed)
            finally:
                gui.close()
                app.shutdown()


if __name__ == "__main__":
    unittest.main()
