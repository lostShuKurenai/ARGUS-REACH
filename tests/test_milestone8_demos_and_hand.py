"""Milestone 8 tests: horizontal confirmation, Hand skeleton overlay, Brave/IoT demo, and launchers."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.hand.hand_v2_numpy import HandGesturePrediction
from src.iot.care_launcher import detect_brave_executable, wait_for_server_ready
from src.runtime.unified_app import ArgusUnifiedApp
from src.ui.desktop_app import ArgusDesktopApp


class TestMilestone8DemosAndHand(unittest.TestCase):
    def test_brave_detection_and_loopback_readiness(self) -> None:
        _ = detect_brave_executable()  # Returns path or None without raising
        with tempfile.TemporaryDirectory(prefix="argus_m8_iot_") as tmp:
            app = ArgusUnifiedApp(db_path=Path(tmp) / "demo.db", start_care_server=True)
            try:
                self.assertIsNotNone(app.care_server)
                self.assertTrue(wait_for_server_ready("127.0.0.1", app.care_server.port, timeout_s=2.0))
            finally:
                app.shutdown()

    @unittest.skipUnless(bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")), "GUI display required")
    def test_horizontal_default_and_hand_skeleton_rendering(self) -> None:
        with tempfile.TemporaryDirectory(prefix="argus_m8_gui_") as tmp:
            app = ArgusUnifiedApp(db_path=Path(tmp) / "demo.db", start_care_server=True)
            gui = ArgusDesktopApp(app)
            try:
                # Default unqualified layout is horizontal 2-card
                rects = gui.compute_card_rects()
                self.assertEqual(len(rects), 2)

                # Confirmation uses 2 large horizontally separated Cancel & Confirm cards
                gui.begin_confirmation("Water")
                crects = gui.compute_card_rects()
                self.assertEqual([r.label for r in crects], ["Confirm", "Cancel"])
                self.assertLess(crects[0].x2, crects[1].x1)
                gui.cancel_confirmation(reason="m8_check")

                # Hand skeleton overlay renders multi-hand & single-hand landmarks
                pts1 = np.full((21, 3), 0.4, dtype=np.float32)
                pts2 = np.full((21, 3), 0.6, dtype=np.float32)
                pred = HandGesturePrediction(
                    valid=False,
                    hand_detected=True,
                    raw_label="unknown",
                    stable_label="unknown",
                    command_intent="STOP",
                    emergency_stop=False,
                    confidence=0.0,
                    margin=0.0,
                    handedness="UNKNOWN",
                    handedness_score=0.0,
                    geometric_label="unknown",
                    landmark_ms=2.0,
                    infer_ms=0.0,
                    rejected_reason="multi_hand_ambiguity",
                    landmarks_norm=pts1,
                    all_hands_landmarks=(pts1, pts2),
                )
                blank = np.zeros((480, 640, 3), dtype=np.uint8)
                vis = gui._render_hand_skeleton_frame(blank, pred)
                self.assertEqual(vis.shape, (480, 640, 3))
                self.assertGreater(int(np.sum(vis)), 0)
            finally:
                gui.close()
                app.shutdown()


if __name__ == "__main__":
    unittest.main()
