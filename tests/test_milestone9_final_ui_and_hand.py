"""Milestone 9 verification: 6-page ASK + permanent Next, Confirm(L)/Cancel(R), strict single-hand."""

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
from src.runtime.unified_app import ArgusUnifiedApp
from src.ui.desktop_app import ASK_SIX_PAGES, ArgusDesktopApp


@unittest.skipUnless(bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")), "GUI display required")
class TestMilestone9FinalUIAndHand(unittest.TestCase):
    def test_six_page_navigation_wraparound_next_repeat_rest_and_confirm_order(self) -> None:
        with tempfile.TemporaryDirectory(prefix="argus_m9_") as tmp:
            app = ArgusUnifiedApp(db_path=Path(tmp) / "m9.db", start_care_server=True)
            gui = ArgusDesktopApp(app)
            try:
                app.set_gaze_qualification(qualified=True, layouts=("reach3", "horizontal2"))
                app.select_ask_layout("reach3")
                gui.render_current_section()

                # Verify all 6 pages + permanent Next at index 3 (bottom-right) + wraparound
                for p_idx in range(len(ASK_SIX_PAGES)):
                    rects = gui.compute_card_rects()
                    self.assertEqual([r.label for r in rects], list(ASK_SIX_PAGES[p_idx]))
                    self.assertEqual(rects[-1].label, "Next")
                    gui._last_nav_advance_s = 0.0
                    gui.begin_confirmation("Next")
                self.assertEqual(gui.ask_page, 0)
                self.assertEqual(len(app.get_care_history()), 0)

                # Cooldown prevents accidental multi-page skip on continuous fixation
                gui._last_nav_advance_s = 0.0
                gui._step_page(1)
                self.assertEqual(gui.ask_page, 1)
                gui._step_page(1)
                self.assertEqual(gui.ask_page, 1)

                # Confirm LEFT (green) and Cancel RIGHT (red)
                gui.begin_confirmation("Water")
                crects = gui.compute_card_rects()
                self.assertEqual([r.label for r in crects], ["Confirm", "Cancel"])
                self.assertLess(crects[0].x2, crects[1].x1)
                self.assertTrue(gui.confirm_pending(source="gaze"))
                self.assertEqual(len(app.get_care_history()), 1)

                # Repeat does not create a duplicate request
                gui.begin_confirmation("Repeat")
                self.assertEqual(len(app.get_care_history()), 1)

                # Rest Eyes pauses and resumes cleanly
                gui.begin_confirmation("Rest Eyes")
                self.assertTrue(gui.rest_eyes_paused)
                gui._toggle_rest_eyes()
                self.assertFalse(gui.rest_eyes_paused)
            finally:
                gui.close()
                app.shutdown()

    def test_strict_single_hand_hides_skeleton_on_multi_hand_ambiguity(self) -> None:
        with tempfile.TemporaryDirectory(prefix="argus_m9_hand_") as tmp:
            app = ArgusUnifiedApp(db_path=Path(tmp) / "m9h.db", start_care_server=True)
            gui = ArgusDesktopApp(app)
            try:
                blank = np.zeros((480, 640, 3), dtype=np.uint8)
                multi_pred = HandGesturePrediction(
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
                    landmarks_norm=None,
                    all_hands_landmarks=None,
                )
                vis_multi = gui._render_hand_skeleton_frame(blank, multi_pred)
                # No green skeleton drawn in the lower frame (only top 58px banner)
                self.assertEqual(int(np.sum(vis_multi[60:, :, :])), 0)

                pts1 = np.full((21, 3), 0.5, dtype=np.float32)
                single_pred = HandGesturePrediction(
                    valid=True,
                    hand_detected=True,
                    raw_label="point_up",
                    stable_label="point_up",
                    command_intent="UP",
                    emergency_stop=False,
                    confidence=0.95,
                    margin=0.80,
                    handedness="Right",
                    handedness_score=0.95,
                    geometric_label="point_up",
                    landmark_ms=2.0,
                    infer_ms=0.5,
                    landmarks_norm=pts1,
                    all_hands_landmarks=(pts1,),
                )
                vis_single = gui._render_hand_skeleton_frame(blank, single_pred)
                self.assertGreater(int(np.sum(vis_single[60:, :, :])), 0)
            finally:
                gui.close()
                app.shutdown()


if __name__ == "__main__":
    unittest.main()
