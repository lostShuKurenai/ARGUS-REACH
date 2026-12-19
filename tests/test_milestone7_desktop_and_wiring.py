"""Milestone 7 GUI, Unicode, wiring, and confirmation integration tests."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.runtime.unified_app import ArgusUnifiedApp
from src.ui.desktop_app import HINDI_ONLY_MAP, ArgusDesktopApp
from tools.run_system_tests import run_eye_gaze_test


@unittest.skipUnless(bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")), "GUI display required")
class TestMilestone7DesktopAndWiring(unittest.TestCase):
    def test_desktop_ui_startup_unicode_layouts_confirmation_and_estop(self) -> None:
        with tempfile.TemporaryDirectory(prefix="argus_m7_gui_") as tmp:
            app = ArgusUnifiedApp(db_path=Path(tmp) / "care.db", start_care_server=True)
            gui = ArgusDesktopApp(app)
            try:
                gui.root.update()
                # 1. Unicode Hindi check (no '?' placeholders)
                for en, hi in HINDI_ONLY_MAP.items():
                    self.assertNotIn("?", hi)
                    self.assertTrue(len(hi) > 0)

                # 2. Paginated ASK (2 cards when unqualified; 4 cards only after qualification)
                rects_2_default = gui.compute_card_rects()
                self.assertEqual(len(rects_2_default), 2)
                app.set_gaze_qualification(qualified=True, layouts=("reach3", "horizontal2"))
                app.select_ask_layout("reach3")
                gui.render_current_section()
                rects_4 = gui.compute_card_rects()
                self.assertEqual(len(rects_4), 4)
                app.set_gaze_qualification(qualified=False, layouts=())
                app.select_ask_layout("horizontal2")
                gui.render_current_section()
                rects_2 = gui.compute_card_rects()
                self.assertEqual(len(rects_2), 2)

                # 3. Runtime filter switching
                self.assertEqual(gui.cycle_filter_profile(), "Balanced")
                self.assertEqual(app.gaze_boundary.filter_profile, "Balanced")

                # 4. Confirmation view recomputes target geometry & resets sticky lock
                gui.begin_confirmation("Water")
                conf_rects = gui.compute_card_rects()
                self.assertEqual({r.label for r in conf_rects}, {"Confirm", "Cancel"})
                self.assertIsNone(app.sticky_focus.active_target)
                gui.cancel_confirmation(reason="test_cancel")
                self.assertIn("test_cancel", gui.confirmation_failure_reasons)

                # 5. Dispatch gate: unqualified gaze cannot dispatch
                self.assertFalse(app.dispatch_ask_card("Water", source="gaze"))
                app.set_gaze_qualification(qualified=True, layouts=("reach3", "horizontal2"))
                gui.begin_confirmation("Water")
                self.assertTrue(gui.confirm_pending(source="gaze"))
                self.assertEqual(len(app.get_care_history()), 1)

                # 6. E-STOP across sections
                gui.select_section("DRIVE")
                app.trigger_emergency_stop("m7_test")
                gui.select_section("SETTINGS")
                self.assertTrue(app.estop_latched)
                app.reset_emergency_stop()
            finally:
                gui.close()
                app.shutdown()

    def test_eye_test_launcher_passes_actual_filter_profile(self) -> None:
        res = run_eye_gaze_test(filter_profile="Balanced", dry_run=True)
        self.assertIn("--filter-profile Balanced", res["command"])
        self.assertEqual(res["filter_profile"], "Balanced")


if __name__ == "__main__":
    unittest.main()
