"""Regression coverage for the unified desktop request catalog and input gates."""

from pathlib import Path
import os
import sqlite3
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from src.iot.protocol import LocalIoTStateStore, resolve_canonical_request_type
from src.runtime.live_gaze_controller import LiveGazeFrameState
from src.runtime.unified_app import ASK_SIX_PAGES, ArgusUnifiedApp
from src.ui.desktop_app import ASK_HORIZONTAL_ITEMS, ArgusDesktopApp


class UnifiedAskRequestsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="argus_unified_ask_")
        self.addCleanup(self.tmp.cleanup)
        self.app = ArgusUnifiedApp(db_path=Path(self.tmp.name) / "care.db", start_care_server=False, demo_mode=True, settings_path=None)
        self.addCleanup(self.app.shutdown)
        self.app.settings.tts_enabled = False

    def test_every_request_and_local_action(self) -> None:
        expected = {}
        for page in ASK_SIX_PAGES:
            for label in page:
                self.assertTrue(self.app.dispatch_ask_card(label), label)
                if label not in ("Next", "Repeat", "Rest Eyes"):
                    expected[label] = resolve_canonical_request_type(label)[0]
        # Preserved additional requests remain canonically supported
        for extra in ("Discomfort", "Conversation", "Sleep"):
            self.assertTrue(self.app.dispatch_ask_card(extra), extra)
            expected[extra] = resolve_canonical_request_type(extra)[0]
        history = self.app.get_care_history()
        self.assertEqual(len(history), len(expected))
        self.assertEqual({rec["request_type"]: rec["canonical_type"] for rec in history}, expected)
        outside = next(rec for rec in history if rec["request_type"] == "Outside")
        self.assertEqual(outside["label_hi"], "बाहर")
        self.assertTrue(outside["source"].startswith("SIMULATED"))
        self.assertFalse(self.app.dispatch_ask_card("Outside"))
        self.assertIn("already pending", self.app.ask_feedback)
        self.assertFalse(self.app.dispatch_ask_card("Nonexistent"))
        self.assertFalse(self.app.dispatch_ask_card("Water", source="gaze"))
        self.assertEqual(len(self.app.get_care_history()), len(expected))

    def test_failed_insert_does_not_publish_or_block_retry(self) -> None:
        store = self.app.store
        with patch.object(store, "_sqlite_request_exists", return_value=False):
            with patch.object(store, "_connect_sqlite", side_effect=sqlite3.OperationalError("test failed write")):
                with self.assertLogs("src.runtime.unified_app", level="ERROR"):
                    self.assertFalse(self.app.dispatch_ask_card("Outside"))
            self.assertEqual(self.app.get_care_history(), [])
            self.assertIn("could not be saved", self.app.ask_feedback)
            self.assertTrue(self.app.dispatch_ask_card("Outside"))

        reopened = LocalIoTStateStore(db_path=store.db_path)
        self.assertEqual([r["request_type"] for r in reopened.filter_requests()], ["Outside"])


@unittest.skipUnless(os.environ.get("DISPLAY"), "GUI display required")
class UnifiedAskCanvasTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory(prefix="argus_unified_canvas_")
        self.addCleanup(tmp.cleanup)
        self.app = ArgusUnifiedApp(db_path=Path(tmp.name) / "care.db", start_care_server=False, demo_mode=True, settings_path=None)
        self.addCleanup(self.app.shutdown)
        self.app.settings.tts_enabled = False
        self.gui = ArgusDesktopApp(self.app, preview_if_unqualified=True)
        self.addCleanup(self.gui.close)
        self.gui.root.update()

    def move_gaze(self, *, x: float, y: float, trigger: str | None = None) -> None:
        revision, _, _ = self.gui.gaze_input()
        self.gui.set_gaze_state(LiveGazeFrameState(
            tracking_state="ACTIVE", filtered_xy=(x, y), active_target=trigger, trigger_label=trigger,
        ), revision)
        self.gui._tick()
        self.gui.root.after_cancel(self.gui._tick_job)
        self.gui.root.update_idletasks()

    def test_preview_gates_and_navigation_release(self) -> None:
        self.assertEqual(len(self.gui.compute_card_rects()), 4)
        self.assertEqual(self.gui.gaze_input()[1], ())
        self.gui.begin_confirmation("Outside")
        self.assertTrue(self.gui.confirm_pending())
        self.assertEqual(self.app.get_care_history(), [])

        self.app.set_gaze_qualification(qualified=True, layouts=("reach_horizontal",))
        self.app.select_ask_layout("reach_horizontal")
        self.gui.compute_card_rects()
        _, targets, _ = self.gui.gaze_input()
        self.assertEqual([r.label for r in targets], ["Water", "Next"])
        self.move_gaze(x=.75, y=.50, trigger="Next")
        self.assertEqual(self.gui.ask_page, 1)
        self.assertEqual(self.gui.gaze_input()[1], ())
        self.gui._last_nav_advance_s = 0.0
        self.move_gaze(x=.75, y=.50, trigger="Next")
        self.assertEqual(self.gui.ask_page, 1)
        self.move_gaze(x=.50, y=.50)
        self.assertTrue(self.gui.gaze_input()[1])
        self.move_gaze(x=.75, y=.50, trigger="Next")
        self.assertEqual(self.gui.ask_page, 2)
        self.assertEqual(self.app.get_care_history(), [])

    def test_failed_dispatch_keeps_tick_running_then_fresh_request_succeeds(self) -> None:
        self.app.set_gaze_qualification(qualified=True, layouts=("reach_horizontal",))
        self.app.select_ask_layout("reach_horizontal")
        self.gui.ask_page = ASK_HORIZONTAL_ITEMS.index("Outside")
        self.gui.compute_card_rects()
        self.move_gaze(x=.25, y=.50, trigger="Outside")
        self.assertEqual(self.gui.confirmation_target, "Outside")
        self.assertEqual(self.gui.gaze_input()[1], ())
        self.move_gaze(x=.50, y=.50)
        _, buttons, confirming = self.gui.gaze_input()
        self.assertTrue(confirming)
        self.assertEqual([r.label for r in buttons], ["Confirm", "Cancel"])
        self.assertTrue(all(r.y1 == 0.0 and r.y2 == 1.0 for r in buttons))
        with patch.object(self.app.store, "submit_request", side_effect=ValueError("test fault")):
            with self.assertLogs("src.runtime.unified_app", level="ERROR"):
                self.move_gaze(x=.25, y=.50, trigger="Confirm")
        self.assertIsNone(self.gui.confirmation_target)
        self.assertEqual(self.app.get_care_history(), [])
        self.assertIsNotNone(self.gui._tick_job)
        self.move_gaze(x=.50, y=.50)
        self.move_gaze(x=.25, y=.50, trigger="Outside")
        self.move_gaze(x=.76, y=.50, trigger="Cancel")
        self.move_gaze(x=.76, y=.50, trigger="Cancel")
        self.assertIsNone(self.gui.confirmation_target)
        self.assertEqual(self.app.get_care_history(), [])

        self.gui.begin_confirmation("Outside")
        self.assertTrue(self.gui.confirm_pending())
        self.assertFalse(self.gui.confirm_pending())
        self.assertEqual(len(self.app.get_care_history()), 1)

        self.gui.begin_confirmation("Food")
        self.gui.confirmation_started_s = time.monotonic() - self.app.settings.confirmation_timeout_s
        self.assertFalse(self.gui.confirm_pending())
        self.assertEqual(len(self.app.get_care_history()), 1)

    def test_running_desktop_renders_while_request_worker_is_blocked(self) -> None:
        gui = self.gui
        gui._toggle_mouse_preview()
        worker_started = threading.Event()
        unblock_worker = threading.Event()
        observations = []

        def failed_write(*_args, **_kwargs):
            worker_started.set()
            unblock_worker.wait(2)
            raise sqlite3.OperationalError("test slow failure")

        def send() -> None:
            gui.begin_confirmation("Outside")
            gui.confirm_pending()

        def observe() -> None:
            observations.append(worker_started.is_set() and not unblock_worker.is_set()
                                and "Sending Outside" in gui.footer_lbl.cget("text"))
            unblock_worker.set()

        gui.root.after(5, send)
        gui.root.after(100, observe)
        gui.root.after(250, gui.root.quit)
        with patch.object(self.app.store, "submit_request", side_effect=failed_write):
            with self.assertLogs("src.runtime.unified_app", level="ERROR"):
                gui.run()
        self.assertEqual(observations, [True])
        self.assertIn("could not be saved", gui.footer_lbl.cget("text"))
        self.assertEqual(self.app.get_care_history(), [])

    def test_drive_reset_and_local_arm_gate(self) -> None:
        self.gui.select_section("DRIVE")
        self.gui.set_camera_status("CAMERA ACTIVE")
        self.gui._toggle_drive_arm()
        self.app.drive_command = type(self.app.drive_command).FORWARD
        self.assertEqual(self.gui._virtual_movement(), "FORWARD")
        self.gui.set_camera_status("CAMERA OFFLINE")
        self.assertEqual(self.gui._virtual_movement(), "STOP")
        self.gui.set_camera_status("CAMERA ACTIVE")
        self.gui._stop_drive()
        self.assertEqual(self.gui._virtual_movement(), "STOP")
        self.gui._reset_drive()
        self.app.drive_command = type(self.app.drive_command).FORWARD
        self.assertEqual(self.gui._virtual_movement(), "STOP")


if __name__ == "__main__":
    unittest.main()
