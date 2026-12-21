"""Final stabilization P6 regression suite covering all 12 required items."""

from __future__ import annotations

import http.client
import json
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import run_argus_unified
from src.camera.opencv_camera import CameraFrame, OpenCVCamera
from src.gaze.calibration_registry import CalibrationRegistry
from src.hand.hand_v2_numpy import HandGestureEngine, HandGesturePrediction
from src.runtime.sticky_focus import StickyTargetRect
from src.runtime.live_gaze_controller import LiveGazeController, LiveGazeFrameState
from src.runtime.unified_app import ArgusUnifiedApp
from src.ui.desktop_app import ArgusDesktopApp


def _pump(gui: ArgusDesktopApp, cycles: int = 4) -> None:
    for _ in range(max(1, cycles)):
        gui._redraw_ask_canvas()
        gui.root.update_idletasks()
        gui.root.update()


def _http_json(
    port: int,
    method: str,
    path: str,
    *,
    body: dict | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=3.0)
    hdrs = dict(headers or {})
    raw_body = json.dumps(body).encode("utf-8") if body is not None else None
    if body is not None:
        hdrs["Content-Type"] = "application/json"
    try:
        conn.request(method, path, body=raw_body, headers=hdrs)
        resp = conn.getresponse()
        data = resp.read().decode("utf-8", errors="replace")
        return resp.status, (json.loads(data) if data else {})
    finally:
        conn.close()


class _DummyFaceLM:
    def initialize(self) -> bool:
        return True

    def close(self) -> None:
        return None


class _DummyGazeEng:
    def initialize(self) -> bool:
        return True


class _DummyCapture:
    def __init__(self) -> None:
        self.released = False
        self.opened = True

    def isOpened(self) -> bool:
        return self.opened and not self.released

    def get(self, prop: int) -> float:
        return 0.0

    def set(self, prop: int, val: float) -> bool:
        return True

    def read(self):
        return False, None

    def release(self) -> None:
        self.released = True
        self.opened = False


class FinalStabilizationP6Tests(unittest.TestCase):
    def _make_app_and_gui(
        self,
        tmp: str,
        *,
        layout: str = "guided4",
        qualified_layouts: tuple[str, ...] = ("reach_horizontal",),
        start_care_server: bool = False,
    ) -> tuple[ArgusUnifiedApp, LiveGazeController, ArgusDesktopApp]:
        tmp_p = Path(tmp)
        app = ArgusUnifiedApp(
            db_path=tmp_p / "argus.db",
            settings_path=tmp_p / "settings.json",
            start_care_server=start_care_server,
            demo_mode=True,
        )
        ctrl = LiveGazeController(app, camera_signature="sig_p6", screen_geometry="1280x840")
        ctrl.registry = CalibrationRegistry(tmp_p / "reg")
        ctrl.face_lm = _DummyFaceLM()  # type: ignore[assignment]
        ctrl.gaze_eng = _DummyGazeEng()  # type: ignore[assignment]
        app.settings.tts_enabled = False
        app.set_gaze_qualification(qualified=True, layouts=qualified_layouts)
        app.select_ask_layout(layout)
        gui = ArgusDesktopApp(app, gaze_controller=ctrl, preview_if_unqualified=False)
        _pump(gui)
        return app, ctrl, gui

    def test_01_single_shared_row_dwell_indicator_in_guided_stage1(self) -> None:
        with tempfile.TemporaryDirectory(prefix="argus_p6_01_") as tmp:
            _app, _ctrl, gui = self._make_app_and_gui(tmp, layout="guided4", qualified_layouts=("reach_horizontal",))
            try:
                gui.set_gaze_state(
                    LiveGazeFrameState(
                        face_detected=True,
                        eyes_open=True,
                        tracking_state="ACTIVE",
                        confidence=0.95,
                        filtered_xy=(0.25, 0.45),
                        visual_xy=(0.25, 0.45),
                        active_target="__ROW_TOP__",
                        dwell_progress=0.55,
                    )
                )
                _pump(gui)
                c = gui._ask_canvas
                assert c is not None
                row_ui = gui._guided_row_ui
                self.assertIsNotNone(row_ui)
                row_outline, badge_bg, badge_txt, bar_bg, bar_fill, ring_bg, ring_arc = row_ui[:7]
                for item in (row_outline, badge_bg, badge_txt, bar_bg, bar_fill, ring_bg, ring_arc):
                    self.assertEqual(c.itemcget(item, "state"), "normal")
                self.assertIn("TOP ROW", c.itemcget(badge_txt, "text"))

                # All 4 individual card indicators remain hidden during Stage 1 row selection
                self.assertEqual(len(gui._cards), 4)
                for items in gui._cards.values():
                    prog_line = items[2]
                    ring_bg_c, ring_arc_c = items[8]
                    self.assertEqual(c.itemcget(prog_line, "state"), "hidden")
                    self.assertEqual(c.itemcget(ring_bg_c, "state"), "hidden")
                    self.assertEqual(c.itemcget(ring_arc_c, "state"), "hidden")
            finally:
                gui.close()

    def test_02_exclusive_individual_card_selection_stage2_and_direct_four_card(self) -> None:
        with tempfile.TemporaryDirectory(prefix="argus_p6_02_") as tmp:
            # A. Guided Stage 2 -> strictly 1 card highlighted and dwelling
            app, _ctrl, gui = self._make_app_and_gui(tmp, layout="guided4", qualified_layouts=("reach_horizontal",))
            try:
                gui._guided_row = 0
                gui._guided_stage = 2
                gui._guided_stage2_started_s = time.monotonic()
                _pump(gui)
                c = gui._ask_canvas
                assert c is not None
                self.assertEqual(c.itemcget(gui._guided_row_ui[0], "state"), "hidden")
                gui.set_gaze_state(
                    LiveGazeFrameState(
                        face_detected=True,
                        eyes_open=True,
                        tracking_state="ACTIVE",
                        confidence=0.95,
                        filtered_xy=(0.25, 0.35),
                        visual_xy=(0.25, 0.35),
                        active_target="Water",
                        dwell_progress=0.45,
                    )
                )
                _pump(gui)
                visible_cards = [
                    lbl for lbl, items in gui._cards.items() if c.itemcget(items[2], "state") == "normal"
                ]
                self.assertEqual(visible_cards, ["Water"])

                # B. Direct 4-card mode (reach3) -> strictly 1 active card highlight/progress
                app.set_gaze_qualification(qualified=True, layouts=("reach3", "reach_horizontal"))
                app.select_ask_layout("reach3")
                gui._reset_guided_stage()
                _pump(gui)
                gui.set_gaze_state(
                    LiveGazeFrameState(
                        face_detected=True,
                        eyes_open=True,
                        tracking_state="ACTIVE",
                        confidence=0.95,
                        filtered_xy=(0.75, 0.35),
                        visual_xy=(0.75, 0.35),
                        active_target="Food",
                        dwell_progress=0.60,
                    )
                )
                _pump(gui)
                visible_direct = [
                    lbl for lbl, items in gui._cards.items() if c.itemcget(items[2], "state") == "normal"
                ]
                self.assertEqual(visible_direct, ["Food"])
            finally:
                gui.close()

    def test_03_stage_transition_resets_dwell_and_sticky_focus(self) -> None:
        with tempfile.TemporaryDirectory(prefix="argus_p6_03_") as tmp:
            app, ctrl, gui = self._make_app_and_gui(tmp, layout="guided4", qualified_layouts=("reach_horizontal",))
            try:
                now = time.monotonic()
                targets = (
                    StickyTargetRect("__ROW_TOP__", 0.0, 0.0, 1.0, 0.5),
                    StickyTargetRect("__ROW_BOTTOM__", 0.0, 0.5, 1.0, 1.0),
                )
                app.sticky_focus.update(
                    valid=True,
                    timestamp_s=now,
                    raw_xy=(0.3, 0.25),
                    calibrated_xy=(0.3, 0.25),
                    filtered_xy=(0.3, 0.25),
                    targets=targets,
                )
                ctrl._dwell_target = "__ROW_TOP__"
                ctrl._dwell_elapsed_s = 1.4
                app.patient_ui.dwell_elapsed_s = 1.4

                # Simulate Stage 1 -> Stage 2 trigger path used in _tick()
                gui.set_gaze_state(
                    LiveGazeFrameState(
                        face_detected=True,
                        eyes_open=True,
                        tracking_state="ACTIVE",
                        confidence=0.95,
                        filtered_xy=(0.3, 0.25),
                        visual_xy=(0.3, 0.25),
                        active_target="__ROW_TOP__",
                        dwell_progress=1.0,
                        trigger_label="__ROW_TOP__",
                    )
                )
                gui._tick()
                self.assertEqual(gui._guided_stage, 2)
                self.assertEqual(gui._guided_row, 0)
                self.assertEqual(ctrl._dwell_elapsed_s, 0.0)
                self.assertEqual(app.patient_ui.dwell_elapsed_s, 0.0)
                self.assertIsNone(app.sticky_focus.active_target)

                # Now Stage 2 -> Confirmation resets dwell and sticky focus again
                ctrl._dwell_target = "Water"
                ctrl._dwell_elapsed_s = 1.2
                app.patient_ui.dwell_elapsed_s = 1.2
                gui.begin_confirmation("Water", source="gaze")
                self.assertEqual(gui.confirmation_target, "Water")
                self.assertEqual(ctrl._dwell_elapsed_s, 0.0)
                self.assertEqual(app.patient_ui.dwell_elapsed_s, 0.0)
                self.assertIsNone(app.sticky_focus.active_target)
            finally:
                gui.close()

    def test_04_gaze_release_enforced_before_next_selection(self) -> None:
        with tempfile.TemporaryDirectory(prefix="argus_p6_04_") as tmp:
            app, _ctrl, gui = self._make_app_and_gui(tmp, layout="reach3", qualified_layouts=("reach3", "reach_horizontal"))
            try:
                next_rect = next(r for r in gui._card_bounds_norm if r.label == "Next")
                cx = (next_rect.x1 + next_rect.x2) * 0.5
                cy = (next_rect.y1 + next_rect.y2) * 0.5
                gui.begin_confirmation("Next", source="gaze")
                self.assertEqual(gui.ask_page, 1)

                # Gaze remains inside Next -> targets stay suppressed until genuine release
                _rev, targets_locked, _conf = gui.gaze_input()
                self.assertEqual(targets_locked, ())
                gui.set_gaze_state(
                    LiveGazeFrameState(
                        face_detected=True,
                        eyes_open=True,
                        tracking_state="ACTIVE",
                        confidence=0.95,
                        filtered_xy=(cx, cy),
                        visual_xy=(cx, cy),
                        active_target="Next",
                        dwell_progress=0.9,
                    )
                )
                _rev, targets_still_locked, _conf = gui.gaze_input()
                self.assertEqual(targets_still_locked, ())

                # Move outside Next -> release clears and targets resume
                gui.set_gaze_state(
                    LiveGazeFrameState(
                        face_detected=True,
                        eyes_open=True,
                        tracking_state="ACTIVE",
                        confidence=0.95,
                        filtered_xy=(0.20, 0.25),
                        visual_xy=(0.20, 0.25),
                    )
                )
                _rev, targets_unlocked, _conf = gui.gaze_input()
                self.assertGreater(len(targets_unlocked), 0)
            finally:
                gui.close()

    def test_05_tracking_loss_during_selection_cancels_and_resets(self) -> None:
        with tempfile.TemporaryDirectory(prefix="argus_p6_05_") as tmp:
            app, ctrl, gui = self._make_app_and_gui(tmp, layout="guided4", qualified_layouts=("reach_horizontal",))
            try:
                gui._guided_row = 0
                gui._guided_stage = 2
                gui._guided_stage2_started_s = time.monotonic()
                gui.set_gaze_state(
                    LiveGazeFrameState(
                        face_detected=False,
                        eyes_open=False,
                        tracking_state="TRACKING_LOST",
                    )
                )
                gui._tick()
                self.assertEqual(gui._guided_stage, 1)
                self.assertIsNone(gui._guided_row)

                # Tracking loss during active gaze confirmation cancels confirmation
                gui.begin_confirmation("Water", source="gaze")
                self.assertEqual(gui.confirmation_target, "Water")
                ctrl.reset_dwell()
                gui.set_gaze_state(
                    LiveGazeFrameState(
                        face_detected=False,
                        eyes_open=False,
                        tracking_state="TRACKING_LOST",
                    )
                )
                gui._tick()
                self.assertIsNone(gui.confirmation_target)
            finally:
                gui.close()

    def test_06_rapid_page_navigation_no_caregiver_requests_and_wraparound(self) -> None:
        with tempfile.TemporaryDirectory(prefix="argus_p6_06_") as tmp:
            app, _ctrl, gui = self._make_app_and_gui(tmp, layout="reach3", qualified_layouts=("reach3", "reach_horizontal"))
            try:
                # 1. Rapid sub-250ms repeats must NOT skip multiple pages
                for _ in range(5):
                    gui.begin_confirmation("Next", source="gaze")
                self.assertEqual(gui.ask_page, 1)

                # 2. Spaced clicks advance all 6 pages and wrap around to 0 with zero caregiver requests
                pages_seen = [gui.ask_page]
                for _ in range(6):
                    gui._last_nav_advance_s = time.monotonic() - 0.5
                    gui.begin_confirmation("Next", source="ui_click")
                    pages_seen.append(gui.ask_page)
                self.assertEqual(pages_seen, [1, 2, 3, 4, 5, 0, 1])
                self.assertEqual(len(app.store.filter_requests()), 0)
            finally:
                gui.close()

    def test_07_duplicate_request_prevention(self) -> None:
        with tempfile.TemporaryDirectory(prefix="argus_p6_07_") as tmp:
            app = ArgusUnifiedApp(db_path=Path(tmp) / "dup.db", start_care_server=False, demo_mode=True)
            app.settings.tts_enabled = False
            try:
                app.set_gaze_qualification(qualified=True, layouts=("reach3", "reach_horizontal"))
                self.assertTrue(app.dispatch_ask_card("Water", source="gaze"))
                self.assertFalse(app.dispatch_ask_card("Water", source="gaze"))
                self.assertEqual(len(app.store.filter_requests()), 1)
                self.assertIn("already pending", app.ask_feedback.lower())
            finally:
                app.shutdown()

    def test_08_ask_drive_switching_single_camera_and_safe_disarm(self) -> None:
        with tempfile.TemporaryDirectory(prefix="argus_p6_08_") as tmp:
            app, _ctrl, gui = self._make_app_and_gui(tmp, layout="guided4", qualified_layouts=("reach_horizontal",))
            try:
                gui.select_section("DRIVE")
                gui._toggle_drive_arm()
                self.assertTrue(gui._drive_armed)
                self.assertTrue(app.drive_armed)

                # Switch back to ASK -> disarms Drive and resets motor output to STOP
                gui.select_section("ASK")
                self.assertFalse(gui._drive_armed)
                self.assertFalse(app.drive_armed)
                self.assertEqual(app.drive_command.value, "STOP")
                self.assertEqual(app.simulator.snapshot().active_command.value, "STOP")
                self.assertEqual(app.motor_driver.current_command.value, "STOP")
                self.assertTrue(len(app.motor_driver.history) > 0)
                self.assertEqual(app.motor_driver.history[-1].command.value, "STOP")
            finally:
                gui.close()

    def test_09_settings_persistence_and_no_model_reinit(self) -> None:
        with tempfile.TemporaryDirectory(prefix="argus_p6_09_") as tmp:
            tmp_p = Path(tmp)
            app, ctrl, gui = self._make_app_and_gui(tmp, layout="reach3", qualified_layouts=("reach3", "reach_horizontal"))
            try:
                for dwell in (1.0, 1.5, 2.5):
                    app.set_dwell_and_timeout(dwell_seconds=dwell)
                app.set_filter_profile("Balanced")
                app.settings.language = "hi"
                app.settings.theme = "dark"
                app.select_ask_layout("guided4")
                app.save_settings()
                self.assertEqual(ctrl.face_init_count, 0)
                self.assertEqual(ctrl.gaze_init_count, 0)
            finally:
                gui.close()

            reloaded = ArgusUnifiedApp(
                db_path=tmp_p / "argus.db",
                settings_path=tmp_p / "settings.json",
                start_care_server=False,
                demo_mode=True,
            )
            try:
                self.assertAlmostEqual(reloaded.settings.dwell_seconds, 2.5, places=3)
                self.assertEqual(reloaded.settings.filter_profile, "Balanced")
                self.assertEqual(reloaded.settings.language, "hi")
                self.assertEqual(reloaded.settings.theme, "dark")
                self.assertEqual(reloaded.settings.requested_layout, "guided4")
            finally:
                reloaded.shutdown()

    def test_10_iot_acknowledgement_synchronization(self) -> None:
        with tempfile.TemporaryDirectory(prefix="argus_p6_10_") as tmp:
            app, _ctrl, gui = self._make_app_and_gui(
                tmp,
                layout="reach3",
                qualified_layouts=("reach3", "reach_horizontal"),
                start_care_server=True,
            )
            try:
                assert app.care_server is not None
                port = app.care_server.port
                headers = {"Authorization": f"Bearer {app.care_view.access_token}"}
                gui.begin_confirmation("Help", source="gaze")
                gui.confirm_pending(source="gaze")
                reqs = app.store.filter_requests()
                self.assertEqual(len(reqs), 1)
                req_id = reqs[0]["request_id"]

                status, state_body = _http_json(port, "GET", "/api/state", headers=headers)
                self.assertEqual(status, 200)
                self.assertEqual(state_body["requests"][0]["request_id"], req_id)
                sess_id = state_body["session"]["id"]

                ack_status, _ack_body = _http_json(
                    port,
                    "POST",
                    f"/api/requests/{req_id}/ack",
                    body={"session_id": sess_id, "acknowledged_by": "p6_caregiver"},
                    headers=headers,
                )
                self.assertEqual(ack_status, 200)
                feedback, _resume = app.poll_care_updates()
                self.assertIn("acknowledged", feedback.lower())
                self.assertEqual(app.store.filter_requests()[0]["status"], "ACKNOWLEDGED")
            finally:
                gui.close()

    def test_11_clean_camera_release_on_shutdown(self) -> None:
        from src.camera.devices import CameraDevice
        stub_dev = CameraDevice(0, "/dev/video0", "Stub Cam", None, "usb0", "CAPTURE")
        cap = _DummyCapture()
        with patch("src.camera.opencv_camera.choose_camera", return_value=stub_dev), patch("cv2.VideoCapture", return_value=cap):
            cam = OpenCVCamera(camera_index=0, width=640, height=480, target_fps=30)
            self.assertTrue(cam.open())
            cam.release()
            self.assertTrue(cap.released)
            self.assertFalse(cam.is_opened())

        with tempfile.TemporaryDirectory(prefix="argus_p6_11_") as tmp:
            rc = run_argus_unified.main(
                [
                    "--final-integration",
                    "--db-path",
                    str(Path(tmp) / "rel.db"),
                    "--no-camera",
                    "--headless",
                    "--smoke",
                ]
            )
            self.assertEqual(rc, 0)

    def test_12_safe_motor_stop_on_fist_multihand_loss_and_estop(self) -> None:
        class _TwoHandResult:
            hand_landmarks = [
                [type("Lm", (), {"x": 0.3, "y": 0.5, "z": 0.0})() for _ in range(21)],
                [type("Lm", (), {"x": 0.7, "y": 0.5, "z": 0.0})() for _ in range(21)],
            ]
            handedness = []

        eng = HandGestureEngine()
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        with tempfile.TemporaryDirectory(prefix="argus_p6_12_") as tmp:
            app = ArgusUnifiedApp(db_path=Path(tmp) / "safe.db", start_care_server=False, demo_mode=True)
            try:
                app.set_drive_armed(True)
                self.assertEqual(app.drive_command.value, "STOP")

                # 1. Ambiguous two-hand input -> rejected & STOP
                with patch.object(eng._landmarker, "detect_for_video", return_value=_TwoHandResult()):
                    pred_two = eng.process_frame(frame, timestamp_ms=1000)
                self.assertEqual(pred_two.command_intent, "STOP")
                self.assertEqual(pred_two.rejected_reason, "multi_hand_ambiguity")
                cmd_two = app.step_drive_hand(pred_two)
                self.assertEqual(cmd_two.value, "STOP")
                self.assertEqual(app.simulator.snapshot().active_command.value, "STOP")

                # 2. Closed fist -> latches EMERGENCY STOP, physical motor remains STOP
                fist_pred = HandGesturePrediction(
                    valid=True,
                    hand_detected=True,
                    raw_label="closed_fist",
                    stable_label="closed_fist",
                    command_intent="STOP",
                    emergency_stop=True,
                    confidence=0.95,
                    margin=0.9,
                    handedness="Right",
                    handedness_score=0.99,
                    geometric_label="closed_fist",
                    landmark_ms=1.0,
                    infer_ms=1.0,
                )
                cmd_fist = app.step_drive_hand(fist_pred)
                self.assertTrue(app.estop_latched)
                self.assertFalse(app.drive_armed)
                self.assertEqual(cmd_fist.value, "STOP")
                self.assertEqual(app.simulator.snapshot().active_command.value, "STOP")
                self.assertEqual(app.motor_driver.current_command.value, "STOP")

                # 3. Tracking loss keeps simulation & physical motor locked at STOP
                lost_pred = HandGesturePrediction(
                    valid=False,
                    hand_detected=False,
                    raw_label="no_hand",
                    stable_label="no_hand",
                    command_intent="STOP",
                    emergency_stop=False,
                    confidence=0.0,
                    margin=0.0,
                    handedness="UNKNOWN",
                    handedness_score=0.0,
                    geometric_label="no_hand",
                    landmark_ms=1.0,
                    infer_ms=0.0,
                    rejected_reason="tracking_lost",
                )
                cmd_lost = app.step_drive_hand(lost_pred)
                self.assertEqual(cmd_lost.value, "STOP")
                self.assertEqual(app.simulator.snapshot().active_command.value, "STOP")
                self.assertEqual(app.motor_driver.current_command.value, "STOP")
            finally:
                app.shutdown()


if __name__ == "__main__":
    unittest.main()
