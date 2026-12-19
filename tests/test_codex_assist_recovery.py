"""Synthetic timestamped observations through the Assist application and Care handlers."""

from contextlib import ExitStack, redirect_stdout
from io import BytesIO, StringIO
import json
import os
import resource
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from scripts import run_argus as app
from src.camera import CameraFrame, CameraStatus, OpenCVCamera
from src.camera.devices import CameraDevice
from src.eye.features import EyeGeometryFeatures
from src.eye.mediapipe_face_landmarker import FaceLandmarkResult
from src.gaze.discrete_four_target import REACH3_TILE_CENTERS
from src.iot.dashboard import CaregiverDashboardServer
from src.iot.patient_ui import PatientCommunicationController
from src.iot.protocol import LocalIoTStateStore
from src.runtime.app_state import CentralApplicationController


def care_api(store, path, data=None):
    handler = object.__new__(CaregiverDashboardServer(store=store)._build_handler())
    body = json.dumps(data).encode() if data is not None else b""
    method = "POST" if data is not None else "GET"
    request = f"{method} {path} HTTP/1.0\r\nContent-Length: {len(body)}\r\n\r\n".encode()
    handler.rfile = BytesIO(request + body)
    handler.wfile = BytesIO()
    handler.close_connection = True
    handler.handle_one_request()
    headers, content = handler.wfile.getvalue().split(b"\r\n\r\n", 1)
    return int(headers.split(b" ")[1]), json.loads(content)


class AssistRecoveryTests(unittest.TestCase):
    def test_quick_recovery_confirmation_and_care_ack_in_application_loop(self):
        self._run_wizard(horizontal=False)

    def test_enter_applies_horizontal_and_food_reaches_care(self):
        self._run_wizard(horizontal=True)

    def test_full_16_point_wizard_and_food_confirmation(self):
        self._run_wizard(horizontal=False, full=True)

    def test_p28_endurance_and_context_invalidation_in_application_loop(self):
        self._run_wizard(horizontal=False, full=True, endurance=int(os.environ.get("ARGUS_P28_ENDURANCE_LOOPS", "10")))

    def _run_wizard(self, *, horizontal, full=False, endurance=0):
        with TemporaryDirectory() as tmp, ExitStack() as patches, redirect_stdout(StringIO()) as log:
            folder = Path(tmp)
            clock = SimpleNamespace(t=time.monotonic() + 1.0, seq=0, target=REACH3_TILE_CENTERS[0])
            image = np.full((100, 120, 3), 110, np.uint8)
            backend = app.CalibrationRegistry(root_dir=folder / "cal")

            observation = SimpleNamespace(stale_once=False, blink=False, gap_once=False, missing_once=False,
                                          window=(10, 20, 1200, 900), missing_rects=0)
            def capture():
                clock.t += 0.08
                clock.seq += 1
                if observation.gap_once:
                    observation.gap_once = False
                    clock.t += 300
                if observation.missing_once:
                    observation.missing_once = False
                    return CameraFrame(None, 0, 0, clock.t, clock.seq, CameraStatus.UNAVAILABLE)
                stale = observation.stale_once
                observation.stale_once = False
                return CameraFrame(image, 120, 100, clock.t - (.26 if stale else 0), clock.seq)

            def get_rect(_):
                if observation.missing_rects:
                    observation.missing_rects -= 1
                    return None
                return observation.window

            class Face:
                is_initialized = True

                def process_frame(self, frame):
                    x, y = clock.target
                    jitter = 0.00025 * (clock.seq % 3)
                    ear = .11 if observation.blink else .29
                    metrics = EyeGeometryFeatures(
                        True, ear, ear, ear, .5 + (x - .5) * .8 + jitter,
                        .5 + (y - .5) * .8 - jitter, 0., 0., False, .90,
                    )
                    return FaceLandmarkResult(True, True, metrics, int(frame.timestamp_s * 1000), 0.)

                def close(self):
                    pass

            live = SimpleNamespace(ui=None, overlay=None, summary=None)
            store = LocalIoTStateStore(db_path=folder / "care.db", session_mode="demo")
            camera = SimpleNamespace(open=lambda: True, release=lambda: None)
            if endurance:
                camera.device = CameraDevice(2, "/dev/video2", "C930e", "/dev/v4l/by-id/test-c930e", "usb-a", "CAPTURE")
                camera.actual_width, camera.actual_height, camera.reported_fourcc = 120, 100, "MJPG"
                camera.requested_width, camera.requested_height = 120, 100
                camera.requested_fps, camera.reported_fps, camera.measured_fps = 30., 30., 30.
                camera.connected = True
            acked = set()
            did_interrupt = False
            no_input_frames = 0
            started_cpu = time.process_time()
            first_ack_rss = None
            slot = SimpleNamespace(start=lambda: None, stop=lambda: None, take_latest=capture)
            sequences = {"stage": "start", "count": 0}
            fit_targets = set()

            def render(ctrl, *args, **kwargs):
                live.ui = ctrl.patient_ui
                live.overlay = kwargs["calib_overlay_prompt"]
                live.summary = kwargs["calib_wizard_summary"]
                live.input = (kwargs["cursor_xy"], kwargs["tracking_state"], ctrl.patient_ui._last_gaze_capture_s)
                self.assertEqual(kwargs["input_mode"], "GAZE")
                return image

            def key(_delay):
                nonlocal did_interrupt, no_input_frames, first_ack_rss
                stage = sequences["stage"]
                if stage == "start":
                    sequences["stage"] = "horizontal" if horizontal else "full" if full else "initial"
                    return ord("h" if horizontal else "c" if full else "4")
                if live.overlay:
                    target = live.overlay["target_xy"]
                    if live.overlay["label"].startswith("FIT:"):
                        fit_targets.add(target)
                    if stage == "initial" and "VAL: BOTTOM_LEFT" in live.overlay["label"]:
                        target = REACH3_TILE_CENTERS[0]
                    clock.target = target
                if stage == "initial" and live.summary:
                    self.assertFalse(live.ui.allow_gaze_selection)
                    self.assertIn("BOTTOM_LEFT", live.summary["weak_regions"])
                    sequences["stage"] = "recovery"
                    return ord("t")
                if stage == "horizontal" and live.summary:
                    self.assertEqual(live.ui.layout_mode, "reach3")
                    self.assertFalse(live.ui.allow_gaze_selection)
                    self.assertEqual(live.summary["recommended_layout"], "reach_horizontal")
                    sequences["stage"] = "food"
                    clock.target = (.25, .5)
                    return 13
                if stage == "full" and live.summary:
                    self.assertEqual(len(fit_targets), 16)
                    self.assertEqual(live.summary["recommended_layout"], "reach3", log.getvalue())
                    sequences["stage"] = "food"
                    clock.target = REACH3_TILE_CENTERS[0]
                    return 13
                if stage == "recovery" and live.summary:
                    self.assertTrue(live.ui.allow_gaze_selection, log.getvalue())
                    sequences["stage"] = "food"
                    clock.target = REACH3_TILE_CENTERS[0]
                    return 13
                if stage == "food" and live.ui.pending_confirmation:
                    self.assertEqual(live.ui.layout_mode, "reach_horizontal" if horizontal else "reach3")
                    self.assertEqual(live.ui.pending_confirmation, "Food")
                    if endurance and not did_interrupt:
                        observation.stale_once = True
                        sequences["stage"] = "stale"
                        did_interrupt = True
                    else:
                        sequences["stage"] = "hold"
                        sequences["count"] = 0
                if stage == "stale":
                    self.assertIsNone(live.ui.pending_confirmation)
                    self.assertTrue(live.ui.allow_gaze_selection)
                    self.assertEqual(store.snapshot()["requests"], [])
                    observation.missing_once = True
                    observation.missing_rects = 12
                    observation.gap_once = True
                    sequences["stage"] = "recover_observation"
                if stage == "recover_observation":
                    no_input_frames += 1
                    self.assertTrue(live.ui.allow_gaze_selection)
                    if no_input_frames == 4:
                        observation.blink = True
                    if no_input_frames == 6:
                        observation.blink = False
                    if no_input_frames == 9:
                        sequences["stage"] = "food"
                if stage == "hold":
                    sequences["count"] += 1
                    self.assertEqual(len(store.snapshot()["requests"]), len(acked))
                    if sequences["count"] == 25:
                        # The new Confirm location requires a different fixation.
                        clock.target = (.75, .5) if horizontal else REACH3_TILE_CENTERS[2]
                        sequences["stage"] = "confirm"
                if stage == "confirm" and len(store.snapshot()["requests"]) > len(acked):
                    code, state = care_api(store, "/api/state")
                    self.assertEqual(code, 200)
                    self.assertEqual(len(state["requests"]), len(acked) + 1)
                    request = state["requests"][0]
                    self.assertEqual(request["request_type"], "Food")
                    code, ack = care_api(store, f"/api/requests/{request['request_id']}/ack", {"acknowledged_by": "test"})
                    self.assertEqual(code, 200)
                    self.assertEqual(ack["request"]["status"], "ACKNOWLEDGED")
                    self.assertEqual(care_api(store, "/api/state")[1]["telemetry"]["actual_motor_command"], "STOP")
                    self.assertNotIn(request["request_id"], acked)
                    acked.add(request["request_id"])
                    if first_ack_rss is None:
                        first_ack_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                    if endurance and len(acked) < endurance:
                        sequences["stage"] = "food"
                        clock.target = REACH3_TILE_CENTERS[0]
                        return -1
                    if endurance:
                        sequences["stage"] = "switch1"
                        return ord("u")
                    sequences["stage"] = "done"
                    return 27
                if stage == "switch1":
                    self.assertFalse(live.ui.allow_gaze_selection)
                    sequences["stage"] = "switch2"
                    return ord("u")
                if stage == "switch2":
                    self.assertFalse(live.ui.allow_gaze_selection)
                    sequences["stage"] = "switch3"
                    return ord("u")
                if stage == "switch3":
                    self.assertTrue(live.ui.allow_gaze_selection)
                    self.assertEqual(live.ui.reach_page, 0)
                    # Move the window without changing its dimensions.
                    observation.window = (40, 20, 1200, 900)
                    sequences.update(stage="resize", count=0)
                if stage == "resize":
                    sequences["count"] += 1
                    if sequences["count"] >= 20:
                        self.assertFalse(live.ui.allow_gaze_selection)
                        self.assertIn("window moved or resized", live.ui.gaze_blocked_reason)
                        self.assertEqual(len(store.snapshot()["requests"]), endurance)
                        sequences["stage"] = "done"
                        return 27
                return -1

            replacements = {
                "time": SimpleNamespace(monotonic=lambda: clock.t, perf_counter=time.perf_counter),
                "LatestFrameSlot": lambda _: slot,
                "CalibrationRegistry": lambda **_: backend,
                "LocalIoTStateStore": lambda **_: store,
                "create_resizable_window": lambda _title, w, h: (w, h),
                "query_active_window_size": lambda _title, w, h: (w, h),
                "query_active_window_rect": get_rect,
                "render_unified_argus_frame": render,
            }
            for name, replacement in replacements.items():
                patches.enter_context(patch.object(app, name, replacement))
            for name in ("setMouseCallback", "imshow", "destroyAllWindows"):
                patches.enter_context(patch.object(app.cv2, name))
            patches.enter_context(patch.object(app.cv2, "waitKeyEx", side_effect=key))
            patches.enter_context(patch.object(CaregiverDashboardServer, "start"))
            argv = ["run_argus", "--sync-gaze", "--gaze-backend", "geometric", "--layout", "reach3",
                    "--communication-only", "--max-frames", str(1250 + endurance * 90), "--session-mode", "demo"]
            if endurance:
                argv += ["--gaze-trace", str(folder / "trace.json")]
            with patch("sys.argv", argv):
                result = app.run_argus(app.parse_args(), camera=camera, face_landmarker=Face())
            self.assertEqual(result, 0, log.getvalue())
            self.assertEqual(sequences["stage"], "done",
                             (live.input, live.ui.selection_state, live.ui.hovered_label, live.ui.gaze_blocked_reason,
                              live.ui.gaze_confidence, live.ui.dwell_elapsed_s, live.ui.layout_mode, log.getvalue()))
            self.assertEqual(len(list((folder / "cal").rglob("*.json"))), 1)
            if endurance:
                self.assertEqual(len(acked), endurance)
                trace = json.loads((folder / "trace.json").read_text())
                self.assertLessEqual(len(trace["recent_transitions"]), 24)
                self.assertTrue(any("window moved" in (item["approval_reason"] or "")
                                    for item in trace["recent_transitions"]))
                print(f"P28 endurance {endurance} requests, {clock.seq} frames, "
                      f"CPU {time.process_time() - started_cpu:.3f} s, "
                      f"process peak RSS delta after first acknowledgement "
                      f"{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - first_ack_rss} KiB",
                      file=sys.stderr)

    def test_repeat_blink_ambiguity_and_disconnect_through_controller(self):
        store = LocalIoTStateStore(session_mode="demo")
        ui = PatientCommunicationController(iot_store=store, layout_mode="reach3", dwell_seconds=1.0)
        ui.set_gaze_selection_allowed(True)
        ctrl = CentralApplicationController(patient_ui=ui, communication_only=True)
        start = 10.0
        xy = REACH3_TILE_CENTERS[0]

        def tick(now, capture=None, state="ACTIVE", point=xy, connected=True):
            frame = CameraFrame(np.ones((2, 2, 3)), 2, 2, now) if connected else None
            ctrl.step(frame=frame, cursor_xy=point, tracking_state=state, now_s=now,
                      use_timestamped_gaze=True, gaze_capture_s=capture)

        tick(start, start)
        self.assertEqual(ui.hovered_label, "Food")
        for index in range(1, 31):
            tick(start + index * .006, start)
        self.assertEqual(ui.dwell_elapsed_s, 0)
        tick(10.08, 10.08)  # Out-of-order wall times are clamped by the controller.
        tick(10.20, 10.20)
        before_blink = ui.dwell_elapsed_s
        tick(10.28, 10.28, "BLINK_HOLD")
        tick(10.36, 10.36)
        self.assertEqual(ui.dwell_elapsed_s, before_blink)
        tick(10.44, 10.44, "UNACCEPTED", point=xy)
        self.assertEqual(ui.dwell_elapsed_s, 0)
        self.assertIsNone(ui.hovered_label)
        for index in range(20):
            now = 10.52 + index * .08
            tick(now, now)
        self.assertEqual(ui.pending_confirmation, "Food")
        tick(12.12, state="TRACKING_LOST", connected=False)
        self.assertIsNone(ui.pending_confirmation)
        for index in range(10):
            now = 12.20 + index * .08
            tick(now, now)
        self.assertEqual(ui.hovered_label, "Food")
        self.assertEqual(store.snapshot()["requests"], [])

    def test_timestamped_navigation_cancel_and_pause_controls(self):
        store = LocalIoTStateStore(session_mode="demo")
        ui = PatientCommunicationController(iot_store=store, layout_mode="reach3", dwell_seconds=1.0)
        ui.set_gaze_selection_allowed(True)
        ui.reach_resume_approved = True
        controller = CentralApplicationController(patient_ui=ui, communication_only=True)
        top_left, top_right, bottom_left, bottom_right = REACH3_TILE_CENTERS
        capture = time.monotonic()
        image = np.zeros((2, 2, 3), np.uint8)

        def look(point, count=24):
            nonlocal capture
            for _ in range(count):
                capture += .08
                frame = CameraFrame(image, 2, 2, capture)
                controller.step(frame=frame, cursor_xy=point, tracking_state="ACTIVE",
                                now_s=capture, gaze_capture_s=capture, use_timestamped_gaze=True)

        look(bottom_right)
        self.assertEqual(ui.reach_page, 1)
        look(bottom_right)
        self.assertEqual(ui.reach_page, 1)
        look(bottom_left, 8)
        look(bottom_right)
        self.assertEqual(ui.reach_page, 2)
        look(bottom_left, 8)
        look(bottom_right)
        self.assertEqual(ui.reach_page, 0)

        look(top_left)
        self.assertEqual(ui.pending_confirmation, "Food")
        look(bottom_right, 23)
        self.assertIsNone(ui.pending_confirmation)
        self.assertEqual(store.snapshot()["requests"], [])

        ui.open_reach_controls()
        look(top_right)
        self.assertTrue(ui.selection_paused)
        look(top_left)
        self.assertFalse(ui.selection_paused)
        self.assertIsNone(ui.pending_confirmation)
        self.assertEqual(store.snapshot()["requests"], [])

        ui.open_reach_controls()
        before = ui.tracking_reset_seq
        look(top_left)
        self.assertGreater(ui.tracking_reset_seq, before)
        self.assertIsNone(ui.pending_confirmation)

    def test_capture_reconnect_keeps_logitech_identity_and_frame_order(self):
        stable = "/dev/v4l/by-id/usb-Logitech_C930e-video-index0"
        first = CameraDevice(2, "/dev/video2", "C930e", stable, "usb-a", "CAPTURE")
        reconnected = CameraDevice(4, "/dev/video4", "C930e", stable, "usb-a", "CAPTURE")
        image = np.zeros((2, 2, 3), np.uint8)
        captures = []

        def device_capture():
            results = iter([(True, image), (False, None), (False, None), (False, None)])
            capture = SimpleNamespace(isOpened=lambda: True, read=lambda: next(results),
                                      set=lambda *_: True, get=lambda *_: 0, release=lambda: None)
            captures.append(capture)
            return capture

        clock = SimpleNamespace(now=100.0)
        camera = OpenCVCamera(preferred_name_hint="C930e")
        with (
            patch("src.camera.opencv_camera.time", SimpleNamespace(monotonic=lambda: clock.now)),
            patch("src.camera.opencv_camera.choose_camera", side_effect=[first, reconnected]) as choose,
            patch.object(camera, "_create_capture", side_effect=device_capture),
        ):
            self.assertTrue(camera.open())
            self.assertEqual(camera.read().frame_id, 1)
            for _ in range(3):
                self.assertFalse(camera.read().is_valid)
            self.assertFalse(camera.connected)
            self.assertFalse(camera.read().is_valid)
            clock.now += 1.1
            frame = camera.read()
            self.assertTrue(frame.is_valid)
            self.assertEqual(frame.frame_id, 2)
            self.assertEqual(frame.timestamp_s, clock.now)
            self.assertEqual(camera.device.identity, stable)
            choose.assert_called_with(None, stable)
            self.assertEqual(len(captures), 2)
            camera.release()
