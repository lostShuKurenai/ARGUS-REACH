"""Interruption recovery and paired synchronous/async observation regressions."""

from collections import deque
from pathlib import Path
from queue import Empty, Queue
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
import unittest

import numpy as np

from src.camera import CameraFrame, CameraStatus, OpenCVCamera
from src.runtime.async_gaze import AsyncGazeInferenceWorker, observe_gaze
from src.runtime.gaze_diagnostics import GazeTransitions, screen_geometry_label, window_changed


class GazeRuntimeTests(unittest.TestCase):
    def test_worker_recovers_from_exception_and_discards_pre_disconnect_observation(self):
        class Face:
            def process_frame(self, frame):
                if frame.frame_id == 2:
                    raise RuntimeError("transient inference error")
                return SimpleNamespace(eye_geometry=None)

        eye = SimpleNamespace(state="open")
        blink = SimpleNamespace(update_from_face_result=lambda *_: eye, reset_ongoing_closure=lambda: None)
        model = SimpleNamespace(predict=lambda *_, **__: SimpleNamespace(
            valid=True, gaze_rad=(.1, .2), yaw_rad=.1, pitch_rad=.2, backend_used="geometric",
        ))
        frames = Queue()

        def take():
            try:
                return frames.get_nowait()
            except Empty:
                return None

        def wait_until(condition):
            deadline = time.monotonic() + 1
            while time.monotonic() < deadline:
                if condition():
                    return
                time.sleep(.002)
            self.fail("Gaze worker did not reach the expected state")

        worker = AsyncGazeInferenceWorker(SimpleNamespace(take_latest=take), Face(), model, blink)
        worker.start()
        self.addCleanup(worker.stop)
        image = np.ones((2, 2, 3), np.uint8)
        first = CameraFrame(image, 2, 2, time.monotonic(), 1)
        sync = observe_gaze(first, Face(), model, blink)
        frames.put(first)
        wait_until(lambda: worker.processed_count == 1)
        async_observation = worker.get_latest()
        np.testing.assert_array_equal(sync.feat_vec, async_observation.feat_vec)
        self.assertEqual(sync.timestamp_s, async_observation.timestamp_s)

        frames.put(CameraFrame(image, 2, 2, time.monotonic(), 2))
        wait_until(lambda: worker.health == "inference_error:RuntimeError")
        self.assertIsNone(worker.get_latest())

        frames.put(CameraFrame(image, 2, 2, time.monotonic(), 3))
        wait_until(lambda: worker.processed_count == 2)
        self.assertEqual(worker.health, "running")
        self.assertEqual(worker.get_latest().frame.frame_id, 3)

        frames.put(CameraFrame(None, 0, 0, time.monotonic(), 3, CameraStatus.UNAVAILABLE))
        wait_until(lambda: worker.get_latest() is None)
        frames.put(CameraFrame(image, 2, 2, time.monotonic(), 4))
        wait_until(lambda: worker.processed_count == 3)
        self.assertEqual(worker.get_latest().frame.frame_id, 4)
        worker.stop()
        self.assertEqual(worker.health, "stopped")

    def test_fps_read_during_camera_reconnect(self):
        class ReconnectingTimes(deque):
            def __len__(self):
                size = super().__len__()
                self.clear()
                return size

        camera = OpenCVCamera()
        camera._timestamps = ReconnectingTimes([1.0, 1.03, 1.06])
        self.assertAlmostEqual(camera.measured_fps, 100 / 3)
        camera._timestamps.clear()
        self.assertEqual(camera.measured_fps, 0.0)

    def test_missing_window_reading_is_not_a_move(self):
        self.assertFalse(window_changed((0, 0, 1200, 900), None))
        self.assertFalse(window_changed((0, 0, 1200, 900), (2, 1, 1199, 899)))
        self.assertTrue(window_changed((0, 0, 1200, 900), (40, 0, 1200, 900)))
        self.assertNotEqual(screen_geometry_label((1200, 900), (-40, 0, 1200, 900)),
                            screen_geometry_label((1200, 900), (40, 0, 1200, 900)))

    def test_capture_first_loss_after_functional_focus_and_bound_history(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "trace.json"
            trace = GazeTransitions(path)
            event = {"monotonic_s": 1., "approved": True, "tracking": "ACTIVE", "hovered": "Food",
                     "profile": "p001", "layout": "reach3", "approval_reason": None, "selection": "DWELLING",
                     "release_lock": None, "mouse": False, "worker": "running"}
            trace.observe(event)
            trace.observe(dict(event, monotonic_s=2., hovered=None, tracking="BLINK_HOLD"))
            self.assertIsNone(trace.first_failure)
            fault = dict(event, monotonic_s=3., hovered=None, tracking="TRACKING_LOST",
                         worker="inference_error:RuntimeError")
            trace.observe(fault)
            trace.observe(dict(fault, monotonic_s=3.7))
            self.assertEqual(trace.first_failure["event"]["worker"], fault["worker"])
            for index in range(40):
                trace.observe(dict(event, monotonic_s=4. + index, selection=str(index)))
            self.assertEqual(len(trace.history), 24)
            trace.save()
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)
