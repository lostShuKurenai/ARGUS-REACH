"""Cursor rendering, independent hit testing, and truthful camera status."""

from contextlib import ExitStack
import sys
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from scripts import run_eye_diagnostic
from src.camera.base import CameraFrame, CameraStatus
from src.camera.devices import camera_capture_indicator
from src.camera.display import DisplayViewportTransform
from src.eye.mediapipe_face_landmarker import FaceLandmarkResult
from src.iot.patient_ui import (
    PATIENT_CURSOR_EXTENT_PX,
    PatientCommunicationController,
    render_patient_communication_screen,
)


class P28InteractionBoundaryTests(unittest.TestCase):
    def test_cursor_stroke_fits_grid_and_confirmation_in_resized_windows(self):
        for layout, window in (("reach3", (1920, 1080)), ("reach_horizontal", (750, 560))):
            with self.subTest(layout=layout):
                ui = PatientCommunicationController(layout_mode=layout)
                transform = DisplayViewportTransform(1200, 900, *window)
                for pending in (False, True):
                    if pending:
                        ui.trigger_button("Food")
                    bounds, = ui.interaction_regions()
                    left, top, right, bottom = transform.norm_rect_to_canvas_px(*bounds)
                    with patch("src.iot.patient_ui.cv2.circle") as circle:
                        render_patient_communication_screen(
                            ui, cursor_xy=(-0.1, 1.1), raw_cursor_xy=(float("nan"), 1.1),
                            tracking_state="OUTSIDE_SCREEN", viewport_transform=transform,
                            width=1200, height=900,
                        )
                    center = next(call.args[1] for call in circle.call_args_list if call.args[2] == 19)
                    self.assertEqual(center, (left + PATIENT_CURSOR_EXTENT_PX, bottom - PATIENT_CURSOR_EXTENT_PX))
                    self.assertLessEqual(center[0] + PATIENT_CURSOR_EXTENT_PX, right)
                    self.assertGreaterEqual(center[1] - PATIENT_CURSOR_EXTENT_PX, top)

    def test_separate_controls_leave_the_header_outside_the_grid(self):
        ui = PatientCommunicationController(layout_mode="reach3")
        ui.reach_page = 2
        ui.set_layout_mode("reach3")
        grid, controls = ui.interaction_regions()
        self.assertLess(controls[3], grid[1])
        filtered = (0.28, 0.42)
        mapped = (0.28, 0.16)
        self.assertEqual(ui.gaze_hit_test_position(filtered, mapped), mapped)

    def test_off_layout_prediction_cannot_keep_a_filtered_edge_tile_dwelling(self):
        ui = PatientCommunicationController(layout_mode="reach3", simulate_gaze_selection=True)
        left, top, _, _ = ui.interaction_regions()[0]
        inside = (left + 0.10, top + 0.01)
        outside = (inside[0], top - 0.01)
        for _ in range(9):
            ui.step_cursor(inside, tracking_state="ACTIVE", dt_s=0.10)
        self.assertGreater(ui.dwell_elapsed_s, 0)
        point = ui.gaze_hit_test_position(inside, outside)
        self.assertEqual(point, outside)
        for _ in range(20):
            ui.step_cursor(point, tracking_state="ACTIVE", dt_s=0.10)
        self.assertEqual(ui.dwell_elapsed_s, 0)
        self.assertIsNone(ui.pending_confirmation)

    def test_saturation_nonfinite_and_stale_gaze_never_accrue_dwell(self):
        ui = PatientCommunicationController(layout_mode="reach_horizontal", simulate_gaze_selection=True)
        inside = (0.25, 0.5)
        for invalid in ((0.0, 0.5), (0.25, 1.0), (float("nan"), 0.5), (float("inf"), 0.5)):
            self.assertIsNone(ui.gaze_hit_test_position(inside, invalid))
        for tick in range(20):
            now = 10.0 + tick * 0.1
            ui.step_gaze_observation(inside, tracking_state="ACTIVE", capture_s=now - 0.25,
                                     now_s=now, confidence=0.90)
        self.assertEqual(ui.dwell_elapsed_s, 0)
        self.assertIsNone(ui.pending_confirmation)

    def test_camera_indicator_distinguishes_capture_from_staleness_or_failure(self):
        frame = CameraFrame(np.zeros((2, 2, 3)), 2, 2, 10.0)
        failed = CameraFrame(None, 0, 0, 10.1, status=CameraStatus.READ_FAILED)
        self.assertEqual(camera_capture_indicator(frame, enabled=True, opened=True, now_s=10.1), "CAMERA ACTIVE")
        self.assertEqual(camera_capture_indicator(frame, enabled=True, opened=True, now_s=10.3), "CAMERA WAITING")
        self.assertEqual(camera_capture_indicator(failed, enabled=True, opened=True, now_s=10.1), "CAMERA OFFLINE")
        self.assertEqual(camera_capture_indicator(frame, enabled=True, opened=True, now_s=10.1,
                                                  last_invalid_s=10.1), "CAMERA OFFLINE")
        self.assertEqual(camera_capture_indicator(frame, enabled=False, opened=False, now_s=10.1), "CAMERA DISABLED")

    def test_eye_lab_reports_capture_even_when_face_tracking_is_lost(self):
        image = np.zeros((80, 100, 3), dtype=np.uint8)
        reads = iter((CameraStatus.OK, CameraStatus.READ_FAILED))

        def read():
            status = next(reads)
            return CameraFrame(image if status == CameraStatus.OK else None, 100, 80,
                               time.monotonic(), status=status)

        camera = SimpleNamespace(open=lambda: True, read=read, release=lambda: None)
        face = SimpleNamespace(is_initialized=True, close=lambda: None, process_frame=lambda frame:
                               FaceLandmarkResult(False, False, None, int(frame.timestamp_s * 1000), 0.0))
        argv = ["eye-lab", "--simulate-gaze-selection", "--max-frames", "2"]
        with ExitStack() as stack:
            stack.enter_context(patch.object(sys, "argv", argv))
            stack.enter_context(patch.object(run_eye_diagnostic, "create_resizable_window", return_value=(1200, 900)))
            stack.enter_context(patch.object(run_eye_diagnostic, "query_active_window_size", return_value=(1200, 900)))
            for method in ("imshow", "destroyAllWindows"):
                stack.enter_context(patch.object(run_eye_diagnostic.cv2, method))
            stack.enter_context(patch.object(run_eye_diagnostic.cv2, "waitKey", return_value=-1))
            render = stack.enter_context(patch.object(run_eye_diagnostic, "render_patient_communication_screen"))
            result = run_eye_diagnostic.run_eye_diagnostic(run_eye_diagnostic.parse_args(), camera=camera, face_landmarker=face)
        self.assertEqual(result, 0)
        self.assertEqual([call.kwargs["camera_indicator"] for call in render.call_args_list],
                         ["CAMERA ACTIVE", "CAMERA OFFLINE"])
        self.assertTrue(all(call.kwargs["cursor_xy"] is None for call in render.call_args_list))


if __name__ == "__main__":
    unittest.main()
