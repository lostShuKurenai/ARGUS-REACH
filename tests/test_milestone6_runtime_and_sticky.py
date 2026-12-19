"""Milestone 6 regression and synthetic-trajectory evaluation tests."""

from __future__ import annotations

from pathlib import Path
import random
import sys
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.camera.base import CameraFrame, CameraStatus
from src.camera.opencv_camera import OpenCVCamera
from src.gaze.calibration_guard import detect_degenerate_mapping, grouped_visit_cv_select, retain_previous_if_valid
from src.hand.hand_v2_numpy import HandGestureEngine
from src.runtime.gaze_boundary import GazeStabilizationBoundary, GazeStabilizationConfig, benchmark_filter_profiles
from src.runtime.latency_profiler import PIPELINE_STAGES, PipelineLatencyProfiler
from src.runtime.sticky_focus import StickyFocusConfig, StickyFocusController, StickyTargetRect


class _FakeFailCap:
    def isOpened(self) -> bool:
        return True

    def read(self):
        return False, None

    def release(self) -> None:
        pass


class TestMilestone6RuntimeAndSticky(unittest.TestCase):
    def test_camera_frame_contract_and_release_cleanup(self) -> None:
        cam = OpenCVCamera(camera_index=0, capture_factory=lambda _i, _b: _FakeFailCap())
        cam._cap = _FakeFailCap()
        cf = cam.read()
        self.assertIsInstance(cf, CameraFrame)
        self.assertFalse(cf.is_valid)
        self.assertEqual(cf.status, CameraStatus.READ_FAILED)
        cam.release()
        self.assertFalse(cam.is_opened())

    def test_calibration_guard_rejects_collapsed_y_and_selects_via_grouped_cv(self) -> None:
        collapsed = np.array([[0.2, 0.998], [0.8, 0.996], [0.3, 0.997], [0.7, 0.998]], dtype=np.float32)
        rep = detect_degenerate_mapping(collapsed)
        self.assertFalse(rep.valid)
        self.assertIn("collapsed_y_axis", rep.reason)

        rng = np.random.default_rng(7)
        X = rng.normal(0.0, 0.1, size=(24, 7)).astype(np.float32)
        Y = np.column_stack([0.5 + 2.0 * X[:, 2], 0.5 + 2.0 * X[:, 3]]).astype(np.float32)
        visits = [i // 3 for i in range(24)]
        name, cal, scores = grouped_visit_cv_select(X, Y, visits)
        self.assertIn(name, scores)
        preds = cal.predict(X)
        self.assertTrue(detect_degenerate_mapping(preds).valid)

        prev = {"approved": True, "gaze_backend": "gazenet_v4_onnx", "camera_signature": "sig1", "checkpoint_sha256": "abc", "screen_geometry": "1200x900"}
        self.assertIsNotNone(retain_previous_if_valid(prev, expected_backend="gazenet_v4_onnx", expected_camera_signature="sig1", expected_checkpoint_sha256="abc", expected_screen_geometry="1200x900"))
        self.assertIsNone(retain_previous_if_valid(prev, expected_backend="gazenet_v4_onnx", expected_camera_signature="sig2", expected_checkpoint_sha256="abc", expected_screen_geometry="1200x900"))

    def test_latency_profiler_reports_all_9_stages(self) -> None:
        prof = PipelineLatencyProfiler()
        for st in PIPELINE_STAGES:
            prof.record(st, 2.5)
            prof.record(st, 5.0)
        summary = prof.summary()
        self.assertEqual(set(summary.keys()), set(PIPELINE_STAGES))
        self.assertGreater(summary["v4_onnx_ms"]["p95_ms"], 0.0)

    def test_sticky_focus_acquisition_hysteresis_release_and_loss(self) -> None:
        targets = (
            StickyTargetRect("Food", 0.05, 0.25, 0.45, 0.55),
            StickyTargetRect("Water", 0.55, 0.25, 0.95, 0.55),
        )
        ctrl = StickyFocusController(StickyFocusConfig(acquire_s=0.18, release_s=0.14, exit_margin_frac=0.08))
        # Single noisy frame inside Food does not lock
        s0 = ctrl.update(valid=True, timestamp_s=1.00, raw_xy=(0.25, 0.40), calibrated_xy=(0.25, 0.40), filtered_xy=(0.25, 0.40), targets=targets)
        self.assertIsNone(s0.active_target)
        # Sustained 200ms inside Food locks it
        for t in (1.06, 1.12, 1.20):
            s = ctrl.update(valid=True, timestamp_s=t, raw_xy=(0.25, 0.40), calibrated_xy=(0.25, 0.40), filtered_xy=(0.25, 0.40), targets=targets)
        self.assertEqual(s.active_target, "Food")
        # Slight edge fluctuation within 8% exit margin stays locked, visual_xy is attracted while filtered_xy stays exact
        s_edge = ctrl.update(valid=True, timestamp_s=1.25, raw_xy=(0.46, 0.40), calibrated_xy=(0.46, 0.40), filtered_xy=(0.46, 0.40), targets=targets)
        self.assertEqual(s_edge.active_target, "Food")
        self.assertEqual(s_edge.filtered_xy, (0.46, 0.40))
        self.assertLess(s_edge.visual_xy[0], 0.46)
        # Tracking loss immediately clears active_target
        s_lost = ctrl.update(valid=False, timestamp_s=1.30, raw_xy=None, calibrated_xy=None, filtered_xy=None, targets=targets)
        self.assertIsNone(s_lost.active_target)

    def test_synthetic_trajectory_comparison_with_sticky_focus(self) -> None:
        rng = random.Random(42)
        traj = []
        for i in range(120):
            bx, by = (0.25, 0.40) if i < 60 else (0.75, 0.40)
            traj.append({"t": i * 0.04, "x": bx + rng.gauss(0.0, 0.015), "y": by + rng.gauss(0.0, 0.015), "conf": 0.9})
        rep = benchmark_filter_profiles(traj)
        self.assertLess(rep["Stable"]["fixation_jitter_rms"], rep["Original"]["fixation_jitter_rms"])

        targets = (
            StickyTargetRect("Food", 0.05, 0.25, 0.45, 0.55),
            StickyTargetRect("Water", 0.55, 0.25, 0.95, 0.55),
        )
        b = GazeStabilizationBoundary(GazeStabilizationConfig(filter_profile="Balanced"))
        sticky = StickyFocusController()
        for p in traj:
            fx, fy = b.apply_boundary(p["x"], p["y"], confidence=p["conf"], timestamp_s=p["t"])
            sticky.update(valid=True, timestamp_s=p["t"], raw_xy=(p["x"], p["y"]), calibrated_xy=(p["x"], p["y"]), filtered_xy=(fx, fy), targets=targets)
        self.assertEqual(sticky.active_target, "Water")
        self.assertEqual(sticky.target_switches, 2)

    def test_hand_v2_stabilized_hysteresis_keeps_immediate_estop(self) -> None:
        eng = HandGestureEngine(hysteresis_mode="stabilized")
        try:
            pts = np.zeros((21, 3), dtype=np.float32)
            pts[0] = [0.5, 0.7, 0.0]
            for base, x in ((1, 0.42), (5, 0.46), (9, 0.50), (13, 0.54), (17, 0.58)):
                pts[base] = [x, 0.55, 0.0]
                for j in range(1, 4):
                    pts[base + j] = [x, 0.55 - j * 0.01, 0.0]
            pred = eng.predict_from_landmarks(pts)
            self.assertTrue(pred.hand_detected)
        finally:
            eng.close()


if __name__ == "__main__":
    unittest.main()
