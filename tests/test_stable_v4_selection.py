"""Device-free checks for the repaired gaze confirmation path."""

import unittest
from unittest.mock import patch

import numpy as np

from src.gaze.screen_calibration import (
    evaluate_four_quadrant_reliability,
    evaluate_horizontal_only_reliability,
    evaluate_screen_calibrator,
)
from src.iot.patient_ui import PatientCommunicationController
from src.iot.protocol import LocalIoTStateStore


class StableV4SelectionTests(unittest.TestCase):
    def setUp(self):
        self.store = LocalIoTStateStore()
        self.ui = PatientCommunicationController(layout_mode="reach3", iot_store=self.store)
        self.ui.set_gaze_selection_allowed(True)
        self.now = 10.0

    def center(self, label):
        button = next(button for button in self.ui.buttons if button.label == label)
        return (button.x1 + button.x2) / 2, (button.y1 + button.y2) / 2

    def hold(self, point, frames=34, *, state="ACTIVE", confidence=0.90):
        for _ in range(frames):
            self.now += 0.05
            self.ui.step_gaze_observation(
                point, tracking_state=state, capture_s=self.now, now_s=self.now, confidence=confidence,
            )

    def requests(self):
        return self.store.snapshot()["requests"]

    def test_two_separate_dwells_send_once_and_show_acknowledgement(self):
        original = self.center("Food")
        self.hold(original, frames=30)
        self.assertGreater(self.ui.dwell_elapsed_s, 1.4)
        self.assertIsNone(self.ui.pending_confirmation)
        self.hold(original, frames=2)
        confirm = self.center("CONFIRM: Food")
        self.assertEqual(self.ui.pending_confirmation, "Food")
        self.hold(original, frames=40)
        self.ui.trigger_button("Food")  # Enter must not shortcut a gaze-started request.
        self.assertEqual(self.requests(), [])
        self.hold(confirm, frames=12)  # Release, settle, and begin a new dwell.
        self.assertGreater(self.ui.dwell_elapsed_s, 0.0)
        self.assertEqual(self.requests(), [])
        self.hold(confirm, frames=30)
        request_id = self.ui.active_request_id
        self.assertIsNotNone(request_id)
        self.store.acknowledge_request(request_id, acknowledged_by="test")
        self.ui.poll_caregiver_feedback(self.now)
        self.assertEqual(self.ui.active_request_status, "ACKNOWLEDGED")
        self.hold(confirm, frames=120)
        self.assertEqual([request["request_id"] for request in self.requests()], [request_id])

    def test_cancel_target_and_departure_during_confirmation_dwell(self):
        original = self.center("Food")
        self.hold(original)
        self.hold(self.center("Cancel"), frames=42)
        self.assertIsNone(self.ui.pending_confirmation)
        self.assertEqual(self.requests(), [])
        self.hold((0.50, 0.18), frames=20)
        self.hold(original)
        self.hold(self.center("CONFIRM: Food"), frames=15)
        self.hold((0.50, 0.18), frames=1)
        self.assertIsNone(self.ui.pending_confirmation)
        self.assertEqual(self.ui.dwell_elapsed_s, 0.0)
        self.assertEqual(self.requests(), [])

    def test_loss_and_timeout_cancel_pending(self):
        original = self.center("Food")
        self.hold(original)
        self.hold(None, frames=1, state="TRACKING_LOST")
        self.assertIsNone(self.ui.pending_confirmation)
        self.hold(original, frames=48)
        self.assertEqual(self.ui.pending_confirmation, "Food")
        self.hold(original, frames=170)
        self.assertIsNone(self.ui.pending_confirmation)
        self.hold(original, frames=80)
        self.assertIsNone(self.ui.pending_confirmation)
        self.assertEqual(self.requests(), [])

    def test_repeated_capture_cannot_finish_dwell_and_stale_input_resets_it(self):
        original = self.center("Food")
        self.hold(original, frames=20)
        elapsed = self.ui.dwell_elapsed_s
        self.ui.step_gaze_observation(
            original, tracking_state="ACTIVE", capture_s=self.now, now_s=self.now + 0.1, confidence=0.90,
        )
        self.assertEqual(self.ui.dwell_elapsed_s, elapsed)
        self.ui.step_gaze_observation(
            original, tracking_state="ACTIVE", capture_s=self.now, now_s=self.now + 0.25, confidence=0.90,
        )
        self.assertEqual(self.ui.dwell_elapsed_s, 0.0)
        self.assertIsNone(self.ui.pending_confirmation)

    def test_losing_calibration_revokes_an_already_open_confirmation(self):
        self.hold(self.center("Food"))
        confirm = self.center("CONFIRM: Food")
        self.ui.set_gaze_selection_allowed(False, "DIAGNOSTIC_ONLY")
        self.hold(confirm, frames=50)
        self.assertIsNone(self.ui.pending_confirmation)
        self.assertEqual(self.requests(), [])

    def test_unvalidated_horizontal_simulation_uses_two_dwells_without_dispatch(self):
        self.ui = PatientCommunicationController(
            layout_mode="reach_horizontal", iot_store=self.store, dashboard_url="http://invalid",
            simulate_gaze_selection=True,
        )
        original = self.center("Food")
        with patch("src.iot.patient_ui.urlopen", side_effect=AssertionError("Unexpected dispatch")):
            self.hold(original)
            self.assertEqual(self.ui.pending_confirmation, "Food")
            self.hold(original)
            self.assertEqual(self.ui.communication_history, [])
            self.hold(self.center("CONFIRM: Food"), frames=42)
            self.ui.poll_caregiver_feedback(self.now)
        self.assertFalse(self.ui.allow_gaze_selection)
        self.assertEqual(self.ui.active_request_status, "SIMULATED")
        self.assertIn("No request sent", self.ui.caregiver_feedback)
        self.assertEqual(len(self.ui.communication_history), 1)
        self.assertEqual(self.requests(), [])

    def test_vertical_error_and_failed_horizontal_hits_preserve_rejection(self):
        class ScreenPrediction:
            def predict(self, features):
                return features

        expected = np.array([[0.42, 0.25], [0.58, 0.25], [0.42, 0.75], [0.58, 0.75]])
        rejected = expected + np.array([[0.0883, 0.2712], [-0.0883, 0.2712],
                                        [0.0883, -0.2712], [-0.0883, -0.2712]])
        mapper = ScreenPrediction()
        metrics = evaluate_screen_calibrator("linear_ridge", mapper, rejected, expected)
        self.assertEqual(metrics.vertical_rmse_norm, 0.2712)
        self.assertEqual(metrics.recommended_mode, "LARGE_TARGET_FALLBACK")
        self.assertFalse(evaluate_four_quadrant_reliability(mapper, rejected, expected)[1])
        self.assertFalse(evaluate_horizontal_only_reliability(mapper, rejected, expected)[2])
        good_x = rejected.copy()
        good_x[:, 0] = expected[:, 0]
        self.assertTrue(evaluate_horizontal_only_reliability(mapper, good_x, expected)[2])


if __name__ == "__main__":
    unittest.main()
