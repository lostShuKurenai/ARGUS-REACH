"""Numerical-only fixtures for the P27 comparison protocol."""

import unittest

import numpy as np

from src.iot.reach_calibration import REACH_HORIZONTAL_VALIDATION_TARGETS, reach_layout_approvals
from scripts.run_live_gaze_comparison import Observation, Visit, evaluate_candidate, feature_summary, fit_candidates


def sample_visits(*, rounds, missing=None, wrong=None):
    visits = []
    for lap in range(rounds):
        for target in range(4):
            observations = []
            actual = target ^ 3 if target == wrong else target
            for frame in range(6):
                x = (actual % 2 - .5) * .25
                y = (actual // 2 - .5) * .21
                jitter = .0003 * (frame + lap)
                vector = np.array([x + jitter, y - jitter, .5 + x, .5 + y, 0., 0., 0.])
                features = {key: vector for key in ("v1", "v4", "geometry")}
                if (lap, target) == missing:
                    features.pop("v1")
                observations.append(Observation(1.05 + .08 * frame, True, features, "accepted", .29, 23., 25., .90))
            visits.append(Visit(target, tuple(observations)))
    return visits


class LiveGazeComparisonTests(unittest.TestCase):
    def test_validation_uses_frozen_selection_and_counts_missing_slots(self):
        fit = sample_visits(rounds=3)
        ranked, unavailable = fit_candidates(fit)
        self.assertFalse(unavailable)
        self.assertEqual(len(ranked), 5)
        self.assertEqual(ranked[0][2][0]["cv_worst_visit_fold"], 1.0)
        v1 = next(item[1] for item in ranked if item[0] == "v1")
        report = evaluate_candidate("v1", v1, sample_visits(rounds=2, missing=(0, 3)))
        self.assertEqual(report["samples"], 48)
        self.assertEqual(report["rejected"], 6)
        self.assertEqual(report["accepted_coverage"], .875)
        self.assertEqual(report["failed_visits"], ["BOTTOM_RIGHT"])
        self.assertEqual(report["incorrect_accepted"], 0)
        self.assertFalse(report["approved"])

        bad = evaluate_candidate("v1", v1, sample_visits(rounds=2, wrong=3))
        self.assertEqual(bad["confusion_matrix"][3][0], 12)
        self.assertEqual(bad["incorrect_accepted"], 12)
        self.assertEqual(bad["horizontal_accuracy_before_joint_rejection"], .75)
        self.assertEqual(bad["vertical_accuracy_before_joint_rejection"], .75)
        self.assertFalse(bad["approved"])

    def test_fit_comparison_penalizes_unavailable_observations(self):
        fit = sample_visits(rounds=3, missing=(0, 3))
        ranked, unavailable = fit_candidates(fit)
        self.assertFalse(unavailable)
        self.assertNotEqual(ranked[0][0], "v1")
        v1 = next(item for item in ranked if item[0] == "v1")
        self.assertEqual(v1[2][0]["cv_worst_visit_fold"], 0.0)
        result = feature_summary(fit)["BOTTOM_RIGHT"]
        self.assertEqual(result["sample_slots"], 18)
        self.assertEqual(result["backends"]["v1"]["available"], 12)
        self.assertEqual(result["quality"]["left_eye_span_px_q25_q50_q75"], [23., 23., 23.])

    def test_horizontal_fallback_requires_independent_resume_hit(self):
        class Exact:
            def predict(self, features):
                return features

        coords = np.repeat(np.array([t[1:] for t in REACH_HORIZONTAL_VALIDATION_TARGETS]), 6, axis=0)
        kwargs = dict(horizontal=True, continuous=False, horizontal_wizard=True)
        self.assertTrue(reach_layout_approvals(Exact(), coords, coords, **kwargs)["reach_horizontal_approved"])
        misses_resume = coords.copy()
        misses_resume[-6:, 0] = .75
        self.assertFalse(reach_layout_approvals(Exact(), misses_resume, coords, **kwargs)["reach_horizontal_approved"])
