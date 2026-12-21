"""Targeted regression tests for Direct Four-Card Accuracy Recovery (P2-P6)."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.camera.devices import CameraDevice, choose_camera
from src.camera.opencv_camera import OpenCVCamera
from src.gaze.calibration_guard import grouped_visit_cv_select
from src.gaze.calibration_registry import CalibrationRegistry
from src.gaze.screen_calibration import (
    IndependentXYRidgeCalibrator,
    compute_four_card_diagnostics,
    evaluate_four_quadrant_reliability,
)
from src.runtime.four_card_validator import (
    FourCardInteractiveValidator,
    FourCardVisitRecord,
    QUADRANT_CENTERS,
    analyze_four_card_records,
    build_balanced_quadrant_schedule,
)
from src.runtime.live_gaze_controller import LiveGazeController
from src.runtime.sticky_focus import StickyTargetRect
from src.runtime.unified_app import ArgusUnifiedApp


class _StubGazeEng:
    active_backend = "gazenet_v4_onnx"
    checkpoint_sha256 = "eecfe2c013307396c207144ad39848b7dade97eeda7d762dc99c1e30cda27ae0"

    def initialize(self) -> bool:
        return True


def _c930e_realistic_7d(seed: int = 21):
    """Synthesize C930e-like 7D features matching observed feature variances & posture shifts."""
    rng = np.random.default_rng(seed)
    c_pts = {
        "C": (0.50, 0.50),
        "TL": (0.25, 0.25),
        "TR": (0.75, 0.25),
        "BL": (0.25, 0.75),
        "BR": (0.75, 0.75),
    }

    def sample(seq, n, roll_shift: float = 0.0, pitch_noise: float = 0.025):
        xs, ys, vs = [], [], []
        for vid, code in enumerate(seq):
            tx, ty = c_pts[code]
            for _ in range(n):
                dx, dy = tx - 0.5, ty - 0.5
                v4_yaw = dx * 0.65 + rng.normal(0.0, 0.03)
                v4_pitch = -0.22 - dy * 0.22 + rng.normal(0.0, pitch_noise)
                iris_x = 0.49 - dx * 0.16 + rng.normal(0.0, 0.01)
                iris_y = 0.47 + dy * 0.085 + rng.normal(0.0, 0.008)
                hy = 0.024 + rng.normal(0.0, 0.006)
                hp = 0.030 + dy * 0.11 + rng.normal(0.0, 0.012)
                hr = -0.027 + roll_shift + rng.normal(0.0, 0.011)
                # Slight nonlinear eyelid curvature inside discrete targets
                if dy > 0:
                    iris_y += 0.010
                xs.append([v4_yaw, v4_pitch, iris_x, iris_y, hy, hp, hr])
                ys.append([tx, ty])
                vs.append(vid)
        return np.asarray(xs, np.float32), np.asarray(ys, np.float32), np.asarray(vs)

    fit_seq = ["C", "TL", "BR", "TR", "BL", "C", "BR", "TL", "BL", "TR"]
    val_seq = ["TL", "BR", "TR", "BL", "TR", "BL", "TL", "BR"]
    X_fit, Y_fit, V_fit = sample(fit_seq, 8, roll_shift=0.0, pitch_noise=0.022)
    X_val, Y_val, _ = sample(val_seq, 8, roll_shift=0.018, pitch_noise=0.028)
    X_neu, _, _ = sample(["C", "C"], 8, roll_shift=0.005)
    return X_fit, Y_fit, V_fit, X_val, Y_val, X_neu


class TestDirectFourCardAccuracyRecovery(unittest.TestCase):
    def test_internal_camera_ab_option_vs_default_c930e(self) -> None:
        internal = CameraDevice(0, "/dev/video0", "HP TrueVision HD Camera", "/dev/v4l/by-id/hp0", "usb0", "CAPTURE", "04f2", "b6f1")
        c930e = CameraDevice(2, "/dev/video2", "Logitech Webcam C930e", "/dev/v4l/by-id/c930e0", "usb2", "CAPTURE", "046d", "0843")
        with patch("src.camera.devices.enumerate_cameras", return_value=[internal, c930e]):
            self.assertEqual(choose_camera(None, None, prefer_external=True), c930e)
            self.assertEqual(choose_camera(None, None, prefer_external=False), internal)

        cam_ab = OpenCVCamera(camera_index=None, prefer_external=False)
        self.assertFalse(cam_ab.prefer_external)

    def test_four_target_calibration_disables_quadratic_bowl_and_clears_90pct(self) -> None:
        X_fit, Y_fit, V_fit, X_val, Y_val, X_neu = _c930e_realistic_7d(seed=21)
        ind_linear = IndependentXYRidgeCalibrator().fit(X_fit, Y_fit)
        self.assertFalse(ind_linear.poly_x)
        self.assertFalse(ind_linear.poly_y)

        best_name, best_cal, scores = grouped_visit_cv_select(X_fit, Y_fit, V_fit)
        self.assertIn(best_name, ("vertical_compensated_ridge", "linear_ridge", "independent_xy_ridge"))
        self.assertNotIn("ridge_regression", scores)
        self.assertNotIn("robust_regression", scores)

        diag = compute_four_card_diagnostics(best_cal, X_val, Y_val, neutral_features=X_neu)
        _mode, ok, q_acc = evaluate_four_quadrant_reliability(best_cal, X_val, Y_val)
        self.assertTrue(ok, f"best_name={best_name} failed quadrant reliability: acc={q_acc}")
        self.assertGreaterEqual(q_acc, 0.90)
        self.assertGreaterEqual(diag["vertical_accuracy"], 0.90)
        self.assertGreaterEqual(diag["horizontal_accuracy"], 0.90)
        self.assertLessEqual(diag["neutral_false_activation"], 0.15)

    def test_weak_region_recalibration_and_strict_horizontal_gate(self) -> None:
        with tempfile.TemporaryDirectory(prefix="argus_weak_") as tmp:
            app = ArgusUnifiedApp(db_path=Path(tmp) / "w.db", settings_path=Path(tmp) / "ui.json", start_care_server=False)
            try:
                ctrl = LiveGazeController(app, camera_signature="sig_w", screen_geometry="1280x840")
                ctrl.registry = CalibrationRegistry(Path(tmp) / "reg")
                ctrl.gaze_eng = _StubGazeEng()  # type: ignore[assignment]

                # Four-target centers match ASK 2x2 cards cleanly
                ctrl.start_calibration("four_target")
                ys = {round(y, 2) for _, _x, y in ctrl._fit_targets}
                self.assertEqual(ys, {0.25, 0.50, 0.75})

                # Weak-region targeted refinement includes weak corner + full quadrant coverage
                ctrl.cal_state.result_weak_regions = ("BOTTOM_LEFT",)
                ctrl.start_calibration("weak_regions")
                labels = [t[0] for t in ctrl._fit_targets]
                self.assertTrue(any(lbl.startswith("TR_BL") for lbl in labels))
                self.assertIn("TOP_LEFT", labels)
                self.assertIn("BOTTOM_RIGHT", labels)

                # Horizontal-only data never unlocks reach3
                rng = np.random.default_rng(9)
                Xh = np.zeros((24, 7), np.float32)
                Yh = np.zeros((24, 2), np.float32)
                for i, tx in enumerate((0.15, 0.50, 0.85)):
                    s, e = i * 8, (i + 1) * 8
                    Xh[s:e, 0] = (tx - 0.5) * 0.6 + rng.normal(0.0, 0.01, size=8)
                    Yh[s:e, 0], Yh[s:e, 1] = tx, 0.50
                Xv = np.zeros((16, 7), np.float32)
                Yv = np.zeros((16, 2), np.float32)
                for i, tx in enumerate((0.25, 0.75)):
                    s, e = i * 8, (i + 1) * 8
                    Xv[s:e, 0] = (tx - 0.5) * 0.6 + rng.normal(0.0, 0.01, size=8)
                    Yv[s:e, 0], Yv[s:e, 1] = tx, 0.50
                ctrl.start_calibration("horizontal")
                ctrl._fit_feats, ctrl._fit_xy = list(Xh), [(float(x), float(y)) for x, y in Yh]
                ctrl._fit_visits = [i // 8 for i in range(24)]
                ctrl._val_feats, ctrl._val_xy = list(Xv), [(float(x), float(y)) for x, y in Yv]
                ctrl._finalize_calibration()
                self.assertNotIn("reach3", app.settings.qualified_layouts)
                self.assertEqual(app.effective_ask_layout()[0], "reach_horizontal")
                app.settings.guided_four_card_enabled = True
                self.assertEqual(app.effective_ask_layout()[0], "guided4")
            finally:
                app.shutdown()

    def test_four_card_interactive_validator_40_visits_non_dispatching_and_diagnosis(self) -> None:
        sched = build_balanced_quadrant_schedule(10, seed=2026)
        self.assertEqual(len(sched), 40)
        for q in ("TL", "TR", "BL", "BR"):
            self.assertEqual(sched.count(q), 10)
        self.assertTrue(all(sched[i] != sched[i - 1] for i in range(1, len(sched))))

        with tempfile.TemporaryDirectory(prefix="argus_val4_") as tmp:
            app = ArgusUnifiedApp(db_path=Path(tmp) / "v4.db", settings_path=Path(tmp) / "ui.json", start_care_server=False)
            try:
                ctrl = LiveGazeController(app, camera_signature="sig_v4", screen_geometry="1280x840")
                ctrl.gaze_eng = _StubGazeEng()  # type: ignore[assignment]
                X_fit, Y_fit, V_fit, _, _, _ = _c930e_realistic_7d(seed=7)
                _, cal, _ = grouped_visit_cv_select(X_fit, Y_fit, V_fit)
                ctrl.calibrator = cal
                self.assertTrue(ctrl.start_4card_validation(visits_per_quadrant=10))
                self.assertFalse(app.hardware_bridge.telemetry.connected)

                t_s = 100.0
                for _visit_i in range(40):
                    q = ctrl.val4.target_quadrant
                    gx, gy = QUADRANT_CENTERS[q]
                    # Step once outside settle + dwell cleanly without dispatching Care requests
                    ctrl.val4._settle_until_s = t_s
                    ctrl.val4._wait_release_from = None
                    reset_req, rep = ctrl.val4.step(
                        now_s=t_s + 1.4,
                        calibrated_xy=(gx, gy),
                        filtered_xy=(gx, gy),
                        active_target=q,
                        trigger_label=q,
                    )
                    self.assertTrue(reset_req)
                    t_s += 2.0
                self.assertFalse(ctrl.val4.active)
                assert ctrl.val4.report is not None
                self.assertEqual(ctrl.val4.report.total_visits, 40)
                self.assertEqual(ctrl.val4.report.overall_accuracy, 1.0)
                self.assertTrue(ctrl.val4.report.passed)
                self.assertGreater(ctrl.val4.report.vertical_separation, 0.35)
                self.assertGreater(ctrl.val4.report.horizontal_separation, 0.35)
                self.assertEqual(app.store.filter_requests(), [])  # strictly non-dispatching
            finally:
                app.shutdown()

        # Verify weak-quadrant failure diagnosis identifies vertical collapse
        bad_records = [
            FourCardVisitRecord(0, "TL", "BL", False, False, 1.5, (0.25, 0.65), (0.25, 0.65)),
            FourCardVisitRecord(1, "TR", "TR", True, False, 1.3, (0.75, 0.30), (0.75, 0.30)),
            FourCardVisitRecord(2, "BL", "BL", True, False, 1.4, (0.25, 0.72), (0.25, 0.72)),
            FourCardVisitRecord(3, "BR", "BR", True, False, 1.3, (0.75, 0.75), (0.75, 0.75)),
        ]
        rep_bad = analyze_four_card_records(bad_records, 1)
        self.assertFalse(rep_bad.passed)
        self.assertEqual(rep_bad.weakest_quadrant, "TL")
        self.assertIn("confused with BL", rep_bad.diagnosis)

    def test_defaults_and_three_clean_restarts_preserve_direct_four_cards_and_isolation(self) -> None:
        real_cfg = REPO_ROOT / "configs" / "desktop_ui_settings.json"
        before_cfg = real_cfg.read_text(encoding="utf-8")
        reg_before = sorted(p.name for p in (REPO_ROOT / "models" / "gaze" / "registry" / "p001").glob("*.json"))

        X_fit, Y_fit, V_fit, X_val, Y_val, _ = _c930e_realistic_7d(seed=21)
        with tempfile.TemporaryDirectory(prefix="argus_restart3_") as tmp:
            t_path = Path(tmp)
            cfg_p = t_path / "ui.json"
            reg_p = t_path / "reg"
            db_p = t_path / "care.db"
            cfg_p.write_text(before_cfg, encoding="utf-8")

            # Initial qualification + calibration persistence
            app0 = ArgusUnifiedApp(db_path=db_p, settings_path=cfg_p, start_care_server=False)
            ctrl0 = LiveGazeController(app0, camera_signature="640x480_MJPG_c930e", screen_geometry="1280x840")
            ctrl0.registry = CalibrationRegistry(reg_p)
            ctrl0.gaze_eng = _StubGazeEng()  # type: ignore[assignment]
            ctrl0.start_calibration("four_target")
            ctrl0._fit_feats, ctrl0._fit_xy, ctrl0._fit_visits = list(X_fit), [(float(x), float(y)) for x, y in Y_fit], list(V_fit)
            ctrl0._val_feats, ctrl0._val_xy = list(X_val), [(float(x), float(y)) for x, y in Y_val]
            ctrl0._finalize_calibration()
            self.assertEqual(ctrl0.cal_state.result_state, "QUALIFIED")
            app0.save_settings()
            app0.shutdown()

            # 3 clean restart cycles verify persistence of reach3, Responsive, Dwell=2.5, HorizontalOnly=False
            for _cycle in range(3):
                app_r = ArgusUnifiedApp(db_path=db_p, settings_path=cfg_p, start_care_server=False)
                ctrl_r = LiveGazeController(app_r, camera_signature="640x480_MJPG_c930e", screen_geometry="1280x840")
                ctrl_r.registry = CalibrationRegistry(reg_p)
                ctrl_r.gaze_eng = _StubGazeEng()  # type: ignore[assignment]
                self.assertTrue(ctrl_r.load_compatible_calibration())
                eff, kind, _ = app_r.effective_ask_layout()
                self.assertEqual(app_r.settings.requested_layout, "reach3")
                self.assertEqual(eff, "reach3")
                self.assertEqual(kind, "LIVE_FOUR_CARD")
                self.assertEqual(app_r.settings.filter_profile, "Responsive")
                self.assertAlmostEqual(app_r.settings.dwell_seconds, 2.5, places=2)
                self.assertFalse(app_r.gaze_boundary.config.horizontal_only)
                app_r.shutdown()

        # Verify real repo config & registry untouched
        self.assertEqual(real_cfg.read_text(encoding="utf-8"), before_cfg)
        reg_after = sorted(p.name for p in (REPO_ROOT / "models" / "gaze" / "registry" / "p001").glob("*.json"))
        self.assertEqual(reg_before, reg_after)


if __name__ == "__main__":
    unittest.main()
