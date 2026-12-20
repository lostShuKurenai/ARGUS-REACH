"""P12 comprehensive tests for vertical calibration, 4-card / guided-4 modes, Settings audit & lifecycle."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.camera.base import CameraFrame, CameraStatus
from src.control import WheelchairCommand
from src.eye.base import EyeState
from src.gaze.calibration_guard import grouped_visit_cv_select
from src.gaze.calibration_registry import CalibrationRegistry
from src.gaze.screen_calibration import (
    HORIZONTAL_FIT_TARGETS,
    HORIZONTAL_VAL_TARGETS,
    LinearRidgeScreenCalibrator,
    RobustHuberScreenCalibrator,
    VerticalCompensatedRidgeCalibrator,
    compute_four_card_diagnostics,
    evaluate_four_quadrant_reliability,
)
from src.gaze.v4_release import V4_PREPROCESSING
from src.hand.hand_v2_numpy import HandGestureEngine, HandGesturePrediction
from src.runtime.live_gaze_controller import LiveGazeController, LiveGazeFrameState
from src.runtime.unified_app import ArgusUnifiedApp
from src.ui.desktop_app import ArgusDesktopApp


class _FakeGazeEng:
    active_backend = "gazenet_v4_onnx"
    checkpoint_sha256 = "testckpt_p12_v4"


def _make_realistic_7d_dataset(seed: int = 2026) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build FIT/VAL 7D datasets mirroring real webcam SNR (strong X, moderate Y, pose drift)."""
    rng = np.random.default_rng(seed)

    def _sample(targets: list[tuple[float, float]], samples_per_visit: int, *, drift_shift: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        feats, xy, visits = [], [], []
        for v_id, (tx, ty) in enumerate(targets):
            vx_drift = float(rng.normal(drift_shift, 0.035))
            vr_drift = float(rng.normal(-drift_shift, 0.030))
            for _ in range(samples_per_visit):
                v4_yaw = (tx - 0.5) * 0.52 + float(rng.normal(0, 0.015))
                v4_pitch = -(ty - 0.5) * 0.24 - 0.04 * (ty > 0.5) + float(rng.normal(0, 0.014))
                iris_x = 0.50 - (tx - 0.5) * 0.14 + float(rng.normal(0, 0.008))
                iris_y = 0.44 + (ty - 0.5) * 0.10 + float(rng.normal(0, 0.008))
                head_yaw = vx_drift + float(rng.normal(0, 0.006))
                head_pitch = -0.10 - (ty - 0.5) * 0.06 + float(rng.normal(0, 0.008))
                head_roll = vr_drift + float(rng.normal(0, 0.005))
                feats.append([v4_yaw, v4_pitch, iris_x, iris_y, head_yaw, head_pitch, head_roll])
                xy.append((tx, ty))
                visits.append(v_id)
        return (
            np.asarray(feats, dtype=np.float32),
            np.asarray(xy, dtype=np.float32),
            np.asarray(visits, dtype=np.int32),
        )

    fit_pts = [
        (0.50, 0.50), (0.25, 0.28), (0.75, 0.28), (0.25, 0.72), (0.75, 0.72),
        (0.50, 0.50), (0.75, 0.72), (0.25, 0.28), (0.75, 0.28), (0.25, 0.72),
    ]
    val_pts = [
        (0.25, 0.28), (0.75, 0.72), (0.75, 0.28), (0.25, 0.72),
        (0.75, 0.28), (0.25, 0.72), (0.25, 0.28), (0.75, 0.72),
    ]
    X_fit, Y_fit, V_fit = _sample(fit_pts, 8, drift_shift=0.0)
    X_val, Y_val, _ = _sample(val_pts, 8, drift_shift=0.06)
    X_neu, _, _ = _sample([(0.50, 0.50)] * 2, 8, drift_shift=0.02)
    return X_fit, Y_fit, V_fit, X_val, Y_val, X_neu


class VerticalCalibrationAndLayoutGateTests(unittest.TestCase):
    def test_vertical_compensated_ridge_beats_overfit_poly_and_clears_90pct_quadrant(self) -> None:
        X_fit, Y_fit, V_fit, X_val, Y_val, X_neu = _make_realistic_7d_dataset()
        poly_base = RobustHuberScreenCalibrator(alpha=0.35).fit(X_fit, Y_fit)
        vert_cal = VerticalCompensatedRidgeCalibrator().fit(X_fit, Y_fit, groups=V_fit)

        d_poly = compute_four_card_diagnostics(poly_base, X_val, Y_val, neutral_features=X_neu)
        d_vert = compute_four_card_diagnostics(vert_cal, X_val, Y_val, neutral_features=X_neu)
        rmse_poly = float(np.sqrt(np.mean(np.sum((poly_base.predict(X_val) - Y_val) ** 2, axis=1))))
        rmse_vert = float(np.sqrt(np.mean(np.sum((vert_cal.predict(X_val) - Y_val) ** 2, axis=1))))

        self.assertGreaterEqual(d_vert["horizontal_accuracy"], 0.90)
        self.assertGreaterEqual(d_vert["vertical_accuracy"], 0.90)
        self.assertGreaterEqual(d_vert["quadrant_balanced_accuracy"], 0.90)
        self.assertLessEqual(d_vert["neutral_false_activation"], 0.05)
        self.assertLess(rmse_vert, rmse_poly)
        self.assertGreaterEqual(d_vert["quadrant_balanced_accuracy"], d_poly["quadrant_balanced_accuracy"])

        best_name, best_cal, _ = grouped_visit_cv_select(X_fit, Y_fit, V_fit)
        self.assertIn(best_name, ("vertical_compensated_ridge", "linear_ridge", "independent_xy_ridge"))
        mode, ok, acc = evaluate_four_quadrant_reliability(best_cal, X_val, Y_val)
        self.assertTrue(ok, f"best_name={best_name} failed quadrant reliability: acc={acc}")
        self.assertEqual(mode, "DISCRETE_4_QUADRANT")

    def test_horizontal_only_val_never_falsely_approves_four_quadrant(self) -> None:
        rng = np.random.default_rng(11)
        X_fit = np.zeros((18, 7), dtype=np.float32)
        Y_fit = np.zeros((18, 2), dtype=np.float32)
        for idx, (_n, tx, ty) in enumerate(HORIZONTAL_FIT_TARGETS):
            s, e = idx * 6, (idx + 1) * 6
            X_fit[s:e, 0] = (tx - 0.5) * 0.4 + rng.normal(0, 0.01, size=6)
            Y_fit[s:e, 0] = tx
            Y_fit[s:e, 1] = ty
        cal = LinearRidgeScreenCalibrator(alpha=0.25).fit(X_fit, Y_fit)

        X_val = np.zeros((12, 7), dtype=np.float32)
        Y_val = np.zeros((12, 2), dtype=np.float32)
        for idx, (_n, tx, ty) in enumerate(HORIZONTAL_VAL_TARGETS):
            s, e = idx * 6, (idx + 1) * 6
            X_val[s:e, 0] = (tx - 0.5) * 0.4 + rng.normal(0, 0.01, size=6)
            Y_val[s:e, 0] = tx
            Y_val[s:e, 1] = ty
        mode, ok, acc = evaluate_four_quadrant_reliability(cal, X_val, Y_val)
        self.assertFalse(ok)
        self.assertEqual(mode, "DIAGNOSTIC_ONLY")
        self.assertEqual(acc, 0.0)

    def test_requested_vs_effective_layout_and_four_target_calibration_metrics(self) -> None:
        with tempfile.TemporaryDirectory(prefix="argus_p12_cal_") as tmp:
            app = ArgusUnifiedApp(db_path=Path(tmp) / "p12.db", start_care_server=False, settings_path=Path(tmp) / "ui.json")
            ctrl = LiveGazeController(app, camera_signature="sig_p12", screen_geometry="1280x840")
            ctrl.registry = CalibrationRegistry(Path(tmp) / "reg")
            ctrl.gaze_eng = _FakeGazeEng()  # type: ignore[assignment]

            # 1. Requested Four Cards with only Horizontal qualified -> honest effective Two Cards or Guided 4
            app.set_gaze_qualification(qualified=True, layouts=("reach_horizontal", "horizontal2"))
            self.assertFalse(app.select_ask_layout("reach3"))
            eff, kind, reason = app.effective_ask_layout()
            self.assertEqual(app.settings.requested_layout, "reach3")
            self.assertEqual(eff, "reach_horizontal")
            self.assertEqual(kind, "LIVE_HORIZONTAL")
            self.assertIn("Four-quadrant calibration", reason)

            # Enabling Guided 4 uses guided4 while still reporting Horizontal requirement
            self.assertTrue(app.select_ask_layout("guided4"))
            eff2, kind2, _ = app.effective_ask_layout()
            self.assertEqual(eff2, "guided4")
            self.assertEqual(kind2, "GUIDED_FOUR_CARD")

            # 2. Run dedicated four_target calibration & verify saved P2 metrics
            ctrl.start_calibration("four_target")
            self.assertEqual(len(ctrl._fit_targets), 10)
            self.assertEqual(len(ctrl._val_targets), 9)
            X_fit, Y_fit, V_fit, X_val, Y_val, X_neu = _make_realistic_7d_dataset()
            ctrl._fit_feats = list(X_fit)
            ctrl._fit_xy = [(float(x), float(y)) for x, y in Y_fit]
            ctrl._fit_visits = [int(v) for v in V_fit]
            ctrl._val_feats = list(X_val)
            ctrl._val_xy = [(float(x), float(y)) for x, y in Y_val]
            ctrl._neutral_feats = list(X_neu)
            ctrl._cal_attempts = 85
            ctrl._cal_rejects = 4
            ctrl._finalize_calibration()

            self.assertEqual(ctrl.cal_state.result_state, "QUALIFIED")
            self.assertGreaterEqual(ctrl.cal_state.result_horizontal_acc, 0.90)
            self.assertGreaterEqual(ctrl.cal_state.result_vertical_acc, 0.90)
            self.assertGreaterEqual(ctrl.cal_state.result_balanced_acc, 0.90)
            self.assertIsNotNone(ctrl.cal_state.result_confusion_matrix)
            self.assertIsNotNone(ctrl.cal_state.result_per_card)
            self.assertAlmostEqual(ctrl.cal_state.result_rejection_rate, 4 / 85, places=3)
            self.assertTrue(app.select_ask_layout("reach3"))
            eff3, kind3, _ = app.effective_ask_layout()
            self.assertEqual(eff3, "reach3")
            self.assertEqual(kind3, "LIVE_FOUR_CARD")
            app.shutdown()


@unittest.skipUnless(bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")), "GUI display required")
class GuidedFourCardSettingsAndLifecycleGUITests(unittest.TestCase):
    def _pump(self, gui: ArgusDesktopApp, cycles: int = 3) -> None:
        for _ in range(cycles):
            gui.root.update_idletasks()
            gui.root.update()

    def test_guided_four_card_two_step_selection_and_tracking_loss_reset(self) -> None:
        with tempfile.TemporaryDirectory(prefix="argus_guided4_") as tmp:
            app = ArgusUnifiedApp(db_path=Path(tmp) / "g4.db", start_care_server=True, demo_mode=True, settings_path=Path(tmp) / "ui.json")
            ctrl = LiveGazeController(app, camera_signature="sig_g4", screen_geometry="1280x840")
            ctrl.gaze_eng = _FakeGazeEng()  # type: ignore[assignment]
            app.set_gaze_qualification(qualified=True, layouts=("reach_horizontal", "horizontal2"))
            app.select_ask_layout("guided4")
            gui = ArgusDesktopApp(app, gaze_controller=ctrl, preview_if_unqualified=False)
            try:
                self._pump(gui)
                self.assertEqual(gui._gaze_layout(), "guided4")
                self.assertEqual(gui._interaction_mode(), "Guided Four Cards")
                self.assertEqual(gui._cards_per_page(), 4)

                # Stage 1 publishes __ROW_TOP__ (left) and __ROW_BOTTOM__ (right)
                rev1, t1, _ = gui.gaze_input()
                self.assertEqual(tuple(r.label for r in t1), ("__ROW_TOP__", "__ROW_BOTTOM__"))

                # Simulate gaze trigger selecting TOP ROW -> advances to Stage 2
                gui._guided_row = 0
                gui._guided_stage = 2
                gui._guided_stage2_started_s = 1e9  # prevent wall-clock timeout in test
                gui._redraw_ask_canvas()
                self._pump(gui)
                rev2, t2, _ = gui.gaze_input()
                self.assertEqual(tuple(r.label for r in t2), ("Water", "Food"))

                # Stage 2 dwell selects Water -> confirmation (Confirm LEFT / Cancel RIGHT) -> Care request
                gui.begin_confirmation("Water", source="gaze")
                self._pump(gui)
                self.assertEqual(gui.confirmation_target, "Water")
                self.assertEqual(gui._guided_stage, 1)
                self.assertTrue(gui.confirm_pending(source="gaze"))
                self._pump(gui)
                reqs = app.get_care_history(limit=5)
                self.assertEqual(len(reqs), 1)
                self.assertEqual(reqs[0]["request_type"], "Water")

                # Verify Escape resets Stage 2 cleanly back to Stage 1
                gui._guided_row = 1
                gui._guided_stage = 2
                gui._redraw_ask_canvas()
                gui._handle_escape()
                self.assertEqual(gui._guided_stage, 1)
            finally:
                gui.close()
                ctrl.close()
                app.shutdown()

    def test_complete_settings_audit_persistence_and_safe_reset_defaults(self) -> None:
        with tempfile.TemporaryDirectory(prefix="argus_settings_audit_") as tmp:
            settings_p = Path(tmp) / "ui_settings.json"
            app = ArgusUnifiedApp(db_path=Path(tmp) / "set.db", start_care_server=True, demo_mode=True, settings_path=settings_p)
            app.set_gaze_qualification(qualified=True, layouts=("reach_horizontal", "horizontal2"))
            gui = ArgusDesktopApp(app)
            try:
                gui.select_section("SETTINGS")
                self._pump(gui)

                # Exercise every supported Settings callback
                gui._set_theme("high_contrast")
                self.assertEqual(app.settings.theme, "high_contrast")
                gui._set_language("hi")
                self.assertEqual(app.settings.language, "hi")
                gui._set_text_scale(130)
                self.assertLessEqual(int(gui.font_small.cget("size")), -15)
                gui._set_dwell(2.5)
                self.assertAlmostEqual(app.settings.dwell_seconds, 2.5)
                gui._set_bool_setting("auto_scan_enabled", True)
                gui._set_bool_setting("camera_preview_enabled", True)
                gui._set_bool_setting("tts_enabled", False)
                gui._set_bool_setting("simple_mode", True)
                gui.cycle_filter_profile()
                self.assertEqual(app.settings.filter_profile, "Balanced")
                gui._set_card_layout("guided4")
                self.assertEqual(app.settings.requested_layout, "guided4")
                self.assertEqual(app.effective_ask_layout()[0], "guided4")
                self._pump(gui)
                self.assertIn("Eff: Guided Four Cards", gui._settings_layout_info.cget("text"))

                # Reload settings into a brand-new ArgusUnifiedApp instance -> verifies disk persistence
                app_reloaded = ArgusUnifiedApp(db_path=Path(tmp) / "set2.db", start_care_server=False, settings_path=settings_p)
                try:
                    self.assertEqual(app_reloaded.settings.theme, "high_contrast")
                    self.assertEqual(app_reloaded.settings.language, "hi")
                    self.assertEqual(app_reloaded.settings.text_scale_pct, 130)
                    self.assertAlmostEqual(app_reloaded.settings.dwell_seconds, 2.5)
                    self.assertEqual(app_reloaded.settings.filter_profile, "Balanced")
                    self.assertEqual(app_reloaded.settings.requested_layout, "guided4")
                    self.assertTrue(app_reloaded.settings.guided_four_card_enabled)
                    self.assertTrue(app_reloaded.settings.auto_scan_enabled)
                    self.assertTrue(app_reloaded.settings.camera_preview_enabled)
                    self.assertFalse(app_reloaded.settings.tts_enabled)
                    self.assertTrue(app_reloaded.settings.simple_mode)
                finally:
                    app_reloaded.shutdown()

                # Reset Settings to Defaults MUST preserve valid calibration qualification
                gui._reset_settings_defaults()
                self.assertEqual(app.settings.theme, "light")
                self.assertEqual(app.settings.language, "en_hi")
                self.assertEqual(app.settings.text_scale_pct, 100)
                self.assertAlmostEqual(app.settings.dwell_seconds, 1.5)
                self.assertEqual(app.settings.filter_profile, "Original")
                self.assertTrue(app.settings.gaze_qualified)
                self.assertIn("reach_horizontal", app.settings.qualified_layouts)

                # Safety E-STOP + Reset in Settings/Drive keeps physical motors disabled
                gui._stop_drive()
                self.assertTrue(app.estop_latched)
                gui._reset_drive()
                self.assertFalse(app.estop_latched)
                self.assertEqual(app.drive_command, WheelchairCommand.STOP)
            finally:
                gui.close()
                app.shutdown()

    def test_single_model_initialization_and_hand_safety(self) -> None:
        with tempfile.TemporaryDirectory(prefix="argus_init_cnt_") as tmp:
            app = ArgusUnifiedApp(db_path=Path(tmp) / "init.db", start_care_server=False, settings_path=Path(tmp) / "ui.json")
            ctrl = LiveGazeController(app, camera_signature="sig_init", screen_geometry="1280x840")
            try:
                self.assertTrue(ctrl.initialize(), ctrl.init_error)
                self.assertEqual(ctrl.face_init_count, 1)
                self.assertEqual(ctrl.gaze_init_count, 1)
                # Switching pages/sections or re-initializing does not duplicate models
                app.switch_section("SETTINGS")
                app.switch_section("ASK")
                ctrl.start_calibration("horizontal")
                ctrl.cancel_calibration()
                self.assertEqual(ctrl.face_init_count, 1)
                self.assertEqual(ctrl.gaze_init_count, 1)

                # Verify Hand V2 safety gating: multi-hand ambiguity forces STOP; no-hand forces STOP
                app.set_drive_armed(True)
                app.step_drive_hand(HandGesturePrediction(
                    valid=False, hand_detected=True, raw_label="unknown", stable_label="unknown",
                    command_intent="STOP", emergency_stop=False, confidence=0.0, margin=0.0,
                    handedness="UNKNOWN", handedness_score=0.0, geometric_label="unknown",
                    landmark_ms=1.0, infer_ms=0.5, rejected_reason="multi_hand_ambiguity",
                ))
                self.assertEqual(app.drive_command, WheelchairCommand.STOP)

                # Verify HandGestureEngine rejects empty/no-hand frames safely
                eng = HandGestureEngine()
                try:
                    blank = np.zeros((480, 640, 3), dtype=np.uint8)
                    pred = eng.process_frame(blank, timestamp_ms=100)
                    self.assertEqual(pred.command_intent, "STOP")
                    self.assertFalse(pred.hand_detected)
                finally:
                    eng.close()
            finally:
                ctrl.close()
                app.shutdown()


if __name__ == "__main__":
    unittest.main()
