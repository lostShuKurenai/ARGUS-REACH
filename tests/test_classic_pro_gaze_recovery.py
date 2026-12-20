"""Regression tests for Classic Pro live gaze recovery, calibration lifecycle, cursor & diagnostics."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import run_argus_unified
from src.gaze.calibration_registry import CalibrationRegistry
from src.gaze.screen_calibration import LinearRidgeScreenCalibrator
from src.gaze.v4_release import V4_PREPROCESSING
from src.iot.care_launcher import open_url_in_brave_once
from src.runtime.live_gaze_controller import LiveGazeController, LiveGazeFrameState
from src.runtime.unified_app import ArgusUnifiedApp
from src.ui.desktop_app import ArgusDesktopApp


def _fit_qualified_calibrator(backend: str = "gazenet_v4_onnx") -> LinearRidgeScreenCalibrator:
    cal = LinearRidgeScreenCalibrator(alpha=0.05)
    feats, xy = [], []
    rng = np.random.default_rng(7)
    for tx in (0.18, 0.50, 0.82):
        for ty in (0.22, 0.50, 0.78):
            for _ in range(4):
                f = np.zeros(7, dtype=np.float32)
                f[0] = (tx - 0.5) * 0.5 + float(rng.normal(0, 0.005))
                f[1] = (ty - 0.5) * 0.5 + float(rng.normal(0, 0.005))
                f[2] = tx
                f[3] = ty
                feats.append(f)
                xy.append((tx, ty))
    cal.fit(np.asarray(feats, dtype=np.float32), np.asarray(xy, dtype=np.float32))
    cal.gaze_backend = backend
    return cal


class _FakeGazeEng:
    active_backend = "gazenet_v4_onnx"
    checkpoint_sha256 = "testckpt123456"


class LiveLauncherAndCalibrationGuardTests(unittest.TestCase):
    def test_launch_script_omits_preview_and_run_argus_defaults_to_live_mode(self) -> None:
        script_txt = (REPO_ROOT / "scripts" / "launch_eye_demo.sh").read_text(encoding="utf-8")
        self.assertIn("--demo-eye", script_txt)
        self.assertNotIn("--preview", script_txt)
        rc = run_argus_unified.main(["--demo-eye", "--no-camera", "--headless", "--smoke"])
        self.assertEqual(rc, 0)

    def test_calibration_failed_preserves_valid_previous_profile_and_reports_reason(self) -> None:
        with tempfile.TemporaryDirectory(prefix="argus_cal_keep_") as tmp:
            app = ArgusUnifiedApp(db_path=Path(tmp) / "c.db", start_care_server=False)
            ctrl = LiveGazeController(app, camera_signature="sig_cam", screen_geometry="1280x840")
            ctrl.registry = CalibrationRegistry(Path(tmp) / "reg")
            ctrl.gaze_eng = _FakeGazeEng()  # type: ignore[assignment]

            # Install valid prior 4-quadrant calibration
            cal = _fit_qualified_calibrator()
            ctrl.registry.save_profile(
                cal,
                user_id="p001",
                gaze_backend="gazenet_v4_onnx",
                camera_signature="sig_cam",
                recommended_mode="DISCRETE_4_QUADRANT",
                validation_rmse_norm=0.08,
                validation_ang_deg=2.2,
                quadrant_accuracy=1.0,
                horizontal_only_approved=True,
                horizontal_accuracy=1.0,
                checkpoint_sha256="testckpt123456",
                screen_geometry="1280x840",
                preprocessing_version=V4_PREPROCESSING,
                layout_approvals={"horizontal2_approved": True, "focus4_approved": True, "continuous_2d_approved": False, "quadrant_accuracy": 1.0, "horizontal_accuracy": 1.0},
            )
            self.assertTrue(ctrl.load_compatible_calibration())
            self.assertTrue(app.settings.gaze_qualified)

            # Now run a bad calibration (degenerate / collapsed)
            ctrl.start_calibration("horizontal")
            bad = np.zeros((8, 7), dtype=np.float32)
            ctrl._fit_feats = [bad[i] for i in range(8)]
            ctrl._fit_xy = [(0.5, 0.5)] * 8
            ctrl._fit_visits = [0] * 4 + [1] * 4
            ctrl._val_feats = [bad[i] for i in range(4)]
            ctrl._val_xy = [(0.25, 0.5)] * 2 + [(0.75, 0.5)] * 2
            ctrl._finalize_calibration()

            # Valid previous calibration MUST stay active instead of wiping qualification
            self.assertFalse(ctrl.cal_state.active)
            self.assertEqual(ctrl.cal_state.result_state, "REJECTED")
            self.assertTrue(app.settings.gaze_qualified)
            self.assertIn("reach3", app.settings.qualified_layouts)
            app.shutdown()

    def test_unqualified_calibration_reports_failure_without_unlocking_selection(self) -> None:
        with tempfile.TemporaryDirectory(prefix="argus_cal_fail_") as tmp:
            app = ArgusUnifiedApp(db_path=Path(tmp) / "c.db", start_care_server=False)
            ctrl = LiveGazeController(app, camera_signature="sig_cam", screen_geometry="1280x840")
            ctrl.registry = CalibrationRegistry(Path(tmp) / "reg")
            ctrl.gaze_eng = _FakeGazeEng()  # type: ignore[assignment]

            # Build linearly opposite X predictions vs targets -> horizontal accuracy 0%
            ctrl.start_calibration("horizontal")
            feats_fit, xy_fit, visits = [], [], []
            for v_idx, (tx, fx) in enumerate(((0.15, -0.35), (0.50, 0.0), (0.85, 0.35))):
                for j in range(6):
                    f = np.zeros(7, dtype=np.float32)
                    f[0] = fx + j * 0.002
                    f[1] = 0.02 * (j % 3 - 1)
                    feats_fit.append(f)
                    xy_fit.append((tx, 0.5))
                    visits.append(v_idx)
            # Corrupt VAL predictions to fail gate
            ctrl._fit_feats, ctrl._fit_xy, ctrl._fit_visits = feats_fit, xy_fit, visits
            f_val_l = np.zeros(7, dtype=np.float32); f_val_l[0] = 0.35; f_val_l[1] = -0.1
            f_val_r = np.zeros(7, dtype=np.float32); f_val_r[0] = -0.35; f_val_r[1] = 0.1
            ctrl._val_feats = [f_val_l, f_val_l.copy(), f_val_r, f_val_r.copy()]
            ctrl._val_xy = [(0.25, 0.5), (0.25, 0.5), (0.75, 0.5), (0.75, 0.5)]
            ctrl._finalize_calibration()

            self.assertFalse(app.settings.gaze_qualified)
            self.assertEqual(ctrl.cal_state.result_state, "FAILED")
            self.assertRegex(ctrl.cal_state.result_message, r"Degenerate mapping|Validation below gate")
            app.shutdown()

    def test_brave_launcher_detaches_without_inheriting_pipes(self) -> None:
        with patch("src.iot.care_launcher.detect_brave_executable", return_value="/usr/bin/brave"), \
             patch("src.iot.care_launcher.subprocess.Popen") as popen:
            ok, msg = open_url_in_brave_once("http://127.0.0.1:8765/")
        self.assertTrue(ok, msg)
        kwargs = popen.call_args.kwargs
        self.assertEqual(kwargs.get("stdin"), subprocess.DEVNULL)
        self.assertEqual(kwargs.get("stdout"), subprocess.DEVNULL)
        self.assertEqual(kwargs.get("stderr"), subprocess.DEVNULL)
        self.assertTrue(kwargs.get("start_new_session"))
        self.assertTrue(kwargs.get("close_fds"))


@unittest.skipUnless(bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")), "GUI display required")
class ClassicProLiveGazeGUITests(unittest.TestCase):
    def _pump(self, gui: ArgusDesktopApp, cycles: int = 3) -> None:
        for _ in range(cycles):
            gui.root.update_idletasks()
            gui.root.update()

    def test_live_mode_default_cursor_calibration_transition_dwell_confirm_and_diag(self) -> None:
        with tempfile.TemporaryDirectory(prefix="argus_live_gui_") as tmp:
            app = ArgusUnifiedApp(db_path=Path(tmp) / "live.db", start_care_server=True, demo_mode=True)
            ctrl = LiveGazeController(app, camera_signature="sig_gui", screen_geometry="1280x840")
            ctrl.registry = CalibrationRegistry(Path(tmp) / "reg")
            ctrl.gaze_eng = _FakeGazeEng()  # type: ignore[assignment]
            gui = ArgusDesktopApp(app, gaze_controller=ctrl, preview_if_unqualified=False)
            try:
                self._pump(gui)
                # 1. Launches in LIVE mode by default (NOT UI preview)
                self.assertFalse(gui._previewing())
                self.assertIn("Calibrate", gui._ask_hint.cget("text"))
                self.assertIn("Calibration required", gui._interaction_mode())

                # 2. Uncalibrated live tracking still shows diagnostic circular gaze cursor (never hides camera working!)
                rev, targets, _ = gui.gaze_input()
                self.assertEqual(targets, ())
                gui.set_gaze_state(
                    LiveGazeFrameState(
                        face_detected=True, eyes_open=True, tracking_state="ACTIVE",
                        confidence=0.92, raw_xy=(0.25, 0.30), calibrated_xy=(0.25, 0.30),
                        filtered_xy=(0.25, 0.30), visual_xy=(0.25, 0.30),
                    ),
                    rev,
                )
                gui._redraw_ask_canvas()
                ring_out, _arc, dot = gui._cursor
                self.assertEqual(gui._ask_canvas.itemcget(ring_out, "state"), "normal")
                self.assertEqual(gui._ask_canvas.itemcget(dot, "state"), "normal")

                # 3. Calibration activates four-card layout and publishes valid card hitboxes
                gui.mouse_preview_four_card = True  # Even if user toggled preview beforehand
                gui.start_calibration("full_16")
                self._pump(gui)
                self.assertTrue(ctrl.cal_state.active)
                self.assertFalse(gui.mouse_preview_four_card)
                # Complete synthetic qualified profile via controller helper
                cal = _fit_qualified_calibrator()
                ctrl.registry.save_profile(
                    cal, user_id="p001", gaze_backend="gazenet_v4_onnx", camera_signature="sig_gui",
                    recommended_mode="DISCRETE_4_QUADRANT", validation_rmse_norm=0.055, validation_ang_deg=1.8,
                    quadrant_accuracy=1.0, horizontal_only_approved=True, horizontal_accuracy=1.0,
                    checkpoint_sha256="testckpt123456", screen_geometry="1280x840",
                    preprocessing_version=V4_PREPROCESSING,
                    layout_approvals={"horizontal2_approved": True, "focus4_approved": True, "continuous_2d_approved": True, "quadrant_accuracy": 1.0, "horizontal_accuracy": 1.0},
                )
                ctrl.cal_state.active = False
                ctrl.load_compatible_calibration()
                ctrl.cal_state.result_state = "QUALIFIED"
                ctrl.cal_state.result_message = "Calibration ready · DISCRETE_4_QUADRANT"
                gui._redraw_ask_canvas()
                self._pump(gui)

                self.assertFalse(gui._previewing())
                self.assertEqual(gui._cards_per_page(), 4)
                rev2, targets2, conf2 = gui.gaze_input()
                self.assertFalse(conf2)
                self.assertEqual(tuple(r.label for r in targets2), ("Water", "Food", "Medicine", "Next"))

                # 4. Gaze dwell triggers Water confirmation -> requires release -> gaze Confirm dispatches once
                water_rect = next(r for r in targets2 if r.label == "Water")
                wx, wy = water_rect.center
                gui.set_gaze_state(
                    LiveGazeFrameState(
                        face_detected=True, eyes_open=True, tracking_state="ACTIVE",
                        confidence=0.95, filtered_xy=(wx, wy), visual_xy=(wx, wy),
                        active_target="Water", dwell_progress=1.0, trigger_label="Water",
                    ),
                    rev2,
                )
                # Trigger confirmation inside _tick semantics
                with gui._gaze_lock:
                    trig, gui._gaze_trigger = gui._gaze_trigger, None
                self.assertEqual(trig, "Water")
                gui.begin_confirmation(trig, source="gaze")
                self._pump(gui)
                self.assertEqual(gui.confirmation_target, "Water")

                # Looking at Water side initially holds release lock; moving to Cancel clears release, then Confirm confirms
                rev3, targets3, conf3 = gui.gaze_input()
                self.assertTrue(conf3)
                self.assertEqual(targets3, ())  # Gated behind release until user looks away from Water
                cancel_rect = next(r for r in gui._card_bounds_norm if r.label == "Cancel")
                cx_off, cy_off = cancel_rect.center
                gui.set_gaze_state(
                    LiveGazeFrameState(face_detected=True, eyes_open=True, tracking_state="ACTIVE", filtered_xy=(cx_off, cy_off), visual_xy=(cx_off, cy_off)),
                    rev3,
                )
                _, targets4, _ = gui.gaze_input()
                self.assertEqual(tuple(r.label for r in targets4), ("Confirm", "Cancel"))

                conf_rect = next(r for r in targets4 if r.label == "Confirm")
                gui.set_gaze_state(
                    LiveGazeFrameState(
                        face_detected=True, eyes_open=True, tracking_state="ACTIVE",
                        filtered_xy=conf_rect.center, visual_xy=conf_rect.center,
                        active_target="Confirm", dwell_progress=1.0, trigger_label="Confirm",
                    ),
                    gui._gaze_revision,
                )
                with gui._gaze_lock:
                    ctrig, gui._gaze_trigger = gui._gaze_trigger, None
                self.assertEqual(ctrig, "Confirm")
                self.assertTrue(gui.confirm_pending(source="gaze"))
                self._pump(gui)
                reqs = app.get_care_history(limit=5)
                self.assertEqual(len(reqs), 1)
                self.assertEqual(reqs[0]["request_type"], "Water")

                # 5. Tracking loss hides cursor cleanly & toggles [D] diagnostics overlay
                gui._toggle_diagnostics()
                self._pump(gui)
                self.assertTrue(gui._diagnostics_enabled)
                self.assertEqual(len(gui._diag_items), 2)
                self.assertIn("Profile:", gui._ask_canvas.itemcget(gui._diag_items[1], "text"))
                gui.set_gaze_state(LiveGazeFrameState(face_detected=False, eyes_open=False, tracking_state="TRACKING_LOST"), gui._gaze_revision)
                gui._redraw_ask_canvas()
                self.assertEqual(gui._ask_canvas.itemcget(gui._cursor[0], "state"), "hidden")
            finally:
                gui.close()
                ctrl.close()
                app.shutdown()


if __name__ == "__main__":
    unittest.main()
