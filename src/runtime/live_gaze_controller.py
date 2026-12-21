"""Live Gaze & In-App Calibration Controller connecting V4 ONNX, 7D hybrid features,
CalibrationRegistry, GazeStabilizationBoundary, StickyFocusController, and Dwell.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.camera.base import CameraFrame
from src.eye.base import EyeState
from src.eye.blink_detector import TimestampBlinkDetector
from src.eye.mediapipe_face_landmarker import FaceLandmarkerConfig, MediaPipeFaceLandmarker
from src.gaze.calibration_guard import detect_degenerate_mapping, grouped_visit_cv_select, retain_previous_if_valid
from src.gaze.calibration_registry import CalibrationRegistry, capture_signature
from src.gaze.inference import GazeInferenceConfig, GazeInferenceEngine, extract_screen_feature_vector
from src.gaze.personalized_dataset import check_sample_quality
from src.gaze.screen_calibration import (
    HORIZONTAL_FIT_TARGETS,
    HORIZONTAL_VAL_TARGETS,
    INDEPENDENT_VALIDATION_TARGETS,
    compute_four_card_diagnostics,
    evaluate_calibration_layout_matrix,
    evaluate_screen_calibrator,
    get_screen_calibration_targets,
    select_weak_region_recalibration_targets,
    validate_calibration_diversity,
)
from src.gaze.v4_release import V4_PREPROCESSING
from src.runtime.four_card_validator import DEFAULT_VALIDATION_TARGETS, FourCardInteractiveValidator
from src.runtime.sticky_focus import StickyTargetRect
from src.runtime.unified_app import ArgusUnifiedApp


@dataclass
class CalibrationUIState:
    active: bool = False
    mode: str = "full_16"  # "full_16", "four_target", "horizontal"
    stage: str = "FIT"  # "FIT" or "VAL"
    target_index: int = 0
    total_targets: int = 0
    target_label: str = ""
    target_xy: Tuple[float, float] = (0.5, 0.5)
    sampling: bool = False
    samples_collected: int = 0
    samples_needed: int = 8
    status_text: str = ""
    last_summary: str = "Uncalibrated (SIMULATION ONLY)"
    face_detected: bool = False
    eye_state_text: str = "unknown"
    lighting_note: str = ""
    rejection_reason: str = ""
    result_state: str = ""  # "", "QUALIFIED", "FAILED", "REJECTED", "ERROR"
    result_mode: str = ""
    result_rmse: float = 0.0
    result_horizontal_acc: float = 0.0
    result_vertical_acc: float = 0.0
    result_quadrant_acc: float = 0.0
    result_balanced_acc: float = 0.0
    result_neutral_false_rate: float = 0.0
    result_rejection_rate: float = 0.0
    result_per_card: Optional[Dict[str, Dict[str, float]]] = None
    result_confusion_matrix: Optional[Dict[str, Dict[str, int]]] = None
    result_weak_regions: Tuple[str, ...] = ()
    result_message: str = ""


@dataclass
class LiveGazeFrameState:
    face_detected: bool = False
    eyes_open: bool = True
    tracking_state: str = "TRACKING_LOST"
    confidence: float = 0.0
    raw_xy: Optional[Tuple[float, float]] = None
    calibrated_xy: Optional[Tuple[float, float]] = None
    unconstrained_filtered_xy: Optional[Tuple[float, float]] = None
    filtered_xy: Optional[Tuple[float, float]] = None
    visual_xy: Optional[Tuple[float, float]] = None
    active_target: Optional[str] = None
    dwell_progress: float = 0.0
    trigger_label: Optional[str] = None
    gaze_latency_ms: float = 0.0
    error: Optional[str] = None
    failure_reason: Optional[str] = None


class LiveGazeController:
    """Runs the historical V4 hybrid gaze + calibration + sticky dwell pipeline."""

    def __init__(
        self,
        app: ArgusUnifiedApp,
        *,
        camera_signature: str = "640x480_MJPG",
        screen_geometry: str = "1280x840",
        user_id: str = "p001",
    ) -> None:
        self.app = app
        self.camera_signature = camera_signature
        self.screen_geometry = screen_geometry
        self.user_id = user_id

        self.face_lm: Optional[MediaPipeFaceLandmarker] = None
        self.gaze_eng: Optional[GazeInferenceEngine] = None
        self.blink_detector = TimestampBlinkDetector()
        self.registry = CalibrationRegistry()
        self.calibrator: Optional[Any] = None
        self.loaded_profile: Optional[Dict[str, Any]] = None
        self.init_error: Optional[str] = None

        self.cal_state = CalibrationUIState()
        self._fit_targets: List[Tuple[str, float, float]] = []
        self._val_targets: List[Tuple[str, float, float]] = []
        self._fit_feats: List[np.ndarray] = []
        self._fit_xy: List[Tuple[float, float]] = []
        self._fit_visits: List[int] = []
        self._val_feats: List[np.ndarray] = []
        self._val_xy: List[Tuple[float, float]] = []
        self._neutral_feats: List[np.ndarray] = []
        self._cal_ear_samples: List[float] = []
        self._cal_attempts: int = 0
        self._cal_rejects: int = 0
        self.face_init_count: int = 0
        self.gaze_init_count: int = 0
        self._settle_until_s: float = 0.0
        self._next_sample_s: float = 0.0
        self._prev_vec: Optional[Tuple[float, float, float, float]] = None
        self._cur_target_samples: int = 0
        self._target_reject_count: int = 0
        self._target_started_s: float = 0.0
        self.last_failure_reason: str = ""

        self._dwell_target: Optional[str] = None
        self._dwell_elapsed_s: float = 0.0
        self._last_dwell_ts_s: Optional[float] = None
        self._release_required_from: Optional[str] = None
        self.diagnostic_2d_mode: bool = False
        self.val4 = FourCardInteractiveValidator(visits_per_quadrant=10)

    def start_4card_validation(self, *, visits_per_quadrant: int = 10) -> bool:
        """Start non-dispatching randomized 4-Card accuracy validation (requires fitted calibrator)."""
        if self.calibrator is None:
            return False
        self.app.set_drive_armed(False)
        if hasattr(self.app, "hardware_bridge"):
            self.app.hardware_bridge.disarm()
        self.diagnostic_2d_mode = False
        self.cal_state.active = False
        self.app.gaze_boundary.reset()
        self.app.sticky_focus.reset()
        self.reset_dwell()
        self.val4.start(now_s=time.monotonic(), visits_per_quadrant=visits_per_quadrant)
        return True

    def cancel_4card_validation(self) -> None:
        self.val4.cancel()
        self.app.gaze_boundary.reset()
        self.app.sticky_focus.reset()
        self.reset_dwell()

    def set_diagnostic_2d_mode(self, enabled: bool) -> bool:
        """Enable or disable temporary non-dispatching unconstrained 2D diagnostic mode."""
        self.diagnostic_2d_mode = bool(enabled)
        self.app.gaze_boundary.reset()
        self.app.sticky_focus.reset()
        self.reset_dwell()
        return self.diagnostic_2d_mode

    def initialize(self) -> bool:
        """Initialize MediaPipe FaceLandmarker + GazeNet V4 ONNX and load compatible calibration."""
        try:
            if self.face_lm is None:
                self.face_lm = MediaPipeFaceLandmarker(FaceLandmarkerConfig())
                if not self.face_lm.initialize():
                    self.init_error = self.face_lm.last_error or "FaceLandmarker initialization failed"
                    return False
                self.face_init_count += 1
            if self.gaze_eng is None:
                self.gaze_eng = GazeInferenceEngine(GazeInferenceConfig(backend="gazenet_v4_onnx"))
                if not self.gaze_eng.initialize():
                    self.init_error = self.gaze_eng.last_error or "GazeNet V4 ONNX initialization failed"
                    return False
                self.gaze_init_count += 1
            self.load_compatible_calibration()
            self.init_error = None
            return True
        except Exception as exc:
            self.init_error = f"{type(exc).__name__}: {exc}"
            return False

    def close(self) -> None:
        if self.face_lm is not None:
            try:
                self.face_lm.close()
            except Exception:
                pass
            self.face_lm = None

    def load_compatible_calibration(self) -> bool:
        """Load saved CalibrationRegistry profile if camera/model/screen match."""
        if self.gaze_eng is None:
            return False
        prof = self.registry.load_profile(
            user_id=self.user_id,
            gaze_backend=self.gaze_eng.active_backend,
            camera_signature=self.camera_signature,
            checkpoint_sha256=self.gaze_eng.checkpoint_sha256,
            screen_geometry=self.screen_geometry,
            preprocessing_version=V4_PREPROCESSING,
        )
        if prof is None:
            return False
        self._apply_loaded_profile(prof)
        return True

    def handle_camera_switch(self, new_camera_signature: str) -> bool:
        """Disarm drive, isolate calibration per camera, and restore compatible profile if present."""
        self.app.set_drive_armed(False)
        if hasattr(self.app, "hardware_bridge"):
            self.app.hardware_bridge.disarm()
        self.camera_signature = str(new_camera_signature)
        self.app.gaze_boundary.reset()
        self.app.sticky_focus.reset()
        self.reset_dwell()
        self.calibrator = None
        self.loaded_profile = None
        self.app.set_gaze_qualification(qualified=False, layouts=())
        self.cal_state.last_summary = "Uncalibrated (camera switched)"
        return self.load_compatible_calibration()

    def _apply_loaded_profile(self, prof: Dict[str, Any]) -> None:
        self.loaded_profile = prof
        self.calibrator = prof.get("calibrator")
        approvals = prof.get("layout_approvals") or {}
        rec_mode = str(prof.get("recommended_mode", "DIAGNOSTIC_ONLY"))
        rmse = float(prof.get("validation_rmse_norm", 1.0))

        qualified_layouts: List[str] = []
        if approvals.get("horizontal2_approved") or rec_mode in ("HORIZONTAL_ONLY", "DISCRETE_4_QUADRANT", "CONTINUOUS_CURSOR"):
            qualified_layouts.append("reach_horizontal")
            qualified_layouts.append("horizontal2")
        if approvals.get("focus4_approved") or rec_mode in ("DISCRETE_4_QUADRANT", "CONTINUOUS_CURSOR"):
            qualified_layouts.append("reach3")
            qualified_layouts.append("focus4")
        if approvals.get("continuous_2d_approved") or rec_mode == "CONTINUOUS_CURSOR":
            qualified_layouts.append("continuous")

        qualified = len(qualified_layouts) > 0
        self.app.set_gaze_qualification(qualified=qualified, layouts=tuple(qualified_layouts))
        self.app.sync_effective_layout()
        self.app.gaze_boundary.reset()
        self.app.sticky_focus.reset()
        self.reset_dwell()
        self.cal_state.last_summary = f"{rec_mode} (RMSE={rmse:.4f})"

    def dismiss_calibration_result(self) -> None:
        self.cal_state.result_state = ""
        self.cal_state.result_message = ""

    def start_calibration(self, mode: str = "full_16") -> None:
        """Start genuine live calibration in the patient Canvas coordinate system."""
        if self.val4.active:
            self.cancel_4card_validation()
        self.reset_dwell()
        self.app.sticky_focus.reset()
        self._fit_feats.clear()
        self._fit_xy.clear()
        self._fit_visits.clear()
        self._val_feats.clear()
        self._val_xy.clear()
        self._neutral_feats.clear()
        self._cal_ear_samples.clear()
        self._cal_attempts = 0
        self._cal_rejects = 0
        self._prev_vec = None

        c_pts = {
            "NEUTRAL_CENTER": (0.50, 0.50),
            "TOP_LEFT": (0.25, 0.25),
            "TOP_RIGHT": (0.75, 0.25),
            "BOTTOM_LEFT": (0.25, 0.75),
            "BOTTOM_RIGHT": (0.75, 0.75),
        }
        if mode == "horizontal":
            self._fit_targets = list(HORIZONTAL_FIT_TARGETS)
            self._val_targets = list(HORIZONTAL_VAL_TARGETS)
            needed = 8
        elif mode == "weak_regions":
            weak_pts = list(select_weak_region_recalibration_targets(self.cal_state.result_weak_regions))
            anchor_pts = [
                (name, *c_pts[name])
                for name in ("TOP_LEFT", "TOP_RIGHT", "BOTTOM_LEFT", "BOTTOM_RIGHT")
            ]
            self._fit_targets = weak_pts + anchor_pts
            self._val_targets = [
                (name, *c_pts[name])
                for name in ("TOP_LEFT", "BOTTOM_RIGHT", "TOP_RIGHT", "BOTTOM_LEFT", "NEUTRAL_CENTER")
            ]
            needed = 6
        elif mode in ("four_target", "four_card"):
            mode = "four_target"
            self._fit_targets = [
                (name, *c_pts[name])
                for name in (
                    "NEUTRAL_CENTER", "TOP_LEFT", "BOTTOM_RIGHT", "TOP_RIGHT", "BOTTOM_LEFT",
                    "NEUTRAL_CENTER", "BOTTOM_RIGHT", "TOP_LEFT", "BOTTOM_LEFT", "TOP_RIGHT",
                )
            ]
            self._val_targets = [
                (name, *c_pts[name])
                for name in (
                    "TOP_LEFT", "BOTTOM_RIGHT", "TOP_RIGHT", "BOTTOM_LEFT",
                    "TOP_RIGHT", "BOTTOM_LEFT", "TOP_LEFT", "BOTTOM_RIGHT",
                    "NEUTRAL_CENTER",
                )
            ]
            needed = 8
        else:
            self._fit_targets = list(get_screen_calibration_targets(16, randomize=True, seed=42))
            self._val_targets = list(INDEPENDENT_VALIDATION_TARGETS)
            needed = 6

        self.cal_state = CalibrationUIState(
            active=True,
            mode=mode,
            stage="FIT",
            target_index=0,
            total_targets=len(self._fit_targets),
            target_label=self._fit_targets[0][0],
            target_xy=(self._fit_targets[0][1], self._fit_targets[0][2]),
            sampling=False,
            samples_collected=0,
            samples_needed=needed,
            status_text=f"Look at target 1/{len(self._fit_targets)} (FIT)",
            last_summary=self.cal_state.last_summary,
            face_detected=False,
            eye_state_text="open",
            lighting_note="",
            rejection_reason="",
            result_state="",
            result_message="",
        )
        now = time.monotonic()
        self._settle_until_s = now + 0.85
        self._next_sample_s = self._settle_until_s
        self._cur_target_samples = 0
        self._target_reject_count = 0
        self._target_started_s = now

    def cancel_calibration(self) -> None:
        self.cal_state.active = False
        self.cal_state.status_text = "Calibration cancelled"

    def arm_confirmation_release(self, selected_label: Optional[str]) -> None:
        """Require genuine release from selected card before confirmation dwell."""
        self.reset_dwell()
        self.app.sticky_focus.reset()
        self._release_required_from = selected_label

    def reset_dwell(self) -> None:
        self._dwell_target = None
        self._dwell_elapsed_s = 0.0
        self._last_dwell_ts_s = None
        self.app.patient_ui.dwell_elapsed_s = 0.0

    def process_frame(
        self,
        cf: CameraFrame,
        *,
        targets: Sequence[StickyTargetRect],
        paused: bool = False,
        confirming: bool = False,
    ) -> LiveGazeFrameState:
        """Run one live camera frame through V4 7D hybrid pipeline + calibration/sticky dwell."""
        if self.face_lm is None or self.gaze_eng is None:
            if not self.initialize():
                return LiveGazeFrameState(error=self.init_error)

        assert self.face_lm is not None and self.gaze_eng is not None
        lm_res = self.face_lm.process_frame(cf)
        self.app.latency_profiler.record("face_landmark_ms", lm_res.inference_latency_ms)

        if not lm_res.face_detected or not lm_res.valid:
            self.blink_detector.reset_ongoing_closure()
            self.app.gaze_boundary.reset()
            self.app.sticky_focus.update(valid=False, timestamp_s=cf.timestamp_s, raw_xy=None, calibrated_xy=None, filtered_xy=None, targets=())
            self.reset_dwell()
            self.last_failure_reason = "face_not_detected"
            if self.cal_state.active:
                self.cal_state.sampling = False
                self.cal_state.face_detected = False
                self.cal_state.eye_state_text = "not_visible"
                self.cal_state.status_text = "Face not detected — center face in front of camera"
            return LiveGazeFrameState(
                face_detected=False,
                eyes_open=False,
                tracking_state="TRACKING_LOST",
                gaze_latency_ms=lm_res.inference_latency_ms,
                failure_reason=self.last_failure_reason,
            )

        eye_m = self.blink_detector.update_from_face_result(lm_res, cf.timestamp_s)
        eye_state = eye_m.state if eye_m.state != EyeState.UNKNOWN else EyeState.OPEN
        g_res = self.gaze_eng.predict(
            cf.data,
            lm_res,
            timestamp_s=cf.timestamp_s,
            eye_state=eye_state,
            raw_face_landmarks=self.face_lm.last_raw_landmarks,
        )
        self.app.latency_profiler.record("v4_onnx_ms", g_res.inference_latency_ms)

        t_f0 = time.perf_counter()
        feat = extract_screen_feature_vector(lm_res, g_res, include_geom_with_neural=True)
        self.app.latency_profiler.record("hybrid_feature_ms", (time.perf_counter() - t_f0) * 1000.0)

        if feat is None or not g_res.valid:
            self.app.gaze_boundary.reset()
            self.app.sticky_focus.update(valid=False, timestamp_s=cf.timestamp_s, raw_xy=None, calibrated_xy=None, filtered_xy=None, targets=())
            self.reset_dwell()
            self.last_failure_reason = f"eyes_{eye_state.value}"
            if self.cal_state.active:
                self.cal_state.sampling = False
                self.cal_state.face_detected = True
                self.cal_state.eye_state_text = str(eye_state.value)
                self.cal_state.status_text = f"Hold eyes open ({eye_state.value})..."
            return LiveGazeFrameState(
                face_detected=True,
                eyes_open=False,
                tracking_state="BLINK_HOLD",
                confidence=g_res.confidence,
                gaze_latency_ms=g_res.inference_latency_ms,
                failure_reason=self.last_failure_reason,
            )

        # Calibration step takes priority when active
        if self.cal_state.active:
            self.cal_state.face_detected = True
            self.cal_state.eye_state_text = str(eye_state.value)
            if cf.data is not None:
                mean_luma = float(np.mean(cf.data[::16, ::16]))
                self.cal_state.lighting_note = "Low light — brighten face" if mean_luma < 45.0 else "Lighting OK"
            self._step_calibration(feat, lm_res, eye_state)
            return LiveGazeFrameState(
                face_detected=True,
                eyes_open=True,
                tracking_state="CALIBRATING",
                confidence=g_res.confidence,
                gaze_latency_ms=lm_res.inference_latency_ms + g_res.inference_latency_ms,
            )

        # Map 7D hybrid vector to screen coordinates
        t_m0 = time.perf_counter()
        if self.calibrator is not None:
            pred_xy = self.calibrator.predict(feat[None, :])[0]
            cal_xy = (float(pred_xy[0]), float(pred_xy[1]))
        else:
            # Uncalibrated diagnostic projection (iris + V4 yaw/pitch)
            cal_xy = (
                max(0.01, min(0.99, 0.5 + float(feat[0]) * 1.4 - (float(feat[2]) - 0.5) * 2.5)),
                max(0.01, min(0.99, 0.5 - float(feat[1]) * 1.4 + (float(feat[3]) - 0.5) * 2.2)),
            )
        self.app.latency_profiler.record("screen_mapping_ms", (time.perf_counter() - t_m0) * 1000.0)

        raw_xy = (max(0.0, min(1.0, cal_xy[0])), max(0.0, min(1.0, cal_xy[1])))
        if cal_xy[1] <= 0.01 or cal_xy[1] >= 0.99:
            self.last_failure_reason = f"y_saturated({cal_xy[1]:.2f})"
        t_flt0 = time.perf_counter()
        if self.app.gaze_boundary.filter_profile != self.app.settings.filter_profile:
            self.app.gaze_boundary.set_filter_profile(self.app.settings.filter_profile)
        val4_active = self.val4.active
        horiz_lock = (not self.diagnostic_2d_mode) and (not val4_active) and (
            self.app.settings.active_layout in ("reach_horizontal", "horizontal2", "guided4")
        )
        if horiz_lock != self.app.gaze_boundary.config.horizontal_only:
            self.app.gaze_boundary.reset()
            self.app.sticky_focus.reset()
            self.reset_dwell()
        self.app.gaze_boundary.config = type(self.app.gaze_boundary.config)(
            filter_profile=self.app.gaze_boundary.filter_profile,
            clamp_bounds=self.app.gaze_boundary.config.clamp_bounds,
            horizontal_only=horiz_lock,
            allow_gaze_selection=self.app.settings.gaze_qualified,
            qualified_layouts=self.app.settings.qualified_layouts,
        )
        fx, fy = self.app.gaze_boundary.apply_boundary(raw_xy[0], raw_xy[1], confidence=g_res.confidence, timestamp_s=cf.timestamp_s)
        unconstrained_fxy = (float(fx), float(raw_xy[1])) if (horiz_lock and fx is not None) else ((float(fx), float(fy)) if (fx is not None and fy is not None) else None)
        self.app.latency_profiler.record("cursor_filter_ms", (time.perf_counter() - t_flt0) * 1000.0)

        if fx is None or fy is None or paused:
            self.app.sticky_focus.update(valid=False, timestamp_s=cf.timestamp_s, raw_xy=raw_xy, calibrated_xy=cal_xy, filtered_xy=None, targets=())
            self.reset_dwell()
            self.last_failure_reason = "paused" if paused else "gaze_filtered_or_outlier"
            return LiveGazeFrameState(
                face_detected=True,
                eyes_open=True,
                tracking_state="PAUSED" if paused else "TRACKING_LOST",
                confidence=g_res.confidence,
                raw_xy=raw_xy,
                calibrated_xy=cal_xy,
                unconstrained_filtered_xy=unconstrained_fxy,
                gaze_latency_ms=lm_res.inference_latency_ms + g_res.inference_latency_ms,
                failure_reason=self.last_failure_reason,
            )

        t_i0 = time.perf_counter()
        eff_targets = DEFAULT_VALIDATION_TARGETS if val4_active else (() if self.diagnostic_2d_mode else targets)
        snap = self.app.sticky_focus.update(
            valid=True,
            timestamp_s=cf.timestamp_s,
            raw_xy=raw_xy,
            calibrated_xy=cal_xy,
            filtered_xy=(fx, fy),
            targets=eff_targets,
        )
        self.app.latency_profiler.record("target_interaction_ms", (time.perf_counter() - t_i0) * 1000.0)

        # Confirmation release check: require leaving prior target side before dwelling on Confirm/Cancel
        if confirming and (not val4_active) and self._release_required_from is not None:
            if snap.active_target is None or snap.active_target != self._release_required_from:
                self._release_required_from = None

        trigger_label: Optional[str] = None
        dwell_prog = 0.0
        dt = 0.033 if self._last_dwell_ts_s is None else max(0.0, min(0.20, cf.timestamp_s - self._last_dwell_ts_s))
        self._last_dwell_ts_s = cf.timestamp_s

        if (not self.diagnostic_2d_mode) and snap.active_target is not None and (val4_active or not confirming or self._release_required_from is None):
            if snap.active_target == self._dwell_target:
                self._dwell_elapsed_s += dt
            else:
                self._dwell_target = snap.active_target
                self._dwell_elapsed_s = 0.0
            self.app.patient_ui.hovered_label = None if val4_active else self._dwell_target
            self.app.patient_ui.dwell_elapsed_s = 0.0 if val4_active else self._dwell_elapsed_s
            dwell_req = 1.2 if val4_active else max(0.5, float(self.app.settings.dwell_seconds))
            dwell_prog = min(1.0, self._dwell_elapsed_s / dwell_req)
            if self._dwell_elapsed_s >= dwell_req:
                trigger_label = self._dwell_target
                self.reset_dwell()
        else:
            self.reset_dwell()
            self.app.patient_ui.hovered_label = None

        if val4_active:
            reset_needed, _rep = self.val4.step(
                now_s=cf.timestamp_s,
                calibrated_xy=cal_xy,
                filtered_xy=snap.filtered_xy,
                active_target=snap.active_target,
                trigger_label=trigger_label,
            )
            if reset_needed:
                self.reset_dwell()
                self.app.sticky_focus.reset()
            trigger_label = None  # Never dispatch caregiver requests during validation mode

        return LiveGazeFrameState(
            face_detected=True,
            eyes_open=True,
            tracking_state="ACTIVE",
            confidence=g_res.confidence,
            raw_xy=raw_xy,
            calibrated_xy=cal_xy,
            unconstrained_filtered_xy=unconstrained_fxy,
            filtered_xy=snap.filtered_xy,
            visual_xy=snap.visual_xy,
            active_target=snap.active_target,
            dwell_progress=dwell_prog,
            trigger_label=trigger_label,
            gaze_latency_ms=round(lm_res.inference_latency_ms + g_res.inference_latency_ms, 2),
        )

    def _step_calibration(self, feat: np.ndarray, lm_res: Any, eye_state: EyeState = EyeState.OPEN) -> None:
        now = time.monotonic()
        if now < self._settle_until_s:
            self.cal_state.sampling = False
            self.cal_state.status_text = (
                f"Hold gaze on {self.cal_state.target_label} "
                f"({self.cal_state.stage} {self.cal_state.target_index + 1}/{self.cal_state.total_targets})..."
            )
            return
        if now < self._next_sample_s:
            return
        self.cal_state.sampling = True
        self._cal_attempts += 1
        geom = getattr(lm_res, "eye_geometry", None)
        ok_q, reason, vec_c = check_sample_quality(
            geom,
            eye_state=eye_state,
            prev_vec=self._prev_vec,
            min_ear=0.15,
            duplicate_eps=0.001,
        )
        if not ok_q or vec_c is None:
            self._cal_rejects += 1
            self.cal_state.rejection_reason = str(reason)
            self._target_reject_count += 1
            if self._target_reject_count >= 25 or (now - self._target_started_s) > 12.0:
                self._prev_vec = None
                self._target_reject_count = 0
                self._target_started_s = now
                self._settle_until_s = now + 0.50
                self._next_sample_s = self._settle_until_s
                self.cal_state.status_text = f"Retrying target ({reason}) — keep head steady"
            else:
                self.cal_state.status_text = f"Hold steady on {self.cal_state.target_label} (skip: {reason})"
                self._next_sample_s = now + 0.05
            return

        self.cal_state.rejection_reason = ""

        self._target_reject_count = 0
        self._prev_vec = vec_c
        feat_7d = np.asarray(feat, dtype=np.float32).reshape(-1)
        tx, ty = self.cal_state.target_xy
        if self.cal_state.stage == "FIT":
            if geom is not None and geom.mean_ear is not None:
                self._cal_ear_samples.append(float(geom.mean_ear))
                if len(self._cal_ear_samples) == 10:
                    self.blink_detector.calibrate_ear_baseline(self._cal_ear_samples)
            self._fit_feats.append(feat_7d)
            self._fit_xy.append((tx, ty))
            self._fit_visits.append(self.cal_state.target_index)
        elif self.cal_state.target_label == "NEUTRAL_CENTER":
            self._neutral_feats.append(feat_7d)
        else:
            self._val_feats.append(feat_7d)
            self._val_xy.append((tx, ty))
        self._cur_target_samples += 1
        self.cal_state.samples_collected = self._cur_target_samples
        self.cal_state.status_text = (
            f"Capturing {self.cal_state.target_label} "
            f"({self._cur_target_samples}/{self.cal_state.samples_needed})"
        )
        self._next_sample_s = now + 0.06

        if self._cur_target_samples >= self.cal_state.samples_needed:
            self._advance_calibration_target(now)

    def _advance_calibration_target(self, now: float) -> None:
        cur_list = self._fit_targets if self.cal_state.stage == "FIT" else self._val_targets
        nxt = self.cal_state.target_index + 1
        self._target_reject_count = 0
        self._target_started_s = now
        self._prev_vec = None
        if nxt < len(cur_list):
            self.cal_state.target_index = nxt
            self.cal_state.target_label = cur_list[nxt][0]
            self.cal_state.target_xy = (cur_list[nxt][1], cur_list[nxt][2])
            self._cur_target_samples = 0
            self.cal_state.samples_collected = 0
            self.cal_state.sampling = False
            self._settle_until_s = now + 0.80
            self._next_sample_s = self._settle_until_s
            return
        if self.cal_state.stage == "FIT":
            if len(self._cal_ear_samples) >= 12:
                self.blink_detector.calibrate_ear_baseline(self._cal_ear_samples)
            self.cal_state.stage = "VAL"
            self.cal_state.target_index = 0
            self.cal_state.total_targets = len(self._val_targets)
            self.cal_state.target_label = self._val_targets[0][0]
            self.cal_state.target_xy = (self._val_targets[0][1], self._val_targets[0][2])
            self._cur_target_samples = 0
            self.cal_state.samples_collected = 0
            self.cal_state.sampling = False
            self._settle_until_s = now + 0.85
            self._next_sample_s = self._settle_until_s
            return
        self._finalize_calibration()

    def _finalize_calibration(self) -> None:
        self.cal_state.active = False
        self.cal_state.sampling = False
        try:
            X_fit = np.asarray(self._fit_feats, dtype=np.float32)
            Y_fit = np.asarray(self._fit_xy, dtype=np.float32)
            X_val = np.asarray(self._val_feats, dtype=np.float32)
            Y_val = np.asarray(self._val_xy, dtype=np.float32)
            if len(X_fit) < 4 or len(X_val) < 2:
                self.cal_state.last_summary = "FAILED (insufficient_samples)"
                self.cal_state.status_text = "Calibration rejected: insufficient samples"
                self.cal_state.result_state = "REJECTED"
                self.cal_state.result_message = "Too few valid samples were captured. Retry in steady lighting."
                return

            unique_fit_targets = len({(round(float(x), 3), round(float(y), 3)) for x, y in Y_fit})
            div_ok, _sx, _sy, _cov, div_reasons = validate_calibration_diversity(
                X_fit,
                Y_fit,
                expected_targets_count=max(1, unique_fit_targets),
                horizontal_only=(self.cal_state.mode == "horizontal"),
            )
            if not div_ok:
                retained = retain_previous_if_valid(
                    self.loaded_profile,
                    expected_backend=(self.gaze_eng.active_backend if self.gaze_eng else "gazenet_v4_onnx"),
                    expected_camera_signature=self.camera_signature,
                    expected_checkpoint_sha256=(self.gaze_eng.checkpoint_sha256 if self.gaze_eng else ""),
                    expected_screen_geometry=self.screen_geometry,
                )
                reason_str = ", ".join(div_reasons)
                self.cal_state.status_text = f"Calibration rejected: {reason_str}"
                self.cal_state.result_state = "REJECTED"
                self.cal_state.result_message = f"Eye-movement diversity check failed ({reason_str})."
                if retained is not None:
                    self._apply_loaded_profile(retained)
                    self.cal_state.result_message += " Kept previous verified calibration."
                else:
                    self.cal_state.last_summary = f"REJECTED ({reason_str})"
                    self.app.set_gaze_qualification(qualified=False, layouts=())
                return

            sw, sh = (1280, 840)
            if "x" in self.screen_geometry:
                try:
                    sw, sh = (int(v) for v in self.screen_geometry.lower().split("x", 1))
                except Exception:
                    pass

            best_name, cal, _cv = grouped_visit_cv_select(
                X_fit, Y_fit, self._fit_visits,
                gaze_backend=(self.gaze_eng.active_backend if self.gaze_eng else "gazenet_v4_onnx"),
            )
            val_preds = cal.predict(X_val)
            health = detect_degenerate_mapping(val_preds)
            metrics = evaluate_screen_calibrator(best_name, cal, X_val, Y_val, display_size=(sw, sh))
            layout_matrix = evaluate_calibration_layout_matrix(
                {"recommended_mode": metrics.recommended_mode, "best_metrics": metrics},
                cal,
                X_val,
                Y_val,
                fit_points_count=len(self._fit_targets),
            )
            diag4 = compute_four_card_diagnostics(
                cal,
                X_val,
                Y_val,
                neutral_features=(np.asarray(self._neutral_feats, dtype=np.float32) if self._neutral_feats else None),
            )
            rej_rate = round(self._cal_rejects / max(1, self._cal_attempts), 4)
            self.cal_state.result_vertical_acc = float(diag4["vertical_accuracy"])
            self.cal_state.result_balanced_acc = float(diag4["quadrant_balanced_accuracy"])
            self.cal_state.result_neutral_false_rate = float(diag4["neutral_false_activation"])
            self.cal_state.result_rejection_rate = rej_rate
            self.cal_state.result_per_card = diag4["per_card_metrics"]
            self.cal_state.result_confusion_matrix = diag4["confusion_matrix"]

            # Reject collapsed/degenerate continuous fit unless horizontal validation genuinely holds
            if not health.valid and not layout_matrix["horizontal2_approved"]:
                retained = retain_previous_if_valid(
                    self.loaded_profile,
                    expected_backend=(self.gaze_eng.active_backend if self.gaze_eng else "gazenet_v4_onnx"),
                    expected_camera_signature=self.camera_signature,
                    expected_checkpoint_sha256=(self.gaze_eng.checkpoint_sha256 if self.gaze_eng else ""),
                    expected_screen_geometry=self.screen_geometry,
                )
                self.cal_state.status_text = f"Calibration failed: {health.reason}"
                self.cal_state.result_state = "FAILED"
                self.cal_state.result_rmse = float(metrics.screen_rmse_norm)
                self.cal_state.result_horizontal_acc = float(layout_matrix["horizontal_accuracy"])
                self.cal_state.result_quadrant_acc = float(layout_matrix["quadrant_accuracy"])
                self.cal_state.result_weak_regions = tuple(layout_matrix.get("weak_regions") or ())
                self.cal_state.result_message = f"Degenerate mapping ({health.reason}; RMSE={metrics.screen_rmse_norm:.3f})."
                if retained is not None:
                    self._apply_loaded_profile(retained)
                    self.cal_state.result_message += " Kept previous verified calibration."
                else:
                    self.cal_state.last_summary = f"FAILED ({health.reason}; RMSE={metrics.screen_rmse_norm:.3f})"
                    self.app.set_gaze_qualification(qualified=False, layouts=())
                return

            rec_mode = metrics.recommended_mode
            if not layout_matrix["continuous_2d_approved"] and rec_mode == "CONTINUOUS_CURSOR":
                rec_mode = (
                    "DISCRETE_4_QUADRANT"
                    if layout_matrix["focus4_approved"]
                    else ("HORIZONTAL_ONLY" if layout_matrix["horizontal2_approved"] else "DIAGNOSTIC_ONLY")
                )
            if rec_mode == "DIAGNOSTIC_ONLY" and layout_matrix["horizontal2_approved"]:
                rec_mode = "HORIZONTAL_ONLY"
            elif rec_mode == "DIAGNOSTIC_ONLY" and layout_matrix["focus4_approved"]:
                rec_mode = "DISCRETE_4_QUADRANT"

            qualified_any = bool(
                layout_matrix["horizontal2_approved"]
                or layout_matrix["focus4_approved"]
                or rec_mode in ("HORIZONTAL_ONLY", "DISCRETE_4_QUADRANT", "CONTINUOUS_CURSOR")
            )
            self.cal_state.result_mode = rec_mode
            self.cal_state.result_rmse = float(metrics.screen_rmse_norm)
            self.cal_state.result_horizontal_acc = float(layout_matrix["horizontal_accuracy"])
            self.cal_state.result_quadrant_acc = float(layout_matrix["quadrant_accuracy"])
            self.cal_state.result_weak_regions = tuple(layout_matrix.get("weak_regions") or ())

            if not qualified_any:
                retained = retain_previous_if_valid(
                    self.loaded_profile,
                    expected_backend=(self.gaze_eng.active_backend if self.gaze_eng else "gazenet_v4_onnx"),
                    expected_camera_signature=self.camera_signature,
                    expected_checkpoint_sha256=(self.gaze_eng.checkpoint_sha256 if self.gaze_eng else ""),
                    expected_screen_geometry=self.screen_geometry,
                )
                self.cal_state.result_state = "FAILED"
                weak_s = ", ".join(self.cal_state.result_weak_regions) or "all regions"
                self.cal_state.result_message = (
                    f"Validation below gate (RMSE {metrics.screen_rmse_norm:.3f}, "
                    f"Horiz {layout_matrix['horizontal_accuracy']:.0%}, Quad {layout_matrix['quadrant_accuracy']:.0%}; "
                    f"weak: {weak_s})."
                )
                self.cal_state.status_text = self.cal_state.result_message
                if retained is not None:
                    self._apply_loaded_profile(retained)
                    self.cal_state.result_message += " Kept previous verified calibration."
                else:
                    self.calibrator = cal  # Diagnostic cursor remains visible even when selection is gated
                    self.cal_state.last_summary = f"{rec_mode} (RMSE={metrics.screen_rmse_norm:.4f})"
                    self.app.set_gaze_qualification(qualified=False, layouts=())
                return

            # Never overwrite an already-verified 4-card calibration with a horizontal-only fallback
            prev_valid = retain_previous_if_valid(
                self.loaded_profile,
                expected_backend=(self.gaze_eng.active_backend if self.gaze_eng else "gazenet_v4_onnx"),
                expected_camera_signature=self.camera_signature,
                expected_checkpoint_sha256=(self.gaze_eng.checkpoint_sha256 if self.gaze_eng else ""),
                expected_screen_geometry=self.screen_geometry,
            )
            if (
                prev_valid is not None
                and bool((prev_valid.get("layout_approvals") or {}).get("focus4_approved"))
                and not bool(layout_matrix.get("focus4_approved"))
            ):
                self._apply_loaded_profile(prev_valid)
                self.cal_state.result_state = "FAILED"
                self.cal_state.result_rmse = float(metrics.screen_rmse_norm)
                self.cal_state.result_horizontal_acc = float(layout_matrix["horizontal_accuracy"])
                self.cal_state.result_quadrant_acc = float(layout_matrix["quadrant_accuracy"])
                self.cal_state.result_weak_regions = tuple(layout_matrix.get("weak_regions") or ())
                self.cal_state.result_message = (
                    f"New 4-card fit did not qualify (Quad {layout_matrix['quadrant_accuracy']:.0%}, "
                    f"RMSE {metrics.screen_rmse_norm:.3f}); kept previous verified 4-card calibration."
                )
                self.cal_state.status_text = "Kept previous verified 4-card calibration"
                return

            dest = self.registry.save_profile(
                cal,
                user_id=self.user_id,
                gaze_backend=(self.gaze_eng.active_backend if self.gaze_eng else "gazenet_v4_onnx"),
                camera_signature=self.camera_signature,
                recommended_mode=rec_mode,
                validation_rmse_norm=float(metrics.screen_rmse_norm),
                validation_ang_deg=float(metrics.estimated_angular_error_deg),
                discrete_fallback_enabled=bool(layout_matrix["discrete_quadrant_fallback"]),
                quadrant_accuracy=float(layout_matrix["quadrant_accuracy"]),
                horizontal_only_approved=bool(layout_matrix["horizontal2_approved"]),
                horizontal_accuracy=float(layout_matrix["horizontal_accuracy"]),
                checkpoint_sha256=(self.gaze_eng.checkpoint_sha256 if self.gaze_eng else ""),
                screen_geometry=self.screen_geometry,
                preprocessing_version=V4_PREPROCESSING,
                calibration_v4_metrics={
                    "selected_calibrator": best_name,
                    "horizontal_accuracy": diag4["horizontal_accuracy"],
                    "vertical_accuracy": diag4["vertical_accuracy"],
                    "quadrant_balanced_accuracy": diag4["quadrant_balanced_accuracy"],
                    "neutral_false_activation": diag4["neutral_false_activation"],
                    "tracking_rejection_rate": rej_rate,
                    "per_card_metrics": diag4["per_card_metrics"],
                    "confusion_matrix": diag4["confusion_matrix"],
                },
                layout_approvals=layout_matrix,
            )
            loaded = self.registry.load_profile(
                user_id=self.user_id,
                gaze_backend=(self.gaze_eng.active_backend if self.gaze_eng else "gazenet_v4_onnx"),
                camera_signature=self.camera_signature,
                checkpoint_sha256=(self.gaze_eng.checkpoint_sha256 if self.gaze_eng else ""),
                screen_geometry=self.screen_geometry,
                preprocessing_version=V4_PREPROCESSING,
            )
            if loaded is not None:
                if self.cal_state.mode in ("four_target", "full_16", "weak_regions") and layout_matrix.get("focus4_approved") and self.app.settings.requested_layout == "guided4":
                    self.app.settings.requested_layout = "reach3"
                self._apply_loaded_profile(loaded)
            self.cal_state.result_state = "QUALIFIED"
            self.cal_state.result_message = (
                f"Calibration ready · {rec_mode} (RMSE {metrics.screen_rmse_norm:.3f}, "
                f"Horiz {layout_matrix['horizontal_accuracy']:.0%}, Quad {layout_matrix['quadrant_accuracy']:.0%})"
            )
            self.cal_state.status_text = f"Calibration saved: {dest.name} -> {rec_mode}"
        except Exception as exc:
            self.cal_state.last_summary = f"ERROR ({type(exc).__name__})"
            self.cal_state.result_state = "ERROR"
            self.cal_state.result_message = f"Calibration error: {type(exc).__name__}: {exc}"
            self.cal_state.status_text = f"Calibration error: {exc}"
