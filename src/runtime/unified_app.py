"""Unified ARGUS Reach application controller (ASK, DRIVE, CARE, SETTINGS)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import json
import logging
import os
from pathlib import Path
import time
from typing import Any, Deque, Dict, List, Optional, Tuple
import webbrowser

from src.camera.carevision import CareVisionClient
from src.control import SafetyConfig, SafetyController, WheelchairCommand
from src.hand.hand_v2_numpy import HandGestureEngine, HandGesturePrediction
from src.hardware import DryRunMotorDriver
from src.hardware.robotics_transport import RoboticsHardwareBridge
from src.iot.dashboard import CaregiverDashboardServer
from src.iot.lan_security import discover_local_lan_ip
from src.iot.patient_ui import PatientCommunicationController, speak_local_tts
from src.iot.protocol import CANONICAL_REQUEST_SCHEMA, LocalIoTStateStore, resolve_canonical_request_type
from src.runtime.gaze_boundary import GazeStabilizationBoundary, GazeStabilizationConfig
from src.runtime.latency_profiler import PipelineLatencyProfiler
from src.runtime.sticky_focus import StickyFocusConfig, StickyFocusController
from src.sim.simulator import DifferentialDriveSimulator, SimulatorState

logger = logging.getLogger(__name__)

SECTIONS: Tuple[str, ...] = ("ASK", "DRIVE", "CARE", "SETTINGS")

ASK_PAGE_GROUPS = (
    ("Essential Needs", ("Water", "Food", "Medicine")),
    ("Health", ("Washroom", "Rest", "Pain")),
    ("Assistance", ("Family", "Help", "Caregiver")),
    ("Activities", ("Garden", "Outside", "Bed")),
    ("Responses", ("Yes", "No", "Repeat")),
    ("Relaxation", ("Music", "Television", "Rest Eyes")),
)
ASK_SIX_PAGES = tuple((*labels, "Next") for _, labels in ASK_PAGE_GROUPS)
ASK_LOCAL_LABELS = {
    "Next": "आगे", "Previous": "पिछला", "Repeat": "दोहराएं",
    "Confirm": "पुष्टि करें", "Cancel": "रद्द करें", "Rest Eyes": "आंखों को आराम दें",
}
ASK_HINDI_OVERRIDES = {"Food": "भोजन", "Medicine": "दवाई", "Caregiver": "देखभालकर्ता", "Bed": "बिस्तर"}


def ask_label_hi(label: str) -> str:
    """Use the caregiver registry for requests and the local labels for controls."""
    if label in ASK_LOCAL_LABELS:
        return ASK_LOCAL_LABELS[label]
    if label in ASK_HINDI_OVERRIDES:
        return ASK_HINDI_OVERRIDES[label]
    canonical, _ = resolve_canonical_request_type(label)
    return str(CANONICAL_REQUEST_SCHEMA[canonical]["label_hi"]).split(" (", 1)[0]


ASK_CARD_CATALOG = {
    category: tuple(
        (label, ask_label_hi(label))
        for group, labels in ASK_PAGE_GROUPS if group == category
        for label in labels
    )
    for category, _ in ASK_PAGE_GROUPS
}
ASK_CARD_CATALOG["Essentials"] = (
    ASK_CARD_CATALOG["Essential Needs"] + ASK_CARD_CATALOG["Health"] + ASK_CARD_CATALOG["Assistance"]
)


_HAND_INTENT_TO_CMD: Dict[str, WheelchairCommand] = {
    "UP": WheelchairCommand.FORWARD,
    "DOWN": WheelchairCommand.BACKWARD,
    "LEFT": WheelchairCommand.LEFT,
    "RIGHT": WheelchairCommand.RIGHT,
    "STOP": WheelchairCommand.STOP,
    "EMERGENCY_STOP": WheelchairCommand.STOP,
    "NONE": WheelchairCommand.STOP,
}


def _read_process_ram_mb() -> float:
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return round(float(parts[1]) / 1024.0, 2)
    except Exception:
        pass
    return 0.0


@dataclass
class UnifiedTelemetry:
    """Live subsystem metrics surfaced in SETTINGS and diagnostics."""

    fps: float = 0.0
    gaze_latency_ms: float = 0.0
    hand_latency_ms: float = 0.0
    cpu_percent: float = 0.0
    ram_mb: float = 0.0


@dataclass
class CareViewState:
    """CARE section state with masked token and optional LAN URL."""

    local_url: str = ""
    lan_url: Optional[str] = None
    access_token: str = ""
    token_visible: bool = False
    connected: bool = False
    port_fallback_used: bool = False
    last_copied: Optional[str] = None

    def masked_token(self) -> str:
        if not self.access_token:
            return "(loopback-only: no token)"
        if self.token_visible:
            return self.access_token
        if len(self.access_token) <= 4:
            return "****"
        return "*" * (len(self.access_token) - 4) + self.access_token[-4:]


@dataclass
class InteractionTraceEntry:
    """Instrumented state transition record for IDLE->HOVER->DWELL->PENDING->RELEASE->CONFIRM/CANCEL->COMPLETED."""

    monotonic_s: float
    state: str
    hovered_label: Optional[str]
    pending_label: Optional[str]
    dwell_elapsed_s: float
    confirmation_remaining_s: Optional[float]
    rejection_reason: Optional[str] = None


@dataclass
class UnifiedSettingsState:
    """SETTINGS section state."""

    camera_device: str = "auto"
    gaze_qualified: bool = False
    qualified_layouts: Tuple[str, ...] = ()
    filter_profile: str = "Original"
    dwell_seconds: float = 1.5
    confirmation_timeout_s: float = 8.0
    language: str = "en_hi"
    tts_enabled: bool = True
    tts_volume: float = 1.0
    active_layout: str = "reach3"
    requested_layout: str = "reach3"
    guided_four_card_enabled: bool = False
    sticky_focus_enabled: bool = True
    discrete_gaze_mode: bool = True
    minimal_cursor: bool = False
    theme: str = "light"
    text_scale_pct: int = 100
    auto_scan_enabled: bool = False
    camera_preview_enabled: bool = False
    simple_mode: bool = False


class ArgusUnifiedApp:
    """Unified 4-section ARGUS Reach application (ASK, DRIVE, CARE, SETTINGS)."""

    def __init__(
        self,
        *,
        db_path: Optional[Path] = None,
        care_host: str = "127.0.0.1",
        care_port: int = 0,
        enable_lan: bool = False,
        auth_token: Optional[str] = None,
        start_care_server: bool = True,
        demo_mode: bool = False,
        gaze_boundary: Optional[GazeStabilizationBoundary] = None,
        hand_engine: Optional[HandGestureEngine] = None,
        settings_path: Optional[Path] = Path("configs/desktop_ui_settings.json"),
        allow_care_port_fallback: bool = True,
    ) -> None:
        self.active_section: str = "ASK"
        self.demo_mode: bool = bool(demo_mode)
        if settings_path is not None and Path(settings_path) == Path("configs/desktop_ui_settings.json") and db_path is not None:
            try:
                import tempfile
                if str(Path(db_path)).startswith(tempfile.gettempdir()):
                    settings_path = Path(db_path).parent / "desktop_ui_settings.json"
            except Exception:
                pass
        self.settings_path: Optional[Path] = Path(settings_path) if settings_path is not None else None
        self.gaze_boundary = gaze_boundary or GazeStabilizationBoundary(GazeStabilizationConfig())
        self.store = LocalIoTStateStore(db_path=db_path or Path("reports/unified_care.db"))
        self.patient_ui = PatientCommunicationController(
            iot_store=self.store,
            layout_mode="reach3",
            dwell_seconds=1.5,
        )
        self.patient_ui.allow_gaze_selection = False
        self.safety_controller = SafetyController(SafetyConfig())
        self.motor_driver = DryRunMotorDriver()  # Physical motors strictly disabled
        self.hardware_bridge = RoboticsHardwareBridge()
        self.carevision = CareVisionClient()
        self.hand_engine = hand_engine
        self.simulator = DifferentialDriveSimulator()
        self.drive_armed: bool = False
        self._last_sim_step_s: Optional[float] = None

        self.estop_latched: bool = False
        self.drive_command: WheelchairCommand = WheelchairCommand.STOP
        self.last_hand_pred: Optional[HandGesturePrediction] = None
        self.last_spoken_label: Optional[str] = None
        self.ask_feedback = ""
        self.telemetry = UnifiedTelemetry()
        self.settings = UnifiedSettingsState()
        self._load_persisted_settings()
        self.latency_profiler = PipelineLatencyProfiler()
        self.sticky_focus = StickyFocusController(StickyFocusConfig(enabled=self.settings.sticky_focus_enabled))
        self.interaction_state: str = "IDLE"
        self.interaction_trace: Deque[InteractionTraceEntry] = deque(maxlen=200)
        self._scan_index: int = 0
        self._last_heartbeat_push_s: float = 0.0
        self._last_synced_ack_ids: Dict[str, str] = {}
        self._last_synced_reply_ts: str = ""
        self._last_synced_resume_seq: int = 0

        self.care_server: Optional[CaregiverDashboardServer] = None
        self.care_view = CareViewState()
        if start_care_server:
            host = "0.0.0.0" if enable_lan else care_host
            self.care_server = CaregiverDashboardServer(
                store=self.store,
                host=host,
                port=care_port,
                enable_lan=enable_lan,
                auth_token=auth_token,
                allow_port_fallback=allow_care_port_fallback,
            )
            self.care_server.start(background=True)
            scheme = "https" if self.care_server.ssl_context is not None else "http"
            self.care_view.local_url = f"{scheme}://127.0.0.1:{self.care_server.port}/"
            if enable_lan:
                lan_ip = discover_local_lan_ip()
                self.care_view.lan_url = f"{scheme}://{lan_ip}:{self.care_server.port}/"
            else:
                self.care_view.lan_url = None
            self.care_view.access_token = self.care_server.auth_token or ""
            self.care_view.connected = True
            self.care_view.port_fallback_used = bool(self.care_server.port_fallback_used)

    def _load_persisted_settings(self) -> None:
        p = self.settings_path
        if p is None or not p.is_file():
            return
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return
        if isinstance(raw.get("theme"), str) and raw["theme"] in ("light", "navy_teal", "dark", "high_contrast"):
            self.settings.theme = "dark" if raw["theme"] == "navy_teal" else raw["theme"]
        if isinstance(raw.get("language"), str) and raw["language"] in ("en_hi", "en", "hi"):
            self.settings.language = raw["language"]
        if isinstance(raw.get("text_scale_pct"), (int, float)) and int(raw["text_scale_pct"]) in (100, 115, 130):
            self.settings.text_scale_pct = int(raw["text_scale_pct"])
        if isinstance(raw.get("dwell_seconds"), (int, float)):
            self.set_dwell_and_timeout(dwell_seconds=float(raw["dwell_seconds"]))
        if isinstance(raw.get("filter_profile"), str):
            try:
                self.set_filter_profile(raw["filter_profile"])
            except Exception:
                pass
        if isinstance(raw.get("requested_layout"), str):
            req = raw["requested_layout"]
            if req in ("reach3", "focus4", "guided4", "reach_horizontal", "horizontal2", "continuous"):
                self.settings.requested_layout = "reach_horizontal" if req == "horizontal2" else req
        if "guided_four_card_enabled" in raw:
            self.settings.guided_four_card_enabled = bool(raw["guided_four_card_enabled"])
        for key in ("tts_enabled", "auto_scan_enabled", "camera_preview_enabled", "simple_mode", "minimal_cursor"):
            if key in raw:
                setattr(self.settings, key, bool(raw[key]))

    def save_settings(self) -> None:
        p = self.settings_path
        if p is None:
            return
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "theme": self.settings.theme,
                "language": self.settings.language,
                "text_scale_pct": int(self.settings.text_scale_pct),
                "dwell_seconds": float(self.settings.dwell_seconds),
                "filter_profile": self.settings.filter_profile,
                "requested_layout": self.settings.requested_layout,
                "guided_four_card_enabled": bool(self.settings.guided_four_card_enabled),
                "tts_enabled": bool(self.settings.tts_enabled),
                "auto_scan_enabled": bool(self.settings.auto_scan_enabled),
                "camera_preview_enabled": bool(self.settings.camera_preview_enabled),
                "simple_mode": bool(self.settings.simple_mode),
                "minimal_cursor": bool(self.settings.minimal_cursor),
            }
            p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        except Exception:
            logger.exception("Failed to save UI settings")

    def reset_settings_to_defaults(self) -> None:
        """Reset UI/interaction preferences to factory release defaults without removing calibration profiles or models."""
        self.settings.theme = "light"
        self.settings.language = "en_hi"
        self.settings.text_scale_pct = 100
        self.set_dwell_and_timeout(dwell_seconds=2.5, confirmation_timeout_s=8.0)
        self.set_filter_profile("Responsive")
        self.settings.tts_enabled = True
        self.settings.auto_scan_enabled = False
        self.settings.camera_preview_enabled = False
        self.settings.simple_mode = True
        self.settings.minimal_cursor = False
        self.settings.guided_four_card_enabled = True
        self.settings.requested_layout = "reach3"
        self.sync_effective_layout()
        self.save_settings()

    def switch_section(self, section: str) -> str:
        """Switch between ASK, DRIVE, CARE, and SETTINGS."""
        sec = section.upper()
        if sec not in SECTIONS:
            raise ValueError(f"Unknown section {section!r}; expected one of {SECTIONS}")
        self.active_section = sec
        # Safety: leaving DRIVE immediately disarms and resets active drive intent to STOP
        if sec != "DRIVE":
            self.drive_armed = False
            self.drive_command = WheelchairCommand.STOP
            self._last_sim_step_s = None
            self.hardware_bridge.disarm()
            self.motor_driver.send_command(self.safety_controller._make_stop_packet(reason="section_switch_stop", now_s=time.monotonic()))
        return self.active_section

    def set_gaze_qualification(self, *, qualified: bool, layouts: Tuple[str, ...] = ()) -> None:
        """Enable only layouts backed by independently validated gaze calibration."""
        self.settings.gaze_qualified = bool(qualified)
        self.settings.qualified_layouts = tuple(layouts)
        self.patient_ui.allow_gaze_selection = bool(qualified)
        self.sync_effective_layout()

    def effective_ask_layout(self) -> Tuple[str, str, str]:
        """Compute (effective_layout, interaction_kind, reason) without bypassing calibration gates."""
        req = self.settings.requested_layout
        qlay = self.settings.qualified_layouts
        if not self.settings.gaze_qualified or not qlay:
            return "", "CALIBRATION_REQUIRED", "Calibration required before gaze selection"
        has_4 = any(x in qlay for x in ("reach3", "focus4", "continuous"))
        has_h = any(x in qlay for x in ("reach_horizontal", "horizontal2"))
        if req in ("reach3", "focus4", "continuous"):
            if req in qlay or (req == "reach3" and has_4):
                eff = req if req in qlay else ("reach3" if "reach3" in qlay else "focus4")
                return eff, "LIVE_FOUR_CARD", ""
            if self.settings.guided_four_card_enabled and has_h:
                return "guided4", "GUIDED_FOUR_CARD", "4-quadrant calibration pending; using Guided 2-step 4-card"
            if has_h:
                return "reach_horizontal", "LIVE_HORIZONTAL", "Four-quadrant calibration has not passed"
        if req == "guided4":
            if has_h or has_4:
                return "guided4", "GUIDED_FOUR_CARD", "Two-step horizontal selection over 2x2 board"
        if req in ("reach_horizontal", "horizontal2") and has_h:
            return "reach_horizontal", "LIVE_HORIZONTAL", ""
        if has_4:
            return ("reach3" if "reach3" in qlay else "focus4"), "LIVE_FOUR_CARD", "Using highest qualified 4-card layout"
        if has_h:
            return "reach_horizontal", "LIVE_HORIZONTAL", "Four-quadrant calibration has not passed"
        return "", "CALIBRATION_REQUIRED", "No qualified layout available"

    def sync_effective_layout(self) -> Tuple[str, str, str]:
        """Align PatientCommunicationController & settings.active_layout with effective qualified mode."""
        prev_layout = self.settings.active_layout
        prev_horiz = bool(self.gaze_boundary.config.horizontal_only)
        eff, kind, reason = self.effective_ask_layout()
        if eff in ("reach3", "focus4", "reach_horizontal", "continuous"):
            self.patient_ui.set_layout_mode(eff)
            self.settings.active_layout = self.patient_ui.layout_mode
        elif eff == "guided4":
            self.patient_ui.set_layout_mode("reach3")
            self.settings.active_layout = "guided4"
        else:
            self.settings.active_layout = "reach_horizontal" if self.settings.gaze_qualified else "reach3"
        new_horiz = self.settings.active_layout in ("reach_horizontal", "horizontal2", "guided4")
        self.gaze_boundary.config = GazeStabilizationConfig(
            filter_profile=self.gaze_boundary.filter_profile,
            clamp_bounds=self.gaze_boundary.config.clamp_bounds,
            horizontal_only=new_horiz,
            allow_gaze_selection=self.settings.gaze_qualified,
            qualified_layouts=self.settings.qualified_layouts,
        )
        if prev_layout != self.settings.active_layout or prev_horiz != new_horiz:
            self.gaze_boundary.reset()
            self.sticky_focus.reset()
        return eff, kind, reason

    def set_filter_profile(self, profile: str) -> str:
        """Switch gaze filter profile (Original, Balanced, Stable, Smooth, Responsive)."""
        canonical = self.gaze_boundary.set_filter_profile(profile)
        self.settings.filter_profile = canonical
        return canonical

    def cycle_filter_profile(self) -> str:
        order = ("Original", "Balanced", "Stable", "Smooth", "Responsive")
        idx = (order.index(self.settings.filter_profile) + 1) % len(order) if self.settings.filter_profile in order else 0
        return self.set_filter_profile(order[idx])

    def set_dwell_and_timeout(self, *, dwell_seconds: Optional[float] = None, confirmation_timeout_s: Optional[float] = None) -> None:
        if dwell_seconds is not None:
            self.settings.dwell_seconds = max(0.5, min(4.0, float(dwell_seconds)))
            self.patient_ui.dwell_seconds = self.settings.dwell_seconds
        if confirmation_timeout_s is not None:
            self.settings.confirmation_timeout_s = max(2.0, min(20.0, float(confirmation_timeout_s)))

    def record_interaction_state(
        self,
        *,
        now_s: Optional[float] = None,
        rejection_reason: Optional[str] = None,
        completed: bool = False,
    ) -> str:
        """Instrument IDLE -> HOVER -> DWELL -> PENDING -> RELEASE -> CONFIRM/CANCEL -> COMPLETED."""
        ts = time.monotonic() if now_s is None else float(now_s)
        ui = self.patient_ui
        conf_rem: Optional[float] = None
        if completed:
            state = "COMPLETED"
        elif ui.pending_confirm_label is not None:
            rem = max(0.0, self.settings.confirmation_timeout_s - max(0.0, ts - getattr(ui, "_pending_started_s", ts)))
            conf_rem = round(rem, 3)
            if ui.gaze_release_target is not None:
                state = "RELEASE"
            elif ui.hovered_label in ("Confirm", "Cancel"):
                state = "CONFIRM/CANCEL"
            else:
                state = "PENDING"
        elif ui.hovered_label is not None and ui.dwell_elapsed_s > 0.0:
            state = "DWELL"
        elif ui.hovered_label is not None:
            state = "HOVER"
        else:
            state = "IDLE"
        self.interaction_state = state
        self.interaction_trace.append(
            InteractionTraceEntry(
                monotonic_s=round(ts, 4),
                state=state,
                hovered_label=ui.hovered_label,
                pending_label=ui.pending_confirm_label,
                dwell_elapsed_s=round(float(ui.dwell_elapsed_s), 3),
                confirmation_remaining_s=conf_rem,
                rejection_reason=rejection_reason,
            )
        )
        return state

    def step_sequential_scan(self) -> Tuple[str, str]:
        """Accessible sequential scanning fallback over ASK cards."""
        flat = [item for items in ASK_CARD_CATALOG.values() for item in items]
        item = flat[self._scan_index % len(flat)]
        self._scan_index = (self._scan_index + 1) % len(flat)
        return item

    def select_ask_layout(self, layout: str) -> bool:
        """Record requested ASK layout and apply only if supported by validated calibration."""
        req = "reach_horizontal" if layout == "horizontal2" else str(layout)
        if req not in ("reach3", "focus4", "guided4", "reach_horizontal", "continuous"):
            return False
        self.settings.requested_layout = req
        if req == "guided4":
            self.settings.guided_four_card_enabled = True
        eff, _kind, _reason = self.sync_effective_layout()
        if req == "guided4":
            return eff == "guided4"
        if not self.settings.gaze_qualified:
            return False
        if layout == "horizontal2" and "horizontal2" in self.settings.qualified_layouts:
            return eff in ("reach_horizontal", "horizontal2")
        if self.settings.qualified_layouts and req not in self.settings.qualified_layouts:
            return False
        return eff == req

    def dispatch_ask_card(self, label: str, *, source: str = "ui_click") -> bool:
        """Dispatch an ASK card (or Repeat/Cancel) with duplicate prevention & optional TTS."""
        self.ask_feedback = ""
        if source == "gaze" and not self.settings.gaze_qualified:
            self.ask_feedback = "Calibrate before using gaze selection."
            return False
        if label == "Repeat":
            if self.last_spoken_label and self.settings.tts_enabled:
                speak_local_tts(self.last_spoken_label)
            elif not self.last_spoken_label:
                self.ask_feedback = "No previous request to repeat."
            return True
        if label == "Cancel":
            self.patient_ui.pending_confirm_label = None
            self.patient_ui.dwell_elapsed_s = 0.0
            return True
        if label in ("Next", "Previous", "Rest Eyes"):
            return True
        try:
            _, request_type = resolve_canonical_request_type(label)
        except ValueError:
            self.ask_feedback = "This option is unavailable. Choose another request."
            return False
        try:
            ok, reason, rec = self.store.submit_request(
                request_type, source=f"SIMULATED / unified_ask_{source}", patient_id="p1",
            )
        except Exception:
            logger.exception("Care request could not be saved")
            self.ask_feedback = "Request could not be saved. Please try again."
            return False
        if not ok:
            self.ask_feedback = ("This request is already pending." if reason == "duplicate_active_request"
                                 else "Request could not be saved. Please try again.")
            return False
        if rec is not None:
            self._last_synced_ack_ids[rec.request_id] = rec.status.value
        self.last_spoken_label = label
        self.ask_feedback = f"{label} request sent to Care."
        if self.settings.tts_enabled:
            speak_local_tts(label)
        return True

    def set_drive_armed(self, armed: bool) -> bool:
        """Arm or disarm virtual wheelchair simulation / hardware bridge (blocked if E-STOP is latched)."""
        if self.estop_latched or self.hardware_bridge.telemetry.estop_latched:
            self.drive_armed = False
            self.drive_command = WheelchairCommand.STOP
            return False
        want_armed = bool(armed)
        if not want_armed:
            self.drive_armed = False
            self.drive_command = WheelchairCommand.STOP
            self.hardware_bridge.disarm()
            self._last_sim_step_s = time.monotonic()
            return False
        if self.hardware_bridge.mode == "PHYSICAL":
            if not self.hardware_bridge.arm():
                self.drive_armed = False
                self.drive_command = WheelchairCommand.STOP
                return False
        elif self.hardware_bridge.telemetry.connected:
            self.hardware_bridge.arm()
        self.drive_armed = True
        self._last_sim_step_s = time.monotonic()
        return self.drive_armed

    def invalidate_drive_on_camera_failure(self, reason: str = "camera_offline") -> WheelchairCommand:
        """Immediately invalidate movement commands and stop motors on camera failure."""
        self.drive_armed = False
        self.drive_command = WheelchairCommand.STOP
        self.motor_driver.send_command(
            self.safety_controller._make_stop_packet(reason=reason, now_s=time.monotonic())
        )
        if self.hardware_bridge.telemetry.connected:
            self.hardware_bridge.disarm()
            self.hardware_bridge.send_drive_command(
                WheelchairCommand.STOP,
                tracking_valid=False,
                hand_detected=False,
                camera_active=False,
            )
        self.step_simulator(camera_active=False)
        return self.drive_command

    def step_simulator(self, *, camera_active: bool = True, now_s: Optional[float] = None) -> SimulatorState:
        """Advance DifferentialDriveSimulator safely with real dt clamping and fault/E-STOP checks."""
        ts = time.monotonic() if now_s is None else float(now_s)
        dt = 0.04 if self._last_sim_step_s is None else max(0.0, min(0.25, ts - self._last_sim_step_s))
        self._last_sim_step_s = ts
        effective_cmd = self.drive_command if (camera_active and self.drive_armed and not self.estop_latched) else WheelchairCommand.STOP
        return self.simulator.step(
            effective_cmd,
            dt,
            simulated_armed=self.drive_armed and camera_active,
            emergency_stop=self.estop_latched,
            mode="HAND_V2",
        )

    def step_drive_hand(self, hand_pred: HandGesturePrediction) -> WheelchairCommand:
        """Update DRIVE virtual wheelchair simulation from Hand V2 prediction."""
        self.last_hand_pred = hand_pred
        self.telemetry.hand_latency_ms = round(hand_pred.landmark_ms + hand_pred.infer_ms, 3)

        if hand_pred.emergency_stop or hand_pred.stable_label == "closed_fist":
            self.estop_latched = True
            self.drive_armed = False
            self.drive_command = WheelchairCommand.STOP
            self.motor_driver.send_command(self.safety_controller.trigger_emergency_stop("hand_closed_fist"))
            self.hardware_bridge.emergency_stop()
            self.step_simulator(camera_active=True)
            return self.drive_command

        if self.estop_latched:
            self.drive_armed = False
            self.drive_command = WheelchairCommand.STOP
            self.motor_driver.send_command(self.safety_controller.trigger_emergency_stop("estop_latched"))
            if self.hardware_bridge.telemetry.connected:
                self.hardware_bridge.send_drive_command(
                    WheelchairCommand.STOP, tracking_valid=False, hand_detected=False, camera_active=True
                )
            self.step_simulator(camera_active=True)
            return self.drive_command

        if not hand_pred.valid or not hand_pred.hand_detected:
            self.drive_command = WheelchairCommand.STOP
            if self.hardware_bridge.telemetry.connected:
                self.hardware_bridge.send_drive_command(
                    WheelchairCommand.STOP, tracking_valid=False, hand_detected=False, camera_active=True
                )
            self.step_simulator(camera_active=True)
            return self.drive_command

        self.drive_command = _HAND_INTENT_TO_CMD.get(hand_pred.command_intent, WheelchairCommand.STOP)
        if self.hardware_bridge.telemetry.connected:
            self.hardware_bridge.poll_heartbeat()
            self.hardware_bridge.send_drive_command(
                self.drive_command,
                tracking_valid=bool(hand_pred.valid),
                hand_detected=bool(hand_pred.hand_detected),
                camera_active=True,
            )
        self.step_simulator(camera_active=True)
        return self.drive_command

    def trigger_emergency_stop(self, reason: str = "operator_estop") -> WheelchairCommand:
        """Latch EMERGENCY STOP across all sections."""
        self.estop_latched = True
        self.drive_armed = False
        self.drive_command = WheelchairCommand.STOP
        self.motor_driver.send_command(self.safety_controller.trigger_emergency_stop(reason))
        self.hardware_bridge.emergency_stop()
        self.step_simulator(camera_active=False)
        return self.drive_command

    def reset_emergency_stop(self) -> None:
        """Explicitly clear latched EMERGENCY STOP and return disarmed."""
        self.estop_latched = False
        self.drive_armed = False
        self.drive_command = WheelchairCommand.STOP
        self.hardware_bridge.reset_emergency_stop()
        self.safety_controller.reset_emergency_stop()
        if self.hand_engine is not None:
            self.hand_engine.reset()
        self.step_simulator(camera_active=False)

    def toggle_care_token_visibility(self) -> bool:
        self.care_view.token_visible = not self.care_view.token_visible
        return self.care_view.token_visible

    def copy_care_url(self) -> str:
        url = self.care_view.lan_url or self.care_view.local_url
        self.care_view.last_copied = url
        return url

    def copy_care_token(self) -> str:
        self.care_view.last_copied = self.care_view.access_token
        return self.care_view.access_token

    def open_care_in_browser(self) -> bool:
        url = self.care_view.lan_url or self.care_view.local_url
        if not url:
            return False
        return bool(webbrowser.open(url))

    def acknowledge_care_request(self, request_id: str) -> bool:
        return self.store.acknowledge_request(request_id) is not None

    def resolve_care_request(self, request_id: str) -> bool:
        status, _rec = self.store.resolve_request_checked(request_id, resolved_by="caregiver_desktop")
        return status == "resolved"

    def get_care_history(self, limit: int = 20) -> List[Dict[str, Any]]:
        return self.store.filter_requests()[:limit]

    def poll_care_updates(self) -> Tuple[Optional[str], bool]:
        """Synchronize caregiver acknowledgements, replies, and resume signals back to patient UI."""
        feedback: Optional[str] = None
        resume_now = False
        for req in self.store.filter_requests()[:12]:
            rid = str(req.get("request_id", ""))
            st = str(req.get("status", "PENDING"))
            prev = self._last_synced_ack_ids.get(rid)
            if rid:
                if prev is not None and prev != st and st in ("ACKNOWLEDGED", "RESOLVED"):
                    verb = "acknowledged" if st == "ACKNOWLEDGED" else "resolved"
                    feedback = f"Caregiver {verb} {req.get('request_type', 'request')}."
                self._last_synced_ack_ids[rid] = st

        snap_mode = dict(getattr(self.store, "_communication_mode", {}) or {})
        res_seq = int(snap_mode.get("rest_eyes_resume_seq", 0))
        if res_seq > self._last_synced_resume_seq:
            self._last_synced_resume_seq = res_seq
            resume_now = True
            feedback = feedback or "Caregiver resumed selection."

        latest_reply = getattr(self.store, "_latest_reply", None)
        if isinstance(latest_reply, dict):
            r_ts = str(latest_reply.get("timestamp_utc", ""))
            r_msg = str(latest_reply.get("message", "")).strip()
            if r_ts and r_ts != self._last_synced_reply_ts and r_msg:
                self._last_synced_reply_ts = r_ts
                feedback = f"Caregiver reply: {r_msg}"

        if feedback:
            self.ask_feedback = feedback
        return feedback, resume_now

    def push_care_heartbeat(self, *, rest_eyes_mode: bool = False, camera_active: bool = True) -> None:
        """Send live privacy-safe status & telemetry to LocalIoTStateStore."""
        safety_state = "EMERGENCY_STOP" if self.estop_latched else ("ARMED" if self.drive_armed else "DISARMED")
        pred = self.last_hand_pred
        sim = self.simulator.snapshot()
        eff_lay, _kind, _reason = self.effective_ask_layout()
        try:
            self.store.update_communication_state(
                layout_mode=eff_lay or self.settings.active_layout,
                rest_eyes_mode=bool(rest_eyes_mode),
                language=self.settings.language,
                dwell_seconds=self.settings.dwell_seconds,
            )
            self.store.update_camera_health(
                status=("OK" if camera_active else "UNAVAILABLE"),
                available=bool(camera_active),
                detail=str(self.settings.camera_device),
            )
            self.store.record_heartbeat(
                {
                    "app_mode": self.active_section,
                    "fps": self.telemetry.fps,
                    "inference_latency_ms": (
                        self.telemetry.hand_latency_ms if self.active_section == "DRIVE" else self.telemetry.gaze_latency_ms
                    ),
                    "tracking_available": bool(camera_active),
                    "calibration_quality": "QUALIFIED" if self.settings.gaze_qualified else "UNCALIBRATED",
                    "hand_model_ok": True,
                    "gaze_model_ok": True,
                    "gaze_backend": "gazenet_v4_onnx",
                    "hand_gesture": (pred.stable_label if pred else "no_hand"),
                    "stable_gesture": (pred.stable_label if pred else "UNKNOWN"),
                    "hand_confidence": (float(pred.confidence) if pred else 0.0),
                    "hand_tracking_available": bool(camera_active and self.active_section == "DRIVE"),
                    "eye_state": "REST_PAUSED" if rest_eyes_mode else ("ACTIVE" if camera_active else "STANDBY"),
                    "gaze_direction": (self.patient_ui.hovered_label or eff_lay or "NONE"),
                    "safety_state": safety_state,
                    "proposed_command": (pred.command_intent if (pred and pred.hand_detected) else "STOP"),
                    "simulated_direction": (sim.active_command.value if hasattr(sim.active_command, "value") else str(sim.active_command)),
                    "armed": bool(self.drive_armed),
                    "emergency_stop": bool(self.estop_latched),
                    "actual_motor_command": "STOP",
                    "active_hand_model": "hand_mlp_v2_selected.npz",
                    **self.hardware_bridge.telemetry.to_care_fields(),
                }
            )
        except Exception:
            logger.debug("Non-fatal Care heartbeat update error", exc_info=True)

    def refresh_telemetry(self, *, fps: float = 0.0, gaze_latency_ms: float = 0.0) -> UnifiedTelemetry:
        self.telemetry.fps = round(float(fps), 2)
        self.telemetry.gaze_latency_ms = round(float(gaze_latency_ms), 3)
        self.telemetry.ram_mb = _read_process_ram_mb()
        try:
            load1, _, _ = os.getloadavg()
            self.telemetry.cpu_percent = round(min(100.0, (load1 / max(1, os.cpu_count() or 1)) * 100.0), 1)
        except Exception:
            self.telemetry.cpu_percent = 0.0
        now_m = time.monotonic()
        if now_m - self._last_heartbeat_push_s >= 0.45:
            self._last_heartbeat_push_s = now_m
            self.push_care_heartbeat()
        return self.telemetry

    def shutdown(self) -> None:
        """Gracefully stop Care server, CareVision, hardware bridge, Hand engine, and motor driver."""
        self.carevision.close()
        self.hardware_bridge.disconnect()
        if self.care_server is not None:
            self.care_server.stop()
            self.care_view.connected = False
        if self.hand_engine is not None:
            self.hand_engine.close()
        self.motor_driver.close()
