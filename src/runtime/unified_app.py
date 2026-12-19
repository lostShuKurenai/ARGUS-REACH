"""Unified ARGUS Reach application controller (ASK, DRIVE, CARE, SETTINGS)."""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple
import webbrowser

from src.control import SafetyConfig, SafetyController, WheelchairCommand
from src.hand.hand_v2_numpy import HandGestureEngine, HandGesturePrediction
from src.hardware import DryRunMotorDriver
from src.iot.dashboard import CaregiverDashboardServer
from src.iot.patient_ui import PatientCommunicationController, speak_local_tts
from src.iot.protocol import LocalIoTStateStore
from src.runtime.gaze_boundary import GazeStabilizationBoundary, GazeStabilizationConfig

logger = logging.getLogger(__name__)

SECTIONS: Tuple[str, ...] = ("ASK", "DRIVE", "CARE", "SETTINGS")

ASK_CARD_CATALOG: Dict[str, Tuple[Tuple[str, str], ...]] = {
    "Essentials": (
        ("Water", "पानी (Water)"),
        ("Food", "भोजन (Food)"),
        ("Medicine", "दवा (Medicine)"),
        ("Washroom", "शौचालय (Washroom)"),
        ("Rest", "आराम (Rest)"),
        ("Pain", "दर्द (Pain)"),
        ("Help", "मदद (Help)"),
        ("Call Caregiver", "देखभालकर्ता को बुलाएं (Call Caregiver)"),
    ),
    "Activities": (
        ("Garden", "बगीचा (Garden)"),
        ("Music", "संगीत (Music)"),
        ("Television", "टीवी (Television)"),
        ("Family", "परिवार (Family)"),
        ("Outside", "बाहर (Outside)"),
        ("Sleep", "नींद (Sleep)"),
    ),
    "Responses": (
        ("Yes", "हाँ (Yes)"),
        ("No", "नहीं (No)"),
        ("Next", "अगला (Next)"),
        ("Previous", "पिछला (Previous)"),
        ("Repeat", "दोहराएं (Repeat)"),
        ("Cancel", "रद्द करें (Cancel)"),
    ),
}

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
class UnifiedSettingsState:
    """SETTINGS section state."""

    camera_device: str = "auto"
    gaze_qualified: bool = False
    qualified_layouts: Tuple[str, ...] = ()
    filter_profile: str = "baseline"
    dwell_seconds: float = 1.5
    language: str = "en_hi"
    tts_enabled: bool = True
    tts_volume: float = 1.0
    active_layout: str = "reach3"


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
        gaze_boundary: Optional[GazeStabilizationBoundary] = None,
        hand_engine: Optional[HandGestureEngine] = None,
    ) -> None:
        self.active_section: str = "ASK"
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
        self.hand_engine = hand_engine

        self.estop_latched: bool = False
        self.drive_command: WheelchairCommand = WheelchairCommand.STOP
        self.last_hand_pred: Optional[HandGesturePrediction] = None
        self.last_spoken_label: Optional[str] = None
        self.telemetry = UnifiedTelemetry()
        self.settings = UnifiedSettingsState()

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
            )
            self.care_server.start(background=True)
            self.care_view.local_url = f"http://127.0.0.1:{self.care_server.port}/"
            self.care_view.lan_url = self.care_server.url if enable_lan else None
            self.care_view.access_token = self.care_server.auth_token or ""
            self.care_view.connected = True

    def switch_section(self, section: str) -> str:
        """Switch between ASK, DRIVE, CARE, and SETTINGS."""
        sec = section.upper()
        if sec not in SECTIONS:
            raise ValueError(f"Unknown section {section!r}; expected one of {SECTIONS}")
        self.active_section = sec
        # Safety: leaving DRIVE immediately resets active drive intent to STOP
        if sec != "DRIVE":
            self.drive_command = WheelchairCommand.STOP
            self.motor_driver.send_command(self.safety_controller._make_stop_packet(reason="section_switch_stop", now_s=time.monotonic()))
        return self.active_section

    def set_gaze_qualification(self, *, qualified: bool, layouts: Tuple[str, ...] = ()) -> None:
        """Enable only layouts backed by independently validated gaze calibration."""
        self.settings.gaze_qualified = bool(qualified)
        self.settings.qualified_layouts = tuple(layouts)
        self.patient_ui.allow_gaze_selection = bool(qualified)

    def select_ask_layout(self, layout: str) -> bool:
        """Switch ASK layout only if supported by validated calibration (or non-gaze review)."""
        if self.settings.qualified_layouts and layout not in self.settings.qualified_layouts:
            return False
        self.patient_ui.set_layout_mode(layout)
        self.settings.active_layout = self.patient_ui.layout_mode
        return True

    def dispatch_ask_card(self, label: str, *, source: str = "ui_click") -> bool:
        """Dispatch an ASK card (or Repeat/Cancel) with duplicate prevention & optional TTS."""
        if label == "Repeat" and self.last_spoken_label:
            if self.settings.tts_enabled:
                speak_local_tts(self.last_spoken_label)
            return True
        if label == "Cancel":
            self.patient_ui.pending_confirm_label = None
            self.patient_ui.dwell_elapsed_s = 0.0
            return True
        if label in ("Next", "Previous"):
            return True
        if source == "gaze" and not self.settings.gaze_qualified:
            return False
        self.last_spoken_label = label
        if self.settings.tts_enabled:
            speak_local_tts(label)
        ok, _reason, _rec = self.store.submit_request(
            label,
            source=f"SIMULATED / unified_ask_{source}",
            patient_id="p1",
        )
        return ok

    def step_drive_hand(self, hand_pred: HandGesturePrediction) -> WheelchairCommand:
        """Update DRIVE virtual wheelchair simulation from Hand V2 prediction."""
        self.last_hand_pred = hand_pred
        self.telemetry.hand_latency_ms = round(hand_pred.landmark_ms + hand_pred.infer_ms, 3)

        if hand_pred.emergency_stop or hand_pred.stable_label == "closed_fist":
            self.estop_latched = True
            self.drive_command = WheelchairCommand.STOP
            self.motor_driver.send_command(self.safety_controller.trigger_emergency_stop("hand_closed_fist"))
            return self.drive_command

        if self.estop_latched:
            self.drive_command = WheelchairCommand.STOP
            self.motor_driver.send_command(self.safety_controller.trigger_emergency_stop("estop_latched"))
            return self.drive_command

        if not hand_pred.valid or not hand_pred.hand_detected:
            self.drive_command = WheelchairCommand.STOP
            return self.drive_command

        self.drive_command = _HAND_INTENT_TO_CMD.get(hand_pred.command_intent, WheelchairCommand.STOP)
        return self.drive_command

    def trigger_emergency_stop(self, reason: str = "operator_estop") -> WheelchairCommand:
        """Latch EMERGENCY STOP across all sections."""
        self.estop_latched = True
        self.drive_command = WheelchairCommand.STOP
        self.motor_driver.send_command(self.safety_controller.trigger_emergency_stop(reason))
        return self.drive_command

    def reset_emergency_stop(self) -> None:
        """Explicitly clear latched EMERGENCY STOP."""
        self.estop_latched = False
        self.drive_command = WheelchairCommand.STOP
        self.safety_controller.reset_emergency_stop()
        if self.hand_engine is not None:
            self.hand_engine.reset()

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

    def get_care_history(self, limit: int = 20) -> List[Dict[str, Any]]:
        return self.store.filter_requests()[:limit]

    def refresh_telemetry(self, *, fps: float = 0.0, gaze_latency_ms: float = 0.0) -> UnifiedTelemetry:
        self.telemetry.fps = round(float(fps), 2)
        self.telemetry.gaze_latency_ms = round(float(gaze_latency_ms), 3)
        self.telemetry.ram_mb = _read_process_ram_mb()
        try:
            load1, _, _ = os.getloadavg()
            self.telemetry.cpu_percent = round(min(100.0, (load1 / max(1, os.cpu_count() or 1)) * 100.0), 1)
        except Exception:
            self.telemetry.cpu_percent = 0.0
        return self.telemetry

    def shutdown(self) -> None:
        """Gracefully stop Care server, Hand engine, and motor dry-run driver."""
        if self.care_server is not None:
            self.care_server.stop()
            self.care_view.connected = False
        if self.hand_engine is not None:
            self.hand_engine.close()
        self.motor_driver.close()
