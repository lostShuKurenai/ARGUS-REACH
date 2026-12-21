"""Wireless ESP-01S / Arduino robotics transport, safety gating, and simulated controller."""

from __future__ import annotations

from dataclasses import dataclass
import json
import secrets
import socket
import threading
import time
from typing import Any, Callable, Dict, Optional, Tuple

from src.control.commands import WheelchairCommand

HARDWARE_COMMANDS: Tuple[str, ...] = (
    "HELLO",
    "FORWARD",
    "REVERSE",
    "LEFT",
    "RIGHT",
    "STOP",
    "EMERGENCY_STOP",
    "ARM",
    "DISARM",
    "HEARTBEAT",
    "STATUS",
)

CONNECTION_STATES: Tuple[str, ...] = (
    "SIMULATED",
    "DISCONNECTED",
    "CONNECTING",
    "CONNECTED",
    "FAULT",
)

WHEELCHAIR_TO_WIRE_CMD: Dict[WheelchairCommand, str] = {
    WheelchairCommand.FORWARD: "FORWARD",
    WheelchairCommand.BACKWARD: "REVERSE",
    WheelchairCommand.LEFT: "LEFT",
    WheelchairCommand.RIGHT: "RIGHT",
    WheelchairCommand.STOP: "STOP",
}


@dataclass
class HardwareNetworkConfig:
    """Configurable ESP-01S Wi-Fi AP network settings (no credentials stored)."""

    host: str = "192.168.4.1"
    port: int = 8888
    connect_timeout_s: float = 0.8
    io_timeout_s: float = 0.2
    heartbeat_interval_ms: int = 100
    watchdog_timeout_ms: int = 300
    speed_limit_pwm: int = 140  # 0..255 conservative bench default
    auth_token: Optional[str] = None


@dataclass
class HardwareTelemetry:
    """Live or simulated hardware telemetry from the ESP-01S / Arduino controller."""

    mode: str = "SIMULATION"  # "SIMULATION" | "PHYSICAL"
    is_simulated: bool = True
    connection_state: str = "DISCONNECTED"  # SIMULATED | DISCONNECTED | CONNECTING | CONNECTED | FAULT
    connected: bool = False
    arduino_ready: bool = False
    armed: bool = False
    estop_latched: bool = False
    session_id: str = ""
    capabilities: Tuple[str, ...] = ()
    accepted_movement: str = "STOP"
    acknowledged_command: str = "STOP"
    obstacle_distance_cm: Optional[float] = None
    obstacle_status: str = "CLEAR"  # CLEAR | CAUTION | BLOCKED | FAULT
    sensor_healthy: bool = True
    communication_healthy: bool = False
    latency_ms: float = 0.0
    heartbeat_age_ms: float = 0.0
    firmware_version: str = "unconnected"
    last_ack_seq: int = 0
    rejected_packets: int = 0
    lcd_line1: str = "ARGUS REACH"
    lcd_line2: str = "DISARMED | STOP"
    last_error: Optional[str] = None

    def to_care_fields(self) -> Dict[str, Any]:
        """Return backward-compatible telemetry fields for ARGUS Care."""
        return {
            "robot_connected": bool(self.connected),
            "hardware_mode": self.mode,
            "hardware_is_simulated": bool(self.is_simulated),
            "hardware_connection_state": self.connection_state,
            "hardware_armed": bool(self.armed),
            "accepted_movement": self.accepted_movement,
            "acknowledged_motor_command": self.acknowledged_command,
            "obstacle_distance_cm": self.obstacle_distance_cm,
            "obstacle_status": self.obstacle_status,
            "sensor_health": "OK" if self.sensor_healthy else "FAULT",
            "communication_health": "OK" if self.communication_healthy else "DISCONNECTED",
            "hardware_latency_ms": round(float(self.latency_ms), 2),
            "hardware_heartbeat_age_ms": round(float(self.heartbeat_age_ms), 1),
            "firmware_version": self.firmware_version,
        }


class SimulatedArduinoTransport:
    """Software-in-the-loop ESP-01S + Arduino firmware state machine for bench testing."""

    def __init__(
        self,
        *,
        watchdog_timeout_ms: int = 300,
        caution_cm: float = 40.0,
        block_cm: float = 25.0,
        hysteresis_cm: float = 4.0,
        firmware_version: str = "argus-fw-sim-1.0",
        expected_auth_token: Optional[str] = None,
    ) -> None:
        self.watchdog_timeout_s = max(0.05, watchdog_timeout_ms / 1000.0)
        self.caution_cm = float(caution_cm)
        self.block_cm = float(block_cm)
        self.hysteresis_cm = float(hysteresis_cm)
        self.firmware_version = firmware_version
        self.expected_auth_token = expected_auth_token
        self.connected: bool = False
        self.ready: bool = True
        self.armed: bool = False
        self.estop_latched: bool = False
        self.current_cmd: str = "STOP"
        self.current_speed_pwm: int = 0
        self.last_seq: int = 0
        self.rejected_packets: int = 0
        self.last_rx_s: float = 0.0
        self.obstacle_cm: float = 120.0
        self.sensor_healthy: bool = True
        self.active_session_id: str = ""
        self.capabilities: Tuple[str, ...] = ("WATCHDOG_300MS", "HCSR04", "LCD_16X2", "ESTOP_LATCH")
        self._obstacle_blocked_latched: bool = False
        self._require_fresh_cmd_after_block: bool = False

    def connect(self, now_s: Optional[float] = None) -> bool:
        ts = time.monotonic() if now_s is None else float(now_s)
        self.connected = True
        self.armed = False
        self.current_cmd = "STOP"
        self.current_speed_pwm = 0
        self.last_seq = 0
        self.active_session_id = ""
        self.last_rx_s = ts
        return True

    def disconnect(self) -> None:
        self.connected = False
        self.armed = False
        self.current_cmd = "STOP"
        self.current_speed_pwm = 0
        self.active_session_id = ""

    def reset_arduino(self, now_s: Optional[float] = None) -> None:
        """Simulate an Arduino hardware reset (clears seq, disarms, stops motors)."""
        ts = time.monotonic() if now_s is None else float(now_s)
        self.armed = False
        self.current_cmd = "STOP"
        self.current_speed_pwm = 0
        self.last_seq = 0
        self.active_session_id = ""
        self.last_rx_s = ts

    def set_obstacle_distance(self, distance_cm: Optional[float], *, healthy: bool = True) -> None:
        self.sensor_healthy = bool(healthy)
        if distance_cm is None or distance_cm < 0:
            self.sensor_healthy = False
            self.obstacle_cm = -1.0
        else:
            self.obstacle_cm = float(distance_cm)

    def _evaluate_obstacle(self) -> str:
        if not self.sensor_healthy or self.obstacle_cm < 0:
            self._obstacle_blocked_latched = True
            self._require_fresh_cmd_after_block = True
            return "FAULT"
        if self.obstacle_cm <= self.block_cm:
            self._obstacle_blocked_latched = True
            self._require_fresh_cmd_after_block = True
            return "BLOCKED"
        if self._obstacle_blocked_latched:
            if self.obstacle_cm >= self.block_cm + self.hysteresis_cm:
                self._obstacle_blocked_latched = False
            else:
                return "BLOCKED"
        if self.obstacle_cm <= self.caution_cm:
            return "CAUTION"
        return "CLEAR"

    def tick(self, now_s: Optional[float] = None) -> None:
        """Enforce Arduino communication watchdog and obstacle safety interlock."""
        ts = time.monotonic() if now_s is None else float(now_s)
        if self.connected and self.last_rx_s > 0.0 and (ts - self.last_rx_s) > self.watchdog_timeout_s:
            self.current_cmd = "STOP"
            self.current_speed_pwm = 0
            self.armed = False
        obs = self._evaluate_obstacle()
        if obs in ("BLOCKED", "FAULT") and self.current_cmd == "FORWARD":
            self.current_cmd = "STOP"
            self.current_speed_pwm = 0

    def process_line(self, wire_line: str, now_s: Optional[float] = None) -> Optional[str]:
        """Process one JSON wire frame and return an ACK/telemetry JSON line."""
        ts = time.monotonic() if now_s is None else float(now_s)
        if not self.connected:
            return None
        try:
            frame = json.loads(wire_line.strip())
        except Exception:
            self.rejected_packets += 1
            return None
        seq = int(frame.get("seq", -1))
        cmd = str(frame.get("cmd", "")).upper()
        speed = max(0, min(255, int(frame.get("speed", 0))))
        if cmd not in HARDWARE_COMMANDS and cmd != "RESET_ESTOP":
            self.rejected_packets += 1
            return None
        if seq <= self.last_seq:
            self.rejected_packets += 1
            return None
        if cmd == "HELLO":
            if self.expected_auth_token is not None and frame.get("auth") != self.expected_auth_token:
                self.rejected_packets += 1
                self.armed = False
                self.current_cmd = "STOP"
                return None
            self.active_session_id = str(frame.get("sid") or secrets.token_hex(6))
            self.armed = False
            self.current_cmd = "STOP"
            self.current_speed_pwm = 0
        elif self.active_session_id and frame.get("sid") != self.active_session_id:
            self.rejected_packets += 1
            return None

        self.last_seq = seq
        self.last_rx_s = ts
        obs = self._evaluate_obstacle()

        if cmd == "EMERGENCY_STOP":
            self.estop_latched = True
            self.armed = False
            self.current_cmd = "STOP"
            self.current_speed_pwm = 0
        elif cmd == "RESET_ESTOP":
            self.estop_latched = False
            self.armed = False
            self.current_cmd = "STOP"
            self.current_speed_pwm = 0
            self._require_fresh_cmd_after_block = False
        elif cmd == "DISARM":
            self.armed = False
            self.current_cmd = "STOP"
            self.current_speed_pwm = 0
            self._require_fresh_cmd_after_block = False
        elif cmd == "ARM":
            if not self.estop_latched and self.ready and bool(self.active_session_id):
                self.armed = True
            self.current_cmd = "STOP"
            self.current_speed_pwm = 0
        elif cmd == "STOP":
            self.current_cmd = "STOP"
            self.current_speed_pwm = 0
            self._require_fresh_cmd_after_block = False
        elif cmd in ("HELLO", "HEARTBEAT", "STATUS"):
            pass
        elif cmd in ("FORWARD", "REVERSE", "LEFT", "RIGHT"):
            if self.estop_latched or not self.armed or not self.ready:
                self.current_cmd = "STOP"
                self.current_speed_pwm = 0
            elif cmd == "FORWARD" and (obs in ("BLOCKED", "FAULT") or self._require_fresh_cmd_after_block):
                self.current_cmd = "STOP"
                self.current_speed_pwm = 0
            else:
                self.current_cmd = cmd
                self.current_speed_pwm = speed // 2 if obs == "CAUTION" else speed

        return json.dumps(
            {
                "ack_seq": seq,
                "cmd": self.current_cmd,
                "speed": self.current_speed_pwm,
                "armed": self.armed,
                "estop": self.estop_latched,
                "dist_cm": round(self.obstacle_cm, 1) if self.sensor_healthy else -1.0,
                "obs": obs,
                "sensor_ok": self.sensor_healthy,
                "fw": self.firmware_version,
                "caps": list(self.capabilities),
                "sid": self.active_session_id,
                "ready": self.ready,
            },
            separators=(",", ":"),
        )


class RoboticsHardwareBridge:
    """High-level transport & safety bridge between ARGUS Drive and ESP-01S/Arduino."""

    def __init__(
        self,
        *,
        config: Optional[HardwareNetworkConfig] = None,
        simulated_arduino: Optional[SimulatedArduinoTransport] = None,
        clock_fn: Optional[Callable[[], float]] = None,
    ) -> None:
        self.config = config or HardwareNetworkConfig()
        self._clock = clock_fn or time.monotonic
        self._sim_arduino = simulated_arduino or SimulatedArduinoTransport(
            watchdog_timeout_ms=self.config.watchdog_timeout_ms,
            expected_auth_token=self.config.auth_token,
        )
        self._lock = threading.RLock()
        self._sock: Optional[socket.socket] = None
        self._rx_buffer: str = ""
        self._seq: int = 0
        self._last_tx_s: float = 0.0
        self._last_ack_s: float = 0.0
        self._last_heartbeat_tx_s: float = 0.0
        self._connect_thread: Optional[threading.Thread] = None
        self.telemetry = HardwareTelemetry(
            mode="SIMULATION",
            is_simulated=True,
            connection_state="DISCONNECTED",
        )

    @property
    def mode(self) -> str:
        return self.telemetry.mode

    def set_mode(self, mode: str) -> str:
        norm = mode.strip().upper()
        if norm not in ("SIMULATION", "PHYSICAL"):
            raise ValueError(f"Unsupported hardware mode {mode!r}")
        with self._lock:
            if norm != self.telemetry.mode:
                self.disconnect()
                self.telemetry = HardwareTelemetry(
                    mode=norm,
                    is_simulated=(norm == "SIMULATION"),
                    connection_state="DISCONNECTED",
                )
            return self.telemetry.mode

    def set_speed_limit(self, pwm: int) -> int:
        self.config.speed_limit_pwm = max(40, min(255, int(pwm)))
        return self.config.speed_limit_pwm

    def connect_async(self) -> None:
        """Start non-blocking background connection so the GUI thread never stalls."""
        with self._lock:
            if self._connect_thread is not None and self._connect_thread.is_alive():
                return
            self.telemetry.connection_state = "CONNECTING"
            t = threading.Thread(target=self.connect, daemon=True, name="argus-hw-connect")
            self._connect_thread = t
            t.start()

    def connect(self) -> bool:
        with self._lock:
            now_s = self._clock()
            self.telemetry.last_error = None
            self._seq = 0
            sid = secrets.token_hex(6)
            if self.telemetry.mode == "SIMULATION":
                self._sim_arduino.connect(now_s=now_s)
                self.telemetry.connected = True
                self.telemetry.connection_state = "SIMULATED"
                self.telemetry.armed = False
                self.telemetry.session_id = sid
                self.telemetry.accepted_movement = "STOP"
                self.telemetry.acknowledged_command = "STOP"
                self.telemetry.communication_healthy = True
                self._last_ack_s = now_s
                self._send_wire("HELLO", 0, now_s=now_s)
                return bool(self.telemetry.arduino_ready)

            self.disconnect()
            self.telemetry.connection_state = "CONNECTING"
            try:
                sock = socket.create_connection(
                    (self.config.host, int(self.config.port)),
                    timeout=self.config.connect_timeout_s,
                )
                sock.settimeout(self.config.io_timeout_s)
                self._sock = sock
                self.telemetry.connected = True
                self.telemetry.connection_state = "CONNECTED"
                self.telemetry.armed = False
                self.telemetry.session_id = sid
                self.telemetry.accepted_movement = "STOP"
                self._last_ack_s = now_s
                self._send_wire("HELLO", 0, now_s=now_s)
                return True
            except OSError as exc:
                self.telemetry.connected = False
                self.telemetry.connection_state = "FAULT"
                self.telemetry.communication_healthy = False
                self.telemetry.session_id = ""
                self.telemetry.last_error = f"ESP-01S connect failed: {exc}"
                self._sock = None
                return False

    def disconnect(self) -> None:
        with self._lock:
            if self.telemetry.connected:
                try:
                    self._send_wire("DISARM", 0, now_s=self._clock())
                except Exception:
                    pass
            if self._sock is not None:
                try:
                    self._sock.close()
                except OSError:
                    pass
                self._sock = None
            self._sim_arduino.disconnect()
            self.telemetry.connected = False
            self.telemetry.connection_state = "DISCONNECTED"
            self.telemetry.armed = False
            self.telemetry.arduino_ready = False
            self.telemetry.session_id = ""
            self.telemetry.communication_healthy = False
            self.telemetry.accepted_movement = "STOP"
            self.telemetry.acknowledged_command = "STOP"
            self._update_lcd_preview()

    def arm(self) -> bool:
        with self._lock:
            if not self.telemetry.connected or not self.telemetry.session_id or self.telemetry.estop_latched:
                self.telemetry.armed = False
                return False
            self._send_wire("ARM", 0)
            return self.telemetry.armed

    def disarm(self) -> None:
        with self._lock:
            self.telemetry.accepted_movement = "STOP"
            if self.telemetry.connected:
                self._send_wire("DISARM", 0)
            self.telemetry.armed = False
            self._update_lcd_preview()

    def emergency_stop(self) -> None:
        with self._lock:
            self.telemetry.estop_latched = True
            self.telemetry.armed = False
            self.telemetry.accepted_movement = "STOP"
            if self.telemetry.connected:
                self._send_wire("EMERGENCY_STOP", 0)
            self.telemetry.acknowledged_command = "STOP"
            self._update_lcd_preview()

    def reset_emergency_stop(self) -> None:
        with self._lock:
            self.telemetry.estop_latched = False
            self.telemetry.armed = False
            self.telemetry.accepted_movement = "STOP"
            if self.telemetry.connected:
                self._send_wire("RESET_ESTOP", 0)
            self._update_lcd_preview()

    def send_drive_command(
        self,
        cmd: WheelchairCommand,
        *,
        tracking_valid: bool,
        hand_detected: bool,
        camera_active: bool,
    ) -> str:
        """Send movement command only when all safety gates pass; otherwise force STOP."""
        with self._lock:
            now_s = self._clock()
            wire_cmd = WHEELCHAIR_TO_WIRE_CMD.get(cmd, "STOP")

            if (
                not self.telemetry.connected
                or not self.telemetry.session_id
                or not self.telemetry.communication_healthy
                or not self.telemetry.arduino_ready
                or not self.telemetry.armed
                or self.telemetry.estop_latched
                or not camera_active
                or not tracking_valid
                or not hand_detected
                or (wire_cmd == "FORWARD" and self.telemetry.obstacle_status in ("BLOCKED", "FAULT"))
            ):
                wire_cmd = "STOP"

            self.telemetry.accepted_movement = wire_cmd
            speed = self.config.speed_limit_pwm if wire_cmd != "STOP" else 0
            self._send_wire(wire_cmd, speed, now_s=now_s)
            return self.telemetry.acknowledged_command

    def poll_heartbeat(self) -> None:
        """Maintain periodic heartbeat and detect communication timeouts."""
        with self._lock:
            if not self.telemetry.connected:
                return
            now_s = self._clock()
            if self.telemetry.mode == "SIMULATION":
                self._sim_arduino.tick(now_s=now_s)
            if (now_s - self._last_heartbeat_tx_s) * 1000.0 >= self.config.heartbeat_interval_ms:
                self._send_wire("HEARTBEAT", 0, now_s=now_s)
            age_ms = max(0.0, (now_s - self._last_ack_s) * 1000.0)
            self.telemetry.heartbeat_age_ms = round(age_ms, 1)
            if age_ms > self.config.watchdog_timeout_ms:
                self.telemetry.communication_healthy = False
                self.telemetry.connection_state = "FAULT"
                self.telemetry.armed = False
                self.telemetry.accepted_movement = "STOP"
                self.telemetry.acknowledged_command = "STOP"
                self.telemetry.last_error = f"Heartbeat timeout ({age_ms:.0f} ms)"
            self._update_lcd_preview()

    def _send_wire(self, cmd: str, speed: int, *, now_s: Optional[float] = None) -> None:
        ts = self._clock() if now_s is None else float(now_s)
        self._seq += 1
        self._last_tx_s = ts
        if cmd == "HEARTBEAT":
            self._last_heartbeat_tx_s = ts
        msg: Dict[str, Any] = {
            "seq": self._seq,
            "cmd": cmd,
            "speed": int(speed),
            "ts_ms": int(ts * 1000.0),
            "sid": self.telemetry.session_id,
        }
        if cmd == "HELLO" and self.config.auth_token:
            msg["auth"] = self.config.auth_token
        payload = json.dumps(msg, separators=(",", ":")) + "\n"

        t0 = time.perf_counter()
        ack_line: Optional[str] = None
        if self.telemetry.mode == "SIMULATION":
            ack_line = self._sim_arduino.process_line(payload, now_s=ts)
            self.telemetry.rejected_packets = self._sim_arduino.rejected_packets
        elif self._sock is not None:
            try:
                self._sock.sendall(payload.encode("utf-8"))
                chunk = self._sock.recv(1024).decode("utf-8", errors="replace")
                self._rx_buffer += chunk
                if "\n" in self._rx_buffer:
                    ack_line, self._rx_buffer = self._rx_buffer.split("\n", 1)
            except OSError as exc:
                self.telemetry.communication_healthy = False
                self.telemetry.connection_state = "FAULT"
                self.telemetry.armed = False
                self.telemetry.accepted_movement = "STOP"
                self.telemetry.acknowledged_command = "STOP"
                self.telemetry.last_error = f"UART/Wi-Fi I/O error: {exc}"
                return

        if ack_line:
            self._apply_ack_line(ack_line, rtt_ms=(time.perf_counter() - t0) * 1000.0, now_s=ts)

    def _apply_ack_line(self, line: str, *, rtt_ms: float, now_s: float) -> None:
        try:
            ack = json.loads(line.strip())
        except Exception:
            return
        ack_seq = int(ack.get("ack_seq", 0))
        if ack_seq < self.telemetry.last_ack_seq:
            return
        self.telemetry.last_ack_seq = ack_seq
        self._last_ack_s = now_s
        self.telemetry.communication_healthy = True
        self.telemetry.connection_state = "SIMULATED" if self.telemetry.is_simulated else "CONNECTED"
        self.telemetry.latency_ms = round(rtt_ms, 2)
        self.telemetry.heartbeat_age_ms = 0.0
        self.telemetry.arduino_ready = bool(ack.get("ready", True))
        self.telemetry.armed = bool(ack.get("armed", False))
        self.telemetry.estop_latched = bool(ack.get("estop", False))
        self.telemetry.acknowledged_command = str(ack.get("cmd", "STOP"))
        caps = ack.get("caps")
        if isinstance(caps, list):
            self.telemetry.capabilities = tuple(str(c) for c in caps)
        dist = ack.get("dist_cm", -1.0)
        self.telemetry.obstacle_distance_cm = None if dist is None or float(dist) < 0 else float(dist)
        self.telemetry.obstacle_status = str(ack.get("obs", "CLEAR"))
        self.telemetry.sensor_healthy = bool(ack.get("sensor_ok", True))
        self.telemetry.firmware_version = str(ack.get("fw", "unknown"))
        self._update_lcd_preview()

    def _update_lcd_preview(self) -> None:
        t = self.telemetry
        if t.estop_latched:
            t.lcd_line1 = "EMERGENCY STOP"
            t.lcd_line2 = "RESET REQUIRED"
        elif not t.connected or not t.communication_healthy:
            t.lcd_line1 = "COMM LOST | STOP"
            t.lcd_line2 = "MOTORS DISABLED"
        elif not t.sensor_healthy:
            t.lcd_line1 = "SENSOR FAULT"
            t.lcd_line2 = "FWD BLOCKED"
        else:
            arm_str = "ARM" if t.armed else "DISARM"
            t.lcd_line1 = f"{t.acknowledged_command[:8]} | {arm_str}"[:16]
            dist_str = f"{int(round(t.obstacle_distance_cm)):03d}" if t.obstacle_distance_cm is not None else "---"
            t.lcd_line2 = f"DIST: {dist_str} cm"[:16]
