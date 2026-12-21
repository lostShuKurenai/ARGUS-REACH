"""Comprehensive Hardware Integration V2 tests (Logitech C930e, ESP/Arduino, CareVision, IoT, Safety)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.camera.carevision import CareVisionClient, is_supported_stream_url, mask_stream_url
from src.camera.devices import CameraDevice, camera_diagnostics, choose_camera
from src.control.commands import WheelchairCommand
from src.gaze.calibration_registry import CalibrationRegistry
from src.hand.hand_v2_numpy import HandGestureEngine, HandGesturePrediction
from src.hardware.robotics_transport import (
    HardwareNetworkConfig,
    RoboticsHardwareBridge,
    SimulatedArduinoTransport,
)
from src.runtime.live_gaze_controller import LiveGazeController
from src.runtime.unified_app import ArgusUnifiedApp


class _FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, dt_s: float) -> float:
        self.now += dt_s
        return self.now


class _StubGazeEng:
    active_backend = "gazenet_v4_onnx"
    checkpoint_sha256 = "stub_sha_v4"

    def initialize(self) -> bool:
        return True


class _UnavailableCapture:
    def isOpened(self) -> bool:
        return False

    def read(self):
        return False, None

    def release(self) -> None:
        return None


class TestHardwareIntegrationV2(unittest.TestCase):
    def test_logitech_c930e_discovery_fallback_override_and_diagnostics(self) -> None:
        internal = CameraDevice(0, "/dev/video0", "HP TrueVision HD Camera", "/dev/v4l/by-id/hp0", "usb0", "CAPTURE", "04f2", "b6f1")
        internal_meta = CameraDevice(1, "/dev/video1", "HP TrueVision HD Camera", "/dev/v4l/by-id/hp1", "usb0", "METADATA_ONLY", "04f2", "b6f1")
        c930e = CameraDevice(2, "/dev/video2", "Logitech Webcam C930e", "/dev/v4l/by-id/usb-046d_Logitech_Webcam_C930e_6522977E-video-index0", "usb2", "CAPTURE", "046d", "0843")
        c930e_meta = CameraDevice(3, "/dev/video3", "Logitech Webcam C930e", "/dev/v4l/by-id/c930e1", "usb2", "METADATA_ONLY", "046d", "0843")

        with patch("src.camera.devices.enumerate_cameras", return_value=[internal, internal_meta, c930e, c930e_meta]):
            chosen = choose_camera(None, None)
            self.assertEqual(chosen, c930e)
            self.assertIn("6522977E-video-index0", chosen.source)

            explicit_hp = choose_camera(0, None)
            self.assertEqual(explicit_hp, internal)

        with patch("src.camera.devices.enumerate_cameras", return_value=[internal, internal_meta]):
            fallback = choose_camera(None, None)
            self.assertEqual(fallback, internal)
            with self.assertRaises(OSError):
                choose_camera(None, None, preferred_name_hint="C930e")

        class _StubCam:
            device = c930e
            actual_width = 640
            actual_height = 480
            requested_width = 640
            requested_height = 480
            reported_fps = 30.0
            requested_fps = 30.0
            measured_fps = 29.8
            reported_fourcc = "MJPG"
            connected = True

        diag = camera_diagnostics(_StubCam(), inference_fps=26.5)
        self.assertEqual(diag["active_name"], "Logitech Webcam C930e")
        self.assertEqual(diag["resolution"], "640x480")
        self.assertEqual(diag["capture_fps"], 29.8)
        self.assertEqual(diag["inference_fps"], 26.5)

    def test_camera_switch_isolates_calibration_and_disarms(self) -> None:
        with tempfile.TemporaryDirectory(prefix="argus_hw_cam_") as tmp:
            app = ArgusUnifiedApp(db_path=Path(tmp) / "cam.db", start_care_server=False, demo_mode=True)
            try:
                ctrl = LiveGazeController(app, camera_signature="640x480_MJPG_internal", screen_geometry="1280x840")
                ctrl.registry = CalibrationRegistry(Path(tmp) / "reg")
                ctrl.gaze_eng = _StubGazeEng()  # type: ignore[assignment]
                app.set_gaze_qualification(qualified=True, layouts=("reach3", "reach_horizontal"))
                app.set_drive_armed(True)
                self.assertTrue(app.drive_armed)

                # Switching to Logitech C930e disarms drive and clears unqualified calibration
                restored = ctrl.handle_camera_switch("640x480_MJPG_device_046d_0843")
                self.assertFalse(restored)
                self.assertFalse(app.drive_armed)
                self.assertFalse(app.settings.gaze_qualified)
            finally:
                app.shutdown()

    def test_transport_auth_commands_watchdog_obstacle_and_lcd(self) -> None:
        clk = _FakeClock(10.0)
        sim = SimulatedArduinoTransport(watchdog_timeout_ms=300, expected_auth_token="tok123")
        bridge = RoboticsHardwareBridge(
            config=HardwareNetworkConfig(watchdog_timeout_ms=300, heartbeat_interval_ms=100, speed_limit_pwm=160, auth_token="tok123"),
            simulated_arduino=sim,
            clock_fn=clk,
        )
        self.assertEqual(bridge.telemetry.connection_state, "DISCONNECTED")
        self.assertTrue(bridge.connect())
        self.assertEqual(bridge.telemetry.connection_state, "SIMULATED")
        self.assertIn("HCSR04", bridge.telemetry.capabilities)
        self.assertFalse(bridge.telemetry.armed)

        # Reject invalid/stale/duplicate seq frames directly on SimulatedArduinoTransport
        prev_rej = sim.rejected_packets
        self.assertIsNone(sim.process_line(json.dumps({"seq": 1, "cmd": "ARM", "sid": bridge.telemetry.session_id}), now_s=clk.now))
        self.assertIsNone(sim.process_line(json.dumps({"seq": 99, "cmd": "BOGUS", "sid": bridge.telemetry.session_id}), now_s=clk.now))
        self.assertGreaterEqual(sim.rejected_packets, prev_rej + 2)

        # Arm & drive all 4 directions + STOP
        self.assertTrue(bridge.arm())
        for cmd, expected in (
            (WheelchairCommand.FORWARD, "FORWARD"),
            (WheelchairCommand.BACKWARD, "REVERSE"),
            (WheelchairCommand.LEFT, "LEFT"),
            (WheelchairCommand.RIGHT, "RIGHT"),
            (WheelchairCommand.STOP, "STOP"),
        ):
            ack = bridge.send_drive_command(cmd, tracking_valid=True, hand_detected=True, camera_active=True)
            self.assertEqual(ack, expected)

        # Obstacle caution (30 cm -> half PWM) and block (<=25 cm -> STOP)
        sim.set_obstacle_distance(30.0, healthy=True)
        self.assertEqual(bridge.send_drive_command(WheelchairCommand.FORWARD, tracking_valid=True, hand_detected=True, camera_active=True), "FORWARD")
        self.assertEqual(sim.current_speed_pwm, 80)

        sim.set_obstacle_distance(20.0, healthy=True)
        self.assertEqual(bridge.send_drive_command(WheelchairCommand.FORWARD, tracking_valid=True, hand_detected=True, camera_active=True), "STOP")
        self.assertEqual(bridge.telemetry.obstacle_status, "BLOCKED")

        # Hysteresis: obstacle clears to 35 cm -> still requires explicit STOP/fresh command (no auto-restart)
        sim.set_obstacle_distance(35.0, healthy=True)
        self.assertEqual(bridge.send_drive_command(WheelchairCommand.FORWARD, tracking_valid=True, hand_detected=True, camera_active=True), "STOP")
        bridge.send_drive_command(WheelchairCommand.STOP, tracking_valid=True, hand_detected=True, camera_active=True)
        self.assertEqual(bridge.send_drive_command(WheelchairCommand.FORWARD, tracking_valid=True, hand_detected=True, camera_active=True), "FORWARD")

        # Sensor fault blocks FORWARD & updates LCD
        sim.set_obstacle_distance(-1.0, healthy=False)
        self.assertEqual(bridge.send_drive_command(WheelchairCommand.FORWARD, tracking_valid=True, hand_detected=True, camera_active=True), "STOP")
        self.assertEqual(bridge.telemetry.lcd_line1, "SENSOR FAULT")

        # Restore sensor, trigger E-STOP latch -> blocks ARM until reset
        sim.set_obstacle_distance(120.0, healthy=True)
        bridge.emergency_stop()
        self.assertEqual(bridge.telemetry.lcd_line1, "EMERGENCY STOP")
        self.assertFalse(bridge.arm())
        bridge.reset_emergency_stop()
        self.assertFalse(bridge.telemetry.armed)
        self.assertTrue(bridge.arm())

        # Watchdog timeout (>300ms without ACK when link drops) -> FAULT & DISARMED
        sim.connected = False
        clk.advance(0.45)
        bridge.poll_heartbeat()
        self.assertEqual(bridge.telemetry.connection_state, "FAULT")
        self.assertFalse(bridge.telemetry.armed)
        self.assertEqual(bridge.telemetry.lcd_line1, "COMM LOST | STOP")

        # Reconnect leaves robot disarmed
        self.assertTrue(bridge.connect())
        self.assertFalse(bridge.telemetry.armed)

    def test_carevision_masking_unavailable_and_clean_disable(self) -> None:
        self.assertEqual(mask_stream_url("rtsp://admin:s3cr3t@192.168.1.50:554/stream1"), "rtsp://admin:****@192.168.1.50:554/stream1")
        self.assertTrue(is_supported_stream_url("rtsp://192.168.1.50:554/h264"))
        self.assertFalse(is_supported_stream_url("ftp://bad"))

        cv_client = CareVisionClient(capture_factory=lambda _u: _UnavailableCapture())
        self.assertFalse(cv_client.status.enabled)
        self.assertEqual(cv_client.status.active_indicator, "DISABLED")
        self.assertTrue(cv_client.enable("rtsp://cam:pw123@192.168.1.55:554/live"))
        # Wait briefly for worker to observe unavailable stream
        import time as _t
        for _ in range(20):
            if cv_client.status.active_indicator == "UNAVAILABLE":
                break
            _t.sleep(0.02)
        self.assertEqual(cv_client.status.active_indicator, "UNAVAILABLE")
        self.assertNotIn("pw123", cv_client.status.masked_url)
        cv_client.disable()
        self.assertFalse(cv_client.status.enabled)
        self.assertEqual(cv_client.status.active_indicator, "DISABLED")

    def test_unified_app_camera_loss_multihand_iot_and_launchers(self) -> None:
        with tempfile.TemporaryDirectory(prefix="argus_hw_app_") as tmp:
            app = ArgusUnifiedApp(db_path=Path(tmp) / "hw.db", start_care_server=False, demo_mode=True)
            try:
                app.hardware_bridge.connect()
                app.set_drive_armed(True)
                self.assertTrue(app.drive_armed)

                # Camera loss immediately invalidates movement & stops
                app.invalidate_drive_on_camera_failure("camera_read_failed")
                self.assertFalse(app.drive_armed)
                self.assertEqual(app.drive_command, WheelchairCommand.STOP)

                # Multi-hand ambiguity keeps STOP
                eng = HandGestureEngine()
                class _Two:
                    hand_landmarks = [
                        [type("Lm", (), {"x": 0.3, "y": 0.5, "z": 0.0})() for _ in range(21)],
                        [type("Lm", (), {"x": 0.7, "y": 0.5, "z": 0.0})() for _ in range(21)],
                    ]
                    handedness = []
                with patch.object(eng._landmarker, "detect_for_video", return_value=_Two()):
                    pred = eng.process_frame(np.zeros((120, 160, 3), dtype=np.uint8), timestamp_ms=1000)
                self.assertEqual(pred.command_intent, "STOP")
                self.assertEqual(app.step_drive_hand(pred), WheelchairCommand.STOP)

                # IoT heartbeat includes backward-compatible hardware fields & keeps actual_motor_command=STOP
                app.push_care_heartbeat(camera_active=True)
                snap = app.store.snapshot()
                self.assertEqual(snap["telemetry"]["actual_motor_command"], "STOP")
                self.assertEqual(snap["telemetry"]["hardware_mode"], "SIMULATION")
                self.assertTrue(snap["telemetry"]["hardware_is_simulated"])
            finally:
                app.shutdown()

        for rel in ("scripts/launch_final_integration_test.sh", "scripts/launch_hardware_integration.sh", "scripts/launch_argus_pi.sh"):
            p = REPO_ROOT / rel
            self.assertTrue(p.is_file(), f"Missing {rel}")
            self.assertTrue(os.access(p, os.X_OK), f"Not executable: {rel}")


if __name__ == "__main__":
    unittest.main()
