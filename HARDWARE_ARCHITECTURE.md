# ARGUS REACH — Hardware Integration V2 Architecture

```
[Logitech C930e (046d:0843, /dev/v4l/by-id/...)] --(fallback: Internal Webcam)--> OpenCVCamera (640x480 MJPG, latest frame)
   |
   +--> ASK: Eye Gaze V4 ONNX + 7D Hybrid + CalibrationRegistry (per-camera isolated)
   +--> DRIVE: Hand V2 NumPy MLP (104D, strict single-hand, multi-hand STOP)
           |
           v
   RoboticsHardwareBridge (src/hardware/robotics_transport.py)
   [SIMULATED | DISCONNECTED | CONNECTING | CONNECTED | FAULT]
   [Session ID + Auth Token + Capabilities + Seq + 100ms Heartbeat]
           |
           +--> SIMULATION: SimulatedArduinoTransport (in-process)
           +--> PHYSICAL:   Wi-Fi (192.168.4.1:8888) -> ESP-01S -> UART -> Arduino -> Motors (ARGUS_HARDWARE_VERIFIED=0 guard)
                                                                                 +-> HC-SR04 Ultrasonic (40/25cm + 4cm hyst)
                                                                                 +-> 16x2 I2C LCD + Physical E-STOP

[Optional CareVision IP Camera] (disabled by default, opt-in RTSP/HTTP, masked credentials, independent daemon thread)
   +--> CARE: LocalIoTStateStore + CaregiverDashboardServer (read-only hardware telemetry; cannot drive or clear physical E-STOP)
```
