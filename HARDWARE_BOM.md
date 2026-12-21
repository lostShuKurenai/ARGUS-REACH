# ARGUS REACH — Hardware Bill of Materials (Provisional)

> **Status:** Provisional BOM subject to Stage G / P13 physical hardware confirmation before wiring or flashing.

| Subsystem | Provisional Component | Notes / Confirmation Required |
|---|---|---|
| Host Compute | Existing Laptop (x86_64) or Raspberry Pi (ARM64) | Confirm exact Raspberry Pi model, RAM, OS |
| Primary Camera | **Logitech Webcam C930e** (`046d:0843`) | Verified V4L2 `/dev/v4l/by-id/usb-046d_Logitech_Webcam_C930e_6522977E-video-index0` |
| Secondary Camera (Optional) | Wi-Fi Pan-Tilt IP Camera (`ARGUS CareVision`) | Confirm brand, model, RTSP/ONVIF/HTTP support; disabled by default |
| Wireless Bridge | ESP-01S (ESP8266) + 3.3V Regulator + 5V<->3.3V Level Shifter | **Never connect 5V Arduino TX directly to 3.3V ESP RX** |
| Embedded Controller | Arduino (Uno / Mega / Nano) | Confirm exact board & 5V/3.3V logic |
| Motor Driver | Dual DC Motor Driver (e.g., BTS7960 / Cytron / L298N) | Confirm motor voltage, stall current, and separate motor battery |
| Obstacle Sensor | HC-SR04 Ultrasonic Sensor (Provisional) | Confirm 5V/3.3V variant and mounting height |
| Status Display | 16x2 I2C LCD (PCF8574, `0x27` / `0x3F`) | Confirm I2C address and logic voltage |
| Safety Cutoff | Physical NC/NO E-STOP Switch + Main Battery Fuse | Dedicated hardware power cutoff independent of software |
