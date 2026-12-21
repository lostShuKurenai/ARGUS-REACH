# ARGUS REACH — Arduino Firmware Guide

- **Location:** `firmware/argus_robot_controller/argus_robot_controller.ino` & `hardware_config.h`
- **Safety Guard:** `#define ARGUS_HARDWARE_VERIFIED 0` — **Do NOT set to `1` or flash onto physical hardware until Stage G / P13 specifications are confirmed.**

## Implemented Safety Features
- **Safe Boot & Reset:** Motors disabled (`LOW`/`PWM 0`), `g_armed = false`.
- **300 ms Independent Watchdog:** Automatically stops motors and disarms if no valid frame arrives within `ARGUS_WATCHDOG_TIMEOUT_MS` (`300 ms`).
- **Sequence & Command Validation:** Rejects stale/duplicate `seq`; supports `FORWARD`, `REVERSE`, `LEFT`, `RIGHT`, `STOP`, `EMERGENCY_STOP`, `ARM`, `DISARM`, `HEARTBEAT`, `STATUS`.
- **HC-SR04 Interlock:** `>40 cm` clear, `25–40 cm` reduced PWM (`ARGUS_CAUTION_MAX_PWM`), `<=25 cm` blocks `FORWARD` (`4 cm` hysteresis; requires fresh `STOP`/command — no auto-restart).
- **16x2 I2C LCD:** Non-blocking `200 ms` updates prioritizing `EMERGENCY STOP`, `COMM LOST | STOP`, and `SENSOR FAULT`.
