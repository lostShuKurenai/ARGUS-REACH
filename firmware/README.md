# ARGUS REACH — Independent Arduino Firmware

> **PROVISIONAL HARDWARE NOTICE:** Do **not** flash firmware or connect motors until the exact Arduino model, motor driver, ESP module (AT vs custom firmware), HC-SR04 variant, and 16x2 I2C LCD address/voltage are confirmed.

## Contents
- `argus_robot_controller/hardware_config.h`: Provisional pin assignments, I2C address (`0x27`), baudrates, and safety thresholds (`300 ms` watchdog, `40 cm` caution, `25 cm` block).
- `argus_robot_controller/argus_robot_controller.ino`: Non-blocking Arduino controller implementing:
  - Safe startup/reset (`DISARMED`, `STOP`)
  - `FORWARD`, `REVERSE`, `LEFT`, `RIGHT`, `STOP`, `EMERGENCY_STOP`, `ARM`, `DISARM`, `HEARTBEAT`, `STATUS`, `RESET_ESTOP`
  - Monotonic sequence validation (`seq > last_seq`)
  - `300 ms` communication watchdog
  - Controlled PWM ramping & zero-crossing direction reversal
  - Non-blocking HC-SR04 obstacle interlock with hysteresis (no auto-resume)
  - Physical active-LOW latched E-STOP
  - Non-blocking 16x2 I2C LCD updates
