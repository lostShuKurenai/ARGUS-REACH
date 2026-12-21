# ARGUS REACH — Hardware Safety Protocol

1. **Physical Motor Lock:** `DryRunMotorDriver` keeps `actual_motor_command == "STOP"` in software simulation, and `hardware_config.h` keeps `ARGUS_HARDWARE_VERIFIED 0` until Stage G electrical confirmation.
2. **Multi-Layer Movement Gates:** Physical motion requires ALL of: Physical Prototype mode, authenticated control session (`session_id`), explicit local arming (`armed=True`), healthy `<300 ms` heartbeat, fresh camera frames, valid single-hand tracking, accepted Hand V2 gesture, healthy HC-SR04 sensor (`>25 cm` for `FORWARD`), and no active E-STOP latch.
3. **Priority Rules:** `STOP` overrides movement commands; `EMERGENCY_STOP` overrides every command and latches until explicit manual reset (`DISARMED`).
4. **Remote Caregiver Restriction:** Caregivers can view read-only telemetry on `CARE`, but **cannot** initiate motor movement or remotely clear a physical E-STOP.
5. **Single-Sensor Limitation:** A single forward HC-SR04 cannot protect the sides or rear; never claim full collision avoidance.
6. **Staged Physical Test Sequence:** (1) Network without motors -> (2) Arduino ACK/telemetry -> (3) LCD & HC-SR04 -> (4) Motor driver with wheels lifted -> (5) Low-speed unoccupied miniature robot. **Never test with a person seated on the prototype.**
