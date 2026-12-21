# ARGUS REACH — Provisional Wiring Guide

> [!CAUTION]
> **DO NOT WIRE OR POWER MOTORS YET.** Complete Electrical Hardware Confirmation (P13 / Stage G) before generating final pin mappings or energizing any motor driver.

## Mandatory Electrical Safety Rules
1. **3.3V ESP-01S Protection:** ESP-01S (`VCC`, `CH_PD`, `RX`) is strictly 3.3V. Supply from a dedicated regulated 3.3V rail (>= 300 mA) and use a bidirectional logic-level shifter or resistor divider on `Arduino TX -> ESP-01S RX`. **Never connect 5V Arduino TX directly to 3.3V ESP RX.**
2. **Motor & Logic Power Separation:** Power motors from an isolated motor battery through a main fuse and physical E-STOP power cutoff. **Never power motors from Arduino or Raspberry Pi logic pins.**
3. **Common Ground:** Tie logic GND and motor-driver control GND at a single star ground point; add flyback/decoupling capacitors for motor noise immunity.
4. **Provisional Arduino Pins (`firmware/argus_robot_controller/hardware_config.h`):**
   - ESP UART: `RX=2`, `TX=3` (via level shifter, `9600 baud`)
   - Physical E-STOP: `Pin 4` (`INPUT_PULLUP`, active LOW)
   - Left Motor: `PWM=5`, `DIR1=6`, `DIR2=7` | Right Motor: `PWM=9`, `DIR1=8`, `DIR2=10`
   - HC-SR04: `TRIG=11`, `ECHO=12`
   - 16x2 I2C LCD: `SDA/SCL` (`0x27` provisional)
