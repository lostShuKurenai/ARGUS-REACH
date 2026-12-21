/**
 * ARGUS REACH — Provisional Hardware Configuration
 *
 * IMPORTANT: Pin assignments, I2C address, and serial baudrate are PROVISIONAL.
 * Confirm actual Arduino model, motor driver, ESP-01S firmware/level-shifter,
 * HC-SR04 variant, and 16x2 I2C LCD before finalizing wiring or flashing.
 */

#ifndef ARGUS_HARDWARE_CONFIG_H
#define ARGUS_HARDWARE_CONFIG_H

// Set to 1 ONLY after physical hardware specifications and wiring are verified.
#define ARGUS_HARDWARE_VERIFIED 0

// Serial / ESP-01S UART settings (provisional)
#define ARGUS_USB_DEBUG_BAUD 115200
#define ARGUS_ESP_UART_BAUD 9600
#define ARGUS_ESP_RX_PIN 2   // Arduino RX <- ESP-01S TX (3.3V)
#define ARGUS_ESP_TX_PIN 3   // Arduino TX (5V -> voltage divider/level shifter) -> ESP-01S RX (3.3V)

// Physical Emergency-Stop switch (active LOW with INPUT_PULLUP)
#define ARGUS_ESTOP_PIN 4

// Motor driver pins (PROVISIONAL — verify L298N / BTS7960 / Cytron pinout)
#define ARGUS_MOTOR_L_PWM 5
#define ARGUS_MOTOR_L_DIR1 6
#define ARGUS_MOTOR_L_DIR2 7
#define ARGUS_MOTOR_R_PWM 9
#define ARGUS_MOTOR_R_DIR1 8
#define ARGUS_MOTOR_R_DIR2 10

// HC-SR04 Ultrasonic sensor (PROVISIONAL)
#define ARGUS_US_TRIG_PIN 11
#define ARGUS_US_ECHO_PIN 12
#define ARGUS_US_TIMEOUT_US 25000UL
#define ARGUS_US_INTERVAL_MS 60UL
#define ARGUS_OBS_CAUTION_CM 40.0f
#define ARGUS_OBS_BLOCK_CM 25.0f
#define ARGUS_OBS_HYSTERESIS_CM 4.0f

// 16x2 I2C LCD (PROVISIONAL — verify 0x27 vs 0x3F and 5V/3.3V I2C)
#define ARGUS_LCD_I2C_ADDR 0x27
#define ARGUS_LCD_COLS 16
#define ARGUS_LCD_ROWS 2
#define ARGUS_LCD_UPDATE_MS 200UL

// Safety & Motion Control Timings
#define ARGUS_WATCHDOG_TIMEOUT_MS 300UL
#define ARGUS_RAMP_INTERVAL_MS 20UL
#define ARGUS_RAMP_STEP_PWM 15
#define ARGUS_CAUTION_MAX_PWM 110

#endif  // ARGUS_HARDWARE_CONFIG_H
