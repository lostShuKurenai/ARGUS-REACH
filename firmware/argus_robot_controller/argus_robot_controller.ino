/**
 * ARGUS REACH — Arduino Motor, Ultrasonic, LCD & ESP-01S Safety Controller
 *
 * Non-blocking embedded firmware with:
 * - Safe boot/reset (motors disabled)
 * - 300 ms communication watchdog
 * - Sequence-number validation (duplicate/stale rejection)
 * - Controlled PWM ramping & safe direction reversal
 * - Non-blocking HC-SR04 obstacle interlock with hysteresis (no auto-resume)
 * - Physical & software latched Emergency Stop
 * - Non-blocking 16x2 I2C LCD status updates
 */

#include <Arduino.h>
#include <Wire.h>
#include <SoftwareSerial.h>
#include <LiquidCrystal_I2C.h>
#include "hardware_config.h"

SoftwareSerial espSerial(ARGUS_ESP_RX_PIN, ARGUS_ESP_TX_PIN);
LiquidCrystal_I2C lcd(ARGUS_LCD_I2C_ADDR, ARGUS_LCD_COLS, ARGUS_LCD_ROWS);

enum MotionState {
  MOTION_STOP = 0,
  MOTION_FORWARD,
  MOTION_REVERSE,
  MOTION_LEFT,
  MOTION_RIGHT
};

enum ObstacleState {
  OBS_CLEAR = 0,
  OBS_CAUTION,
  OBS_BLOCKED,
  OBS_FAULT
};

// Controller state
static bool g_armed = false;
static bool g_estop_latched = false;
static bool g_require_fresh_cmd_after_block = false;
static bool g_obs_blocked_latched = false;

static MotionState g_target_motion = MOTION_STOP;
static MotionState g_actual_motion = MOTION_STOP;
static int g_target_pwm = 0;
static int g_current_pwm = 0;

static long g_last_seq = 0;
static unsigned long g_last_rx_ms = 0;
static unsigned long g_last_ramp_ms = 0;
static unsigned long g_last_us_ms = 0;
static unsigned long g_last_lcd_ms = 0;

static float g_filtered_dist_cm = 120.0f;
static bool g_sensor_healthy = true;
static ObstacleState g_obs_state = OBS_CLEAR;

static char g_rx_buf[128];
static uint8_t g_rx_len = 0;

static const char* motionToStr(MotionState m) {
  switch (m) {
    case MOTION_FORWARD: return "FORWARD";
    case MOTION_REVERSE: return "REVERSE";
    case MOTION_LEFT:    return "LEFT";
    case MOTION_RIGHT:   return "RIGHT";
    default:             return "STOP";
  }
}

static const char* obsToStr(ObstacleState o) {
  switch (o) {
    case OBS_CAUTION: return "CAUTION";
    case OBS_BLOCKED: return "BLOCKED";
    case OBS_FAULT:   return "FAULT";
    default:          return "CLEAR";
  }
}

static void applyMotorPins(MotionState m, int pwm) {
  int clamped = constrain(pwm, 0, 255);
  if (g_estop_latched || !g_armed || m == MOTION_STOP || clamped == 0) {
    digitalWrite(ARGUS_MOTOR_L_DIR1, LOW);
    digitalWrite(ARGUS_MOTOR_L_DIR2, LOW);
    digitalWrite(ARGUS_MOTOR_R_DIR1, LOW);
    digitalWrite(ARGUS_MOTOR_R_DIR2, LOW);
    analogWrite(ARGUS_MOTOR_L_PWM, 0);
    analogWrite(ARGUS_MOTOR_R_PWM, 0);
    g_actual_motion = MOTION_STOP;
    g_current_pwm = 0;
    return;
  }

  switch (m) {
    case MOTION_FORWARD:
      digitalWrite(ARGUS_MOTOR_L_DIR1, HIGH);
      digitalWrite(ARGUS_MOTOR_L_DIR2, LOW);
      digitalWrite(ARGUS_MOTOR_R_DIR1, HIGH);
      digitalWrite(ARGUS_MOTOR_R_DIR2, LOW);
      break;
    case MOTION_REVERSE:
      digitalWrite(ARGUS_MOTOR_L_DIR1, LOW);
      digitalWrite(ARGUS_MOTOR_L_DIR2, HIGH);
      digitalWrite(ARGUS_MOTOR_R_DIR1, LOW);
      digitalWrite(ARGUS_MOTOR_R_DIR2, HIGH);
      break;
    case MOTION_LEFT:
      digitalWrite(ARGUS_MOTOR_L_DIR1, LOW);
      digitalWrite(ARGUS_MOTOR_L_DIR2, HIGH);
      digitalWrite(ARGUS_MOTOR_R_DIR1, HIGH);
      digitalWrite(ARGUS_MOTOR_R_DIR2, LOW);
      break;
    case MOTION_RIGHT:
      digitalWrite(ARGUS_MOTOR_L_DIR1, HIGH);
      digitalWrite(ARGUS_MOTOR_L_DIR2, LOW);
      digitalWrite(ARGUS_MOTOR_R_DIR1, LOW);
      digitalWrite(ARGUS_MOTOR_R_DIR2, HIGH);
      break;
    default:
      break;
  }
  analogWrite(ARGUS_MOTOR_L_PWM, clamped);
  analogWrite(ARGUS_MOTOR_R_PWM, clamped);
  g_actual_motion = m;
}

static void hardStopMotors() {
  g_target_motion = MOTION_STOP;
  g_target_pwm = 0;
  g_current_pwm = 0;
  applyMotorPins(MOTION_STOP, 0);
}

static void latchEmergencyStop() {
  g_estop_latched = true;
  g_armed = false;
  hardStopMotors();
}

static void updateUltrasonic(unsigned long now_ms) {
  if (now_ms - g_last_us_ms < ARGUS_US_INTERVAL_MS) return;
  g_last_us_ms = now_ms;

  digitalWrite(ARGUS_US_TRIG_PIN, LOW);
  delayMicroseconds(2);
  digitalWrite(ARGUS_US_TRIG_PIN, HIGH);
  delayMicroseconds(10);
  digitalWrite(ARGUS_US_TRIG_PIN, LOW);

  unsigned long duration = pulseIn(ARGUS_US_ECHO_PIN, HIGH, ARGUS_US_TIMEOUT_US);
  if (duration == 0) {
    g_sensor_healthy = false;
    g_obs_state = OBS_FAULT;
    g_obs_blocked_latched = true;
    g_require_fresh_cmd_after_block = true;
    return;
  }

  float raw_cm = (duration * 0.0343f) * 0.5f;
  if (raw_cm < 2.0f || raw_cm > 400.0f) {
    g_sensor_healthy = false;
    g_obs_state = OBS_FAULT;
    g_obs_blocked_latched = true;
    g_require_fresh_cmd_after_block = true;
    return;
  }

  g_sensor_healthy = true;
  g_filtered_dist_cm = 0.6f * g_filtered_dist_cm + 0.4f * raw_cm;

  if (g_filtered_dist_cm <= ARGUS_OBS_BLOCK_CM) {
    g_obs_blocked_latched = true;
    g_require_fresh_cmd_after_block = true;
    g_obs_state = OBS_BLOCKED;
  } else if (g_obs_blocked_latched) {
    if (g_filtered_dist_cm >= (ARGUS_OBS_BLOCK_CM + ARGUS_OBS_HYSTERESIS_CM)) {
      g_obs_blocked_latched = false;
      g_obs_state = (g_filtered_dist_cm <= ARGUS_OBS_CAUTION_CM) ? OBS_CAUTION : OBS_CLEAR;
    } else {
      g_obs_state = OBS_BLOCKED;
    }
  } else if (g_filtered_dist_cm <= ARGUS_OBS_CAUTION_CM) {
    g_obs_state = OBS_CAUTION;
  } else {
    g_obs_state = OBS_CLEAR;
  }
}

static void updateMotorRamp(unsigned long now_ms) {
  if (g_estop_latched || !g_armed) {
    hardStopMotors();
    return;
  }
  if (g_target_motion == MOTION_FORWARD && (g_obs_state == OBS_BLOCKED || g_obs_state == OBS_FAULT)) {
    hardStopMotors();
    return;
  }
  if (now_ms - g_last_ramp_ms < ARGUS_RAMP_INTERVAL_MS) return;
  g_last_ramp_ms = now_ms;

  int effective_target_pwm = g_target_pwm;
  if (g_obs_state == OBS_CAUTION && g_target_motion == MOTION_FORWARD) {
    effective_target_pwm = min(effective_target_pwm, ARGUS_CAUTION_MAX_PWM);
  }

  // Safe direction reversal: ramp down to 0 before changing direction
  if (g_actual_motion != g_target_motion && g_current_pwm > 0) {
    g_current_pwm = max(0, g_current_pwm - ARGUS_RAMP_STEP_PWM);
    applyMotorPins(g_actual_motion, g_current_pwm);
    return;
  }

  if (g_current_pwm < effective_target_pwm) {
    g_current_pwm = min(effective_target_pwm, g_current_pwm + ARGUS_RAMP_STEP_PWM);
  } else if (g_current_pwm > effective_target_pwm) {
    g_current_pwm = max(effective_target_pwm, g_current_pwm - ARGUS_RAMP_STEP_PWM);
  }
  applyMotorPins(g_target_motion, g_current_pwm);
}

static void updateLcd(unsigned long now_ms) {
  if (now_ms - g_last_lcd_ms < ARGUS_LCD_UPDATE_MS) return;
  g_last_lcd_ms = now_ms;

  lcd.setCursor(0, 0);
  if (g_estop_latched) {
    lcd.print("EMERGENCY STOP  ");
    lcd.setCursor(0, 1);
    lcd.print("RESET REQUIRED  ");
    return;
  }
  if ((now_ms - g_last_rx_ms) > ARGUS_WATCHDOG_TIMEOUT_MS) {
    lcd.print("COMM LOST | STOP");
    lcd.setCursor(0, 1);
    lcd.print("MOTORS DISABLED ");
    return;
  }
  if (!g_sensor_healthy) {
    lcd.print("SENSOR FAULT    ");
    lcd.setCursor(0, 1);
    lcd.print("FWD BLOCKED     ");
    return;
  }

  char line1[17];
  char line2[17];
  snprintf(line1, sizeof(line1), "%-8s | %-5s", motionToStr(g_actual_motion), g_armed ? "ARM" : "DISRM");
  snprintf(line2, sizeof(line2), "DIST: %03d cm    ", (int)(g_filtered_dist_cm + 0.5f));
  lcd.print(line1);
  lcd.setCursor(0, 1);
  lcd.print(line2);
}

static void sendAck(long seq) {
  char out[192];
  int dist_int = g_sensor_healthy ? (int)(g_filtered_dist_cm * 10.0f) : -10;
  snprintf(
      out,
      sizeof(out),
      "{\"ack_seq\":%ld,\"cmd\":\"%s\",\"speed\":%d,\"armed\":%s,\"estop\":%s,"
      "\"dist_cm\":%d.%d,\"obs\":\"%s\",\"sensor_ok\":%s,\"fw\":\"argus-ino-1.0\",\"ready\":true}\n",
      seq,
      motionToStr(g_actual_motion),
      g_current_pwm,
      g_armed ? "true" : "false",
      g_estop_latched ? "true" : "false",
      dist_int / 10,
      abs(dist_int % 10),
      obsToStr(g_obs_state),
      g_sensor_healthy ? "true" : "false"
  );
  espSerial.print(out);
}

static void handleCommandLine(const char* line, unsigned long now_ms) {
  // Minimal zero-allocation JSON field extraction for seq, cmd, speed
  const char* seq_p = strstr(line, "\"seq\":");
  const char* cmd_p = strstr(line, "\"cmd\":\"");
  if (!seq_p || !cmd_p) return;

  long seq = atol(seq_p + 6);
  if (seq <= g_last_seq) return;  // Reject duplicate or stale commands
  g_last_seq = seq;
  g_last_rx_ms = now_ms;

  char cmd[24] = {0};
  const char* cmd_start = cmd_p + 7;
  const char* cmd_end = strchr(cmd_start, '"');
  if (!cmd_end) return;
  size_t len = min((size_t)(cmd_end - cmd_start), sizeof(cmd) - 1);
  memcpy(cmd, cmd_start, len);
  cmd[len] = '\0';

  int speed = 0;
  const char* spd_p = strstr(line, "\"speed\":");
  if (spd_p) speed = constrain(atoi(spd_p + 8), 0, 255);

  if (strcmp(cmd, "EMERGENCY_STOP") == 0) {
    latchEmergencyStop();
  } else if (strcmp(cmd, "RESET_ESTOP") == 0) {
    g_estop_latched = false;
    g_armed = false;
    hardStopMotors();
  } else if (strcmp(cmd, "DISARM") == 0) {
    g_armed = false;
    hardStopMotors();
  } else if (strcmp(cmd, "ARM") == 0) {
    if (!g_estop_latched) {
      g_armed = true;
    }
    hardStopMotors();
  } else if (strcmp(cmd, "STOP") == 0) {
    g_require_fresh_cmd_after_block = false;
    g_target_motion = MOTION_STOP;
    g_target_pwm = 0;
  } else if (strcmp(cmd, "HEARTBEAT") == 0 || strcmp(cmd, "STATUS") == 0) {
    // Keepalive / telemetry poll
  } else if (g_armed && !g_estop_latched) {
    if (strcmp(cmd, "FORWARD") == 0) {
      if (g_obs_state != OBS_BLOCKED && g_obs_state != OBS_FAULT) {
        g_require_fresh_cmd_after_block = false;
        g_target_motion = MOTION_FORWARD;
        g_target_pwm = speed;
      } else {
        hardStopMotors();
      }
    } else if (strcmp(cmd, "REVERSE") == 0) {
      g_target_motion = MOTION_REVERSE;
      g_target_pwm = speed;
    } else if (strcmp(cmd, "LEFT") == 0) {
      g_target_motion = MOTION_LEFT;
      g_target_pwm = speed;
    } else if (strcmp(cmd, "RIGHT") == 0) {
      g_target_motion = MOTION_RIGHT;
      g_target_pwm = speed;
    }
  }
  sendAck(seq);
}

void setup() {
  pinMode(ARGUS_MOTOR_L_PWM, OUTPUT);
  pinMode(ARGUS_MOTOR_L_DIR1, OUTPUT);
  pinMode(ARGUS_MOTOR_L_DIR2, OUTPUT);
  pinMode(ARGUS_MOTOR_R_PWM, OUTPUT);
  pinMode(ARGUS_MOTOR_R_DIR1, OUTPUT);
  pinMode(ARGUS_MOTOR_R_DIR2, OUTPUT);
  hardStopMotors();

  pinMode(ARGUS_ESTOP_PIN, INPUT_PULLUP);
  pinMode(ARGUS_US_TRIG_PIN, OUTPUT);
  pinMode(ARGUS_US_ECHO_PIN, INPUT);

  Serial.begin(ARGUS_USB_DEBUG_BAUD);
  espSerial.begin(ARGUS_ESP_UART_BAUD);

  lcd.init();
  lcd.backlight();
  lcd.setCursor(0, 0);
  lcd.print("ARGUS REACH     ");
  lcd.setCursor(0, 1);
  lcd.print("BOOT SAFE STOP  ");

  g_last_rx_ms = millis();
}

void loop() {
  unsigned long now_ms = millis();

  // Physical E-STOP check (active LOW)
  if (digitalRead(ARGUS_ESTOP_PIN) == LOW) {
    latchEmergencyStop();
  }

  // Non-blocking serial read from ESP-01S
  while (espSerial.available() > 0) {
    char c = (char)espSerial.read();
    if (c == '\n') {
      g_rx_buf[g_rx_len] = '\0';
      handleCommandLine(g_rx_buf, now_ms);
      g_rx_len = 0;
    } else if (c != '\r' && g_rx_len < sizeof(g_rx_buf) - 1) {
      g_rx_buf[g_rx_len++] = c;
    }
  }

  // Communication watchdog (300 ms)
  if ((now_ms - g_last_rx_ms) > ARGUS_WATCHDOG_TIMEOUT_MS) {
    g_armed = false;
    hardStopMotors();
  }

  updateUltrasonic(now_ms);
  updateMotorRamp(now_ms);
  updateLcd(now_ms);
}
