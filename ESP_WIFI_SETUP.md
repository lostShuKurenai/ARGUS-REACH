# ARGUS REACH — ESP-01S Wi-Fi & Caregiver LAN Setup

## 1. Architecture
`Raspberry Pi / Laptop -> Wi-Fi (192.168.4.1:8888) -> ESP-01S -> UART -> Arduino`

Two firmware modes are supported conceptually (confirm exact ESP-01S firmware before bench test):
1. **ESP AT Firmware** driven by Arduino over UART.
2. **Custom ESP8266 AP + TCP-to-UART Bridge** (`192.168.4.1:8888`, newline-delimited JSON frames).

## 2. Coexistence with Caregiver Dashboard LAN
If the host's single Wi-Fi adapter connects to the ESP-01S AP (`192.168.4.1`), it cannot simultaneously associate with a separate home Wi-Fi router unless one of these setups is used:
1. **Dual Interface (Recommended):** USB Wi-Fi dongle or Ethernet connected to the Caregiver LAN, built-in Wi-Fi connected to the ESP-01S AP.
2. **Shared External Router / Hotspot:** Configure the ESP8266 in Station (STA) mode on the same router as the Caregiver tablet/phone and update the ESP IP in ARGUS Settings (keep Wi-Fi credentials outside Git).
