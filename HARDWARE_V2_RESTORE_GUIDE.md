# ARGUS REACH — Hardware V2 Restore Guide

- **Current Branch:** `feature/hardware-integration-v2`
- **Preserved Software-Only Release:** `upgrade/final-gaze-precision` (`496f25b149a39f5c0df2424d5ae6e2d31e88d12c`) & tag `argus-reach-v1.0-prototype`
- **Preserved Phase 1 Hardware Branch:** `feature/physical-robotics-integration` (`17d2329`)
- **Pre-Hardware-V2 Local Backup:** `/home/dipesh/Documents/Raghav/NRL_ARGUS_REACH_FINAL/_safe_backups/ARGUS_BEFORE_HARDWARE_V2`

## Launchers
- **Original Software Release Launcher (Unchanged):** `bash scripts/launch_final_integration_test.sh`
- **Hardware V2 Launcher (Starts Disarmed in Simulation Mode):** `bash scripts/launch_hardware_integration.sh`
- **Raspberry Pi Launcher:** `bash scripts/launch_argus_pi.sh`

## Rollback to Software-Only Freeze
```bash
cd /home/dipesh/Documents/Raghav/NRL_ARGUS_REACH_FINAL/integration_staging
git checkout upgrade/final-gaze-precision
```
