# ARGUS REACH — Session Handoff (Permanent Direct Four Cards Startup Fix)

- **Timestamp:** `2026-12-20T21:12:00+05:30`
- **Active Directory:** `/home/dipesh/Documents/Raghav/NRL_ARGUS_REACH_FINAL/integration_staging`
- **Branch:** `upgrade/final-gaze-precision` (new checkpoint after `bfb657ab9891aa7372a4e2ccf1dd929ab039e312`; existing tag `argus-reach-v1.0-prototype` preserved untouched)
- **Pre-Fix Backup:** `_safe_backups/ARGUS_BEFORE_DIRECT4_STARTUP_FIX_20261220_210300` (`CHECKSUM_VERIFY=OK`)
- **Release Backups Preserved:** `ARGUS_FINAL_WORKING_RELEASE_20261220`, `ARGUS_FINAL_WORKING_RELEASE_20261220_FROZEN`
- **Release Promotion:** NOT promoted to `restored_app` (awaiting operator manual acceptance).
- **Motor Safety:** Physical motor output locked to `STOP`.

## Startup Defect & Permanent Fix
1. **CLI Filter Override ([scripts/run_argus_unified.py](file:///home/dipesh/Documents/Raghav/NRL_ARGUS_REACH_FINAL/integration_staging/scripts/run_argus_unified.py)):** `--filter-profile` defaulted to `"Original"` and overwrote `app.settings.filter_profile = boundary.filter_profile`, discarding the persisted `"Responsive"` profile in `configs/desktop_ui_settings.json`. Changed `--filter-profile` default to `None` so persisted settings are preserved unless explicitly overridden, and added `[ARGUS GAZE]` startup logging of profile, requested/effective layout, `HorizontalOnly`, `Filter`, and any fallback reason.
2. **4-Card Profile Protection ([src/runtime/live_gaze_controller.py](file:///home/dipesh/Documents/Raghav/NRL_ARGUS_REACH_FINAL/integration_staging/src/runtime/live_gaze_controller.py)):** Guarded `_finalize_calibration()` so a noisy recalibration that fails `focus4_approved` never overwrites an existing compatible `focus4_approved=True` profile on disk.
3. **Restored Operator Calibration & Settings:** Restored verified `p001` calibration (`RMSE=0.183`, `Horiz=100%`, `Quad=100%`, `focus4_approved=true`) and `configs/desktop_ui_settings.json` (`requested_layout="reach3"`, `filter_profile="Responsive"`).

## Verification
- **Real Launcher (`bash scripts/launch_final_integration_test.sh`, bounded 7s):**
  `[ARGUS GAZE] Profile=LARGE_TARGET_FALLBACK (RMSE=0.1830) | Requested=reach3 | Effective=reach3 (LIVE_FOUR_CARD) | HorizontalOnly=False | Filter=Responsive`
  `CAMERA_FREE`, `Motors=STOP`.
- **Regression Suite** (`test_final_release_restart`, `test_direct_four_card_fix`, `test_final_gaze_precision`, `test_classic_pro_gaze_recovery`): **16/16 PASS** (`7.373s`).
- **Protected Model Checksums:** Verified unchanged.

## Launch Command
```bash
bash scripts/launch_final_integration_test.sh
```
