# P26.1 Live Gaze Calibration Recovery Report

**Date:** 2026-12-09  
**Status:** **AUTOMATED & INTEGRATION VERIFIED — LIVE OPERATOR VALIDATION PENDING**  
**Physical Motor Output:** Strictly `STOP`

---

## 1. Root-Cause Investigation (Task 1)

1. **Why `BOTTOM_LEFT` got `66.67%` (4/6) and `Mahalanobis` was selected (`approved=False`):**
   - `[4]` calibration previously collected only **1** fixation episode (`10` frames at `0.07s` intervals = `0.70s`) per target in `FIT`, and `select_and_evaluate_four_target_classifiers` used `np.arange(n) % folds == f` for internal CV.
   - Because adjacent `0.07s` frames from a single fixation are nearly identical, `Mahalanobis` (full 7×7 covariance per class) overfit the single-fixation micro-state on CV and missed 2/6 independent `VAL` samples on `BOTTOM_LEFT`.
2. **Why `[T]` Targeted Weak-Region Recovery could not fix `BOTTOM_LEFT` in `[4]` mode:**
   - `cal_four_target_mode` was reset to `False` when `[4]` finished, so pressing `[T]` reverted to 2D grid points and 7-target validation instead of preserving 4-target mode and non-weak validation samples.
   - Sample counting used `sum(1 for item in fit_xy if item == (tx, ty)) >= 10`, which breaks when a target is visited across multiple independent fixation episodes.
3. **Why snapped tile-center coordinates appeared while `d4_clf=NONE` and `conf=0.90`:**
   - `discrete_quadrant_fallback` snapped `raw_xy` to `REACH3_TILE_CENTERS` even when `reach_focus4_approved` was `False` and `active_discrete_classifier` was `None`.
   - `conf=0.90` in `[GAZE_DIAG]` came from the static heuristic in `src/eye/features.py` (`0.65 if partial_occlusion else 0.90`), not from `d4_clf`.
4. **Comparison with P14.1 & P20 Archives (`NRL_Backups`):**
   - Inspected `ARGUS_P14_1_20261208_103419.tar.gz` and `ARGUS_P20_20261208_161840.tar.gz` in `/tmp/p14_1_inspect` and `/tmp/p20_inspect`. P14.1/P20 used synchronous single-pass Ridge regression (`8` fit / `6` val samples) with `focus4`/`horizontal2` layouts. We preserved the current 3-page `reach3` UI and Care IoT while adding multi-episode 4-target FIT, true targeted `[T]` weak-region recovery, and strict approval gating.

---

## 2. Implemented Fixes (Tasks 2–5)

- **Multi-Episode 4-Target Calibration (`scripts/run_argus.py`, `src/gaze/discrete_four_target.py`):**
  - `[4]` now collects **2 independent fixation episodes** per target (`2 × 6 = 12` FIT samples/target) using per-visit `cal_target_samples`, and `select_and_evaluate_four_target_classifiers` splits internal CV by **fixation episode** when both halves contain all 4 classes.
- **Adaptive Weak-Target Recovery (`[T]`) (`scripts/run_argus.py`):**
  - Remembers `cal_last_was_four_target`. When `[T]` is pressed after `[4]`, it preserves all successful `FIT` observations and non-weak `VAL` observations, collects 2 fresh `FIT` episodes + 1 fresh `VAL` episode **only for the weak target(s)** (e.g., `BOTTOM_LEFT`), refits on `FIT`, and evaluates against fresh `VAL`.
- **Honest Diagnostics & No Unapproved Snapping (`scripts/run_argus.py`):**
  - Disables `REACH3_TILE_CENTERS` snapping unless `reach_focus4_approved` is `True` or `active_discrete_classifier` is active.
  - Logs `eye_conf` and `d4_conf` separately in `[GAZE_DIAG]`, plus `cov` and `false_act` in `[CALIB_D4]`.
- **Horizontal Fallback & V1 Option:**
  - `[H]` (3-point Horizontal 2-Option calibration, already verified at `100%` / `0.0275` RMSE in `p001` logs) remains available as an accessible fallback covering all 9 requests.
  - V1 (`gazenet_ds_cnn_onnx`) remains selectable via `bash scripts/launch_argus.sh assist --gaze-backend gazenet_ds_cnn_onnx`.

---

## 3. Live Operator Validation Steps

1. Run `bash scripts/launch_argus.sh assist` (or with `--gaze-backend gazenet_ds_cnn_onnx` to compare V1 vs V4).
2. Press **`[4]`** (quick 4-target calibration, 2 short passes) or **`[C]`** (16-point).
3. If a single target (e.g. `BOTTOM_LEFT`) is `<90%`, press **`[T]`** to recover only that weak target without redoing the other 3.
4. Once `reach4=True` (`d4_clf != NONE`), look at **Food** → dwell `1.5s` → look away briefly (`>0.12s`) → dwell **CONFIRM: Food** → verify **1** Caregiver Smartphone notification + acknowledgement, then test **Water, Washroom, Next, Medicine, Home**.
