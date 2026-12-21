"""P1 Calibration Consistency, Grouped Visit CV Selection, and Degenerate-Mapping Guard.

Preserves the exact 7D hybrid feature contract and Ridge/Huber mappers while:
1. Evaluating candidates via grouped visit CV strictly inside FIT data (excluding VAL from selection).
2. Rejecting degenerate mappings (collapsed axes, near-constant Y, or excessive saturation).
3. Retaining a verified compatible previous profile if a new calibration fails.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.gaze.screen_calibration import (
    IndependentXYRidgeCalibrator,
    LinearRidgeScreenCalibrator,
    RidgeScreenCalibrator,
    RobustHuberScreenCalibrator,
    VerticalCompensatedRidgeCalibrator,
)


@dataclass(frozen=True)
class MappingHealthReport:
    """Diagnostic health check for a fitted screen-calibration mapping."""

    valid: bool
    reason: str
    std_x: float
    std_y: float
    range_x: float
    range_y: float
    saturated_ratio: float


def detect_degenerate_mapping(preds_xy: np.ndarray) -> MappingHealthReport:
    """Reject collapsed axes, near-constant predictions, and excessive edge saturation."""
    arr = np.asarray(preds_xy, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2 or len(arr) < 4 or not np.all(np.isfinite(arr)):
        return MappingHealthReport(False, "non_finite_or_insufficient", 0.0, 0.0, 0.0, 0.0, 1.0)

    std_x = float(np.std(arr[:, 0]))
    std_y = float(np.std(arr[:, 1]))
    range_x = float(np.ptp(arr[:, 0]))
    range_y = float(np.ptp(arr[:, 1]))
    sat = np.any((arr <= 0.01) | (arr >= 0.99), axis=1)
    sat_ratio = float(np.mean(sat))

    if std_x < 0.03 or range_x < 0.08:
        return MappingHealthReport(False, f"collapsed_x_axis(std={std_x:.3f},range={range_x:.3f})", std_x, std_y, range_x, range_y, sat_ratio)
    if std_y < 0.03 or range_y < 0.08:
        return MappingHealthReport(False, f"collapsed_y_axis(std={std_y:.3f},range={range_y:.3f})", std_x, std_y, range_x, range_y, sat_ratio)
    if sat_ratio >= 0.45:
        return MappingHealthReport(False, f"excessive_saturation({sat_ratio:.2f})", std_x, std_y, range_x, range_y, sat_ratio)
    return MappingHealthReport(True, "ok", std_x, std_y, range_x, range_y, sat_ratio)


def _oof_quadrant_accuracy(preds: np.ndarray, targets: np.ndarray) -> Tuple[bool, float]:
    """Return `(has_2d_targets, quadrant_accuracy)` for OOF CV ranking without weakening gates."""
    has_2d = bool(
        np.any(targets[:, 0] < 0.45)
        and np.any(targets[:, 0] > 0.55)
        and np.any(targets[:, 1] < 0.45)
        and np.any(targets[:, 1] > 0.55)
    )
    if not has_2d:
        return False, 1.0
    p_q = (preds[:, 0] >= 0.5).astype(int) + 2 * (preds[:, 1] >= 0.5).astype(int)
    g_q = (targets[:, 0] >= 0.5).astype(int) + 2 * (targets[:, 1] >= 0.5).astype(int)
    return True, float(np.mean(p_q == g_q))


def grouped_visit_cv_select(
    fit_features: np.ndarray,
    fit_targets_xy: np.ndarray,
    visit_ids: Sequence[Any],
    *,
    gaze_backend: str = "gazenet_v4_onnx",
) -> Tuple[str, Any, Dict[str, Any]]:
    """Select the best non-degenerate mapper using grouped visit CV strictly within FIT."""
    X = np.asarray(fit_features, dtype=np.float32)
    Y = np.asarray(fit_targets_xy, dtype=np.float32)
    vids = np.asarray(list(visit_ids))
    unique_visits = list(dict.fromkeys(vids.tolist()))
    unique_targets = len({(round(float(x), 3), round(float(y), 3)) for x, y in Y})
    allow_poly = unique_targets >= 9

    builders: Dict[str, Any] = {
        "vertical_compensated_ridge": lambda: VerticalCompensatedRidgeCalibrator(alpha_x=0.25, alpha_y=0.35),
        "linear_ridge": lambda: LinearRidgeScreenCalibrator(alpha=0.25),
        "independent_xy_ridge": lambda: IndependentXYRidgeCalibrator(alpha_x=0.15, alpha_y=0.35, allow_poly=allow_poly),
    }
    if allow_poly:
        builders["robust_regression"] = lambda: RobustHuberScreenCalibrator(alpha=0.35)
        builders["ridge_regression"] = lambda: RidgeScreenCalibrator(alpha=0.50)

    complexity_rank = {
        "vertical_compensated_ridge": 0,
        "linear_ridge": 1,
        "independent_xy_ridge": 2,
        "robust_regression": 3,
        "ridge_regression": 4,
    }

    def _fit_candidate(make_fn: Any, fx: np.ndarray, fy: np.ndarray, fg: np.ndarray) -> Any:
        cand = make_fn()
        if isinstance(cand, VerticalCompensatedRidgeCalibrator):
            return cand.fit(fx, fy, groups=fg)
        return cand.fit(fx, fy)

    cv_scores: Dict[str, Dict[str, Any]] = {}
    has_2d = False
    if len(unique_visits) >= 3:
        for name, make_fn in builders.items():
            oof_preds: List[np.ndarray] = []
            oof_targets: List[np.ndarray] = []
            for hold_v in unique_visits:
                tr_mask = vids != hold_v
                va_mask = vids == hold_v
                if int(np.sum(tr_mask)) < 4 or int(np.sum(va_mask)) < 1:
                    continue
                cal = _fit_candidate(make_fn, X[tr_mask], Y[tr_mask], vids[tr_mask])
                oof_preds.append(cal.predict(X[va_mask]))
                oof_targets.append(Y[va_mask])
            if not oof_preds:
                continue
            pred_all = np.vstack(oof_preds)
            tgt_all = np.vstack(oof_targets)
            health = detect_degenerate_mapping(pred_all)
            rmse = float(np.sqrt(np.mean(np.sum((pred_all - tgt_all) ** 2, axis=1))))
            v_rmse = float(np.sqrt(np.mean((pred_all[:, 1] - tgt_all[:, 1]) ** 2)))
            has_2d, q_acc = _oof_quadrant_accuracy(pred_all, tgt_all)
            cv_scores[name] = {
                "rmse_norm": round(rmse, 5),
                "vertical_rmse_norm": round(v_rmse, 5),
                "quadrant_acc": round(q_acc, 4),
                "healthy": health.valid,
                "reason": health.reason,
            }

    def _rank_key(k: str) -> Tuple[Any, ...]:
        s = cv_scores[k]
        q_ok = (0 if s["quadrant_acc"] >= 0.85 else 1) if has_2d else 0
        q_pen = -min(s["quadrant_acc"], 0.95) if has_2d else 0.0
        return (
            q_ok,
            round(q_pen, 3),
            round(s["rmse_norm"], 3),
            complexity_rank.get(k, 9),
            round(s["vertical_rmse_norm"], 4),
        )

    healthy_names = [k for k, v in cv_scores.items() if v["healthy"]]
    if healthy_names:
        best_name = min(healthy_names, key=_rank_key)
    elif cv_scores:
        best_name = min(cv_scores.keys(), key=_rank_key)
    else:
        best_name = "vertical_compensated_ridge"

    final_cal = _fit_candidate(builders[best_name], X, Y, vids)
    final_cal.gaze_backend = str(gaze_backend)
    return best_name, final_cal, cv_scores


def retain_previous_if_valid(
    previous_profile: Optional[Dict[str, Any]],
    *,
    expected_backend: str,
    expected_camera_signature: str,
    expected_checkpoint_sha256: str,
    expected_screen_geometry: str,
) -> Optional[Dict[str, Any]]:
    """Retain a verified previous calibration if the new attempt failed and compatibility holds."""
    if not previous_profile:
        return None
    approvals = previous_profile.get("layout_approvals") or {}
    rec_mode = str(previous_profile.get("recommended_mode", ""))
    approved = bool(
        previous_profile.get("approved")
        or approvals.get("horizontal2_approved")
        or approvals.get("focus4_approved")
        or approvals.get("continuous_2d_approved")
        or rec_mode in ("HORIZONTAL_ONLY", "DISCRETE_4_QUADRANT", "CONTINUOUS_CURSOR")
    )
    if not approved:
        return None
    if previous_profile.get("gaze_backend") != expected_backend:
        return None
    if previous_profile.get("camera_signature") != expected_camera_signature:
        return None
    if previous_profile.get("checkpoint_sha256") != expected_checkpoint_sha256:
        return None
    if previous_profile.get("screen_geometry") != expected_screen_geometry:
        return None
    return previous_profile
