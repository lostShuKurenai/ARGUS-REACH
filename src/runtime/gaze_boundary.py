"""P0/P1 Gaze Stabilization Boundary & Timestamp-Aware Adaptive One Euro Filter.

Preserves V4 ONNX, 7D hybrid features, Ridge calibration, and raw coordinates.
Provides four selectable post-mapping filter profiles:
  1. Original   - historical baseline One Euro parameters
  2. Balanced   - moderate adaptive smoothing
  3. Stable     - stronger fixation stabilization (lower vertical cutoff)
  4. Responsive - lower movement latency
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import time
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class FilterProfileParams:
    """Axis-independent One Euro + deadzone + outlier parameters."""

    name: str
    min_cutoff_x: float
    min_cutoff_y: float
    beta_x: float
    beta_y: float
    d_cutoff: float
    deadzone_x: float
    deadzone_y: float
    outlier_jump_norm: float


FILTER_PROFILES: Dict[str, FilterProfileParams] = {
    "Original": FilterProfileParams(
        name="Original",
        min_cutoff_x=1.20,
        min_cutoff_y=1.20,
        beta_x=0.80,
        beta_y=0.80,
        d_cutoff=1.00,
        deadzone_x=0.005,
        deadzone_y=0.005,
        outlier_jump_norm=0.45,
    ),
    "Balanced": FilterProfileParams(
        name="Balanced",
        min_cutoff_x=0.95,
        min_cutoff_y=0.80,
        beta_x=1.40,
        beta_y=1.25,
        d_cutoff=1.00,
        deadzone_x=0.007,
        deadzone_y=0.009,
        outlier_jump_norm=0.35,
    ),
    "Stable": FilterProfileParams(
        name="Stable",
        min_cutoff_x=0.65,
        min_cutoff_y=0.50,
        beta_x=1.10,
        beta_y=0.95,
        d_cutoff=1.00,
        deadzone_x=0.011,
        deadzone_y=0.014,
        outlier_jump_norm=0.28,
    ),
    "Responsive": FilterProfileParams(
        name="Responsive",
        min_cutoff_x=1.80,
        min_cutoff_y=1.55,
        beta_x=2.40,
        beta_y=2.10,
        d_cutoff=1.20,
        deadzone_x=0.003,
        deadzone_y=0.004,
        outlier_jump_norm=0.50,
    ),
    "Smooth": FilterProfileParams(
        name="Smooth",
        min_cutoff_x=0.52,
        min_cutoff_y=0.38,
        beta_x=1.55,
        beta_y=1.35,
        d_cutoff=1.00,
        deadzone_x=0.012,
        deadzone_y=0.015,
        outlier_jump_norm=0.22,
    ),
}

_PROFILE_ALIASES: Dict[str, str] = {
    "original": "Original",
    "baseline": "Original",
    "balanced": "Balanced",
    "stable": "Stable",
    "steady": "Stable",
    "responsive": "Responsive",
    "smooth": "Smooth",
}


def canonical_filter_profile(name: str) -> str:
    key = str(name).strip().lower()
    if key not in _PROFILE_ALIASES:
        raise ValueError(f"Unsupported filter profile: {name!r}")
    return _PROFILE_ALIASES[key]


class _OneEuroAxis:
    def __init__(self) -> None:
        self._x_prev: Optional[float] = None
        self._dx_prev: float = 0.0

    def reset(self) -> None:
        self._x_prev = None
        self._dx_prev = 0.0

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * max(1e-4, cutoff))
        return 1.0 / (1.0 + tau / max(1e-4, dt))

    def step(self, x: float, dt: float, *, min_cutoff: float, beta: float, d_cutoff: float, deadzone: float) -> float:
        if self._x_prev is None:
            self._x_prev = x
            self._dx_prev = 0.0
            return x
        if abs(x - self._x_prev) < deadzone:
            return self._x_prev
        dx = (x - self._x_prev) / max(1e-3, dt)
        a_d = self._alpha(d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev
        cutoff = min_cutoff + beta * abs(dx_hat)
        a = self._alpha(cutoff, dt)
        x_hat = a * x + (1.0 - a) * self._x_prev
        self._x_prev = x_hat
        self._dx_prev = dx_hat
        return x_hat


@dataclass(frozen=True)
class GazeStabilizationConfig:
    """Configuration for the pluggable gaze stabilization boundary."""

    filter_profile: str = "Original"
    clamp_bounds: Tuple[float, float, float, float] = (0.001, 0.001, 0.999, 0.999)
    horizontal_only: bool = False
    allow_gaze_selection: bool = False
    qualified_layouts: Tuple[str, ...] = ()


@dataclass(frozen=True)
class GazeObservation:
    """Normalized gaze observation emitted across the integration boundary."""

    valid: bool
    x_norm: Optional[float]
    y_norm: Optional[float]
    raw_x_norm: Optional[float]
    raw_y_norm: Optional[float]
    confidence: float
    backend_used: str
    latency_ms: float
    eyes_open: bool = True
    rejected_reason: Optional[str] = None


PostFilterHook = Callable[[float, float, float, float], Tuple[float, float]]


class GazeStabilizationBoundary:
    """Adapter boundary preserving V4 ONNX + 7D hybrid features + Ridge calibration."""

    def __init__(
        self,
        config: Optional[GazeStabilizationConfig] = None,
        *,
        post_filter_hook: Optional[PostFilterHook] = None,
    ) -> None:
        self.config = config or GazeStabilizationConfig()
        self._post_filter_hook = post_filter_hook
        self.filter_profile = canonical_filter_profile(self.config.filter_profile)
        self._ax_x = _OneEuroAxis()
        self._ax_y = _OneEuroAxis()
        self._last_ts_s: Optional[float] = None
        self._last_raw: Optional[Tuple[float, float]] = None
        self._pending_outlier: Optional[Tuple[float, float]] = None
        self._median_window: List[Tuple[float, float]] = []
        self._recovery_frames: int = 0
        self._recorded_trajectory: List[Dict[str, float]] = []
        self._recording_enabled: bool = False

    def set_filter_profile(self, profile: str) -> str:
        """Switch between Original, Balanced, Stable, Smooth, and Responsive filter profiles."""
        self.filter_profile = canonical_filter_profile(profile)
        self.reset()
        return self.filter_profile

    def reset(self) -> None:
        """Reset filter state after tracking loss, blink recovery, or camera changes."""
        self._ax_x.reset()
        self._ax_y.reset()
        self._last_ts_s = None
        self._last_raw = None
        self._pending_outlier = None
        self._median_window.clear()
        self._recovery_frames = 3

    def set_recording(self, enabled: bool) -> None:
        """Enable or disable consent-based numeric trajectory recording (no images)."""
        self._recording_enabled = bool(enabled)
        if not enabled:
            self._recorded_trajectory.clear()

    def export_recorded_trajectory(self, out_path: Path) -> int:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(self._recorded_trajectory, indent=2), encoding="utf-8")
        return len(self._recorded_trajectory)

    def apply_boundary(
        self,
        x_norm: Optional[float],
        y_norm: Optional[float],
        *,
        confidence: float = 0.0,
        timestamp_s: Optional[float] = None,
        dt_s: float = 0.033,
    ) -> Tuple[Optional[float], Optional[float]]:
        """Apply timestamp-aware adaptive filtering, outlier rejection, and boundary clamp."""
        if x_norm is None or y_norm is None or not (math.isfinite(x_norm) and math.isfinite(y_norm)):
            self.reset()
            return None, None

        rx, ry = float(x_norm), float(y_norm)
        if self.config.horizontal_only:
            ry = 0.5

        now_s = float(timestamp_s) if timestamp_s is not None else time.monotonic()
        dt = float(dt_s) if self._last_ts_s is None else max(1e-3, min(0.25, now_s - self._last_ts_s))
        self._last_ts_s = now_s

        if self._recording_enabled:
            self._recorded_trajectory.append({"t": now_s, "x": rx, "y": ry, "conf": float(confidence)})

        params = FILTER_PROFILES[self.filter_profile]

        # Single-frame outlier rejection + 3-frame median guard for Smooth profile
        if self.filter_profile == "Smooth":
            self._median_window.append((rx, ry))
            if len(self._median_window) > 3:
                self._median_window.pop(0)
            if len(self._median_window) == 3 and self._last_raw is not None:
                if math.hypot(rx - self._last_raw[0], ry - self._last_raw[1]) > params.outlier_jump_norm * 0.75:
                    rx = float(sorted(p[0] for p in self._median_window)[1])
                    ry = float(sorted(p[1] for p in self._median_window)[1])

        if self._last_raw is not None:
            jump = math.hypot(rx - self._last_raw[0], ry - self._last_raw[1])
            if jump > params.outlier_jump_norm:
                if self._pending_outlier is None or math.hypot(rx - self._pending_outlier[0], ry - self._pending_outlier[1]) > params.outlier_jump_norm * 0.5:
                    self._pending_outlier = (rx, ry)
                    rx, ry = self._last_raw
                else:
                    self._pending_outlier = None
            else:
                self._pending_outlier = None
        self._last_raw = (rx, ry)

        eff_min_x, eff_min_y = params.min_cutoff_x, params.min_cutoff_y
        eff_beta_x, eff_beta_y = params.beta_x, params.beta_y
        if self._recovery_frames > 0:
            # Soften initial post-blink / tracking-recovery frames to prevent cursor jump
            self._recovery_frames -= 1
            eff_min_x *= 0.65
            eff_min_y *= 0.65
            eff_beta_x *= 0.5
            eff_beta_y *= 0.5

        fx = self._ax_x.step(rx, dt, min_cutoff=eff_min_x, beta=eff_beta_x, d_cutoff=params.d_cutoff, deadzone=params.deadzone_x)
        fy = self._ax_y.step(ry, dt, min_cutoff=eff_min_y, beta=eff_beta_y, d_cutoff=params.d_cutoff, deadzone=params.deadzone_y)

        if self._post_filter_hook is not None:
            fx, fy = self._post_filter_hook(fx, fy, float(confidence), dt)

        xmin, ymin, xmax, ymax = self.config.clamp_bounds
        return max(xmin, min(xmax, fx)), max(ymin, min(ymax, fy))


def benchmark_filter_profiles(
    trajectory: Iterable[Dict[str, float]],
    *,
    profiles: Optional[Sequence[str]] = None,
) -> Dict[str, Dict[str, float]]:
    """Evaluate filter profiles on an identical numeric trajectory."""
    pts = list(trajectory)
    results: Dict[str, Dict[str, float]] = {}
    profile_list = tuple(profiles) if profiles is not None else ("Original", "Balanced", "Stable", "Responsive")
    for pname in profile_list:
        b = GazeStabilizationBoundary(GazeStabilizationConfig(filter_profile=pname))
        filtered: List[Tuple[float, float]] = []
        t0 = time.perf_counter()
        for p in pts:
            fx, fy = b.apply_boundary(p["x"], p["y"], confidence=p.get("conf", 0.9), timestamp_s=p["t"])
            if fx is not None and fy is not None:
                filtered.append((fx, fy))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        arr = np.asarray(filtered, dtype=np.float64)
        # Static jitter: RMS frame-to-frame delta on first 40% (fixation segment)
        fix_n = max(2, int(len(arr) * 0.4))
        diffs = np.diff(arr[:fix_n], axis=0)
        jitter_rms = float(np.sqrt(np.mean(np.sum(diffs ** 2, axis=1)))) if len(diffs) else 0.0
        # Step response lag: mean error on remaining 60%
        raw_tail = np.array([[p["x"], p["y"]] for p in pts[fix_n:]], dtype=np.float64)
        lag_rmse = float(np.sqrt(np.mean(np.sum((arr[fix_n:] - raw_tail) ** 2, axis=1)))) if len(raw_tail) else 0.0
        results[pname] = {
            "fixation_jitter_rms": round(jitter_rms, 6),
            "step_lag_rmse": round(lag_rmse, 6),
            "overhead_ms_total": round(elapsed_ms, 4),
            "overhead_us_per_frame": round((elapsed_ms * 1000.0) / max(1, len(pts)), 2),
        }
    return results
