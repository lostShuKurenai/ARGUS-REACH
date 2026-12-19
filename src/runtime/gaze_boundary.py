"""Clean P0 integration boundary around the preserved historical V4 hybrid gaze pipeline.

Codex is independently implementing cursor boundary constraints, adaptive smoothing,
and confirmation improvements on ``candidates/dec09_p28_v4``. This module isolates
the unified application from internal gaze engine changes so Codex's stabilization
updates can be plugged in cleanly without rewriting the gaze pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Optional, Tuple


@dataclass(frozen=True)
class GazeStabilizationConfig:
    """Configuration for the pluggable gaze stabilization boundary."""

    filter_profile: str = "baseline"  # "baseline" or "steady"
    clamp_bounds: Tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)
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
        self.filter_profile = self.config.filter_profile

    def set_filter_profile(self, profile: str) -> str:
        """Switch between preserved 'baseline' and optional 'steady' filter profiles."""
        if profile not in ("baseline", "steady"):
            raise ValueError(f"Unsupported filter profile: {profile!r}")
        self.filter_profile = profile
        return self.filter_profile

    def apply_boundary(
        self,
        x_norm: Optional[float],
        y_norm: Optional[float],
        *,
        confidence: float = 0.0,
        dt_s: float = 0.033,
    ) -> Tuple[Optional[float], Optional[float]]:
        """Apply optional Codex post-filter hook and normalized cursor boundary clamping."""
        if x_norm is None or y_norm is None:
            return None, None
        x, y = float(x_norm), float(y_norm)
        if self._post_filter_hook is not None:
            x, y = self._post_filter_hook(x, y, float(confidence), float(dt_s))
        xmin, ymin, xmax, ymax = self.config.clamp_bounds
        x = max(xmin, min(xmax, x))
        y = max(ymin, min(ymax, y))
        return x, y
