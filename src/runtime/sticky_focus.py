"""P3/P4 Intelligent Sticky Target Interaction Controller.

Separate from the gaze estimator. Maintains independent coordinates:
  - raw_xy: raw uncalibrated gaze
  - calibrated_xy: Ridge/Huber calibrated screen coordinates
  - filtered_xy: adaptive One Euro filtered coordinates
  - visual_xy: gentle visual attraction toward active sticky card (NEVER used for dwell/accuracy)
  - active_target: sticky focused card label
  - confirmed_interaction: last confirmed selection
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple


@dataclass(frozen=True)
class StickyTargetRect:
    """Normalized card rectangle [0, 1]^2."""

    label: str
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def center(self) -> Tuple[float, float]:
        return (0.5 * (self.x1 + self.x2), 0.5 * (self.y1 + self.y2))

    def contains(self, x: float, y: float, *, margin_frac: float = 0.0) -> bool:
        mw = (self.x2 - self.x1) * margin_frac
        mh = (self.y2 - self.y1) * margin_frac
        return (self.x1 - mw) <= x <= (self.x2 + mw) and (self.y1 - mh) <= y <= (self.y2 + mh)


@dataclass(frozen=True)
class StickyFocusConfig:
    """Experimental defaults for sticky target acquisition, release, and attraction."""

    acquire_s: float = 0.18
    release_s: float = 0.14
    exit_margin_frac: float = 0.08
    visual_attraction_alpha: float = 0.45
    enabled: bool = True


@dataclass(frozen=True)
class StickyFocusSnapshot:
    """Separated coordinate and focus state for UI rendering and dwell gating."""

    raw_xy: Optional[Tuple[float, float]]
    calibrated_xy: Optional[Tuple[float, float]]
    filtered_xy: Optional[Tuple[float, float]]
    visual_xy: Optional[Tuple[float, float]]
    active_target: Optional[str]
    confirmed_interaction: Optional[str]
    target_switches: int


class StickyFocusController:
    """Hysteresis-backed sticky card focus controller."""

    def __init__(self, config: Optional[StickyFocusConfig] = None) -> None:
        self.config = config or StickyFocusConfig()
        self.raw_xy: Optional[Tuple[float, float]] = None
        self.calibrated_xy: Optional[Tuple[float, float]] = None
        self.filtered_xy: Optional[Tuple[float, float]] = None
        self.visual_xy: Optional[Tuple[float, float]] = None
        self.active_target: Optional[str] = None
        self.confirmed_interaction: Optional[str] = None

        self._candidate_label: Optional[str] = None
        self._candidate_elapsed_s: float = 0.0
        self._outside_elapsed_s: float = 0.0
        self._last_ts_s: Optional[float] = None
        self.target_switches: int = 0

    def reset(self, *, clear_confirmed: bool = False) -> None:
        """Immediately clear sticky focus on tracking loss, invalid gaze, or confirmation transition."""
        self.active_target = None
        self._candidate_label = None
        self._candidate_elapsed_s = 0.0
        self._outside_elapsed_s = 0.0
        self._last_ts_s = None
        self.visual_xy = self.filtered_xy
        if clear_confirmed:
            self.confirmed_interaction = None

    def mark_confirmed(self, label: str) -> None:
        """Record confirmed interaction and clear sticky target lock for next stage."""
        self.confirmed_interaction = label
        self.reset(clear_confirmed=False)

    def update(
        self,
        *,
        valid: bool,
        timestamp_s: float,
        raw_xy: Optional[Tuple[float, float]],
        calibrated_xy: Optional[Tuple[float, float]],
        filtered_xy: Optional[Tuple[float, float]],
        targets: Sequence[StickyTargetRect],
    ) -> StickyFocusSnapshot:
        """Update sticky focus using filtered_xy (never visual_xy) and return separated state."""
        self.raw_xy = raw_xy
        self.calibrated_xy = calibrated_xy
        self.filtered_xy = filtered_xy

        if not valid or filtered_xy is None:
            self.reset()
            self.visual_xy = None
            return self.snapshot()

        dt = 0.033 if self._last_ts_s is None else max(0.0, min(0.20, float(timestamp_s) - self._last_ts_s))
        self._last_ts_s = float(timestamp_s)
        fx, fy = filtered_xy

        if not self.config.enabled:
            hit = next((t.label for t in targets if t.contains(fx, fy)), None)
            if hit != self.active_target and hit is not None:
                self.target_switches += 1
            self.active_target = hit
            self.visual_xy = filtered_xy
            return self.snapshot()

        target_map: Dict[str, StickyTargetRect] = {t.label: t for t in targets}

        # Check if currently locked target is still within expanded exit boundary
        if self.active_target is not None:
            cur_rect = target_map.get(self.active_target)
            if cur_rect is not None and cur_rect.contains(fx, fy, margin_frac=self.config.exit_margin_frac):
                self._outside_elapsed_s = 0.0
            else:
                self._outside_elapsed_s += dt
                if self._outside_elapsed_s >= self.config.release_s:
                    self.active_target = None
                    self._outside_elapsed_s = 0.0

        # Acquire a new target only after sustained valid evidence (prevents single-frame flips)
        if self.active_target is None:
            hit = next((t.label for t in targets if t.contains(fx, fy, margin_frac=0.0)), None)
            if hit is None:
                self._candidate_label = None
                self._candidate_elapsed_s = 0.0
            elif hit == self._candidate_label:
                self._candidate_elapsed_s += dt
                if self._candidate_elapsed_s >= self.config.acquire_s:
                    self.active_target = hit
                    self.target_switches += 1
                    self._candidate_label = None
                    self._candidate_elapsed_s = 0.0
            else:
                self._candidate_label = hit
                self._candidate_elapsed_s = 0.0

        # Gentle visual attraction toward active_target center (visual_xy only)
        if self.active_target is not None and self.active_target in target_map:
            cx, cy = target_map[self.active_target].center
            a = self.config.visual_attraction_alpha
            self.visual_xy = (fx + a * (cx - fx), fy + a * (cy - fy))
        else:
            self.visual_xy = filtered_xy

        return self.snapshot()

    def snapshot(self) -> StickyFocusSnapshot:
        return StickyFocusSnapshot(
            raw_xy=self.raw_xy,
            calibrated_xy=self.calibrated_xy,
            filtered_xy=self.filtered_xy,
            visual_xy=self.visual_xy,
            active_target=self.active_target,
            confirmed_interaction=self.confirmed_interaction,
            target_switches=self.target_switches,
        )
