"""Non-dispatching interactive 4-Card Gaze Accuracy Validation Mode (P5).

Randomly cues all four Direct Four Card quadrants (>=10 independent visits per quadrant)
using live calibrated/filtered 2D cursor + sticky focus + dwell WITHOUT ever dispatching
caregiver requests or enabling physical motors.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import random
import statistics
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.runtime.sticky_focus import StickyTargetRect

QUADRANT_LABELS: Tuple[str, ...] = ("TL", "TR", "BL", "BR")
QUADRANT_DISPLAY: Dict[str, str] = {
    "TL": "Top-Left (Water)",
    "TR": "Top-Right (Food)",
    "BL": "Bottom-Left (Medicine)",
    "BR": "Bottom-Right (Next)",
}
QUADRANT_CENTERS: Dict[str, Tuple[float, float]] = {
    "TL": (0.25, 0.25),
    "TR": (0.75, 0.25),
    "BL": (0.25, 0.75),
    "BR": (0.75, 0.75),
}
DEFAULT_VALIDATION_TARGETS: Tuple[StickyTargetRect, ...] = (
    StickyTargetRect("TL", 0.01, 0.01, 0.49, 0.49),
    StickyTargetRect("TR", 0.51, 0.01, 0.99, 0.49),
    StickyTargetRect("BL", 0.01, 0.51, 0.49, 0.99),
    StickyTargetRect("BR", 0.51, 0.51, 0.99, 0.99),
)


@dataclass
class FourCardVisitRecord:
    """Single randomized quadrant trial record."""

    visit_index: int
    expected_quadrant: str
    selected_quadrant: Optional[str]
    correct: bool
    timed_out: bool
    selection_time_s: float
    mean_calibrated_xy: Optional[Tuple[float, float]]
    mean_filtered_xy: Optional[Tuple[float, float]]


@dataclass
class FourCardValidationReport:
    """Aggregate metrics and failure-mechanism diagnosis across 40+ validation visits."""

    total_visits: int
    visits_per_quadrant: int
    overall_accuracy: float
    per_quadrant_accuracy: Dict[str, float]
    confusion_matrix: Dict[str, Dict[str, int]]
    false_selections: int
    timeouts: int
    median_selection_time_s: float
    vertical_separation: float
    horizontal_separation: float
    cursor_jitter_norm: float
    rmse_norm: float
    weakest_quadrant: Optional[str]
    diagnosis: str
    passed: bool

    def summary_line(self) -> str:
        pq = " ".join(f"{q}:{self.per_quadrant_accuracy.get(q, 0.0):.0%}" for q in QUADRANT_LABELS)
        return (
            f"4-Card Val: {self.overall_accuracy:.0%} ({pq}) | False={self.false_selections} "
            f"Timeout={self.timeouts} | Med={self.median_selection_time_s:.2f}s | "
            f"Sep(H={self.horizontal_separation:.2f},V={self.vertical_separation:.2f}) "
            f"Jit={self.cursor_jitter_norm:.3f} RMSE={self.rmse_norm:.3f}"
        )


def build_balanced_quadrant_schedule(visits_per_quadrant: int = 10, *, seed: int = 2026) -> List[str]:
    """Build balanced randomized schedule avoiding consecutive duplicates where possible."""
    rng = random.Random(seed)
    schedule: List[str] = []
    prev: Optional[str] = None
    for _ in range(max(1, int(visits_per_quadrant))):
        block = list(QUADRANT_LABELS)
        rng.shuffle(block)
        if prev is not None and block[0] == prev and len(block) > 1:
            block[0], block[1] = block[1], block[0]
        schedule.extend(block)
        prev = block[-1]
    return schedule


def analyze_four_card_records(records: Sequence[FourCardVisitRecord], visits_per_quadrant: int) -> FourCardValidationReport:
    """Summarize per-quadrant accuracy, confusion matrix, cursor jitter, separation, and failure cause."""
    cm: Dict[str, Dict[str, int]] = {g: {p: 0 for p in QUADRANT_LABELS} for g in QUADRANT_LABELS}
    per_q_hits: Dict[str, List[int]] = {q: [] for q in QUADRANT_LABELS}
    sel_times: List[float] = []
    top_ys: List[float] = []
    bot_ys: List[float] = []
    left_xs: List[float] = []
    right_xs: List[float] = []
    sq_errs: List[float] = []
    jitters: List[float] = []
    false_sel = 0
    timeouts = 0

    for rec in records:
        hit = 1 if rec.correct else 0
        per_q_hits[rec.expected_quadrant].append(hit)
        if rec.selected_quadrant in cm[rec.expected_quadrant]:
            cm[rec.expected_quadrant][rec.selected_quadrant] += 1
        if rec.timed_out:
            timeouts += 1
        elif not rec.correct:
            false_sel += 1
        if rec.selected_quadrant is not None and rec.selection_time_s > 0.0:
            sel_times.append(float(rec.selection_time_s))
        if rec.mean_filtered_xy is not None:
            fx, fy = rec.mean_filtered_xy
            gx, gy = QUADRANT_CENTERS[rec.expected_quadrant]
            sq_errs.append((fx - gx) ** 2 + (fy - gy) ** 2)
            if rec.expected_quadrant in ("TL", "TR"):
                top_ys.append(fy)
            else:
                bot_ys.append(fy)
            if rec.expected_quadrant in ("TL", "BL"):
                left_xs.append(fx)
            else:
                right_xs.append(fx)
        if rec.mean_calibrated_xy is not None and rec.mean_filtered_xy is not None:
            cx, cy = rec.mean_calibrated_xy
            fx, fy = rec.mean_filtered_xy
            jitters.append(math.hypot(cx - fx, cy - fy))

    total = len(records)
    overall = float(sum(1 for r in records if r.correct) / max(1, total))
    per_q = {q: round(float(np.mean(per_q_hits[q])) if per_q_hits[q] else 0.0, 4) for q in QUADRANT_LABELS}
    v_sep = (float(np.mean(bot_ys)) - float(np.mean(top_ys))) if (top_ys and bot_ys) else 0.0
    h_sep = (float(np.mean(right_xs)) - float(np.mean(left_xs))) if (left_xs and right_xs) else 0.0
    rmse = math.sqrt(float(np.mean(sq_errs))) if sq_errs else 1.0
    jitter = float(np.mean(jitters)) if jitters else 0.0
    med_t = float(statistics.median(sel_times)) if sel_times else 0.0
    weakest = min(QUADRANT_LABELS, key=lambda q: per_q.get(q, 0.0)) if records else None

    if overall >= 0.90:
        diag = "Passed (>=90%): independent 4-quadrant selection verified."
    else:
        reasons: List[str] = []
        if v_sep < 0.16:
            reasons.append(f"weak vertical separation ({v_sep:.2f})")
        if h_sep < 0.16:
            reasons.append(f"weak horizontal separation ({h_sep:.2f})")
        if weakest is not None:
            row_cm = cm[weakest]
            worst_conf = max(
                ((p, cnt) for p, cnt in row_cm.items() if p != weakest),
                key=lambda item: item[1],
                default=("", 0),
            )
            if worst_conf[1] > 0:
                reasons.append(f"{weakest} accuracy {per_q[weakest]:.0%} (confused with {worst_conf[0]} x{worst_conf[1]})")
            else:
                reasons.append(f"{weakest} timed out ({per_q[weakest]:.0%})")
        if timeouts > false_sel and timeouts > 0:
            reasons.append("dwell timeouts / unstable fixation")
        diag = "; ".join(reasons) or "Below 90% threshold — recalibrate 4-Card [4] or Retry Weak [W]."

    return FourCardValidationReport(
        total_visits=total,
        visits_per_quadrant=int(visits_per_quadrant),
        overall_accuracy=round(overall, 4),
        per_quadrant_accuracy=per_q,
        confusion_matrix=cm,
        false_selections=false_sel,
        timeouts=timeouts,
        median_selection_time_s=round(med_t, 3),
        vertical_separation=round(v_sep, 4),
        horizontal_separation=round(h_sep, 4),
        cursor_jitter_norm=round(jitter, 4),
        rmse_norm=round(rmse, 4),
        weakest_quadrant=weakest,
        diagnosis=diag,
        passed=(overall >= 0.90),
    )


class FourCardInteractiveValidator:
    """State machine for non-dispatching randomized 4-card accuracy verification."""

    def __init__(
        self,
        *,
        visits_per_quadrant: int = 10,
        settle_s: float = 0.65,
        visit_timeout_s: float = 8.0,
        seed: int = 2026,
    ) -> None:
        self.visits_per_quadrant = max(1, int(visits_per_quadrant))
        self.settle_s = float(settle_s)
        self.visit_timeout_s = float(visit_timeout_s)
        self.seed = int(seed)

        self.active: bool = False
        self.schedule: List[str] = []
        self.visit_index: int = 0
        self.target_quadrant: str = "TL"
        self.status_text: str = ""
        self.records: List[FourCardVisitRecord] = []
        self.report: Optional[FourCardValidationReport] = None

        self._visit_started_s: float = 0.0
        self._settle_until_s: float = 0.0
        self._wait_release_from: Optional[str] = None
        self._cal_samples: List[Tuple[float, float]] = []
        self._flt_samples: List[Tuple[float, float]] = []

    def start(self, *, now_s: float, visits_per_quadrant: Optional[int] = None) -> None:
        if visits_per_quadrant is not None:
            self.visits_per_quadrant = max(1, int(visits_per_quadrant))
        self.schedule = build_balanced_quadrant_schedule(self.visits_per_quadrant, seed=self.seed)
        self.visit_index = 0
        self.target_quadrant = self.schedule[0]
        self.records = []
        self.report = None
        self.active = True
        self._wait_release_from = None
        self._begin_visit(now_s)

    def cancel(self) -> None:
        self.active = False
        self.status_text = "4-Card validation cancelled"

    def _begin_visit(self, now_s: float) -> None:
        self.target_quadrant = self.schedule[self.visit_index]
        self._visit_started_s = float(now_s)
        self._settle_until_s = float(now_s) + self.settle_s
        self._cal_samples.clear()
        self._flt_samples.clear()
        self.status_text = f"Look at {QUADRANT_DISPLAY[self.target_quadrant]} ({self.visit_index + 1}/{len(self.schedule)})"

    def step(
        self,
        *,
        now_s: float,
        calibrated_xy: Optional[Tuple[float, float]],
        filtered_xy: Optional[Tuple[float, float]],
        active_target: Optional[str],
        trigger_label: Optional[str],
    ) -> Tuple[bool, Optional[FourCardValidationReport]]:
        """Advance validation by one gaze frame; returns `(reset_dwell_requested, report_if_done)`."""
        if not self.active:
            return False, self.report

        # Require brief gaze leave from prior selected quadrant before next visit dwells
        if self._wait_release_from is not None:
            if active_target is None or active_target != self._wait_release_from:
                self._wait_release_from = None
            else:
                self.status_text = f"Move gaze toward {QUADRANT_DISPLAY[self.target_quadrant]} ({self.visit_index + 1}/{len(self.schedule)})"
                return True, None

        if now_s < self._settle_until_s:
            return True, None

        if calibrated_xy is not None:
            self._cal_samples.append(calibrated_xy)
        if filtered_xy is not None:
            self._flt_samples.append(filtered_xy)

        timed_out = (now_s - self._visit_started_s) >= self.visit_timeout_s
        if trigger_label in QUADRANT_LABELS or timed_out:
            selected = str(trigger_label) if trigger_label in QUADRANT_LABELS else None
            mean_cal = (
                tuple(float(v) for v in np.mean(self._cal_samples, axis=0))
                if self._cal_samples
                else None
            )
            mean_flt = (
                tuple(float(v) for v in np.mean(self._flt_samples, axis=0))
                if self._flt_samples
                else None
            )
            self.records.append(
                FourCardVisitRecord(
                    visit_index=self.visit_index,
                    expected_quadrant=self.target_quadrant,
                    selected_quadrant=selected,
                    correct=(selected == self.target_quadrant),
                    timed_out=(selected is None),
                    selection_time_s=round(max(0.0, now_s - self._visit_started_s), 3),
                    mean_calibrated_xy=mean_cal,  # type: ignore[arg-type]
                    mean_filtered_xy=mean_flt,  # type: ignore[arg-type]
                )
            )
            self.visit_index += 1
            if self.visit_index >= len(self.schedule):
                self.active = False
                self.report = analyze_four_card_records(self.records, self.visits_per_quadrant)
                self.status_text = self.report.summary_line()
                return True, self.report
            self._wait_release_from = selected
            self._begin_visit(now_s)
            return True, None

        return False, None
