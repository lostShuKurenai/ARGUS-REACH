"""P2 9-stage runtime pipeline latency profiler (median and P95 per stage)."""

from __future__ import annotations

from collections import deque
from typing import Deque, Dict, Tuple

import numpy as np

PIPELINE_STAGES: Tuple[str, ...] = (
    "camera_capture_ms",
    "frame_age_ms",
    "face_landmark_ms",
    "v4_onnx_ms",
    "hybrid_feature_ms",
    "screen_mapping_ms",
    "cursor_filter_ms",
    "target_interaction_ms",
    "ui_render_ms",
)


class PipelineLatencyProfiler:
    """Bounded per-stage latency tracker reporting median and P95 in milliseconds."""

    def __init__(self, window: int = 240) -> None:
        self._window = max(16, int(window))
        self._samples: Dict[str, Deque[float]] = {
            stage: deque(maxlen=self._window) for stage in PIPELINE_STAGES
        }

    def record(self, stage: str, value_ms: float) -> None:
        if stage in self._samples and np.isfinite(value_ms) and value_ms >= 0.0:
            self._samples[stage].append(float(value_ms))

    def summary(self) -> Dict[str, Dict[str, float]]:
        out: Dict[str, Dict[str, float]] = {}
        for stage in PIPELINE_STAGES:
            vals = list(self._samples[stage])
            if not vals:
                out[stage] = {"count": 0, "median_ms": 0.0, "p95_ms": 0.0}
            else:
                arr = np.asarray(vals, dtype=np.float64)
                out[stage] = {
                    "count": len(vals),
                    "median_ms": round(float(np.median(arr)), 3),
                    "p95_ms": round(float(np.percentile(arr, 95)), 3),
                }
        return out
