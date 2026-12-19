"""Asynchronous latest-frame gaze inference worker for smooth 30+ FPS UI."""

from __future__ import annotations

from dataclasses import dataclass
import threading
import time
from typing import Any, Optional

import numpy as np

from src.camera import CameraFrame
from src.eye import TimestampBlinkDetector
from src.gaze.inference import extract_screen_feature_vector


@dataclass(frozen=True)
class GazeObservation:
    frame: CameraFrame
    face_result: Any
    eye_metrics: Any
    gaze_output: Any
    feat_vec: Optional[np.ndarray]
    gaze_latency_ms: float
    face_latency_ms: float
    timestamp_s: float


def observe_gaze(frame: CameraFrame, face_landmarker: Any, gaze_engine: Any,
                 blink_detector: TimestampBlinkDetector) -> GazeObservation:
    """One capture-time observation shared by synchronous and asynchronous Assist."""
    begin = time.perf_counter()
    face = face_landmarker.process_frame(frame)
    face_ms = (time.perf_counter() - begin) * 1000.0
    captured_s = frame.timestamp_s
    eye = blink_detector.update_from_face_result(face, captured_s)
    begin = time.perf_counter()
    gaze = gaze_engine.predict(
        frame.data, face, eye_state=eye.state, timestamp_s=captured_s,
        raw_face_landmarks=getattr(face_landmarker, "last_raw_landmarks", None),
    )
    gaze_ms = (time.perf_counter() - begin) * 1000.0
    features = extract_screen_feature_vector(face, gaze, include_geom_with_neural=True)
    return GazeObservation(frame, face, eye, gaze, features, gaze_ms, face_ms, captured_s)


class AsyncGazeInferenceWorker:
    """Runs FaceLandmarker + GazeNet V4 off the UI thread on latest frames only."""

    def __init__(
        self,
        slot: Any,
        face_landmarker: Any,
        gaze_engine: Any,
        blink_detector: TimestampBlinkDetector,
        *,
        max_hz: float = 30.0,
    ) -> None:
        self._slot = slot
        self._face_lm = face_landmarker
        self._gaze_eng = gaze_engine
        self._blink_det = blink_detector
        self._min_period_s = 1.0 / max(1.0, float(max_hz))
        self._lock = threading.Lock()
        self._active = threading.Event()
        self._active.set()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._latest: Optional[GazeObservation] = None
        self._processed_count = 0
        self._last_frame_id = -1
        self._fault: Optional[str] = None

    def set_active(self, active: bool) -> None:
        if active:
            self._active.set()
        else:
            self._active.clear()

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._loop, name="argus-async-gaze", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            if not self._thread.is_alive():
                self._thread = None

    def get_latest(self, *, max_age_s: float = 0.35, now_s: Optional[float] = None) -> Optional[GazeObservation]:
        now = time.monotonic() if now_s is None else float(now_s)
        with self._lock:
            obs = self._latest
        if obs is None:
            return None
        captured_s = obs.frame.timestamp_s if obs.frame is not None else obs.timestamp_s
        if not 0.0 <= now - captured_s <= max_age_s:
            return None
        return obs

    @property
    def processed_count(self) -> int:
        with self._lock:
            return self._processed_count

    @property
    def health(self) -> str:
        if self._thread is None or not self._thread.is_alive():
            return "stopped"
        with self._lock:
            return self._fault or ("running" if self._active.is_set() else "paused")

    def _loop(self) -> None:
        while not self._stop_event.is_set():
            if not self._active.is_set():
                time.sleep(0.02)
                continue
            t_start = time.monotonic()
            frame: Optional[CameraFrame] = self._slot.take_latest()
            if frame is not None and not frame.is_valid:
                with self._lock:
                    self._latest = None
                self._blink_det.reset_ongoing_closure()
                continue
            if frame is None or frame.frame_id == self._last_frame_id:
                self._stop_event.wait(0.004)
                continue
            self._last_frame_id = frame.frame_id

            try:
                obs = observe_gaze(frame, self._face_lm, self._gaze_eng, self._blink_det)
            except Exception as exc:
                # A transient model/landmark exception must expire the old prediction
                # and leave the worker available for the next camera frame.
                with self._lock:
                    self._fault = f"inference_error:{type(exc).__name__}"
                    self._latest = None
                self._blink_det.reset_ongoing_closure()
                self._stop_event.wait(0.04)
                continue
            with self._lock:
                self._fault = None
                self._latest = obs
                self._processed_count += 1

            elapsed = time.monotonic() - t_start
            if elapsed < self._min_period_s:
                time.sleep(min(0.01, self._min_period_s - elapsed))
