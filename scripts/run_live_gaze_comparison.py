#!/usr/bin/env python3
"""Compare gaze feature sets on shared, consented fixation visits. No image recording."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import json
import os
from pathlib import Path
import random
import sys
import time

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.camera import OpenCVCamera
from src.camera.devices import add_camera_arguments
from src.eye import FaceLandmarkerConfig, MediaPipeFaceLandmarker, TimestampBlinkDetector
from src.gaze.discrete_four_target import (
    DiscreteTargetStabilizer,
    GeomNeuralFusionFourTargetClassifier,
    IndependentHVFourTargetClassifier,
    LogisticL2FourTargetClassifier,
    REACH3_QUADRANT_TARGETS,
    REACH3_TILE_LABELS,
    select_four_target_classifier,
    summarize_four_target_predictions,
)
from src.gaze.inference import GazeInferenceConfig, GazeInferenceEngine, extract_screen_feature_vector
from src.gaze.personalized_dataset import check_sample_quality
from src.runtime import configure_bounded_cpu_threads

WINDOW = "ARGUS Live Gaze Comparison"
SETTLE_S = 1.05
SAMPLE_INTERVAL_S = 0.07
SAMPLES_PER_VISIT = 6
BACKENDS = {"v1": "gazenet_ds_cnn_onnx", "v4": "gazenet_v4_onnx", "geometry": "geometric"}
CANDIDATES = {
    "v1": ("v1", slice(0, 2), (IndependentHVFourTargetClassifier, LogisticL2FourTargetClassifier)),
    "v4": ("v4", slice(0, 2), (IndependentHVFourTargetClassifier, LogisticL2FourTargetClassifier)),
    "geometry": ("geometry", slice(0, 2), (IndependentHVFourTargetClassifier, LogisticL2FourTargetClassifier)),
    "v1_fusion": ("v1", slice(None), (GeomNeuralFusionFourTargetClassifier, IndependentHVFourTargetClassifier)),
    "v4_fusion": ("v4", slice(None), (GeomNeuralFusionFourTargetClassifier, IndependentHVFourTargetClassifier)),
}
FEATURES = ("yaw_rad", "pitch_rad", "iris_x", "iris_y", "head_yaw_rad", "head_pitch_rad", "head_roll_rad")


@dataclass(frozen=True)
class Observation:
    offset_s: float
    settled: bool
    features: dict[str, np.ndarray]
    quality: str
    ear: float | None = None
    left_eye_span_px: float | None = None
    right_eye_span_px: float | None = None
    eye_confidence: float = 0.0


@dataclass(frozen=True)
class Visit:
    target: int
    observations: tuple[Observation, ...]


def _show(lines: tuple[str, ...], target: int | None = None) -> None:
    canvas = np.full((900, 1200, 3), (20, 24, 32), np.uint8)
    if target is not None:
        _, x, y = REACH3_QUADRANT_TARGETS[target]
        center = (round(x * 1199), round(y * 899))
        cv2.circle(canvas, center, 23, (60, 100, 255), -1, cv2.LINE_AA)
        cv2.circle(canvas, center, 5, (255, 255, 255), -1, cv2.LINE_AA)
    for index, line in enumerate(lines):
        cv2.putText(canvas, line[:100], (32, 39 + index * 30), cv2.FONT_HERSHEY_SIMPLEX,
                    .66, (231, 240, 255), 1, cv2.LINE_AA)
    cv2.imshow(WINDOW, canvas)


def _key() -> int:
    key = cv2.waitKey(1) & 0xFF
    if key in (27, ord("q")) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
        raise KeyboardInterrupt
    return key


def _rest(message: str) -> None:
    _show((message, "Rest your eyes. Enter when ready. Esc exits."))
    while _key() not in (10, 13, ord(" ")):
        time.sleep(.025)


def _eye_span(eye: np.ndarray | None) -> float | None:
    return float(np.linalg.norm(eye[0] - eye[3])) if eye is not None else None


def collect_visits(cam, face, engines, *, stage: str, rounds: int, rng: random.Random,
                   window_size: tuple[int, int]) -> list[Visit]:
    """Share one landmark pass and one camera frame across all candidates."""
    visits: list[Visit] = []
    blink = TimestampBlinkDetector()
    for round_index in range(rounds):
        _rest(f"{stage} pass {round_index + 1}/{rounds}")
        order = rng.sample(range(4), 4)
        if visits and order[0] == visits[-1].target:
            order[0], order[1] = order[1], order[0]
        for target in order:
            title = f"{stage} {len(visits) + 1}/{4 * rounds} | Follow the dot | P to rest | Esc to exit"
            _show((title,), target)
            _key()
            if cv2.getWindowImageRect(WINDOW)[2:] != window_size:
                raise RuntimeError("The window size changed. Restart with a fixed window size.")
            started = time.monotonic()
            next_sample = started
            collected: list[Observation] = []
            settled_count = 0
            while settled_count < SAMPLES_PER_VISIT:
                frame = cam.read()
                key = _key()
                if key == ord("p"):
                    _rest("Paused. This fixation visit will restart.")
                    _show((title,), target)
                    _key()
                    started = next_sample = time.monotonic()
                    collected.clear()
                    settled_count = 0
                    blink = TimestampBlinkDetector()
                    continue
                if frame.timestamp_s < next_sample:
                    time.sleep(.003)
                    continue
                offset = frame.timestamp_s - started
                next_sample = frame.timestamp_s + SAMPLE_INTERVAL_S
                if cv2.getWindowImageRect(WINDOW)[2:] != window_size:
                    raise RuntimeError("The window size changed. Restart with a fixed window size.")
                settled = offset >= SETTLE_S
                values: dict[str, np.ndarray] = {}
                geom = None
                quality = "camera_frame_unavailable"
                if frame.is_valid:
                    result = face.process_frame(frame)
                    geom = result.eye_geometry
                    eye = blink.update_from_face_result(result, frame.timestamp_s)
                    accepted, quality, _ = check_sample_quality(geom, eye_state=eye.state)
                    if accepted:
                        for name, engine in engines.items():
                            gaze = engine.predict(frame.data, result, eye_state=eye.state,
                                                  timestamp_s=frame.timestamp_s,
                                                  raw_face_landmarks=face.last_raw_landmarks)
                            vector = extract_screen_feature_vector(result, gaze, include_geom_with_neural=True)
                            if vector is not None and len(vector) == len(FEATURES) and np.isfinite(vector).all():
                                values[name] = vector
                collected.append(Observation(offset, settled, values, quality,
                                             geom.mean_ear if geom else None,
                                             _eye_span(geom.left_eye_px) if geom else None,
                                             _eye_span(geom.right_eye_px) if geom else None,
                                             geom.confidence if geom else 0.0))
                settled_count += int(settled)
                state = "Settling" if not settled else f"Samples {settled_count}/{SAMPLES_PER_VISIT}"
                _show((title, f"{state} | {quality} | {len(values)}/{len(engines)} backends available"), target)
            visits.append(Visit(target, tuple(collected)))
    return visits


def fit_candidates(visits: list[Visit]):
    """Freeze backend and classifier selection before collecting any VAL visits."""
    ranked = []
    unavailable = {}
    for name, (backend, columns, factories) in CANDIDATES.items():
        missing = np.full(len(FEATURES), np.nan)
        rows = [(index, visit.target, sample.features.get(backend, missing)[columns])
                for index, visit in enumerate(visits) for sample in visit.observations if sample.settled]
        if not rows:
            unavailable[name] = "no FIT observations"
            continue
        episodes, labels, features = zip(*rows)
        groups = np.array(episodes)
        y = np.array(labels)
        X = np.array(features)
        usable = np.isfinite(X).all(axis=1)
        if any(len(np.unique(groups[usable & (y == target)])) < 2 for target in range(4)):
            unavailable[name] = "fewer than two usable FIT visits for a target"
            continue
        model, cv = select_four_target_classifier(X, y, fit_episodes=groups, factories=factories)
        ranked.append((name, model, cv, float(usable.mean())))
    ranked.sort(key=lambda item: (item[2][0]["cv_worst_visit_fold"], item[2][0]["cv_min_target"],
                                  item[2][0]["cv_overall"], item[3]), reverse=True)
    return ranked, unavailable


def _quartiles(values: list[float]) -> list[float] | None:
    return [round(float(v), 5) for v in np.percentile(values, [25, 50, 75])] if values else None


def evaluate_candidate(name: str, model, visits: list[Visit]) -> dict:
    backend, columns, _ = CANDIDATES[name]
    labels = []
    predictions = []
    stabilization_ms = []
    failed_visits = []
    axis_correct = [0, 0]
    for visit in visits:
        stabilizer = DiscreteTargetStabilizer()
        settled = []
        run = 0
        latency = None
        for sample in visit.observations:
            vector = sample.features.get(backend)
            pred = model.predict_one(vector[columns], input_confidence=sample.eye_confidence) if vector is not None else None
            point = stabilizer.update_accepted(pred)
            run = run + 1 if point is not None and pred.target_idx == visit.target else 0
            if run == 2 and latency is None:
                latency = round(sample.offset_s * 1000)
            if sample.settled:
                settled.append(pred)
                if vector is not None:
                    p = model.predict_probs(vector[columns][None, :])[0].reshape(2, 2)
                    if np.isfinite(p).all():
                        axis_correct[0] += int(np.argmax(p.sum(axis=0)) == visit.target % 2)
                        axis_correct[1] += int(np.argmax(p.sum(axis=1)) == visit.target // 2)
        if latency is not None:
            stabilization_ms.append(latency)
        labels.extend([visit.target] * len(settled))
        predictions.extend(settled)
        report = summarize_four_target_predictions(model.name, [visit.target] * len(settled), settled)
        if report["overall_accuracy"] < .90:
            failed_visits.append(REACH3_TILE_LABELS[visit.target])
    metrics = summarize_four_target_predictions(model.name, labels, predictions)
    metrics["approved"] &= not failed_visits and all(sum(v.target == t for v in visits) >= 2 for t in range(4))
    metrics["horizontal_accuracy_before_joint_rejection"] = round(axis_correct[0] / max(1, len(labels)), 4)
    metrics["vertical_accuracy_before_joint_rejection"] = round(axis_correct[1] / max(1, len(labels)), 4)
    metrics["failed_visits"] = failed_visits
    metrics["transition_to_two_correct_stable_updates_ms_q25_q50_q75"] = _quartiles(stabilization_ms)
    metrics["transitions_observed"] = len(stabilization_ms)
    return metrics


def feature_summary(visits: list[Visit]) -> dict:
    result = {}
    for target, label in enumerate(REACH3_TILE_LABELS):
        selected = [v for v in visits if v.target == target]
        samples = [s for v in selected for s in v.observations if s.settled]
        quality = {field + "_q25_q50_q75": _quartiles([v for s in samples if (v := getattr(s, field)) is not None])
                   for field in ("ear", "left_eye_span_px", "right_eye_span_px")}
        quality["sample_quality_counts"] = dict(Counter(s.quality for s in samples))
        models = {}
        for backend in BACKENDS:
            groups = [np.array([s.features[backend] for s in visit.observations if s.settled and backend in s.features])
                      for visit in selected]
            usable = [g for g in groups if len(g)]
            if not usable:
                models[backend] = {"available": 0}
                continue
            pooled = np.concatenate(usable)
            centers = np.array([np.median(g, axis=0) for g in usable])
            residuals = np.concatenate([np.abs(g - center) for g, center in zip(usable, centers)])
            models[backend] = {"available": len(pooled), "features": {
                feature: {"q25_q50_q75": _quartiles(pooled[:, col].tolist()),
                          "within_visit_median_absolute_deviation": round(float(np.median(residuals[:, col])), 5),
                          "visit_median_range": round(float(np.ptp(centers[:, col])), 5)}
                for col, feature in enumerate(FEATURES)
            }}
        result[label] = {"sample_slots": len(samples), "quality": quality, "backends": models}
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_camera_arguments(parser)
    parser.add_argument("--camera-consent", action="store_true", help="Consent to in-memory camera processing")
    parser.add_argument("--output", type=Path, help="Optional aggregate JSON report path")
    args = parser.parse_args()
    if not args.camera_consent:
        parser.error("Provide --camera-consent after the participant consents.")
    cam = OpenCVCamera(camera_index=args.camera_index, camera_device=args.camera_device,
                       preferred_name_hint=None if args.camera_index is not None or args.camera_device else "C930e",
                       fourcc="MJPG", buffer_size=1)
    if not cam.open():
        print(f"Camera unavailable: {cam.last_error}", file=sys.stderr)
        return 1
    face = None
    window_open = False
    try:
        x11 = os.environ.get("DISPLAY")
        if not (x11 or os.environ.get("WAYLAND_DISPLAY")):
            raise RuntimeError("Run from a graphical desktop session.")
        os.environ.setdefault("QT_QPA_PLATFORM", os.environ.get("ARGUS_QT_QPA_PLATFORM") or ("xcb" if x11 else "wayland"))
        configure_bounded_cpu_threads(2)
        face = MediaPipeFaceLandmarker(FaceLandmarkerConfig(num_faces=1))
        if not face.initialize():
            raise RuntimeError(f"Face Landmarker unavailable: {face.last_error}")
        engines = {}
        for name, backend in BACKENDS.items():
            engine = GazeInferenceEngine(GazeInferenceConfig(backend=backend, cpu_threads=2, allow_geometric_fallback=False))
            if not engine.initialize():
                raise RuntimeError(f"{name} backend unavailable: {engine.last_error}")
            engines[name] = engine
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        cv2.resizeWindow(WINDOW, 1200, 900)
        window_open = True
        _rest("Position the comparison window as you use Assist. Keep it fixed during the test.")
        window_size = cv2.getWindowImageRect(WINDOW)[2:]
        rng = random.Random()
        fit = collect_visits(cam, face, engines, stage="FIT", rounds=3, rng=rng, window_size=window_size)
        ranked, unavailable = fit_candidates(fit)
        if not ranked:
            raise RuntimeError(f"No candidate could be fit: {unavailable}. Check camera position and sample-quality feedback.")
        val = collect_visits(cam, face, engines, stage="Independent validation", rounds=2,
                             rng=rng, window_size=window_size)
        winner = ranked[0][0]
        candidates = {name: {"fit_cv": cv, "fit_coverage": coverage,
                             "held_out": evaluate_candidate(name, model, val)}
                      for name, model, cv, coverage in ranked}
        report = {"scope": "live comparison, session-specific, aggregate only",
                  "selected_on_fit": winner, "selected_passed_validation": candidates[winner]["held_out"]["approved"],
                  "camera_size": [cam.actual_width, cam.actual_height],
                  "window_size": list(window_size),
                  "model_hashes": {name: engine.checkpoint_sha256 for name, engine in engines.items()},
                  "fit_visits": len(fit), "validation_visits": len(val),
                  "validation_timestamp_slots_per_visit": SAMPLES_PER_VISIT,
                  "candidate_results": candidates, "unavailable_candidates": unavailable,
                  "fit_quality": feature_summary(fit), "validation_quality": feature_summary(val)}
        output = json.dumps(report, indent=2, allow_nan=False)
        if args.output:
            fd = os.open(args.output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                stream.write(output + "\n")
        print(output)
        return 0
    except KeyboardInterrupt:
        return 130
    except (OSError, RuntimeError, cv2.error) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    finally:
        cam.release()
        if face is not None:
            face.close()
        if window_open:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    raise SystemExit(main())
