"""Standalone live webcam test for Hand V2 NumPy Gesture Recognition."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.camera.opencv_camera import OpenCVCamera
from src.hand.hand_v2_numpy import HAND_CONNECTIONS, HandGestureEngine, HandGesturePrediction


def _draw_hand_overlay(
    frame_bgr: np.ndarray,
    pred: HandGesturePrediction,
    fps: float,
    estop_latched: bool,
) -> np.ndarray:
    canvas = cv2.flip(frame_bgr, 1)
    h, w = canvas.shape[:2]

    if pred.landmarks_norm is not None:
        pts_px = [(int(round((1.0 - float(x)) * w)), int(round(float(y) * h))) for x, y, _ in pred.landmarks_norm]
        for a, b in HAND_CONNECTIONS:
            cv2.line(canvas, pts_px[a], pts_px[b], (80, 220, 255), 2, cv2.LINE_AA)
        for idx, (px, py) in enumerate(pts_px):
            color = (0, 255, 130) if idx in (4, 8, 12, 16, 20) else (255, 255, 255)
            cv2.circle(canvas, (px, py), 4, color, -1, cv2.LINE_AA)

    cv2.rectangle(canvas, (0, 0), (w, 118), (20, 20, 24), -1)
    if estop_latched:
        status_col, headline = (0, 0, 255), "E-STOP LATCHED (Press R to reset)"
    elif pred.stable_label in ("open_palm", "no_hand"):
        status_col, headline = (0, 200, 255), f"{pred.stable_label.upper()} -> {pred.command_intent}"
    elif pred.stable_label in ("point_up", "point_down", "point_left", "point_right"):
        status_col, headline = (0, 255, 130), f"{pred.stable_label.upper()} -> {pred.command_intent}"
    else:
        status_col, headline = (160, 160, 180), f"REJECTED / IDLE ({pred.rejected_reason or 'none'})"

    cv2.putText(canvas, headline, (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.78, status_col, 2, cv2.LINE_AA)
    cv2.putText(
        canvas,
        f"Raw: {pred.raw_label} | Conf: {pred.confidence:.2f} | Margin: {pred.margin:.2f} | Geom: {pred.geometric_label}",
        (16, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (230, 230, 235), 1, cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"FPS: {fps:.1f} | Landmark: {pred.landmark_ms:.1f} ms | MLP: {pred.infer_ms:.3f} ms | Hand: {pred.handedness}",
        (16, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (180, 220, 255), 1, cv2.LINE_AA,
    )
    cv2.putText(canvas, "Controls: R = Reset E-STOP | Q / ESC = Quit", (16, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (200, 200, 200), 1, cv2.LINE_AA)
    return canvas


def main() -> int:
    parser = argparse.ArgumentParser(description="Live webcam test for ARGUS REACH Hand V2 NumPy baseline.")
    parser.add_argument("--camera", default=0, help="OpenCV camera index or device path (default: 0)")
    args = parser.parse_args()

    estop_latched = False
    cam_idx = int(args.camera) if str(args.camera).isdigit() else None
    cam_dev = None if str(args.camera).isdigit() else str(args.camera)
    cam = OpenCVCamera(camera_index=cam_idx, camera_device=cam_dev, width=640, height=480, target_fps=30, fourcc="MJPG", buffer_size=1)
    engine = HandGestureEngine()
    try:
        cam.open()
        while True:
            cf = cam.read()
            if cf is None or not getattr(cf, "is_valid", False) or cf.data is None:
                time.sleep(0.005)
                continue
            frame = cf.data
            ts_ms = int(round(cf.timestamp_s * 1000.0)) if getattr(cf, "timestamp_s", 0.0) > 0 else int(time.perf_counter() * 1000.0)
            pred = engine.process_frame(frame, timestamp_ms=ts_ms)
            if pred.emergency_stop:
                estop_latched = True
            cv2.imshow("ARGUS REACH - Hand V2 NumPy", _draw_hand_overlay(frame, pred, cam.measured_fps, estop_latched))
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            if key in (ord("r"), ord("R")):
                estop_latched = False
                engine.reset()
    finally:
        for cleanup in (cam.release, engine.close, cv2.destroyAllWindows):
            try:
                cleanup()
            except Exception:
                pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
