"""Unified ARGUS Reach entrypoint (ASK, DRIVE, CARE, SETTINGS) with shared camera."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time
from typing import Optional

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.camera.opencv_camera import OpenCVCamera
from src.eye.features import extract_eye_geometry
from src.eye.mediapipe_face_landmarker import FaceLandmarkerConfig, MediaPipeFaceLandmarker
from src.gaze.calibration import GazeCalibrator
from src.gaze.inference import GazeInferenceConfig, GazeInferenceEngine, extract_screen_feature_vector
from src.hand.hand_v2_numpy import HandGestureEngine
from src.runtime.gaze_boundary import GazeStabilizationBoundary, GazeStabilizationConfig
from src.runtime.unified_app import ASK_CARD_CATALOG, SECTIONS, ArgusUnifiedApp


def _draw_unified_frame(
    app: ArgusUnifiedApp,
    frame_bgr: Optional[np.ndarray],
    gaze_xy: Optional[tuple[float, float]],
    *,
    width: int = 1200,
    height: int = 800,
) -> np.ndarray:
    canvas = np.full((height, width, 3), (18, 20, 26), dtype=np.uint8)
    # Top navigation bar (ASK | DRIVE | CARE | SETTINGS)
    nav_h = 64
    tab_w = width // len(SECTIONS)
    for idx, sec in enumerate(SECTIONS):
        x1, x2 = idx * tab_w, (idx + 1) * tab_w - 4
        active = sec == app.active_section
        col = (40, 120, 220) if active else (36, 40, 50)
        cv2.rectangle(canvas, (x1 + 4, 6), (x2, nav_h - 6), col, -1)
        cv2.putText(canvas, f"[{idx + 1}] {sec}", (x1 + 24, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (245, 245, 250), 2)

    if app.estop_latched:
        cv2.rectangle(canvas, (0, nav_h), (width, nav_h + 38), (0, 0, 190), -1)
        cv2.putText(canvas, "EMERGENCY STOP LATCHED (Press R to Reset)", (24, nav_h + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    y_top = nav_h + (44 if app.estop_latched else 12)
    if app.active_section == "ASK":
        y_cur = y_top + 10
        for cat, items in ASK_CARD_CATALOG.items():
            cv2.putText(canvas, cat.upper(), (24, y_cur + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (140, 190, 255), 2)
            y_cur += 30
            cols = 4
            cw = (width - 64) // cols
            for i, (en, hi) in enumerate(items):
                r, c = divmod(i, cols)
                bx1 = 24 + c * cw
                by1 = y_cur + r * 62
                cv2.rectangle(canvas, (bx1, by1), (bx1 + cw - 10, by1 + 54), (42, 48, 60), -1)
                lbl = hi if app.settings.language in ("hi", "en_hi") else en
                cv2.putText(canvas, lbl[:22], (bx1 + 10, by1 + 34), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (240, 240, 245), 1)
            rows = (len(items) + cols - 1) // cols
            y_cur += rows * 62 + 12
    elif app.active_section == "DRIVE":
        cv2.putText(canvas, f"DRIVE SIM (MOTORS DISABLED): {app.drive_command.value}", (30, y_top + 50), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (80, 240, 140), 2)
        if app.last_hand_pred is not None:
            p = app.last_hand_pred
            cv2.putText(canvas, f"Hand: {p.stable_label} | Intent: {p.command_intent} | Conf: {p.confidence:.2f}", (30, y_top + 95), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (220, 220, 230), 1)
    elif app.active_section == "CARE":
        cv2.putText(canvas, f"CARE Local URL: {app.care_view.local_url}", (30, y_top + 45), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (230, 230, 240), 1)
        cv2.putText(canvas, f"Token: {app.care_view.masked_token()} (Press T to toggle)", (30, y_top + 80), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (180, 220, 255), 1)
        reqs = app.get_care_history(limit=8)
        for idx, req in enumerate(reqs):
            cv2.putText(canvas, f"- {req.get('request_type')} [{req.get('status')}] ({req.get('id')})", (30, y_top + 125 + idx * 32), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (210, 210, 220), 1)
    else:  # SETTINGS
        t = app.telemetry
        lines = [
            f"Camera: {app.settings.camera_device} | Layout: {app.settings.active_layout} | Gaze Qualified: {app.settings.gaze_qualified}",
            f"Filter Profile: {app.settings.filter_profile} | Dwell: {app.settings.dwell_seconds:.1f}s | Language: {app.settings.language}",
            f"FPS: {t.fps:.1f} | Gaze: {t.gaze_latency_ms:.1f} ms | Hand: {t.hand_latency_ms:.1f} ms | CPU: {t.cpu_percent:.1f}% | RAM: {t.ram_mb:.1f} MB",
        ]
        for idx, line in enumerate(lines):
            cv2.putText(canvas, line, (30, y_top + 45 + idx * 42), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (220, 230, 240), 1)

    if frame_bgr is not None:
        pip = cv2.resize(cv2.flip(frame_bgr, 1), (240, 180))
        canvas[height - 196 : height - 16, width - 256 : width - 16] = pip

    if gaze_xy is not None:
        gx, gy = int(gaze_xy[0] * width), int(gaze_xy[1] * height)
        cv2.circle(canvas, (gx, gy), 10, (0, 220, 255), 2)
    return canvas


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="ARGUS Reach Unified Application")
    parser.add_argument("--camera-device", default=None, help="Camera index or /dev/v4l/by-id path")
    parser.add_argument("--no-camera", action="store_true", help="Run without physical webcam")
    parser.add_argument("--headless", action="store_true", help="Run headless (no OpenCV window)")
    parser.add_argument("--smoke", action="store_true", help="Run one-shot startup/shutdown smoke check")
    parser.add_argument("--enable-lan", action="store_true", help="Bind Care server on LAN with auth token")
    parser.add_argument("--filter-profile", default="Original", choices=("Original", "Balanced", "Stable", "Responsive", "baseline", "steady"))
    args = parser.parse_args(argv)

    hand_eng = HandGestureEngine()
    boundary = GazeStabilizationBoundary(GazeStabilizationConfig(filter_profile=args.filter_profile))
    app = ArgusUnifiedApp(
        enable_lan=args.enable_lan,
        start_care_server=True,
        gaze_boundary=boundary,
        hand_engine=hand_eng,
    )

    if args.smoke or (args.headless and args.no_camera):
        app.refresh_telemetry(fps=0.0, gaze_latency_ms=0.0)
        print(
            f"[ARGUS UNIFIED OK] Section={app.active_section} | CareURL={app.care_view.local_url} | "
            f"Motors=DISABLED | RAM={app.telemetry.ram_mb:.1f}MB"
        )
        app.shutdown()
        return 0

    cam = None if args.no_camera else OpenCVCamera(camera_index=None if args.camera_device else 0, camera_device=args.camera_device, width=640, height=480, target_fps=30, fourcc="MJPG", buffer_size=1)
    face_lm = None if args.no_camera else MediaPipeFaceLandmarker(FaceLandmarkerConfig())
    gaze_eng = None if args.no_camera else GazeInferenceEngine(GazeInferenceConfig(backend="gazenet_v4_onnx"))

    try:
        if cam is not None:
            cam.open()
            if face_lm is not None:
                face_lm.initialize()
            if gaze_eng is not None:
                gaze_eng.initialize()

        win = "ARGUS Reach Unified"
        while True:
            frame = None
            gaze_xy = None
            gaze_ms = 0.0
            if cam is not None:
                ok, cf = cam.read()
                if ok and cf is not None:
                    frame = cf.image
                    if app.active_section == "DRIVE":
                        pred = hand_eng.process_frame(frame)
                        app.step_drive_hand(pred)
                    elif app.active_section == "ASK" and face_lm is not None and gaze_eng is not None:
                        lm_res = face_lm.process_frame(frame)
                        g_res = gaze_eng.infer(frame, lm_res)
                        gaze_ms = g_res.inference_latency_ms
                        feat = extract_screen_feature_vector(lm_res, g_res, include_geom_with_neural=True)
                        if feat is not None and g_res.yaw_rad is not None and g_res.pitch_rad is not None:
                            nx = max(0.0, min(1.0, 0.5 + float(g_res.yaw_rad)))
                            ny = max(0.0, min(1.0, 0.5 - float(g_res.pitch_rad)))
                            bx, by = boundary.apply_boundary(nx, ny, confidence=g_res.confidence)
                            if bx is not None and by is not None:
                                gaze_xy = (bx, by)

            app.refresh_telemetry(fps=(cam.measured_fps if cam is not None else 0.0), gaze_latency_ms=gaze_ms)
            if not args.headless:
                vis = _draw_unified_frame(app, frame, gaze_xy)
                cv2.imshow(win, vis)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    break
                if key in (ord("1"), ord("2"), ord("3"), ord("4")):
                    app.switch_section(SECTIONS[int(chr(key)) - 1])
                elif key in (ord("f"), ord("F")):
                    app.cycle_filter_profile()
                elif key in (ord("r"), ord("R")):
                    app.reset_emergency_stop()
                elif key in (ord("t"), ord("T")):
                    app.toggle_care_token_visibility()
            else:
                time.sleep(0.02)
    finally:
        if cam is not None:
            cam.close()
        if face_lm is not None:
            face_lm.close()
        if gaze_eng is not None:
            gaze_eng.close()
        app.shutdown()
        if not args.headless:
            cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
