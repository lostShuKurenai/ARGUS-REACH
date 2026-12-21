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
from src.eye.mediapipe_face_landmarker import FaceLandmarkerConfig, MediaPipeFaceLandmarker
from src.gaze.calibration_registry import capture_signature
from src.gaze.inference import GazeInferenceConfig, GazeInferenceEngine, extract_screen_feature_vector
from src.hand.hand_v2_numpy import HandGestureEngine
from src.iot.care_launcher import open_url_in_brave_once, verify_server_health, wait_for_server_ready
from src.runtime.gaze_boundary import GazeStabilizationBoundary, GazeStabilizationConfig
from src.runtime.live_gaze_controller import LiveGazeController
from src.runtime.sticky_focus import StickyTargetRect
from src.runtime.unified_app import ASK_CARD_CATALOG, SECTIONS, ArgusUnifiedApp
from src.ui.desktop_app import ArgusDesktopApp


def _draw_unified_frame(
    app: ArgusUnifiedApp,
    frame_bgr: Optional[np.ndarray],
    gaze_xy: Optional[tuple[float, float]],
    *,
    width: int = 1200,
    height: int = 800,
) -> np.ndarray:
    canvas = np.full((height, width, 3), (18, 20, 26), dtype=np.uint8)
    nav_h = 64
    tab_w = width // len(SECTIONS)
    for idx, sec in enumerate(SECTIONS):
        x1, x2 = idx * tab_w, (idx + 1) * tab_w - 4
        col = (40, 120, 220) if sec == app.active_section else (36, 40, 50)
        cv2.rectangle(canvas, (x1 + 4, 6), (x2, nav_h - 6), col, -1)
        cv2.putText(canvas, f"[{idx + 1}] {sec}", (x1 + 24, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (245, 245, 250), 2)

    if app.estop_latched:
        cv2.rectangle(canvas, (0, nav_h), (width, nav_h + 38), (0, 0, 190), -1)
        cv2.putText(canvas, "EMERGENCY STOP LATCHED (Press R to Reset)", (24, nav_h + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    y_top = nav_h + (44 if app.estop_latched else 12)
    if app.active_section == "ASK":
        y_cur = y_top + 10
        active_sticky = app.sticky_focus.active_target
        for cat, items in ASK_CARD_CATALOG.items():
            cv2.putText(canvas, cat.upper(), (24, y_cur + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (140, 190, 255), 2)
            y_cur += 30
            cols = 4
            cw = (width - 64) // cols
            for i, (en, hi) in enumerate(items):
                r, c = divmod(i, cols)
                bx1 = 24 + c * cw
                by1 = y_cur + r * 62
                card_col = (35, 110, 90) if en == active_sticky else (42, 48, 60)
                cv2.rectangle(canvas, (bx1, by1), (bx1 + cw - 10, by1 + 54), card_col, -1)
                lbl = hi if app.settings.language in ("hi", "en_hi") else en
                cv2.putText(canvas, lbl[:22], (bx1 + 10, by1 + 34), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (240, 240, 245), 1)
            y_cur += ((len(items) + cols - 1) // cols) * 62 + 12
    elif app.active_section == "DRIVE":
        cv2.putText(canvas, f"DRIVE SIM (MOTORS DISABLED): {app.drive_command.value}", (30, y_top + 50), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (80, 240, 140), 2)
        if app.last_hand_pred is not None:
            p = app.last_hand_pred
            cv2.putText(canvas, f"Hand: {p.stable_label} | Intent: {p.command_intent} | Conf: {p.confidence:.2f}", (30, y_top + 95), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (220, 220, 230), 1)
    elif app.active_section == "CARE":
        cv2.putText(canvas, f"CARE Local URL: {app.care_view.local_url}", (30, y_top + 45), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (230, 230, 240), 1)
        cv2.putText(canvas, f"Token: {app.care_view.masked_token()} (Press T to toggle)", (30, y_top + 80), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (180, 220, 255), 1)
        for idx, req in enumerate(app.get_care_history(limit=8)):
            cv2.putText(canvas, f"- {req.get('request_type')} [{req.get('status')}] ({req.get('request_id')})", (30, y_top + 125 + idx * 32), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (210, 210, 220), 1)
    else:
        t = app.telemetry
        lat = app.latency_profiler.summary()
        lines = [
            f"Camera: {app.settings.camera_device} | Layout: {app.settings.active_layout} | Gaze Qualified: {app.settings.gaze_qualified}",
            f"Filter: {app.settings.filter_profile} [F] | Sticky Focus: {app.settings.sticky_focus_enabled} | Dwell: {app.settings.dwell_seconds:.1f}s",
            f"FPS: {t.fps:.1f} | Gaze: {t.gaze_latency_ms:.1f}ms | Hand: {t.hand_latency_ms:.1f}ms | CPU: {t.cpu_percent:.1f}% | RAM: {t.ram_mb:.1f}MB",
            f"Median ms - Capture: {lat['camera_capture_ms']['median_ms']:.1f} | Landmark: {lat['face_landmark_ms']['median_ms']:.1f} | V4: {lat['v4_onnx_ms']['median_ms']:.1f}",
        ]
        for idx, line in enumerate(lines):
            cv2.putText(canvas, line, (30, y_top + 45 + idx * 40), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (220, 230, 240), 1)

    if frame_bgr is not None:
        pip = cv2.resize(cv2.flip(frame_bgr, 1), (240, 180))
        canvas[height - 196 : height - 16, width - 256 : width - 16] = pip

    if gaze_xy is not None and not app.settings.minimal_cursor:
        gx, gy = int(gaze_xy[0] * width), int(gaze_xy[1] * height)
        cv2.circle(canvas, (gx, gy), 10, (0, 220, 255), 2)
    return canvas


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="ARGUS Reach Unified Application")
    parser.add_argument("--camera-device", default=None, help="Camera index or /dev/v4l/by-id path")
    parser.add_argument(
        "--prefer-internal-camera",
        action="store_true",
        help="Diagnostic A/B option: prefer the internal laptop webcam instead of Logitech C930e when --camera-device is unset",
    )
    parser.add_argument("--no-camera", action="store_true", help="Run without physical webcam")
    parser.add_argument("--headless", action="store_true", help="Run headless (no OpenCV window)")
    parser.add_argument("--smoke", action="store_true", help="Run one-shot startup/shutdown smoke check")
    parser.add_argument("--enable-lan", action="store_true", help="Bind Care server on LAN with auth token")
    parser.add_argument("--filter-profile", default=None, choices=("Original", "Balanced", "Stable", "Smooth", "Responsive", "baseline", "steady"))
    parser.add_argument("--ui", default="desktop", choices=("desktop", "opencv"), help="GUI frontend (default: desktop)")
    parser.add_argument("--fullscreen", action="store_true", help="Launch desktop UI fullscreen")
    parser.add_argument("--demo-eye", action="store_true", help="Eye Gaze + IoT demo mode (isolated DB + Brave auto-open)")
    parser.add_argument("--demo-hand", action="store_true", help="Hand Gesture + Virtual Mobility demo mode")
    parser.add_argument("--final-integration", action="store_true", help="Unified live Eye + Hand + IoT integration session with isolated test DB")
    parser.add_argument("--db-path", default=None, help="Override Care SQLite database path")
    parser.add_argument("--care-port", type=int, default=0, help="Caregiver dashboard port (0 = ephemeral free port)")
    parser.add_argument("--preview", action="store_true", help="Start in mouse/keyboard UI preview instead of live eye mode")
    args = parser.parse_args(argv)

    boundary = (
        GazeStabilizationBoundary(GazeStabilizationConfig(filter_profile=args.filter_profile))
        if args.filter_profile is not None
        else None
    )
    if args.db_path:
        care_db: Optional[Path] = Path(args.db_path)
    elif args.final_integration:
        care_db = Path("reports/demo_sessions/final_integration_care.db")
    elif args.demo_eye:
        care_db = Path("reports/demo_sessions/eye_demo_care.db")
    else:
        care_db = None

    app = ArgusUnifiedApp(
        db_path=care_db,
        care_port=int(args.care_port),
        enable_lan=args.enable_lan,
        start_care_server=True,
        demo_mode=bool(args.demo_eye or args.final_integration),
        gaze_boundary=boundary,
        hand_engine=None,  # Lazy initialization when DRIVE is selected
        allow_care_port_fallback=True,
    )
    if args.filter_profile is not None and boundary is not None:
        app.settings.filter_profile = boundary.filter_profile
    if args.demo_hand and not args.final_integration:
        app.switch_section("DRIVE")
    if (args.demo_eye or args.final_integration) and app.care_server is not None and not args.headless and not args.smoke:
        if wait_for_server_ready("127.0.0.1", app.care_server.port, timeout_s=4.0):
            healthy, health_info = verify_server_health(
                "127.0.0.1",
                app.care_server.port,
                auth_token=(app.care_view.access_token or None),
                timeout_s=2.0,
            )
            opened, msg = (open_url_in_brave_once(app.care_view.local_url) if healthy else (False, f"Health check failed: {health_info}"))
            lan_note = f" | LAN={app.care_view.lan_url}" if app.care_view.lan_url else " | LAN=loopback-only"
            tok_note = " | Token=CONFIGURED(view in Care tab)" if app.care_view.access_token else ""
            print(f"[ARGUS CARE] HealthOK={healthy} | {msg}{lan_note}{tok_note} (opened={opened})")

    if args.smoke or (args.headless and args.no_camera):
        app.refresh_telemetry(fps=0.0, gaze_latency_ms=0.0)
        lan_info = f" | LanURL={app.care_view.lan_url}" if app.care_view.lan_url else ""
        print(
            f"[ARGUS UNIFIED OK] Section={app.active_section} | CareURL={app.care_view.local_url}{lan_info} | "
            f"Motors=DISABLED | Filter={app.settings.filter_profile} | RAM={app.telemetry.ram_mb:.1f}MB"
        )
        app.shutdown()
        return 0

    cam_idx = int(args.camera_device) if (args.camera_device and str(args.camera_device).isdigit()) else None
    cam_dev = str(args.camera_device) if (args.camera_device and not str(args.camera_device).isdigit()) else None
    cam = None if args.no_camera else OpenCVCamera(
        camera_index=cam_idx,
        camera_device=cam_dev,
        prefer_external=(not args.prefer_internal_camera),
        width=640,
        height=480,
        target_fps=30,
        fourcc="MJPG",
        buffer_size=1,
    )
    face_lm: Optional[MediaPipeFaceLandmarker] = None
    gaze_eng: Optional[GazeInferenceEngine] = None
    hand_eng: Optional[HandGestureEngine] = None
    gaze_ctrl: Optional[LiveGazeController] = None

    try:
        cam_opened = False
        if cam is not None:
            cam_opened = bool(cam.open())
            if cam_opened:
                app.settings.camera_device = str(getattr(cam, "device", cam_dev or f"video{cam_idx or 0}"))

        if args.ui == "desktop" and not args.headless:
            cam_sig = capture_signature(cam, 640, 480, "MJPG") if cam is not None else "no_camera"
            active_cam_sig = cam_sig
            gaze_ctrl = LiveGazeController(app, camera_signature=cam_sig, screen_geometry="1280x840")
            if not args.demo_hand and cam_opened:
                gaze_ctrl.initialize()
                eff_lay, eff_kind, eff_reason = app.effective_ask_layout()
                print(
                    f"[ARGUS GAZE] Profile={gaze_ctrl.cal_state.last_summary} | "
                    f"Requested={app.settings.requested_layout} | Effective={eff_lay or 'NONE'} ({eff_kind}) | "
                    f"HorizontalOnly={app.gaze_boundary.config.horizontal_only} | Filter={app.gaze_boundary.filter_profile}"
                    + (f" | Reason={eff_reason}" if eff_reason else "")
                )

            desktop: Optional[ArgusDesktopApp] = None

            last_telemetry_s = 0.0

            def _desktop_step() -> Optional[np.ndarray]:
                nonlocal hand_eng, last_telemetry_s, active_cam_sig
                if cam is None or not cam_opened or desktop is None:
                    return None
                t_cap0 = time.perf_counter()
                cf = cam.read()
                app.latency_profiler.record("camera_capture_ms", (time.perf_counter() - t_cap0) * 1000.0)
                if cf is None or not cf.is_valid or cf.data is None:
                    app.invalidate_drive_on_camera_failure("camera_read_failed")
                    desktop.set_camera_status("CAMERA OFFLINE / READ FAILED")
                    return None
                cur_sig = capture_signature(cam, 640, 480, "MJPG")
                if cur_sig != active_cam_sig:
                    active_cam_sig = cur_sig
                    app.invalidate_drive_on_camera_failure("camera_switched")
                    if gaze_ctrl is not None:
                        gaze_ctrl.handle_camera_switch(cur_sig)
                        eff_lay, eff_kind, eff_reason = app.effective_ask_layout()
                        print(
                            f"[ARGUS CAMERA SWITCH] Sig={cur_sig} | Profile={gaze_ctrl.cal_state.last_summary} | "
                            f"Requested={app.settings.requested_layout} | Effective={eff_lay or 'NONE'} ({eff_kind})"
                            + (f" | Reason={eff_reason}" if eff_reason else "")
                        )
                frame_bgr = cf.data
                status = "CAMERA ACTIVE"
                app.latency_profiler.record("frame_age_ms", max(0.0, (time.monotonic() - cf.timestamp_s) * 1000.0))
                gaze_lat_ms = 0.0
                if app.active_section == "DRIVE":
                    if hand_eng is None:
                        hand_eng = HandGestureEngine()
                        app.hand_engine = hand_eng
                    pred = hand_eng.process_frame(frame_bgr, timestamp_ms=int(round(cf.timestamp_s * 1000.0)))
                    app.step_drive_hand(pred)
                elif app.active_section == "ASK" and gaze_ctrl is not None:
                    revision, targets, confirming = desktop.gaze_input()
                    gstate = gaze_ctrl.process_frame(
                        cf,
                        targets=targets,
                        paused=desktop.rest_eyes_paused,
                        confirming=confirming,
                    )
                    gaze_lat_ms = gstate.gaze_latency_ms
                    desktop.set_gaze_state(gstate, revision)
                    if gstate.error:
                        status = f"GAZE ERROR: {gstate.error}"
                desktop.set_camera_status(status)
                if time.monotonic() - last_telemetry_s >= 0.5:
                    last_telemetry_s = time.monotonic()
                    app.refresh_telemetry(fps=cam.measured_fps, gaze_latency_ms=gaze_lat_ms)
                return frame_bgr

            desktop = ArgusDesktopApp(
                app,
                fullscreen=args.fullscreen,
                camera_step_fn=_desktop_step if (cam is not None and cam_opened) else None,
                gaze_controller=gaze_ctrl,
                preview_if_unqualified=args.preview,
            )
            if cam is None:
                desktop.set_camera_status("NO CAMERA (--no-camera)")
            elif not cam_opened:
                desktop.set_camera_status(f"CAMERA FAILED TO OPEN: {getattr(cam, 'last_error', 'check /dev/video*')}")
            elif gaze_ctrl.init_error:
                desktop.set_camera_status(f"GAZE INIT ERROR: {gaze_ctrl.init_error}")
            else:
                desktop.set_camera_status("CAMERA ACTIVE")
            try:
                desktop.run()
            except KeyboardInterrupt:
                pass
            return 0

        win = "ARGUS Reach Unified"
        while True:
            frame = None
            gaze_xy = None
            gaze_ms = 0.0
            if cam is not None:
                t_cap0 = time.perf_counter()
                cf = cam.read()
                t_cap1 = time.perf_counter()
                app.latency_profiler.record("camera_capture_ms", (t_cap1 - t_cap0) * 1000.0)

                if cf is not None and cf.is_valid and cf.data is not None:
                    frame = cf.data
                    app.latency_profiler.record("frame_age_ms", max(0.0, (time.monotonic() - cf.timestamp_s) * 1000.0))

                    if app.active_section == "DRIVE":
                        if hand_eng is None:
                            hand_eng = HandGestureEngine()
                            app.hand_engine = hand_eng
                        pred = hand_eng.process_frame(frame, timestamp_ms=int(round(cf.timestamp_s * 1000.0)))
                        app.step_drive_hand(pred)
                    elif app.active_section == "ASK":
                        if face_lm is None:
                            face_lm = MediaPipeFaceLandmarker(FaceLandmarkerConfig())
                            face_lm.initialize()
                        if gaze_eng is None:
                            gaze_eng = GazeInferenceEngine(GazeInferenceConfig(backend="gazenet_v4_onnx"))
                            gaze_eng.initialize()
                        lm_res = face_lm.process_frame(cf)
                        app.latency_profiler.record("face_landmark_ms", lm_res.inference_latency_ms)
                        g_res = gaze_eng.predict(frame, lm_res, timestamp_s=cf.timestamp_s, raw_face_landmarks=face_lm.last_raw_landmarks)
                        gaze_ms = g_res.inference_latency_ms
                        app.latency_profiler.record("v4_onnx_ms", gaze_ms)

                        t_f0 = time.perf_counter()
                        feat = extract_screen_feature_vector(lm_res, g_res, include_geom_with_neural=True)
                        app.latency_profiler.record("hybrid_feature_ms", (time.perf_counter() - t_f0) * 1000.0)

                        if feat is not None and g_res.yaw_rad is not None and g_res.pitch_rad is not None:
                            raw_xy = (max(0.0, min(1.0, 0.5 + float(g_res.yaw_rad))), max(0.0, min(1.0, 0.5 - float(g_res.pitch_rad))))
                            t_flt0 = time.perf_counter()
                            fx, fy = boundary.apply_boundary(raw_xy[0], raw_xy[1], confidence=g_res.confidence, timestamp_s=cf.timestamp_s)
                            app.latency_profiler.record("cursor_filter_ms", (time.perf_counter() - t_flt0) * 1000.0)

                            t_int0 = time.perf_counter()
                            targets = [StickyTargetRect(b.label, b.x1, b.y1, b.x2, b.y2) for b in app.patient_ui.buttons]
                            snap = app.sticky_focus.update(
                                valid=(fx is not None and fy is not None),
                                timestamp_s=cf.timestamp_s,
                                raw_xy=raw_xy,
                                calibrated_xy=raw_xy,
                                filtered_xy=(fx, fy) if (fx is not None and fy is not None) else None,
                                targets=targets,
                            )
                            app.latency_profiler.record("target_interaction_ms", (time.perf_counter() - t_int0) * 1000.0)
                            gaze_xy = snap.visual_xy
                        else:
                            app.sticky_focus.update(valid=False, timestamp_s=cf.timestamp_s, raw_xy=None, calibrated_xy=None, filtered_xy=None, targets=())

            app.refresh_telemetry(fps=(cam.measured_fps if cam is not None else 0.0), gaze_latency_ms=gaze_ms)
            if not args.headless:
                t_ren0 = time.perf_counter()
                vis = _draw_unified_frame(app, frame, gaze_xy)
                cv2.imshow(win, vis)
                app.latency_profiler.record("ui_render_ms", (time.perf_counter() - t_ren0) * 1000.0)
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
        for res, method in ((cam, "release"), (gaze_ctrl, "close"), (face_lm, "close"), (app, "shutdown")):
            if res is not None:
                try:
                    getattr(res, method)()
                except Exception:
                    pass
        if not args.headless:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
