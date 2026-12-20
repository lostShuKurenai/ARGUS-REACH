"""Bounded end-to-end integration tests for IoT Caregiver dashboard, Eye + Hand switching, and launcher."""

from __future__ import annotations

import http.client
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import run_argus_unified
from src.camera.opencv_camera import OpenCVCamera
from src.control import WheelchairCommand
from src.gaze.calibration_registry import CalibrationRegistry
from src.gaze.screen_calibration import LinearRidgeScreenCalibrator
from src.gaze.v4_release import V4_PREPROCESSING
from src.hand.hand_v2_numpy import HandGestureEngine, HandGesturePrediction
from src.iot.care_launcher import verify_server_health
from src.iot.dashboard import CaregiverDashboardServer
from src.iot.protocol import LocalIoTStateStore
from src.runtime.live_gaze_controller import LiveGazeController, LiveGazeFrameState
from src.runtime.unified_app import ASK_SIX_PAGES, ArgusUnifiedApp
from src.ui.desktop_app import ArgusDesktopApp


def _http_json(
    port: int,
    method: str,
    path: str,
    *,
    body: dict | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], dict]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=3.0)
    hdrs = dict(headers or {})
    raw_body = None
    if body is not None:
        raw_body = json.dumps(body).encode("utf-8")
        hdrs["Content-Type"] = "application/json"
    try:
        conn.request(method, path, body=raw_body, headers=hdrs)
        resp = conn.getresponse()
        data = resp.read().decode("utf-8", errors="replace")
        resp_headers = {k.lower(): v for k, v in resp.getheaders()}
        try:
            parsed = json.loads(data) if data else {}
        except json.JSONDecodeError:
            parsed = {"raw": data}
        return resp.status, resp_headers, parsed
    finally:
        conn.close()


class FinalLauncherAndIoTInvestigationTests(unittest.TestCase):
    def test_final_integration_script_executable_flags_and_isolated_db(self) -> None:
        script = REPO_ROOT / "scripts" / "launch_final_integration_test.sh"
        self.assertTrue(script.is_file())
        self.assertTrue(os.access(script, os.X_OK), "launch_final_integration_test.sh must be executable")
        txt = script.read_text(encoding="utf-8")
        self.assertIn("--final-integration", txt)
        self.assertIn("--enable-lan", txt)
        self.assertNotIn("--preview", txt)
        self.assertNotIn("--no-camera", txt)

        with tempfile.TemporaryDirectory(prefix="argus_fi_smoke_") as tmp:
            db_p = Path(tmp) / "fi_smoke.db"
            rc = run_argus_unified.main(["--final-integration", "--enable-lan", "--db-path", str(db_p), "--no-camera", "--headless", "--smoke"])
            self.assertEqual(rc, 0)
            self.assertTrue(db_p.is_file())

    def test_lan_url_auth_port_conflict_and_all_16_request_types_delivery(self) -> None:
        with tempfile.TemporaryDirectory(prefix="argus_iot_full_") as tmp:
            db_p = Path(tmp) / "iot_full.db"
            # Occupy a port to verify port-conflict fallback
            busy_srv = CaregiverDashboardServer(host="127.0.0.1", port=0, store=LocalIoTStateStore(db_path=Path(tmp) / "busy.db"))
            busy_srv.start(background=True)
            busy_port = busy_srv.port
            try:
                app = ArgusUnifiedApp(
                    db_path=db_p,
                    care_port=busy_port,
                    enable_lan=True,
                    start_care_server=True,
                    demo_mode=True,
                    settings_path=Path(tmp) / "ui.json",
                    allow_care_port_fallback=True,
                )
            finally:
                busy_srv.stop()

            try:
                assert app.care_server is not None
                self.assertTrue(app.care_view.port_fallback_used)
                self.assertNotEqual(app.care_server.port, busy_port)
                self.assertTrue(app.care_view.local_url.startswith("http://127.0.0.1:"))
                self.assertIsNotNone(app.care_view.lan_url)
                self.assertNotIn("0.0.0.0", app.care_view.lan_url or "")
                self.assertTrue(bool(app.care_view.access_token))

                port = app.care_server.port
                # 1. Unauthenticated requests MUST fail
                st_root, hdr_root, _ = _http_json(port, "GET", "/")
                self.assertEqual(st_root, 302)
                self.assertEqual(hdr_root.get("location"), "/login")
                st_api, _, _ = _http_json(port, "GET", "/api/state")
                self.assertEqual(st_api, 401)
                st_bad_login, _, _ = _http_json(port, "POST", "/login", body={"token": "wrong-token"})
                self.assertEqual(st_bad_login, 401)

                # 2. Server health verification succeeds with token
                healthy, health_data = verify_server_health("127.0.0.1", port, auth_token=app.care_view.access_token, timeout_s=2.0)
                self.assertTrue(healthy, health_data)

                # 3. Cookie auth login works cleanly for Brave / LAN browser
                st_ok_login, hdr_login, login_data = _http_json(port, "POST", "/login", body={"token": app.care_view.access_token})
                self.assertEqual(st_ok_login, 200)
                self.assertTrue(login_data.get("ok"))
                cookie_val = hdr_login.get("set-cookie", "").split(";", 1)[0]
                self.assertTrue(cookie_val.startswith("argus_care_session="))
                auth_hdr = {"Cookie": cookie_val}

                # 4. Push live heartbeat -> Dashboard reports ASSIST CONNECTED + Motors DISABLED
                app.refresh_telemetry(fps=22.5, gaze_latency_ms=16.8)
                st_state, _, state_data = _http_json(port, "GET", "/api/state", headers=auth_hdr)
                self.assertEqual(st_state, 200)
                self.assertTrue(state_data["connection"]["connected"])
                self.assertEqual(state_data["connection"]["reason"], "heartbeat_ok")
                self.assertTrue(state_data["physical_motors_disabled"])
                self.assertAlmostEqual(state_data["telemetry"]["fps"], 22.5, places=1)
                session_id = state_data["session"]["id"]

                # 5. Non-dispatch controls never send requests (even when gaze is qualified)
                app.set_gaze_qualification(qualified=True, layouts=("reach3", "reach_horizontal"))
                for nav_lbl in ("Next", "Previous", "Rest Eyes", "Repeat"):
                    self.assertTrue(app.dispatch_ask_card(nav_lbl, source="gaze" if nav_lbl != "Repeat" else "ui_click"))
                self.assertEqual(len(app.get_care_history(limit=50)), 0)

                # 6. All 16 requestable ASK cards dispatch, prioritize Pain/Help, reject duplicates, ack & resolve
                request_labels = [
                    lbl for page in ASK_SIX_PAGES for lbl in page if lbl not in ("Next", "Repeat", "Rest Eyes")
                ]
                self.assertEqual(len(request_labels), 16)
                latencies_ms = []
                for lbl in request_labels:
                    t0 = time.perf_counter()
                    self.assertTrue(app.dispatch_ask_card(lbl, source="gaze"), f"Failed dispatch for {lbl}")
                    # Duplicate guard immediately blocks second identical pending request
                    self.assertFalse(app.dispatch_ask_card(lbl, source="gaze"))
                    _, _, s_now = _http_json(port, "GET", "/api/state", headers=auth_hdr)
                    latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                    match = next((r for r in s_now["requests"] if r["request_type"] == lbl or r["canonical_type"] == lbl), None)
                    self.assertIsNotNone(match, f"Missing {lbl} in /api/state")
                    assert match is not None
                    if lbl in ("Pain", "Help"):
                        self.assertEqual(match["priority"], "HIGH")
                        self.assertIn(match, s_now["urgent_requests"])
                    else:
                        self.assertEqual(match["priority"], "NORMAL")

                # 7. Urgent requests sort first in /api/state & duplicate ack rejected cleanly (409)
                _, _, s_all = _http_json(port, "GET", "/api/state", headers=auth_hdr)
                self.assertEqual(s_all["counts"]["pending"], 16)
                self.assertEqual(s_all["requests"][0]["priority"], "HIGH")
                first_id = s_all["requests"][0]["request_id"]
                st_ack1, _, ack1 = _http_json(port, "POST", f"/api/requests/{first_id}/ack", body={"session_id": session_id}, headers=auth_hdr)
                self.assertEqual(st_ack1, 200)
                self.assertEqual(ack1["request"]["status"], "ACKNOWLEDGED")
                st_ack2, _, _ = _http_json(port, "POST", f"/api/requests/{first_id}/ack", body={"session_id": session_id}, headers=auth_hdr)
                self.assertEqual(st_ack2, 409)
                st_res, _, res_d = _http_json(port, "POST", f"/api/requests/{first_id}/resolve", body={"session_id": session_id}, headers=auth_hdr)
                self.assertEqual(st_res, 200)
                self.assertEqual(res_d["request"]["status"], "RESOLVED")
                self.assertLess(max(latencies_ms), 250.0)
            finally:
                app.shutdown()

    def test_shared_camera_and_eye_hand_section_switching(self) -> None:
        with tempfile.TemporaryDirectory(prefix="argus_cam_sw_") as tmp:
            app = ArgusUnifiedApp(db_path=Path(tmp) / "sw.db", start_care_server=False, settings_path=Path(tmp) / "ui.json")
            ctrl = LiveGazeController(app, camera_signature="test_sig", screen_geometry="1280x840")
            hand = HandGestureEngine()
            cam = OpenCVCamera(camera_index=0, width=640, height=480, target_fps=30, fourcc="MJPG", buffer_size=1)
            opened = cam.open()
            try:
                self.assertTrue(ctrl.initialize(), ctrl.init_error)
                if opened:
                    cf = cam.read()
                    self.assertTrue(cf.is_valid and cf.data is not None)
                    gstate = ctrl.process_frame(cf, targets=())
                    self.assertIn(gstate.tracking_state, ("ACTIVE", "TRACKING_LOST", "BLINK_HOLD"))
                    app.switch_section("DRIVE")
                    app.set_drive_armed(True)
                    hpred = hand.process_frame(cf.data, timestamp_ms=int(round(cf.timestamp_s * 1000.0)))
                    self.assertEqual(hpred.command_intent, "STOP" if not hpred.hand_detected else hpred.command_intent)
                    app.step_drive_hand(hpred)
                    app.switch_section("ASK")
                    self.assertFalse(app.drive_armed)
                    self.assertEqual(app.drive_command, WheelchairCommand.STOP)
            finally:
                cam.release()
                hand.close()
                ctrl.close()
                app.shutdown()


@unittest.skipUnless(bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")), "GUI display required")
class FinalDesktopIoTSyncAndE2ETests(unittest.TestCase):
    def _pump(self, gui: ArgusDesktopApp, cycles: int = 3) -> None:
        for _ in range(cycles):
            gui.root.update_idletasks()
            gui.root.update()

    def test_eye_dwell_confirm_iot_delivery_and_caregiver_ack_reply_sync(self) -> None:
        with tempfile.TemporaryDirectory(prefix="argus_e2e_sync_") as tmp:
            app = ArgusUnifiedApp(
                db_path=Path(tmp) / "e2e.db",
                enable_lan=True,
                start_care_server=True,
                demo_mode=True,
                settings_path=Path(tmp) / "ui.json",
            )
            ctrl = LiveGazeController(app, camera_signature="sig_e2e", screen_geometry="1280x840")
            cal = LinearRidgeScreenCalibrator(alpha=0.05)
            rng = np.random.default_rng(19)
            feats, xy = [], []
            for tx in (0.20, 0.80):
                for ty in (0.25, 0.75):
                    for _ in range(4):
                        f = np.zeros(7, dtype=np.float32)
                        f[0] = (tx - 0.5) * 0.5 + float(rng.normal(0, 0.004))
                        f[1] = (ty - 0.5) * 0.5 + float(rng.normal(0, 0.004))
                        feats.append(f)
                        xy.append((tx, ty))
            cal.fit(np.asarray(feats, dtype=np.float32), np.asarray(xy, dtype=np.float32))
            ctrl.calibrator = cal
            app.set_gaze_qualification(qualified=True, layouts=("reach3", "reach_horizontal"))
            app.select_ask_layout("reach3")

            gui = ArgusDesktopApp(app, gaze_controller=ctrl, preview_if_unqualified=False)
            try:
                self._pump(gui)
                # 1. Select Water via dwell -> Confirm -> Caregiver DB + HTTP server
                gui.begin_confirmation("Water", source="gaze")
                self._pump(gui)
                self.assertEqual(gui.confirmation_target, "Water")
                self.assertTrue(gui.confirm_pending(source="gaze"))
                self._pump(gui)

                assert app.care_server is not None
                port = app.care_server.port
                _, hdr_login, _ = _http_json(port, "POST", "/login", body={"token": app.care_view.access_token})
                auth_hdr = {"Cookie": hdr_login.get("set-cookie", "").split(";", 1)[0]}
                _, _, s_data = _http_json(port, "GET", "/api/state", headers=auth_hdr)
                self.assertEqual(len(s_data["requests"]), 1)
                req_id = s_data["requests"][0]["request_id"]
                sess_id = s_data["session"]["id"]

                # Seed poll baseline, then caregiver acknowledges & replies via Brave HTTP endpoints
                app.poll_care_updates()
                st_ack, _, _ = _http_json(port, "POST", f"/api/requests/{req_id}/ack", body={"session_id": sess_id, "acknowledged_by": "brave_care"}, headers=auth_hdr)
                self.assertEqual(st_ack, 200)
                fb, _ = app.poll_care_updates()
                self.assertIn("acknowledged Water", fb or "")

                st_rep, _, _ = _http_json(port, "POST", "/api/patient/reply", body={"session_id": sess_id, "message": "Someone is coming"}, headers=auth_hdr)
                self.assertEqual(st_rep, 200)
                fb2, _ = app.poll_care_updates()
                self.assertIn("Someone is coming", fb2 or "")

                # 2. Rest Eyes remote resume from Caregiver Dashboard unpauses Patient UI
                gui._toggle_rest_eyes()
                self.assertTrue(gui.rest_eyes_paused)
                st_res_eyes, _, _ = _http_json(port, "POST", "/api/patient/resume_rest", body={"session_id": sess_id}, headers=auth_hdr)
                self.assertEqual(st_res_eyes, 200)
                _fb3, resume_now = app.poll_care_updates()
                self.assertTrue(resume_now)

                # 3. CARE view surfaces Local URL, LAN URL, and Token cleanly + E-STOP cross-section safety
                gui.select_section("CARE")
                self._pump(gui)
                self.assertIn("LAN ready", gui._care_status.cget("text"))
                gui.select_section("DRIVE")
                gui._stop_drive()
                self.assertTrue(app.estop_latched)
                gui.select_section("ASK")
                self.assertTrue(gui.estop_banner.winfo_manager())
            finally:
                gui.close()
                ctrl.close()
                app.shutdown()


if __name__ == "__main__":
    unittest.main()
