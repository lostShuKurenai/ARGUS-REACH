"""Optional lightweight Tkinter graphical launcher for ARGUS Reach (Physical Motors: STOP)."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import platform
import os
from pathlib import Path
import subprocess
import signal
import sys
import time
from typing import Any, Dict, List, Optional, Sequence

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.camera.devices import enumerate_cameras
from src.gaze.v4_release import V4_BACKENDS
from src.gaze.model_registry import GazeModelRegistry, compute_file_sha256
from src.hand.model import DEFAULT_V2_SELECTED_CHECKPOINT_PATH
from src.runtime.core_runtime import validate_all_artifacts
from src.runtime.pi_runtime import DEFAULT_PI_CONFIG_PATH, PiDeploymentConfig, list_reach_profiles


@dataclass(frozen=True)
class LauncherCardSpec:
    """Typed specification for a graphical launcher module card."""

    card_id: str
    title: str
    subtitle: str
    uses_webcam: bool
    experimental: bool
    safety_note: str
    command_args: tuple[str, ...]
    cwd_relative: bool = True


LAUNCHER_CARDS: tuple[LauncherCardSpec, ...] = (
    LauncherCardSpec(
        card_id="assist",
        title="ARGUS Assist",
        subtitle="Three-page patient dashboard with ARGUS Care",
        uses_webcam=True,
        experimental=False,
        safety_note="Gaze for communication only; mobility stays isolated & disarmed.",
        command_args=(
            "scripts/run_argus.py",
            "--reach-profile",
            "desktop_external_webcam",
            "--gaze-backend",
            "gazenet_v4_onnx",
            "--threads",
            "2",
            "--calib-points",
            "16",
            "--dwell-seconds",
            "1.5",
            "--layout",
            "reach3",
            "--lan",
            "--session-mode",
            "demo",
            "--communication-only",
        ),
    ),
    LauncherCardSpec(
        card_id="patient",
        title="Patient communication",
        subtitle="Three-page dashboard with V4 and independent calibration",
        uses_webcam=True,
        experimental=False,
        safety_note="Communication only. Physical motors STOP.",
        command_args=(
            "scripts/run_argus.py",
            "--reach-profile",
            "desktop_external_webcam",
            "--communication-only",
            "--layout",
            "reach3",
            "--gaze-backend",
            "gazenet_v4_onnx",
            "--threads",
            "2",
            "--calib-points",
            "16",
            "--dwell-seconds",
            "1.5",
            "--lan",
        ),
    ),
    LauncherCardSpec(
        card_id="drive",
        title="ARGUS Drive (Sim)",
        subtitle="Hand-Only Wheelchair Simulator",
        uses_webcam=True,
        experimental=False,
        safety_note="Physical motors ALWAYS STOP. Starts DISARMED; never auto-arms.",
        command_args=(
            "scripts/run_hand_simulator_live.py",
            "--mode",
            "ai",
            "--motion-v4",
            "--prefer-external-camera",
            "--checkpoint",
            "models/hand_v2/hand_mlp_v2_selected.pt",
        ),
    ),
    LauncherCardSpec(
        card_id="care",
        title="ARGUS Care",
        subtitle="Caregiver Smartphone Web Dashboard",
        uses_webcam=False,
        experimental=False,
        safety_note="LAN auth & SQLite persistence; remote motor endpoints disabled.",
        command_args=("scripts/run_dashboard.py",),
    ),
    LauncherCardSpec(
        card_id="watch",
        title="ARGUS Watch",
        subtitle="Safety Monitoring Replay (SIMULATED / RECORDED)",
        uses_webcam=False,
        experimental=True,
        safety_note="EXPERIMENTAL, NOT MEDICAL DIAGNOSIS. Replay / recorded evaluation only.",
        command_args=("scripts/run_watch_replay.py",),
    ),
    LauncherCardSpec(
        card_id="companion",
        title="ARGUS Companion",
        subtitle="Virtual Companion Robot Interface",
        uses_webcam=False,
        experimental=True,
        safety_note="Virtual bedside face/voice feedback only (ESP32 HW disabled).",
        command_args=("scripts/run_companion.py", "--dashboard-url", "http://127.0.0.1:8765", "--tts"),
    ),
    LauncherCardSpec(
        card_id="eye_lab",
        title="V1 Eye Lab",
        subtitle="16-Pt Calibration & Vision Diagnostics",
        uses_webcam=True,
        experimental=False,
        safety_note="Inspect raw/smoothed gaze & collect fresh Screen V4 calibrations.",
        command_args=(
            "scripts/run_eye_diagnostic.py",
            "--gaze-backend",
            "gazenet_ds_cnn_onnx",
            "--threads",
            "2",
            "--calib-points",
            "16",
        ),
    ),
    LauncherCardSpec(
        card_id="eye_lab_v4",
        title="V4 Eye Lab",
        subtitle="Model and camera diagnostics with V4 ONNX",
        uses_webcam=True,
        experimental=True,
        safety_note="Standalone validation. Physical motors STOP.",
        command_args=("scripts/run_eye_diagnostic.py", "--gaze-backend", "gazenet_v4_onnx",
                      "--threads", "2", "--calib-points", "16"),
    ),
    LauncherCardSpec(
        card_id="health",
        title="Link & Health",
        subtitle="Model Registry, Pi Bundle & System Diagnostics",
        uses_webcam=False,
        experimental=False,
        safety_note="Checks DS-CNN ONNX, Hand V2, RAM/CPU, and profile configuration.",
        command_args=("scripts/run_p20_platform.py", "health"),
    ),
    LauncherCardSpec(
        card_id="demo",
        title="Simulated Demo",
        subtitle="Automated 5-Scenario System Walkthrough",
        uses_webcam=False,
        experimental=True,
        safety_note="Deterministic simulated demo verifying STOP invariant & locks.",
        command_args=("scripts/run_p20_platform.py", "demo"),
    ),
    LauncherCardSpec(
        card_id="tests",
        title="System Validation",
        subtitle="Full automated unittest suite",
        uses_webcam=False,
        experimental=False,
        safety_note="Runs full Python test suite verification.",
        command_args=("-m", "unittest", "discover", "-s", "tests", "-v"),
    ),
)


def probe_launcher_readiness(repo_root: Path = PROJECT_ROOT) -> Dict[str, Any]:
    """Inspect model integrity, calibration registry, profiles, and camera node presence."""
    root = Path(repo_root)
    pi_cfg = PiDeploymentConfig.from_json(root / DEFAULT_PI_CONFIG_PATH) if (root / DEFAULT_PI_CONFIG_PATH).is_file() else PiDeploymentConfig()
    artifacts = validate_all_artifacts(
        hand_checkpoint=root / DEFAULT_V2_SELECTED_CHECKPOINT_PATH,
        hand_landmarker=root / pi_cfg.hand_landmarker_path,
        face_landmarker=root / pi_cfg.face_landmarker_path,
        gaze_calibration=root / pi_cfg.gaze_calibration_path,
        pi_config=root / DEFAULT_PI_CONFIG_PATH,
    )
    registry = GazeModelRegistry()
    reg_audit = registry.audit_all()
    dscnn_path = root / "models/gaze_net/ds_cnn_full/argus_gazenet_best.onnx"
    hand_v2_path = root / DEFAULT_V2_SELECTED_CHECKPOINT_PATH
    profiles = list_reach_profiles() if (root / "configs/argus_reach_profiles.json").is_file() else {}
    capture_nodes = [camera for camera in enumerate_cameras() if camera.status == "CAPTURE"]
    video_nodes = [Path(camera.node).name for camera in capture_nodes]

    card_scripts_ok: Dict[str, bool] = {}
    for card in LAUNCHER_CARDS:
        first_arg = card.command_args[0]
        if first_arg.startswith("-"):
            card_scripts_ok[card.card_id] = True
        else:
            card_scripts_ok[card.card_id] = (root / first_arg).is_file()

    return {
        "python_exe": sys.executable,
        "physical_motor_invariant": "STOP",
        "auto_arm_mobility": False,
        "hand_v2_ready": hand_v2_path.is_file(),
        "hand_v2_sha256": compute_file_sha256(hand_v2_path) if hand_v2_path.is_file() else None,
        "dscnn_onnx_ready": dscnn_path.is_file(),
        "dscnn_onnx_sha256": compute_file_sha256(dscnn_path) if dscnn_path.is_file() else None,
        "gaze_registry_ready_count": int(reg_audit.get("ready_count", 0)),
        "gaze_registry_total": int(reg_audit.get("total_models", 0)),
        "reach_profiles_count": len(profiles),
        "camera_devices": video_nodes,
        "camera_present": len(video_nodes) > 0,
        "artifact_health": artifacts,
        "card_scripts_ok": card_scripts_ok,
    }


CARE_SERVER_CARDS = ("assist", "patient", "care")
GAZE_MODEL_CARDS = ("assist", "patient", "eye_lab", "eye_lab_v4")

def resolve_card_argv(
    card_id: str,
    *,
    python_exe: Optional[str] = None,
    camera_device: Optional[str] = None,
    gaze_backend: Optional[str] = None,
    session_mode: Optional[str] = None,
    calibration_points: Optional[int] = None,
    patient_profile: Optional[str] = None,
) -> List[str]:
    """Build exact subprocess argv for a launcher card without auto-arming mobility."""
    spec = next((c for c in LAUNCHER_CARDS if c.card_id == card_id), None)
    if spec is None:
        raise KeyError(f"Unknown launcher card: {card_id!r}")
    py = python_exe or sys.executable
    argv = [py, *spec.command_args]
    if card_id in ("assist", "patient"):
        argv.append("--camera-consent")
    if card_id == "assist" and platform.machine() in ("aarch64", "arm64"):
        argv.extend(("--gaze-backend", "gazenet_ds_cnn_onnx"))
    if camera_device and spec.uses_webcam:
        argv.extend(("--camera-device", camera_device))
    if gaze_backend and card_id in GAZE_MODEL_CARDS:
        argv.extend(("--gaze-backend", gaze_backend))
    if session_mode and card_id in CARE_SERVER_CARDS:
        argv.extend(("--session-mode", session_mode))
    if calibration_points and card_id in GAZE_MODEL_CARDS:
        argv.extend(("--calib-points", str(calibration_points)))
    if patient_profile and card_id in ("assist", "patient"):
        argv.extend(("--patient-profile", patient_profile))
    return argv


class LauncherProcessManager:
    """Manages child subprocesses with webcam mutual-exclusion conflict prevention."""

    def __init__(self, *, repo_root: Path = PROJECT_ROOT, python_exe: Optional[str] = None) -> None:
        self.repo_root = Path(repo_root)
        self.python_exe = python_exe or sys.executable
        self._processes: Dict[str, subprocess.Popen[bytes]] = {}
        self.last_returncodes: Dict[str, int] = {}
        self._specs: Dict[str, LauncherCardSpec] = {c.card_id: c for c in LAUNCHER_CARDS}

    def refresh_exited(self) -> List[str]:
        """Reap finished child processes and return newly exited card IDs."""
        done: List[str] = []
        for cid, proc in list(self._processes.items()):
            code = proc.poll()
            if code is not None:
                self.last_returncodes[cid] = code
                done.append(cid)
                del self._processes[cid]
        return done

    def is_running(self, card_id: str) -> bool:
        """Report whether a module is still running."""
        return card_id in self._processes

    def active_webcam_card(self) -> Optional[str]:
        self.refresh_exited()
        for cid in self._processes:
            if self._specs[cid].uses_webcam:
                return cid
        return None

    def check_launch_allowed(self, card_id: str) -> tuple[bool, str]:
        """Enforce single-process per card and single exclusive webcam consumer."""
        self.refresh_exited()
        if card_id not in self._specs:
            return False, f"Unknown module card: {card_id}"
        if card_id in self._processes:
            return False, f"{self._specs[card_id].title} is already running."
        spec = self._specs[card_id]
        if card_id in CARE_SERVER_CARDS:
            server_card = next((c for c in self._processes if c in CARE_SERVER_CARDS), None)
            if server_card is not None:
                return False, f"Care already runs with {self._specs[server_card].title}. Open its dashboard."
        if spec.uses_webcam:
            blocker = self.active_webcam_card()
            if blocker is not None:
                return False, (
                    f"Webcam in use by {self._specs[blocker].title}. "
                    "Stop it first to prevent conflicting V4L2 camera access."
                )
        return True, "ok"

    def start(
        self, card_id: str, *, camera_device: Optional[str] = None, gaze_backend: Optional[str] = None,
        session_mode: Optional[str] = None, calibration_points: Optional[int] = None,
        patient_profile: Optional[str] = None,
    ) -> tuple[bool, str]:
        ok, reason = self.check_launch_allowed(card_id)
        if not ok:
            return False, reason
        argv = resolve_card_argv(
            card_id, python_exe=self.python_exe, camera_device=camera_device, gaze_backend=gaze_backend,
            session_mode=session_mode, calibration_points=calibration_points,
            patient_profile=patient_profile,
        )
        env = dict(os.environ)
        env.setdefault("QT_QPA_PLATFORM", "xcb")
        proc = subprocess.Popen(argv, cwd=str(self.repo_root), env=env)
        self._processes[card_id] = proc
        return True, f"Started {self._specs[card_id].title} (PID {proc.pid})"

    def stop(self, card_id: str) -> tuple[bool, str]:
        proc = self._processes.get(card_id)
        if proc is None:
            return False, f"{card_id} is not running."
        if proc.poll() is None:
            proc.send_signal(signal.SIGINT) if card_id in CARE_SERVER_CARDS else proc.terminate()
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2.0)
        self._processes.pop(card_id, None)
        return True, f"Stopped {self._specs[card_id].title}"

    def stop_all(self) -> None:
        for cid in list(self._processes.keys()):
            self.stop(cid)


def launch_tk_gui(readiness: Dict[str, Any], manager: LauncherProcessManager) -> int:
    """Open the native module workspace with keyboard-accessible process controls."""
    import tkinter as tk
    from tkinter import font, ttk

    from src.ui import brand

    root = tk.Tk()
    root.title("ARGUS Reach")
    root.geometry("900x560")
    root.minsize(560, 410)
    root.configure(bg=brand.GRAPHITE)
    body_font = font.nametofont("TkDefaultFont")
    title_font = body_font.copy()
    title_font.configure(size=24, weight="bold")
    bold_font = body_font.copy()
    bold_font.configure(weight="bold")

    header = tk.Frame(root, bg="#000000", padx=16, pady=8)
    header.pack(fill="x")
    logo = None
    try:
        from PIL import Image, ImageTk

        with Image.open(brand.LOCKUP) as artwork:
            artwork.thumbnail((155, 45), Image.Resampling.LANCZOS)
            logo = ImageTk.PhotoImage(artwork, master=root)
    except (ImportError, OSError):
        pass
    tk.Label(header, image=logo, text="" if logo else "ARGUS", font=bold_font,
             fg=brand.TEXT, bg="#000000").pack(side="left")
    tk.Label(header, text="Physical motor: STOP", fg=brand.WARNING, bg="#000000",
             font=bold_font).pack(side="right")

    footer = tk.Frame(root, bg=brand.SURFACE, padx=16, pady=6)
    footer.pack(side="bottom", fill="x")
    status = tk.StringVar(value="Select a module to get started.")
    status_label = tk.Label(footer, textvariable=status, bg=brand.SURFACE, fg=brand.MUTED,
                            justify="left", anchor="w")
    status_label.pack(fill="x")
    footer.bind("<Configure>", lambda event: status_label.configure(wraplength=max(150, event.width - 32)))

    workspace = tk.Frame(root, bg=brand.GRAPHITE)
    workspace.pack(fill="both", expand=True)
    sidebar = tk.Frame(workspace, bg=brand.SURFACE, padx=8, pady=8)
    sidebar.pack(side="left", fill="y")
    tk.Label(sidebar, text="Modules", font=bold_font, fg=brand.TEXT, bg=brand.SURFACE,
             anchor="w", padx=8).pack(fill="x", pady=(0, 4))
    module_list = tk.Listbox(
        sidebar, width=21, height=len(LAUNCHER_CARDS), bg=brand.SURFACE, fg=brand.TEXT,
        selectbackground=brand.SELECTED, selectforeground=brand.TEXT, activestyle="dotbox",
        selectmode="browse", exportselection=False, borderwidth=0, font=body_font,
        highlightthickness=2, highlightbackground=brand.SURFACE, highlightcolor=brand.LIME,
    )
    module_list.pack(fill="both", expand=True)
    scrollbar = tk.Scrollbar(sidebar, orient="vertical", command=module_list.yview)
    module_list.configure(yscrollcommand=lambda first, last: update_scrollbar(first, last))

    def update_scrollbar(first: str, last: str) -> None:
        scrollbar.set(first, last)
        if float(first) > 0.0 or float(last) < 1.0:
            scrollbar.place(relx=1, rely=0.09, relheight=0.9, anchor="ne")
        else:
            scrollbar.place_forget()

    work = tk.Frame(workspace, bg=brand.GRAPHITE, padx=20, pady=14)
    work.pack(side="left", fill="both", expand=True)
    title = tk.StringVar()
    subtitle = tk.StringVar()
    scope = tk.StringVar()
    process = tk.StringVar()
    notes = tk.StringVar()

    def copy_line(value: tk.StringVar, foreground: str, family: font.Font, gap: int) -> tk.Label:
        label = tk.Label(work, textvariable=value, fg=foreground, bg=brand.GRAPHITE,
                         font=family, anchor="w", justify="left")
        label.pack(fill="x", pady=(0, gap))
        return label

    labels = [
        copy_line(scope, brand.PURPLE_LIGHT, bold_font, 4),
        copy_line(title, brand.TEXT, title_font, 6),
        copy_line(subtitle, brand.MUTED, body_font, 12),
        copy_line(process, brand.SUCCESS, bold_font, 4),
        copy_line(notes, brand.MUTED, body_font, 10),
    ]
    camera_option = tk.StringVar(value="Auto · module default")
    backend_option = tk.StringVar(value="Module default")
    session_option = tk.StringVar(value="Fresh Demo Session")
    point_option = tk.StringVar(value="25")
    profile_option = tk.StringVar(value="Patient 1 (p001)")
    session_modes = {"Fresh Demo Session": "demo", "Persistent Care Session": "persistent"}
    profile_choices = {
        "Patient 1 (p001)": "p001",
        "Patient 2 (p002)": "p002",
        "Guest (Temporary)": "guest",
    }
    backends = {"Module default": None, "V1 DS-CNN ONNX": "gazenet_ds_cnn_onnx",
                "V4 ONNX": V4_BACKENDS[0],
                "V4 PyTorch · Experimental": V4_BACKENDS[1],
                "Geometric · Diagnostic": "geometric"}
    camera_options: dict[str, Optional[str]] = {camera_option.get(): None}
    selectors = tk.Frame(work, bg=brand.GRAPHITE)
    selectors.pack(fill="x", pady=(0, 10))
    selectors.columnconfigure(1, weight=1)

    def selection_label(text: str, row: int) -> None:
        tk.Label(selectors, text=text, fg=brand.TEXT, bg=brand.GRAPHITE).grid(
            row=row, column=0, sticky="w", padx=(0, 10), pady=3,
        )

    selection_label("Camera", 0)
    camera_picker = ttk.Combobox(selectors, textvariable=camera_option, state="readonly", width=18)
    camera_picker.grid(row=0, column=1, sticky="ew", pady=3)
    selection_label("Gaze model", 1)
    backend_picker = ttk.Combobox(selectors, textvariable=backend_option, values=list(backends), state="readonly", width=18)
    backend_picker.grid(row=1, column=1, sticky="ew", pady=3)

    selection_label("Care session", 2)
    session_picker = ttk.Combobox(selectors, textvariable=session_option,
                                  values=list(session_modes), state="readonly")
    session_picker.grid(row=2, column=1, sticky="ew", pady=3)
    selection_label("Calibration points", 3)
    points_picker = ttk.Combobox(selectors, textvariable=point_option,
                                 values=("5", "9", "16", "25"), state="readonly")
    points_picker.grid(row=3, column=1, sticky="ew", pady=3)
    selection_label("Patient profile", 4)
    profile_picker = ttk.Combobox(selectors, textvariable=profile_option,
                                  values=list(profile_choices), state="readonly")
    profile_picker.grid(row=4, column=1, sticky="ew", pady=3)

    def refresh_cameras() -> None:
        previous_path = camera_options.get(camera_option.get())
        options = {"Auto · module default": None}
        for device in enumerate_cameras():
            if device.status == "CAPTURE":
                options[f"{device.name} · video{device.index} (CAPTURE)"] = device.source
        if previous_path and previous_path not in options.values():
            options["Previously selected · unavailable"] = previous_path
        camera_options.clear()
        camera_options.update(options)
        camera_picker.configure(values=list(camera_options))
        if previous_path is None:
            preferred = next((lbl for lbl in options if "c930e" in lbl.lower()), None)
            camera_option.set(preferred or "Auto · module default")
        else:
            camera_option.set(next(label for label, path in options.items() if path == previous_path))

    tk.Button(selectors, text="Refresh", command=refresh_cameras, bg=brand.ELEVATED, fg=brand.TEXT,
              takefocus=True).grid(row=0, column=2, padx=(8, 0), pady=3)
    refresh_cameras()
    buttons = tk.Frame(work, bg=brand.GRAPHITE)
    buttons.pack(fill="x")

    def process_button(text: str, command, *, primary: bool = False) -> tk.Button:
        background = brand.LIME if primary else brand.ELEVATED
        foreground = brand.BLACK if primary else brand.TEXT
        button = tk.Button(buttons, text=text, command=command, bg=background, fg=foreground,
                           activebackground=brand.PURPLE_LIGHT, activeforeground=brand.BLACK,
                           disabledforeground=brand.MUTED, borderwidth=0, font=bold_font,
                           padx=10, pady=5, takefocus=True, highlightthickness=2,
                           highlightbackground=brand.GRAPHITE, highlightcolor=brand.LIME)
        button.bind("<Return>", lambda _event: button.invoke())
        return button

    selected = LAUNCHER_CARDS[0]

    def launch() -> None:
        from tkinter import messagebox

        allowed, reason = manager.check_launch_allowed(selected.card_id)
        if not allowed:
            status.set(reason)
            return
        if selected.uses_webcam and not messagebox.askyesno(
            "Camera consent", "Has the patient or guardian consented to local camera capture?", parent=root,
        ):
            return
        try:
            _, message = manager.start(
                selected.card_id,
                camera_device=camera_options.get(camera_option.get()),
                gaze_backend=backends.get(backend_option.get()),
                session_mode=session_modes[session_option.get()],
                calibration_points=int(point_option.get()),
                patient_profile=profile_choices[profile_option.get()],
            )
        except OSError as exc:
            message = f"Unable to start {selected.title}: {exc}"
        status.set(message)
        refresh()

    def stop() -> None:
        _, message = manager.stop(selected.card_id)
        status.set(message)
        refresh()

    launch_button = process_button("Launch module", launch, primary=True)
    launch_button.pack(side="left", padx=(0, 8))
    stop_button = process_button("Stop process", stop)
    stop_button.pack(side="left")
    check_text = (
        f"Webcam {'detected' if readiness['camera_present'] else 'not detected'}"
        f"   ·   GazeNet {'present' if readiness['dscnn_onnx_ready'] else 'missing'}"
        f"   ·   Hand V2 {'present' if readiness['hand_v2_ready'] else 'missing'}"
    )
    readiness_label = tk.Label(work, text=check_text, fg=brand.MUTED, bg=brand.GRAPHITE,
                               anchor="sw", justify="left")
    readiness_label.pack(side="bottom", fill="x")

    def wrap_details(event: tk.Event) -> None:
        for label in (*labels, readiness_label):
            label.configure(wraplength=max(150, event.width - 40))

    work.bind("<Configure>", wrap_details)

    for card in LAUNCHER_CARDS:
        module_list.insert("end", card.title.removeprefix("ARGUS "))
    module_list.selection_set(0)

    def refresh() -> None:
        for card_id in manager.refresh_exited():
            spec = next(card for card in LAUNCHER_CARDS if card.card_id == card_id)
            code = manager.last_returncodes[card_id]
            status.set(f"{spec.title} finished (exit {code}).")
        for index, card in enumerate(LAUNCHER_CARDS):
            running = manager.is_running(card.card_id)
            module_list.itemconfigure(index, foreground=brand.SUCCESS if running else brand.TEXT)
        running = manager.is_running(selected.card_id)
        available = readiness["card_scripts_ok"].get(selected.card_id, False)
        allowed, blocker = (True, "") if running else manager.check_launch_allowed(selected.card_id)
        if running:
            state = "RUNNING"
        elif not available:
            state = "SCRIPT UNAVAILABLE"
        elif not allowed:
            state = "WEBCAM BUSY"
        elif selected.uses_webcam and len(camera_options) == 1:
            state = "NO WEBCAM DETECTED"
        else:
            state = "STANDBY"
        process.set(state)
        labels[3].configure(fg=brand.SUCCESS if running else (brand.MUTED if state == "STANDBY" else brand.WARNING))
        notes.set(selected.safety_note + (f"\n{blocker}" if not allowed else ""))
        launch_button.configure(state="normal" if available and allowed and not running else "disabled",
                                bg=brand.LIME if available and allowed and not running else brand.ELEVATED)
        stop_button.configure(state="normal" if running else "disabled")

    def select(_event: Optional[tk.Event] = None) -> None:
        nonlocal selected
        indices = module_list.curselection()
        if indices:
            selected = LAUNCHER_CARDS[indices[0]]
        title.set(selected.title)
        subtitle.set(selected.subtitle)
        camera_picker.configure(state="readonly" if selected.uses_webcam else "disabled")
        backend_picker.configure(state="readonly" if selected.card_id in GAZE_MODEL_CARDS else "disabled")
        points_picker.configure(state="readonly" if selected.card_id in GAZE_MODEL_CARDS else "disabled")
        session_picker.configure(state="readonly" if selected.card_id in CARE_SERVER_CARDS else "disabled")
        parts = ["EXPERIMENTAL"] if selected.experimental else []
        if selected.uses_webcam:
            parts.append("WEBCAM")
        if selected.card_id in {"demo", "watch", "drive"}:
            parts.append("SIMULATED")
        scope.set("  /  ".join(parts))
        refresh()

    def tick() -> None:
        refresh()
        root.after(500, tick)

    def close() -> None:
        manager.stop_all()
        root.destroy()

    module_list.bind("<<ListboxSelect>>", select)
    module_list.bind("<Return>", lambda _event: launch_button.invoke())
    root.protocol("WM_DELETE_WINDOW", close)
    select()
    module_list.focus_set()
    root.after(500, tick)
    root.mainloop()
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Print readiness & launcher card commands without opening GUI")
    args = parser.parse_args(argv)
    readiness = probe_launcher_readiness()
    if args.dry_run:
        cards_out = [
            {
                "card_id": c.card_id,
                "title": c.title,
                "uses_webcam": c.uses_webcam,
                "experimental": c.experimental,
                "script_ok": readiness["card_scripts_ok"].get(c.card_id, False),
                "argv": resolve_card_argv(c.card_id),
            }
            for c in LAUNCHER_CARDS
        ]
        print(json.dumps({"readiness": readiness, "cards": cards_out}, indent=2))
        return 0
    manager = LauncherProcessManager()
    return launch_tk_gui(readiness, manager)


if __name__ == "__main__":
    raise SystemExit(main())
