"""Tkinter Canvas frontend for the unified ARGUS Reach demos."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
import math
from pathlib import Path
import subprocess
import threading
import time
import tkinter as tk
from tkinter import font as tkfont
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageTk, features

from src.hand.hand_v2_numpy import HAND_CONNECTIONS, HandGesturePrediction
from src.runtime.four_card_validator import QUADRANT_CENTERS, QUADRANT_DISPLAY
from src.runtime.live_gaze_controller import LiveGazeController, LiveGazeFrameState
from src.runtime.sticky_focus import StickyTargetRect
from src.iot.care_launcher import open_url_in_brave_once
from src.runtime.unified_app import ASK_LOCAL_LABELS, ASK_PAGE_GROUPS, ASK_SIX_PAGES, SECTIONS, ArgusUnifiedApp, ask_label_hi

THEMES: Dict[str, Dict[str, str]] = {
    "light": {
        "bg": "#F5F6F0",
        "surface": "#FFFFFF",
        "nav": "#FFFFFF",
        "nav_active": "#E4EFEB",
        "card": "#FFFFFF",
        "card_active": "#E4EFEB",
        "card_border": "#DFE3DC",
        "next_card": "#FFFFFF",
        "accent": "#0C6B68",
        "accent_bright": "#0C6B68",
        "lime": "#B9ED3A",
        "purple": "#7838F5",
        "text": "#172926",
        "hindi": "#60736A",
        "muted": "#60736A",
        "status_bg": "#E0F0E6",
        "status_fg": "#235C45",
        "urgent_bg": "#FFF0EA",
        "urgent_fg": "#B92525",
        "confirm_bg": "#0C6B68",
        "confirm_accent": "#4ADE80",
        "cancel_bg": "#EFEDEB",
        "cancel_accent": "#B92525",
        "photo_bg": "#C4BEB4",
        "danger": "#B92525",
        "warn": "#D97706",
        "success": "#0C6B68",
    },
    "dark": {
        "bg": "#141418",
        "surface": "#202126",
        "nav": "#202126",
        "nav_active": "#252923",
        "card": "#202126",
        "card_active": "#252923",
        "card_border": "#55555E",
        "next_card": "#202126",
        "accent": "#B5F242",
        "accent_bright": "#B5F242",
        "lime": "#B5F242",
        "purple": "#7838F5",
        "text": "#F5F5F5",
        "hindi": "#BABBC0",
        "muted": "#BABBC0",
        "status_bg": "#252923",
        "status_fg": "#B5F242",
        "urgent_bg": "#382127",
        "urgent_fg": "#F87171",
        "confirm_bg": "#16382B",
        "confirm_accent": "#4ADE80",
        "cancel_bg": "#382127",
        "cancel_accent": "#F87171",
        "photo_bg": "#2E2F36",
        "danger": "#F87171",
        "warn": "#F59E0B",
        "success": "#4ADE80",
    },
    "high_contrast": {
        "bg": "#000000",
        "surface": "#111827",
        "nav": "#111827",
        "nav_active": "#1E3A8A",
        "card": "#111827",
        "card_active": "#1E3A8A",
        "card_border": "#FACC15",
        "next_card": "#111827",
        "accent": "#FACC15",
        "accent_bright": "#FACC15",
        "lime": "#FACC15",
        "purple": "#C084FC",
        "text": "#F8FAFC",
        "hindi": "#FDE047",
        "muted": "#E5E7EB",
        "status_bg": "#1F2937",
        "status_fg": "#FACC15",
        "urgent_bg": "#450A0A",
        "urgent_fg": "#FCA5A5",
        "confirm_bg": "#14532D",
        "confirm_accent": "#4ADE80",
        "cancel_bg": "#450A0A",
        "cancel_accent": "#F87171",
        "photo_bg": "#1F2937",
        "danger": "#DC2626",
        "warn": "#F59E0B",
        "success": "#16A34A",
    },
}
# Preserve navy_teal key as alias to dark for backward compatibility with older tests
THEMES["navy_teal"] = THEMES["dark"]

CARD_PHOTO_SLUGS: Dict[str, str] = {
    "Water": "water",
    "Food": "food",
    "Medicine": "medicine",
    "Washroom": "washroom",
    "Rest": "rest",
    "Pain": "pain",
    "Family": "family",
    "Help": "help",
    "Caregiver": "caregiver",
    "Call Caregiver": "call_caregiver",
    "Garden": "garden",
    "Outside": "outside",
    "Bed": "bed",
    "Sleep": "sleep",
    "Yes": "yes",
    "No": "no",
    "Repeat": "repeat",
    "Music": "music",
    "Television": "television",
    "Rest Eyes": "rest_eyes",
    "Next": "next",
}

ASK_HORIZONTAL_ITEMS = tuple(label for _, labels in ASK_PAGE_GROUPS for label in labels)
HINDI_ONLY_MAP = {**{label: ask_label_hi(label) for label in ASK_HORIZONTAL_ITEMS}, **ASK_LOCAL_LABELS}
CONFIRMATION_QUESTIONS = {
    "Water": ("Do you need water?", "क्या आपको पानी चाहिए?"),
    "Food": ("Do you need food?", "क्या आपको भोजन चाहिए?"),
    "Medicine": ("Do you need medicine?", "क्या आपको दवाई चाहिए?"),
    "Washroom": ("Do you need the washroom?", "क्या आपको शौचालय जाना है?"),
    "Rest": ("Would you like to rest?", "क्या आप आराम करना चाहते हैं?"),
    "Pain": ("Are you in pain?", "क्या आपको दर्द हो रहा है?"),
    "Help": ("Do you need help?", "क्या आपको मदद चाहिए?"),
    "Discomfort": ("Are you uncomfortable?", "क्या आप असहज महसूस कर रहे हैं?"),
    "Caregiver": ("Would you like to call your caregiver?", "क्या आप अपने देखभालकर्ता को बुलाना चाहते हैं?"),
    "Family": ("Would you like to see your family?", "क्या आप अपने परिवार से मिलना चाहते हैं?"),
    "Garden": ("Would you like to go to the garden?", "क्या आप बगीचे में जाना चाहते हैं?"),
    "Outside": ("Would you like to go outside?", "क्या आप बाहर जाना चाहते हैं?"),
    "Bed": ("Would you like to go to bed?", "क्या आप बिस्तर पर जाना चाहते हैं?"),
    "Sleep": ("Would you like to sleep?", "क्या आप सोना चाहते हैं?"),
    "Music": ("Would you like to listen to music?", "क्या आप संगीत सुनना चाहते हैं?"),
    "Television": ("Would you like to watch television?", "क्या आप टीवी देखना चाहते हैं?"),
    "Conversation": ("Would you like to talk?", "क्या आप बात करना चाहते हैं?"),
    "Yes": ("Would you like to say yes?", "क्या आप हाँ कहना चाहते हैं?"),
    "No": ("Would you like to say no?", "क्या आप नहीं कहना चाहते हैं?"),
}


def _rounded_rect_points(x1: float, y1: float, x2: float, y2: float, r: float = 24.0) -> List[float]:
    radius = min(r, (x2 - x1) / 2, (y2 - y1) / 2)
    points = []
    for x, y, start in (
        (x2 - radius, y1 + radius, -90), (x2 - radius, y2 - radius, 0),
        (x1 + radius, y2 - radius, 90), (x1 + radius, y1 + radius, 180),
    ):
        for offset in range(0, 91, 10):
            angle = math.radians(start + offset)
            points.extend((x + radius * math.cos(angle), y + radius * math.sin(angle)))
    return points


def _draw_rounded_rect(canvas: tk.Canvas, x1: float, y1: float, x2: float, y2: float, *, radius: float = 24.0, fill: str, outline: str, width: int = 2) -> int:
    pts = _rounded_rect_points(x1, y1, x2, y2, radius)
    return canvas.create_polygon(pts, fill=fill, outline=outline, width=width)


def _draw_vector_icon(canvas: tk.Canvas, label: str, cx: float, cy: float, size: float, color: str) -> None:
    """Draw crisp geometric vector icons on Canvas (never broken emoji glyphs)."""
    s = size
    def stroke(*points: Tuple[float, float], smooth: bool = False, width: int = 3) -> int:
        coords = [v for x, y in points for v in (cx + x * s, cy + y * s)]
        return canvas.create_line(*coords, fill=color, width=width, capstyle=tk.ROUND,
                                  joinstyle=tk.ROUND, smooth=smooth)

    if label == "Water":
        stroke((-.41, -.59), (-.46, -.34), (-.72, -.17), (-.80, .11), (-.64, .34),
               (-.39, .40), (-.17, .24), (-.15, .01), (-.36, -.26), (-.41, -.59), smooth=True)
        stroke((.13, -.76), (.06, -.48), (-.02, -.38), (.14, -.76), (.25, -.46), (.57, -.18),
               (.74, .09), (.72, .44), (.51, .70), (.18, .82), (-.12, .72), (-.27, .57), smooth=True)
    elif label == "Food":
        stroke((-.76, -.77), (-.81, -.20), (-.50, .07), (-.20, -.20), (-.24, -.77), smooth=True)
        stroke((-.50, -.77), (-.50, -.18))
        stroke((-.76, -.18), (-.22, -.18))
        stroke((-.50, .02), (-.50, .85))
        stroke((.68, .84), (.68, -.78), (.30, -.66), (.22, -.28), (.22, .30),
               (.42, .33), (.68, .33), smooth=True)
    elif label == "Medicine":
        capsule = []
        diagonal = math.sqrt(.5)
        for center, start in ((.58, -90), (-.58, 90)):
            for angle in range(start, start + 181, 10):
                a = math.radians(angle)
                x, y = center + .37 * math.cos(a), .37 * math.sin(a)
                capsule.append(((x + y) * diagonal, (y - x) * diagonal))
        stroke(*capsule, capsule[0])
        stroke((-.26, -.26), (.26, .26))
    elif label == "Next":
        canvas.create_oval(cx - s * 0.78, cy - s * 0.78, cx + s * 0.78, cy + s * 0.78, outline=color, width=3)
        canvas.create_line(cx - s * 0.42, cy, cx + s * 0.36, cy, fill=color, width=3)
        canvas.create_line(cx + s * 0.08, cy - s * 0.28, cx + s * 0.40, cy, cx + s * 0.08, cy + s * 0.28, fill=color, width=3)
    elif label in ("Confirm", "Yes"):
        canvas.create_oval(cx - s * 0.82, cy - s * 0.82, cx + s * 0.82, cy + s * 0.82, outline=color, width=4)
        canvas.create_line(cx - s * 0.42, cy + s * 0.05, cx - s * 0.08, cy + s * 0.40, cx + s * 0.48, cy - s * 0.34, fill=color, width=4)
    elif label in ("Cancel", "No"):
        canvas.create_oval(cx - s * 0.82, cy - s * 0.82, cx + s * 0.82, cy + s * 0.82, outline=color, width=4)
        canvas.create_line(cx - s * 0.38, cy - s * 0.38, cx + s * 0.38, cy + s * 0.38, fill=color, width=4)
        canvas.create_line(cx + s * 0.38, cy - s * 0.38, cx - s * 0.38, cy + s * 0.38, fill=color, width=4)
    elif label == "Repeat":
        canvas.create_arc(cx - s * 0.72, cy - s * 0.72, cx + s * 0.72, cy + s * 0.72, start=30, extent=290, style=tk.ARC, outline=color, width=3)
        canvas.create_polygon(cx + s * 0.72, cy - s * 0.1, cx + s * 0.34, cy - s * 0.42, cx + s * 0.88, cy - s * 0.50, fill=color)
    elif label in ("Caregiver", "Help", "Discomfort"):
        canvas.create_oval(cx - s * 0.75, cy - s * 0.75, cx + s * 0.75, cy + s * 0.75, outline=color, width=3)
        canvas.create_line(cx, cy - s * 0.42, cx, cy + s * 0.15, fill=color, width=4)
        canvas.create_oval(cx - 3, cy + s * 0.34, cx + 3, cy + s * 0.46, fill=color, outline="")
    elif label == "Washroom":
        canvas.create_rectangle(cx - s * 0.55, cy - s * 0.75, cx + s * 0.55, cy + s * 0.75, outline=color, width=3)
        canvas.create_oval(cx + s * 0.24, cy - s * 0.05, cx + s * 0.38, cy + s * 0.09, fill=color, outline="")
    elif label in ("Rest", "Sleep"):
        canvas.create_arc(cx - s * 0.75, cy - s * 0.75, cx + s * 0.75, cy + s * 0.75, start=40, extent=250, style=tk.ARC, outline=color, width=3)
        canvas.create_line(cx + s * 0.2, cy - s * 0.4, cx + s * 0.55, cy - s * 0.4, cx + s * 0.2, cy - s * 0.1, cx + s * 0.55, cy - s * 0.1, fill=color, width=2)
    elif label == "Pain":
        canvas.create_polygon(cx, cy - s * 0.82, cx + s * 0.78, cy + s * 0.68, cx - s * 0.78, cy + s * 0.68, fill="", outline=color, width=3)
        canvas.create_line(cx, cy - s * 0.28, cx, cy + s * 0.22, fill=color, width=3)
        canvas.create_oval(cx - 2, cy + s * 0.38, cx + 2, cy + s * 0.46, fill=color, outline="")
    elif label == "Family":
        canvas.create_oval(cx - s * 0.52, cy - s * 0.62, cx - s * 0.08, cy - s * 0.18, outline=color, width=3)
        canvas.create_arc(cx - s * 0.68, cy - s * 0.12, cx + s * 0.08, cy + s * 0.75, start=0, extent=180, style=tk.ARC, outline=color, width=3)
        canvas.create_oval(cx + s * 0.12, cy - s * 0.48, cx + s * 0.48, cy - s * 0.12, outline=color, width=3)
        canvas.create_arc(cx - s * 0.02, cy - s * 0.02, cx + s * 0.62, cy + s * 0.75, start=0, extent=180, style=tk.ARC, outline=color, width=3)
    elif label == "Garden":
        stroke((0, .72), (0, -.15))
        stroke((0, .31), (-.58, .19), (-.74, -.43), (-.20, -.30), (0, .31), smooth=True)
        stroke((0, -.08), (.12, -.62), (.72, -.73), (.59, -.22), (0, -.08), smooth=True)
    elif label == "Outside":
        canvas.create_oval(cx - s * 0.45, cy - s * 0.45, cx + s * 0.45, cy + s * 0.45, outline=color, width=3)
        for deg in range(0, 360, 45):
            rad = math.radians(deg)
            canvas.create_line(cx + math.cos(rad) * s * 0.60, cy + math.sin(rad) * s * 0.60, cx + math.cos(rad) * s * 0.85, cy + math.sin(rad) * s * 0.85, fill=color, width=2)
    elif label == "Music":
        canvas.create_oval(cx - s * 0.55, cy + s * 0.25, cx - s * 0.10, cy + s * 0.65, fill=color, outline="")
        canvas.create_line(cx - s * 0.12, cy + s * 0.45, cx - s * 0.12, cy - s * 0.68, cx + s * 0.52, cy - s * 0.45, fill=color, width=3)
    elif label == "Television":
        canvas.create_rectangle(cx - s * 0.75, cy - s * 0.55, cx + s * 0.75, cy + s * 0.42, outline=color, width=3)
        canvas.create_line(cx - s * 0.35, cy + s * 0.65, cx + s * 0.35, cy + s * 0.65, fill=color, width=3)
    elif label == "Rest Eyes":
        canvas.create_arc(cx - s * 0.82, cy - s * 0.35, cx + s * 0.82, cy + s * 0.55, start=180, extent=180, style=tk.ARC, outline=color, width=3)
    elif label in ("ASK", "Conversation"):
        stroke((-.54, .43), (-.76, .25), (-.78, -.33), (-.38, -.74), (.37, -.74),
               (.78, -.30), (.76, .30), (.39, .68), (-.13, .67), (-.62, .80), (-.54, .43),
               smooth=True, width=2 if label == "ASK" else 3)
    elif label == "DRIVE":
        stroke((-.42, -.47), (.42, -.47), (.71, -.23), (.87, .43), (.60, .68),
               (.24, .32), (-.24, .32), (-.60, .68), (-.87, .43), (-.71, -.23),
               (-.42, -.47), smooth=True, width=2)
        stroke((-.55, 0), (-.18, 0), width=2)
        stroke((-.37, -.18), (-.37, .18), width=2)
        canvas.create_oval(cx + s * .23, cy - s * .12, cx + s * .44, cy + s * .09, fill=color, outline="")
    elif label == "CARE":
        stroke((0, .72), (-.56, .19), (-.82, -.26), (-.52, -.70), (-.15, -.65),
               (0, -.40), (.15, -.65), (.52, -.70), (.82, -.26), (.56, .19), (0, .72), smooth=True, width=2)
        stroke((-.50, .14), (-.17, -.16), (.02, .04), (.23, -.15), (.58, .17), width=2)
    elif label == "SETTINGS":
        gear = []
        for i in range(24):
            angle = i * math.pi / 12
            radius = .81 if i % 4 in (1, 2) else .64
            gear.append((radius * math.cos(angle), radius * math.sin(angle)))
        stroke(*gear, gear[0], width=2)
        canvas.create_oval(cx - s * .28, cy - s * .28, cx + s * .28, cy + s * .28, outline=color, width=2)
    else:
        # Eye icon for brand badge
        canvas.create_arc(cx - s * 0.85, cy - s * 0.55, cx + s * 0.85, cy + s * 0.55, start=0, extent=180, style=tk.ARC, outline=color, width=2)
        canvas.create_arc(cx - s * 0.85, cy - s * 0.55, cx + s * 0.85, cy + s * 0.55, start=180, extent=180, style=tk.ARC, outline=color, width=2)
        canvas.create_oval(cx - s * 0.28, cy - s * 0.28, cx + s * 0.28, cy + s * 0.28, outline=color, width=2)


class ArgusDesktopApp:
    """Event-driven Tkinter desktop interface for ARGUS Reach."""

    def __init__(
        self,
        app: ArgusUnifiedApp,
        *,
        theme: Optional[str] = None,
        fullscreen: bool = False,
        camera_step_fn: Optional[Callable[[], Optional[np.ndarray]]] = None,
        gaze_controller: Optional[LiveGazeController] = None,
        preview_if_unqualified: bool = False,
    ) -> None:
        self.app = app
        chosen_theme = theme or getattr(app.settings, "theme", "light")
        self.theme_name = chosen_theme if chosen_theme in THEMES else "light"
        self.fullscreen = bool(fullscreen)
        self._camera_step_fn = camera_step_fn
        self.gaze_controller = gaze_controller

        self.root = tk.Tk()
        self.root.title("ARGUS Reach — Assistive Communication & Mobility Control")
        self.root.geometry("1280x840")
        self.root.minsize(800, 520)
        if self.fullscreen:
            self.root.attributes("-fullscreen", True)

        self.ui_font_family = "DejaVu Sans"
        self.font_title = tkfont.Font(family=self.ui_font_family, size=-29, weight="bold")
        self.font_section = tkfont.Font(family=self.ui_font_family, size=-21, weight="bold")
        self.font_card = tkfont.Font(family=self.ui_font_family, size=-24, weight="bold")
        self.font_hindi = tkfont.Font(family="Noto Sans Devanagari", size=-18)
        self.font_sub = tkfont.Font(family=self.ui_font_family, size=-15)
        self.font_small = tkfont.Font(family=self.ui_font_family, size=-13)
        self._apply_text_scale()
        self._hindi_bitmaps: Dict[Tuple[str, str], ImageTk.PhotoImage] = {}
        self._hindi_face = None
        if features.check_feature("raqm"):
            try:
                filename = subprocess.check_output(
                    ["fc-match", "-f", "%{file}", "Noto Sans Devanagari"], text=True, timeout=1,
                )
                self._hindi_face = ImageFont.truetype(filename, 17, layout_engine=ImageFont.Layout.RAQM)
            except (OSError, subprocess.SubprocessError):
                pass

        # Preload Classic Pro logo & card photographs into memory (zero disk I/O during tick loop)
        self._logo_photo: Optional[ImageTk.PhotoImage] = None
        self._raw_card_images: Dict[str, Image.Image] = {}
        self._card_photo_cache: Dict[Tuple[str, int, int, str], ImageTk.PhotoImage] = {}
        self._load_classic_pro_assets()

        self.ask_page: int = 0
        self.rest_eyes_paused: bool = False
        self.confirmation_target: Optional[str] = None
        self.confirmation_started_s: float = 0.0
        self._confirmation_source = ""
        self.confirmation_failure_reasons: List[str] = []

        self._card_bounds_norm: List[StickyTargetRect] = []
        self._ask_canvas: Optional[tk.Canvas] = None
        self._drive_preview_label: Optional[tk.Label] = None
        self._drive_sim_canvas: Optional[tk.Canvas] = None
        self._drive_sample: Optional[Tuple[np.ndarray, Optional[HandGesturePrediction]]] = None
        self._preview_photo: Optional[ImageTk.PhotoImage] = None
        self._settings_preview_label: Optional[tk.Canvas] = None
        self._settings_preview_img_id: Optional[int] = None
        self._settings_preview_photo: Optional[ImageTk.PhotoImage] = None
        self._displayed_frame: Optional[np.ndarray] = None
        self._preview_size = (0, 0)
        self._stop_event = threading.Event()
        self._worker_thread: Optional[threading.Thread] = None
        self._dispatch_executor: Optional[ThreadPoolExecutor] = None
        self._pending_dispatch: Optional[Tuple[str, Future[bool]]] = None
        self._last_sim_state: Optional[Tuple[Any, ...]] = None
        self._last_nav_advance_s = 0.0
        self._last_auto_scan_s = time.monotonic()
        self._latest_gaze_state = LiveGazeFrameState()
        self._camera_status_text = "CAMERA WAITING"
        self._gaze_lock = threading.Lock()
        self._gaze_revision = 0
        self._gaze_targets: Tuple[StickyTargetRect, ...] = ()
        self._gaze_confirmation: Optional[str] = None
        self._gaze_release_rect: Optional[StickyTargetRect] = None
        self._gaze_trigger: Optional[str] = None
        self.mouse_preview_four_card = False
        self.diagnostic_2d_mode = False
        self._preview_if_unqualified = preview_if_unqualified
        self._preview_dismissed = False
        self._keyboard_card: Optional[str] = None
        self._cards = {}
        self._ask_geometry = None
        self._cal_signature = None
        self._cursor_xy = None
        self._status_signature = None
        self._last_telemetry_refresh = 0.0
        self._drive_armed = False
        self._activation_key = None
        self._key_release_job = None
        self._tick_job = None
        self._diagnostics_enabled = False
        self._diag_signature: Any = None
        self._diag_items: Tuple[int, ...] = ()
        self._cursor_render_xy: Optional[Tuple[float, float]] = None
        self._selection_pulse_until: float = 0.0
        self._cal_progress_bar: Optional[Tuple[int, int, int, int, int]] = None
        self._guided_stage: int = 1
        self._guided_row: Optional[int] = None
        self._guided_stage2_started_s: float = 0.0
        self._guided_row_ui: Optional[Tuple[int, int, int, int, int, int, int, float, float, float, float, float, float]] = None
        self._guided_row_sig: Any = None
        self._drive_hdr_sig: Any = None
        self.nav_canvases: Dict[str, tk.Canvas] = {}

        self._build_shell()
        self._bind_keys()
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.render_current_section()

    def _apply_text_scale(self) -> None:
        scale = float(getattr(self.app.settings, "text_scale_pct", 100)) / 100.0
        self.font_title.configure(size=-max(20, round(28 * scale)))
        self.font_section.configure(size=-max(16, round(21 * scale)))
        self.font_card.configure(size=-max(18, round(24 * scale)))
        self.font_hindi.configure(size=-max(14, round(17 * scale)))
        self.font_sub.configure(size=-max(13, round(15 * scale)))
        self.font_small.configure(size=-max(11, round(13 * scale)))

    def _load_classic_pro_assets(self) -> None:
        asset_dir = Path("assets/ui/classic_pro")
        logo_path = asset_dir / "argus_logo.png"
        if not logo_path.is_file():
            logo_path = Path("assets/brand/argus-lockup.jpg")
        if logo_path.is_file():
            try:
                logo_img = Image.open(logo_path).convert("RGBA")
                target_h = 44
                target_w = max(80, round(logo_img.width * (target_h / max(1, logo_img.height))))
                logo_resized = logo_img.resize((target_w, target_h), Image.Resampling.LANCZOS)
                self._logo_photo = ImageTk.PhotoImage(logo_resized, master=self.root)
            except Exception:
                self._logo_photo = None
        for label, slug in CARD_PHOTO_SLUGS.items():
            for ext in (".jpg", ".png", ".webp"):
                p = asset_dir / f"{slug}{ext}"
                if p.is_file():
                    try:
                        img = Image.open(p).convert("RGB")
                        img.thumbnail((700, 300), Image.Resampling.BILINEAR)
                        self._raw_card_images[label] = img
                    except Exception:
                        pass
                    break

    def _get_card_photo(self, label: str, max_w: int, max_h: int, bg_hex: str) -> Optional[ImageTk.PhotoImage]:
        raw = self._raw_card_images.get(label)
        if raw is None or max_w < 24 or max_h < 24:
            return None
        key = (label, max_w, max_h, bg_hex)
        cached = self._card_photo_cache.get(key)
        if cached is not None:
            return cached
        src_w, src_h = raw.size
        scale = min(max_w / max(1, src_w), max_h / max(1, src_h))
        nw = max(1, round(src_w * scale))
        nh = max(1, round(src_h * scale))
        resized = raw.resize((nw, nh), Image.Resampling.BILINEAR)
        fill_rgb = raw.getpixel((4, 4))
        backdrop = Image.new("RGB", (max_w, max_h), fill_rgb)
        backdrop.paste(resized, ((max_w - nw) // 2, (max_h - nh) // 2))
        # Clip cleanly with rounded corners so no sharp rectangular seam shows inside rounded cards
        mask = Image.new("L", (max_w, max_h), 0)
        ImageDraw.Draw(mask).rounded_rectangle((0, 0, max_w - 1, max_h - 1), radius=12, fill=255)
        card_base = Image.new("RGB", (max_w, max_h), bg_hex)
        composed = Image.composite(backdrop, card_base, mask)
        photo = ImageTk.PhotoImage(composed, master=self.root)
        if len(self._card_photo_cache) >= 32:
            self._card_photo_cache.clear()
        self._card_photo_cache[key] = photo
        return photo

    def _draw_hindi(self, c: tk.Canvas, x: float, y: float, text: str, color: str) -> None:
        if self._hindi_face is None:
            c.create_text(x, y, text=text, fill=color, font=self.font_hindi)
            return
        key = (text, color)
        if key not in self._hindi_bitmaps:
            left, top, right, bottom = self._hindi_face.getbbox(text, language="hi")
            bitmap = Image.new("RGBA", (right - left + 4, bottom - top + 4))
            ImageDraw.Draw(bitmap).text((2 - left, 2 - top), text, fill=color, font=self._hindi_face, language="hi")
            self._hindi_bitmaps[key] = ImageTk.PhotoImage(bitmap, master=self.root)
        c.create_image(x, y, image=self._hindi_bitmaps[key])

    def _palette(self) -> Dict[str, str]:
        return THEMES[self.theme_name]

    def _build_shell(self) -> None:
        pal = self._palette()
        self.root.configure(bg=pal["bg"])
        self.header = tk.Frame(self.root, bg=pal["surface"], padx=24, pady=0)
        self.header.pack(fill="x", side="top")
        top_row = tk.Frame(self.header, bg=pal["surface"], height=74)
        top_row.pack(fill="x")
        top_row.pack_propagate(False)

        brand = tk.Frame(top_row, bg=pal["surface"])
        brand.pack(side="left", pady=12)
        if self._logo_photo is not None:
            logo_wrap = tk.Frame(brand, bg="#050505", padx=4, pady=3)
            logo_wrap.pack(side="left")
            tk.Label(logo_wrap, image=self._logo_photo, bg="#050505", bd=0).pack()
            self._brand_logo_wrap = logo_wrap
        else:
            badge = tk.Canvas(brand, width=44, height=44, bg=pal["surface"], highlightthickness=0)
            badge.pack(side="left", padx=(0, 8))
            _draw_rounded_rect(badge, 1, 1, 43, 43, radius=10, fill="#141418", outline="", width=0)
            _draw_vector_icon(badge, "EYE_BADGE", 22, 22, 11, pal["lime"])
            tk.Label(brand, text="ARGUS", font=self.font_section, bg=pal["surface"], fg=pal["text"]).pack(side="left")
            self._brand_logo_wrap = badge

        nav_holder = tk.Frame(top_row, bg=pal["surface"])
        nav_holder.pack(side="left", fill="y", padx=(24, 12))
        for i, section in enumerate(SECTIONS):
            nc = tk.Canvas(nav_holder, width=102, height=74, bg=pal["surface"], highlightthickness=0, cursor="hand2", takefocus=True)
            nc.pack(side="left", padx=2, fill="y")
            for event in ("<Configure>", "<FocusIn>", "<FocusOut>"):
                nc.bind(event, lambda _e: self._draw_nav_cards())
            for event in ("<Button-1>", "<Return>", "<space>"):
                nc.bind(event, lambda _e, sec=section: self.select_section(sec))
            self.nav_canvases[section] = nc

        self.status_canvas = tk.Canvas(top_row, width=260, height=34, bg=pal["surface"], highlightthickness=0)
        self.status_canvas.pack(side="right", pady=18)
        self._status_pill_bg = _draw_rounded_rect(self.status_canvas, 2, 2, 258, 32, radius=8, fill=pal["status_bg"], outline="", width=0)
        self._status_dot = self.status_canvas.create_oval(0, 0, 0, 0, outline="")
        self._status_text = self.status_canvas.create_text(244, 17, anchor="e", font=self.font_small)

        self._separator = tk.Frame(self.root, bg=pal["card_border"], height=1)
        self._separator.pack(fill="x", side="top")
        self.estop_banner = tk.Label(self.root, font=self.font_sub, fg="#FFFFFF", pady=5)
        self.footer = tk.Frame(self.root, bg=pal["bg"], padx=26, pady=8)
        self.footer.pack(fill="x", side="bottom")
        self.footer_lbl = self._label(self.footer, "", self.font_small, tone="muted", background="bg")
        self.footer_lbl.pack(side="left")
        self.footer_right_lbl = self._label(self.footer, "", self.font_small, tone="muted", background="bg")
        self.footer_right_lbl.pack(side="right")
        self.body = tk.Frame(self.root, bg=pal["bg"], padx=26, pady=10)
        self.body.pack(fill="both", expand=True)
        self._shell_backgrounds = (top_row, brand, nav_holder)
        self._shell_labels = (self.footer_lbl, self.footer_right_lbl)

    def _draw_nav_cards(self) -> None:
        pal = self._palette()
        focused = self.root.focus_get()
        for section, c in self.nav_canvases.items():
            w, h = c.winfo_width(), c.winfo_height()
            if w < 2 or h < 2:
                continue
            c.configure(bg=pal["surface"])
            c.delete("all")
            active = section == self.app.active_section
            fill_c = pal["nav_active"] if active else pal["surface"]
            c.create_rectangle(0, 0, w, h, fill=fill_c, outline="")
            if active:
                c.create_rectangle(0, h - 4, w, h, fill=pal["accent"], outline="")
            if focused is c:
                c.create_rectangle(2, 2, w - 2, h - 6, outline=pal["accent"], width=2)
            c.create_text(w / 2, h / 2, text=section.title(), fill=pal["accent"] if active else pal["text"],
                          font=(self.ui_font_family, 14, "bold" if active else "normal"))

    def _bind_keys(self) -> None:
        for idx, sec in enumerate(SECTIONS, 1):
            self.root.bind(str(idx), lambda _e, s=sec: self.select_section(s))
        self.root.bind("<F11>", lambda _e: self.toggle_fullscreen())
        self.root.bind("<Escape>", lambda _e: self._handle_escape())
        self.root.bind("r", lambda _e: self._reset_drive())
        self.root.bind("R", lambda _e: self._reset_drive())
        self.root.bind("k", lambda _e: self._toggle_drive_arm() if self.app.active_section == "DRIVE" else None)
        self.root.bind("<F4>", lambda _e: self.select_section("SETTINGS"))
        self.root.bind("f", lambda _e: self.cycle_filter_profile())
        self.root.bind("c", lambda _e: self.start_calibration("full_16"))
        self.root.bind("C", lambda _e: self.start_calibration("full_16"))
        self.root.bind("h", lambda _e: self.start_calibration("horizontal"))
        self.root.bind("H", lambda _e: self.start_calibration("horizontal"))
        self.root.bind("4", lambda _e: self._handle_key_4())
        self.root.bind("w", lambda _e: self.start_calibration("weak_regions"))
        self.root.bind("W", lambda _e: self.start_calibration("weak_regions"))
        self.root.bind("v", lambda _e: self.start_4card_validation())
        self.root.bind("V", lambda _e: self.start_4card_validation())
        self.root.bind("d", lambda _e: self._toggle_diagnostics())
        self.root.bind("D", lambda _e: self._toggle_diagnostics())
        self.root.bind("t", lambda _e: self._toggle_diagnostic_2d())
        self.root.bind("T", lambda _e: self._toggle_diagnostic_2d())

    def _toggle_diagnostics(self) -> None:
        self._diagnostics_enabled = not self._diagnostics_enabled
        self._diag_signature = None
        if self.app.active_section == "ASK":
            self._redraw_ask_canvas()

    def _handle_key_4(self) -> None:
        if self.app.active_section == "ASK":
            self.start_calibration("four_target")
        else:
            self.select_section("SETTINGS")

    def _handle_escape(self) -> None:
        if self.gaze_controller is not None and self.gaze_controller.cal_state.active:
            self.gaze_controller.cancel_calibration()
            self.render_current_section()
        elif self.gaze_controller is not None and self.gaze_controller.val4.active:
            self.gaze_controller.cancel_4card_validation()
            self.render_current_section()
        elif self._gaze_layout() == "guided4" and self._guided_stage == 2 and self.confirmation_target is None:
            self._reset_guided_stage()
            self._redraw_ask_canvas()
        else:
            self.cancel_confirmation(reason="manual_escape")

    def _reset_guided_stage(self) -> None:
        self._guided_stage = 1
        self._guided_row = None
        self._guided_stage2_started_s = 0.0

    def start_calibration(self, mode: str = "full_16") -> None:
        self.select_section("ASK")
        if self.gaze_controller is not None:
            self.mouse_preview_four_card = False
            self.diagnostic_2d_mode = False
            self._preview_dismissed = True
            self.gaze_controller.set_diagnostic_2d_mode(False)
            self._reset_guided_stage()
            self.cancel_confirmation(reason="calibration_started")
            self.gaze_controller.start_calibration(mode)
            self.render_current_section()

    def start_4card_validation(self, visits_per_quadrant: int = 10) -> bool:
        """Start dedicated non-dispatching interactive 4-Card Accuracy Validation Mode."""
        if self.gaze_controller is None:
            return False
        self.select_section("ASK")
        self.mouse_preview_four_card = False
        self.diagnostic_2d_mode = False
        self._preview_dismissed = True
        self.gaze_controller.set_diagnostic_2d_mode(False)
        self._reset_guided_stage()
        self.cancel_confirmation(reason="val4_started")
        ok = self.gaze_controller.start_4card_validation(visits_per_quadrant=visits_per_quadrant)
        if not ok:
            self.app.ask_feedback = "Calibrate eyes first [4] before running 4-Card validation."
        else:
            self.app.ask_feedback = "4-Card Accuracy Test active (non-dispatching, motors STOP)."
        self.render_current_section()
        return ok

    def set_camera_status(self, text: str) -> None:
        self._camera_status_text = text

    def set_gaze_state(self, state: LiveGazeFrameState, revision: Optional[int] = None) -> None:
        with self._gaze_lock:
            if revision is not None and revision != self._gaze_revision:
                return
            if self._gaze_release_rect is not None:
                if (state.tracking_state == "ACTIVE" and state.filtered_xy
                        and not self._gaze_release_rect.contains(*state.filtered_xy)):
                    self._gaze_release_rect = None
            elif state.trigger_label is not None:
                self._gaze_trigger = state.trigger_label
            self._latest_gaze_state = replace(state, trigger_label=None) if state.trigger_label else state

    def toggle_fullscreen(self) -> None:
        self.fullscreen = not self.fullscreen
        self.root.attributes("-fullscreen", self.fullscreen)

    def select_section(self, section: str) -> None:
        if section != self.app.active_section:
            self.cancel_confirmation(reason="section_change")
            self._reset_guided_stage()
            if self.diagnostic_2d_mode:
                self.diagnostic_2d_mode = False
                if self.gaze_controller is not None:
                    self.gaze_controller.set_diagnostic_2d_mode(False)
            self._drive_armed = False
            self._drive_sample = None
        self.app.switch_section(section)
        self.render_current_section()

    def cycle_filter_profile(self) -> str:
        prof = self.app.cycle_filter_profile()
        self.app.save_settings()
        self.render_current_section()
        return prof

    def _set_filter_profile(self, profile: str) -> str:
        prof = self.app.set_filter_profile(profile)
        self.app.save_settings()
        self.render_current_section()
        return prof

    def _clear_body(self) -> None:
        self._ask_canvas = None
        self._drive_preview_label = None
        self._drive_sim_canvas = None
        for child in self.body.winfo_children():
            child.destroy()
        self._card_bounds_norm = []
        self._publish_gaze_targets(())

    def _gaze_layout(self) -> str:
        eff, _kind, _reason = self.app.effective_ask_layout()
        return eff

    def _previewing(self) -> bool:
        return self.mouse_preview_four_card or (
            self._preview_if_unqualified and not self._gaze_layout() and not self._preview_dismissed
        )

    def _cards_per_page(self) -> int:
        return 4 if self.diagnostic_2d_mode or self._previewing() or self._gaze_layout() in ("reach3", "focus4", "continuous", "guided4") else 2

    def _interaction_mode(self) -> str:
        if self.diagnostic_2d_mode:
            return "Diagnostic 2D Test (No Dispatch)"
        if self._previewing():
            return "UI Preview (Mouse/KB Only)"
        _eff, kind, _reason = self.app.effective_ask_layout()
        return {
            "LIVE_FOUR_CARD": "Direct Four Cards",
            "GUIDED_FOUR_CARD": "Guided Four Cards",
            "LIVE_HORIZONTAL": "Horizontal Two Cards",
        }.get(kind, "Calibration required")

    def _has_critical_error(self) -> bool:
        return any(word in self._camera_status_text.upper() for word in ("ERROR", "FAILED", "OFFLINE"))

    def _refresh_footer(self) -> None:
        pal = self._palette()
        section = self.app.active_section
        gs = self._latest_gaze_state
        pill_bg = pal["status_bg"]
        if self._has_critical_error():
            status, color, pill_bg = "Camera unavailable", pal["danger"], pal["urgent_bg"]
        elif section == "DRIVE":
            active = self._camera_status_text == "CAMERA ACTIVE" and bool(
                self.app.last_hand_pred and self.app.last_hand_pred.hand_detected
            )
            status = "Hand tracking active" if active else "Hand tracking standby"
            color = pal["status_fg"] if active else pal["muted"]
        elif section != "ASK":
            status, color = "Eye tracking standby", pal["muted"]
        elif self.rest_eyes_paused:
            status, color = "Eyes resting", pal["warn"]
        elif self.diagnostic_2d_mode:
            status, color = "Diagnostic 2D · No Dispatch", pal["warn"]
        elif self._previewing():
            status, color = "UI Preview · Mouse/KB Only", pal["status_fg"]
        else:
            status, color = {
                "ACTIVE": ("Tracking active", pal["status_fg"]),
                "CALIBRATING": ("Calibrating eyes", pal["accent_bright"]),
                "BLINK_HOLD": ("Blink detected", pal["warn"]),
                "PAUSED": ("Eyes resting", pal["warn"]),
                "TRACKING_LOST": ("Tracking lost · look at camera", pal["warn"]),
            }.get(gs.tracking_state, ("Tracking standby", pal["muted"]))
        signature = (status, color, pill_bg, pal["surface"])
        if signature != self._status_signature:
            self._status_signature = signature
            self.status_canvas.configure(bg=pal["surface"])
            tw = self.font_small.measure(status) + 34
            x1 = max(2, 256 - tw)
            self.status_canvas.delete(self._status_pill_bg)
            self._status_pill_bg = _draw_rounded_rect(self.status_canvas, x1, 2, 258, 32, radius=8, fill=pill_bg, outline="", width=0)
            self.status_canvas.tag_lower(self._status_pill_bg)
            self.status_canvas.itemconfigure(self._status_dot, fill=color)
            self.status_canvas.coords(self._status_dot, x1 + 11, 13, x1 + 19, 21)
            self.status_canvas.itemconfigure(self._status_text, text=status, fill=color)

        if section == "ASK":
            per_page = self._cards_per_page()
            total = len(ASK_SIX_PAGES) if per_page == 4 else len(ASK_HORIZONTAL_ITEMS)
            category = ASK_PAGE_GROUPS[self.ask_page % total][0] if per_page == 4 else "Horizontal"
            left = f"Hold {self.app.settings.dwell_seconds:.1f} s  ·  {category} · Page {self.ask_page % total + 1} of {total}  ·  {self._interaction_mode()}"
            if self.app.ask_feedback:
                left = f"{self.app.ask_feedback}  ·  {left}"
            if self._pending_dispatch:
                left = f"Sending {self._pending_dispatch[0]} to Care…"
            right = (
                "Simple mode" if getattr(self.app.settings, "simple_mode", False)
                else f"Space pause  ·  C calibrate  ·  F filter ({self.app.settings.filter_profile})"
            )
            if self.app.demo_mode and not self._previewing():
                right = f"{right}  ·  Demo mode"
        else:
            t = self.app.telemetry
            left = f"FPS: {t.fps:.1f}   ·   RAM: {t.ram_mb:.1f} MB"
            right = "Eye tracking standby · Physical motors disabled" if section == "DRIVE" else (
                "Demo mode" if self.app.demo_mode else "Local session"
            )
        for widget, value in ((self.footer_lbl, left), (self.footer_right_lbl, right)):
            if widget.cget("text") != value:
                widget.configure(text=value)

        if self.app.estop_latched and section != "DRIVE":
            self.estop_banner.configure(text="EMERGENCY STOP LATCHED  ·  Reset in Drive [R]", bg=pal["danger"])
            if not self.estop_banner.winfo_manager():
                self.estop_banner.pack(fill="x", before=self.body)
        elif self.estop_banner.winfo_manager():
            self.estop_banner.pack_forget()

    def render_current_section(self) -> None:
        pal = self._palette()
        self.root.configure(bg=pal["bg"])
        self.header.configure(bg=pal["surface"])
        self.body.configure(bg=pal["bg"])
        self.footer.configure(bg=pal["bg"])
        for widget in self._shell_backgrounds:
            widget.configure(bg=pal["surface"])
        self._separator.configure(bg=pal["card_border"])
        for widget in self._shell_labels:
            widget.configure(bg=pal["bg"], fg=pal["muted"])
        self._status_signature = None
        self._draw_nav_cards()
        self._ask_geometry = None
        self._clear_body()
        section = self.app.active_section
        if section == "ASK":
            self._render_ask_canvas_host()
        elif section == "DRIVE":
            self._render_drive_view()
        elif section == "CARE":
            self._render_care_view()
        else:
            self._render_settings_view()
        self._refresh_footer()

    def _render_ask_canvas_host(self) -> None:
        pal = self._palette()
        self._ask_header = tk.Frame(self.body, bg=pal["bg"])
        self._ask_header.pack(fill="x", pady=(4, 10))
        copy = tk.Frame(self._ask_header, bg=pal["bg"])
        copy.pack(side="left")
        self._ask_category_lbl = self._label(copy, "Essential Needs", self.font_title, background="bg")
        self._ask_category_lbl.pack(anchor="w")
        status_wrap = tk.Frame(copy, bg=pal["status_bg"], padx=10, pady=4)
        status_wrap.pack(anchor="w", pady=(4, 0))
        self._ask_hint = tk.Label(status_wrap, text="", font=self.font_small, bg=pal["status_bg"], fg=pal["status_fg"])
        self._ask_hint.pack()

        right_col = tk.Frame(self._ask_header, bg=pal["bg"])
        right_col.pack(side="right")
        self._page_seg_canvas = tk.Canvas(right_col, width=220, height=22, bg=pal["bg"], highlightthickness=0)
        self._page_seg_canvas.pack(anchor="e", pady=(0, 6))
        btn_row = tk.Frame(right_col, bg=pal["bg"])
        btn_row.pack(anchor="e")
        for label, command, width in (
            ("Resume" if self.rest_eyes_paused else "Rest Eyes", self._toggle_rest_eyes, 96),
            ("Calibrate [C]", lambda: self.start_calibration("full_16"), 110),
            ("Diag [D]", self._toggle_diagnostics, 78),
            ("Exit UI Preview" if self._previewing() else "UI Preview (Mouse)", self._toggle_mouse_preview, 142),
        ):
            button = self._button(btn_row, label, command, width=width)
            button.pack(side="left", padx=(6, 0))
            if command == self._toggle_mouse_preview:
                self._preview_button = button

        c = self._ask_canvas = tk.Canvas(self.body, bg=pal["bg"], highlightthickness=0, takefocus=True)
        c.pack(fill="both", expand=True)
        c.bind("<Configure>", lambda _e: self._redraw_ask_canvas())
        c.bind("<Button-1>", self._on_ask_canvas_click)
        c.bind("<Motion>", self._on_ask_canvas_motion)
        c.bind("<Leave>", lambda _e: self._highlight_card(None))
        c.bind("<FocusIn>", lambda _e: self._highlight_card(self._keyboard_card or self._first_card()))
        c.bind("<FocusOut>", lambda _e: self._highlight_card(None))
        for key, delta in (("Left", -1), ("Right", 1), ("Up", -2), ("Down", 2)):
            c.bind(f"<{key}>", lambda _e, d=delta: self._move_card_focus(d))
        for key in ("Return", "space"):
            c.bind(f"<KeyPress-{key}>", self._activate_focused_card)
            c.bind(f"<KeyRelease-{key}>", self._release_activation_key)
        self._redraw_ask_canvas()

    def _card_at(self, event: tk.Event) -> Optional[str]:
        w, h = self._ask_canvas.winfo_width(), self._ask_canvas.winfo_height()
        return next((r.label for r in self._card_bounds_norm if r.contains(event.x / w, event.y / h)), None)

    def _first_card(self) -> Optional[str]:
        return next(iter(self._cards), None)

    def _highlight_card(self, label: Optional[str]) -> None:
        self._keyboard_card = label
        self._redraw_ask_canvas()

    def _move_card_focus(self, delta: int) -> str:
        labels = list(self._cards)
        if labels:
            i = labels.index(self._keyboard_card) if self._keyboard_card in labels else 0
            self._highlight_card(labels[(i + delta) % len(labels)])
        return "break"

    def _activate_focused_card(self, event: tk.Event) -> str:
        if self._key_release_job is not None:
            self.root.after_cancel(self._key_release_job)
            self._key_release_job = None
        if self._activation_key != event.keysym:
            self._activation_key = event.keysym
            self._activate_card(self._keyboard_card or self._first_card())
        return "break"

    def _release_activation_key(self, _event: tk.Event) -> str:
        def clear_key() -> None:
            self._key_release_job = None
            self._activation_key = None
        self._key_release_job = self.root.after_idle(clear_key)
        return "break"

    def _on_ask_canvas_motion(self, event: tk.Event) -> None:
        label = self._card_at(event)
        if label != self._keyboard_card:
            self._highlight_card(label)

    def _on_ask_canvas_click(self, event: tk.Event) -> None:
        self._ask_canvas.focus_set()
        self._activate_card(self._card_at(event))

    def _activate_card(self, label: Optional[str]) -> None:
        if self.rest_eyes_paused:
            self._toggle_rest_eyes()
        elif label == "Confirm":
            self.confirm_pending()
        elif label == "Cancel":
            self.cancel_confirmation(reason="user_cancel")
        elif label:
            self.begin_confirmation(label)

    def _publish_gaze_targets(self, targets: Tuple[StickyTargetRect, ...]) -> None:
        with self._gaze_lock:
            if targets != self._gaze_targets or self.confirmation_target != self._gaze_confirmation:
                self._gaze_targets = targets
                self._gaze_confirmation = self.confirmation_target
                self._gaze_revision += 1
                self._gaze_trigger = None

    def gaze_input(self) -> Tuple[int, Tuple[StickyTargetRect, ...], bool]:
        """Snapshot the rendered target geometry for a camera worker frame."""
        with self._gaze_lock:
            if self.diagnostic_2d_mode:
                return self._gaze_revision, (), False
            targets = self._gaze_targets if self._gaze_release_rect is None else ()
            return self._gaze_revision, targets, self._gaze_confirmation is not None

    def _require_release(self, label: str, *, horizontal: bool = False) -> None:
        rect = next((r for r in self._card_bounds_norm if r.label == label), None)
        if rect is None:
            with self._gaze_lock:
                rect = next((r for r in self._gaze_targets if r.label == label), None)
        if rect and horizontal:
            rect = StickyTargetRect(rect.label, rect.x1, 0.0, rect.x2, 1.0)
        with self._gaze_lock:
            self._gaze_release_rect = rect
            self._gaze_revision += 1
            self._gaze_trigger = None

    def _redraw_ask_canvas(self) -> None:
        c = self._ask_canvas
        if c is None:
            return
        calibration = self.gaze_controller.cal_state if self.gaze_controller else None
        calibrating = bool(calibration and calibration.active)
        val4 = self.gaze_controller.val4 if self.gaze_controller else None
        val4_active = bool(val4 and val4.active)
        val4_target = val4.target_quadrant if val4_active and val4 else None
        val4_visit = val4.visit_index if val4_active and val4 else -1
        overlay = calibrating or val4_active or self.rest_eyes_paused or self.confirmation_target is not None
        if overlay and self._ask_header.winfo_manager():
            self._ask_header.pack_forget()
        elif not overlay and not self._ask_header.winfo_manager():
            self._ask_header.pack(fill="x", pady=(6, 12), before=c)
        w, h = c.winfo_width(), c.winfo_height()
        if w < 2 or h < 2:
            return
        cal_result = (calibration.result_state, calibration.result_message) if calibration else ("", "")
        cal_pos = ("bottom" if (calibration and calibration.target_xy[1] < 0.45) else "top") if calibrating else ""
        val4_summary = val4.report.summary_line() if (val4 and val4.report and not val4_active) else ""
        signature = (w, h, self.theme_name, calibrating, cal_pos, val4_active, val4_target, val4_visit,
                     val4_summary, self.rest_eyes_paused, self.confirmation_target,
                     self.ask_page, self._cards_per_page(), self._interaction_mode(), self.app.settings.language,
                     self._diagnostics_enabled, cal_result, self._guided_stage, self._guided_row)
        if signature != self._ask_geometry:
            self._ask_geometry = signature
            self._build_ask_items(c, w, h, calibrating, val4_active=val4_active, cal_pos=cal_pos)
        self._update_ask_items(c, w, h, calibration if calibrating else None)

    def _update_page_segments(self, category: str, page_idx: int, total: int) -> None:
        pal = self._palette()
        if hasattr(self, "_ask_category_lbl") and self._ask_category_lbl.winfo_exists():
            if self._ask_category_lbl.cget("text") != category:
                self._ask_category_lbl.configure(text=category)
        pc = getattr(self, "_page_seg_canvas", None)
        if pc is None or not pc.winfo_exists():
            return
        pc.configure(bg=pal["bg"])
        pc.delete("all")
        segs = min(total, 6)
        cur_seg = page_idx % segs
        w = 220
        txt = f"{page_idx + 1} of {total}"
        pc.create_text(w - 2, 11, text=txt, anchor="e", fill=pal["muted"], font=self.font_small)
        start_x = w - 58 - segs * 24
        for s_i in range(segs):
            sx1 = start_x + s_i * 24
            pc.create_rectangle(sx1, 8, sx1 + 19, 13, fill=pal["accent"] if s_i == cur_seg else pal["card_border"], outline="")
        self._refresh_footer()

    def _build_ask_items(
        self, c: tk.Canvas, w: int, h: int, calibrating: bool, *, val4_active: bool = False, cal_pos: str = "top",
    ) -> None:
        c.delete("all")
        self._cards.clear()
        self._card_bounds_norm = []
        self._card_focus = None
        self._card_progress = None
        self._cal_signature = None
        self._cursor_xy = None
        self._countdown = None
        pal = self._palette()
        self._cursor = (
            c.create_oval(0, 0, 0, 0, outline="#145E58", width=3, state="hidden"),
            c.create_arc(0, 0, 0, 0, start=90, extent=0, style=tk.ARC, outline=pal["lime"], width=5, state="hidden"),
            c.create_oval(0, 0, 0, 0, fill=pal["accent"], outline="#FFFFFF", width=1, state="hidden"),
        )
        self._cal_items = ()
        self._cal_progress_bar = None
        self._diag_items = ()
        self._diag_signature = None
        self._guided_row_ui = None
        self._guided_row_sig = None
        if calibrating:
            y_top = (h - 122) if cal_pos == "bottom" else 10
            _draw_rounded_rect(c, w * .16, y_top, w * .84, y_top + 112, radius=16, fill=pal["card"], outline=pal["card_border"], width=1)
            bar_x1, bar_y, bar_x2 = w * 0.24, y_top + 88, w * 0.76
            c.create_line(bar_x1, bar_y, bar_x2, bar_y, fill=pal["card_border"], width=8, capstyle=tk.ROUND)
            bar_fill = c.create_line(bar_x1, bar_y, bar_x1, bar_y, fill=pal["accent"], width=8, capstyle=tk.ROUND)
            self._cal_progress_bar = (bar_fill, int(bar_x1), int(bar_y), int(bar_x2), 0)
            self._cal_items = (
                c.create_text(w / 2, y_top + 22, fill=pal["accent_bright"], font=self.font_section),
                c.create_text(w / 2, y_top + 46, fill=pal["text"], font=self.font_sub),
                c.create_text(w / 2, y_top + 68, fill=pal["muted"], font=self.font_small),
                c.create_oval(0, 0, 0, 0, outline=pal["card_border"], width=2),
                c.create_oval(0, 0, 0, 0, width=4),
                c.create_oval(0, 0, 0, 0, fill=pal["accent"], outline="#FFFFFF", width=2),
            )
        elif val4_active and self.gaze_controller is not None:
            val4 = self.gaze_controller.val4
            gap = 14
            half = (w - gap - 4) / 2
            height = (h - gap - 4) / 2
            for idx_q, (q_code, q_lbl) in enumerate((("TL", "Water"), ("TR", "Food"), ("BL", "Medicine"), ("BR", "Next"))):
                row, col = divmod(idx_q, 2)
                x1, y1 = 2 + col * (half + gap), 2 + row * (height + gap)
                x2, y2 = x1 + half, y1 + height
                is_cued = (q_code == val4.target_quadrant)
                _draw_rounded_rect(
                    c, x1, y1, x2, y2, radius=18,
                    fill=pal["card_active"] if is_cued else pal["card"],
                    outline=pal["lime"] if is_cued else pal["card_border"],
                    width=4 if is_cued else 1,
                )
                cx_q, cy_q = (x1 + x2) / 2, (y1 + y2) / 2
                c.create_text(cx_q, cy_q - 16, text=f"{q_lbl} ({q_code})", fill=pal["text"], font=self.font_title)
                c.create_text(cx_q, cy_q + 20, text="LOOK HERE" if is_cued else "Hold off", fill=pal["lime"] if is_cued else pal["muted"], font=self.font_sub)
                if is_cued:
                    c.create_oval(cx_q - 24, cy_q - 64, cx_q + 24, cy_q - 16, outline=pal["lime"], width=3)
                    c.create_oval(cx_q - 6, cy_q - 46, cx_q + 6, cy_q - 34, fill=pal["lime"], outline="")
            _draw_rounded_rect(c, w * 0.22, h * 0.43, w * 0.78, h * 0.57, radius=14, fill="#0E1521", outline=pal["accent"], width=2)
            c.create_text(w / 2, h * 0.48, text=val4.status_text, fill="#F8FAFC", font=self.font_sub)
            c.create_text(w / 2, h * 0.53, text="Non-dispatching 4-Card Accuracy Test · Physical motors STOP · Esc to cancel", fill="#94A3B8", font=self.font_small)
        elif self.rest_eyes_paused:
            _draw_rounded_rect(c, w * .18, h * .24, w * .82, h * .76, radius=20, fill=pal["card"], outline=pal["warn"], width=2)
            c.create_text(w / 2, h * .44, text="Eyes resting · Paused", fill=pal["text"], font=self.font_title)
            c.create_text(w / 2, h * .56, text="Click anywhere or press Space / Rest Eyes to resume", fill=pal["muted"], font=self.font_sub)
        elif self.confirmation_target:
            self._build_confirmation(c, w, h)
        else:
            preview = self._previewing()
            self._preview_button.itemconfigure("caption", text="Exit UI Preview" if preview else "UI Preview (Mouse)")
            dwell_s = self.app.settings.dwell_seconds
            cal_obj = self.gaze_controller.cal_state if self.gaze_controller else None
            eff_lay = self._gaze_layout()
            guided_labels: Tuple[str, ...] = ()
            gap = 14
            half = (w - gap - 4) / 2
            if self._cards_per_page() == 4:
                p_idx = self.ask_page % len(ASK_SIX_PAGES)
                self._update_page_segments(ASK_PAGE_GROUPS[p_idx][0], p_idx, len(ASK_SIX_PAGES))
                height = (h - gap - 4) / 2
                labels = ASK_SIX_PAGES[p_idx]
                guided_labels = labels
                for i, label in enumerate(labels):
                    row, col = divmod(i, 2)
                    x, y = 2 + col * (half + gap), 2 + row * (height + gap)
                    self._build_card(c, label, (x, y, x + half, y + height), w, h, key_num=i + 1)
            else:
                p_idx = self.ask_page % len(ASK_HORIZONTAL_ITEMS)
                self._update_page_segments("Horizontal Mode", p_idx, len(ASK_HORIZONTAL_ITEMS))
                label = ASK_HORIZONTAL_ITEMS[p_idx]
                height = min(round(h * 0.78), 320)
                y = (h - height) / 2
                for k_i, (x, name) in enumerate(((2, label), (half + gap + 2, "Next")), 1):
                    self._build_card(c, name, (x, y, x + half, y + height), w, h, key_num=k_i)
            val4_done = self.gaze_controller.val4 if (self.gaze_controller and not self.gaze_controller.val4.active and self.gaze_controller.val4.report) else None
            if val4_done is not None and val4_done.report is not None:
                hint_txt = f"{val4_done.report.summary_line()} — {val4_done.report.diagnosis}"
            elif cal_obj and cal_obj.result_state in ("FAILED", "REJECTED", "ERROR") and cal_obj.result_message:
                hint_txt = f"{cal_obj.result_message}  (Press H for Horizontal or 4 for Guided 4-Card)"
            elif eff_lay == "guided4" and not preview and len(guided_labels) == 4:
                if self._guided_stage == 2 and self._guided_row in (0, 1):
                    r_cards = guided_labels[self._guided_row * 2 : self._guided_row * 2 + 2]
                    hint_txt = f"Guided 4-Card (Step 2/2) · Look LEFT for {r_cards[0]} · Look RIGHT for {r_cards[1]}"
                else:
                    hint_txt = f"Guided 4-Card (Step 1/2) · Look LEFT for {guided_labels[0]}/{guided_labels[1]} · Look RIGHT for {guided_labels[2]}/{guided_labels[3]}"
            elif cal_obj and cal_obj.result_state == "QUALIFIED" and cal_obj.result_message:
                hint_txt = f"{cal_obj.result_message}  ·  Dwell {dwell_s:.1f}s to select"
            elif self.diagnostic_2d_mode:
                hint_txt = "DIAGNOSTIC 2D TEST ONLY · Unconstrained X/Y · Dwell & dispatch disabled · Press [T] to exit"
            elif preview:
                hint_txt = "UI Preview (Mouse/KB Only) · Click, keyboard, or Exit UI Preview for live gaze"
            elif not eff_lay:
                hint_txt = "Live camera active · Press [4] 4-Card Cal, [C] 16-Pt Cal, or [H] Horizontal Cal"
            else:
                hint_txt = f"{self._interaction_mode()} · Dwell on a card for {dwell_s:.1f}s, then confirm"
            self._ask_hint.configure(text=hint_txt)
        targets: Tuple[StickyTargetRect, ...] = ()
        eff_lay = self._gaze_layout()
        if eff_lay and not self._previewing() and not self.diagnostic_2d_mode:
            if self.confirmation_target:
                targets = tuple(StickyTargetRect(r.label, r.x1, 0.0, r.x2, 1.0) for r in self._card_bounds_norm)
            elif eff_lay == "guided4" and len(self._card_bounds_norm) == 4:
                if self._guided_stage == 2 and self._guided_row in (0, 1):
                    row_rects = self._card_bounds_norm[self._guided_row * 2 : self._guided_row * 2 + 2]
                    targets = (
                        StickyTargetRect(row_rects[0].label, 0.0, 0.0, 0.50, 1.0),
                        StickyTargetRect(row_rects[1].label, 0.50, 0.0, 1.0, 1.0),
                    )
                else:
                    targets = (
                        StickyTargetRect("__ROW_TOP__", 0.0, 0.0, 0.50, 1.0),
                        StickyTargetRect("__ROW_BOTTOM__", 0.50, 0.0, 1.0, 1.0),
                    )
            else:
                targets = tuple(self._card_bounds_norm)
        self._publish_gaze_targets(targets)
        if eff_lay == "guided4" and not self._previewing() and not self.confirmation_target and not self.rest_eyes_paused and not calibrating and len(self._card_bounds_norm) == 4:
            gap = 14
            row_h = (h - gap - 4) / 2
            row_outline = _draw_rounded_rect(c, 2, 2, w - 2, 2 + row_h, radius=20, fill="", outline=pal["lime"], width=4)
            badge_bg = _draw_rounded_rect(c, w / 2 - 110, 6, w / 2 + 110, 32, radius=10, fill="#145E58", outline=pal["lime"], width=1)
            badge_txt = c.create_text(w / 2, 19, text="ROW · STEP 1/2", fill="#FFFFFF", font=(self.ui_font_family, 11, "bold"))
            bar_x1, bar_x2 = w * 0.25, w * 0.75
            bar_bg = c.create_line(bar_x1, 0, bar_x2, 0, fill="#145E58", width=8, capstyle=tk.ROUND, state="hidden")
            bar_fill = c.create_line(bar_x1, 0, bar_x1, 0, fill=pal["lime"], width=8, capstyle=tk.ROUND, state="hidden")
            ring_bg = c.create_oval(0, 0, 0, 0, outline="#145E58", fill=pal["surface"], width=2, state="hidden")
            ring_arc = c.create_arc(0, 0, 0, 0, start=90, extent=0, style=tk.ARC, outline=pal["lime"], width=5, state="hidden")
            for item_id in (row_outline, badge_bg, badge_txt, bar_bg, bar_fill, ring_bg, ring_arc):
                c.itemconfigure(item_id, state="hidden")
            self._guided_row_ui = (
                row_outline, badge_bg, badge_txt, bar_bg, bar_fill, ring_bg, ring_arc,
                float(w), float(row_h), float(gap), float(bar_x1), float(bar_x2), float(h),
            )
        if self._diagnostics_enabled and not calibrating:
            dx1, dy1, dx2, dy2 = max(12, w - 350), max(12, h - 188), w - 12, h - 12
            diag_bg = _draw_rounded_rect(c, dx1, dy1, dx2, dy2, radius=12, fill="#0E1521", outline=pal["accent"], width=1)
            diag_txt = c.create_text(dx1 + 12, dy1 + 10, anchor="nw", fill="#E2E8F0", font=(self.ui_font_family, 10))
            self._diag_items = (diag_bg, diag_txt)
        for item in self._cursor:
            c.tag_raise(item)

    def _build_confirmation(self, c: tk.Canvas, w: int, h: int) -> None:
        pal = self._palette()
        label = self.confirmation_target
        en, hi = CONFIRMATION_QUESTIONS[label]
        top_h = min(h * 0.24, 130)
        c.create_text(w / 2, top_h * 0.28, text=en, fill=pal["text"], font=self.font_title)
        self._draw_hindi(c, w / 2, top_h * 0.62, hi, pal["muted"])
        c.create_text(w / 2, top_h * 0.90,
                      text="Look away briefly, then hold LEFT to Confirm or RIGHT to Cancel",
                      fill=pal["accent"], font=self.font_sub)

        y1, y2 = top_h + 10, h - 38
        gap = 18
        card_w = (w - gap - 8) / 2
        self._build_confirmation_card(c, "Confirm", label, (4, y1, 4 + card_w, y2), w, h, key_num=1)
        self._build_confirmation_card(c, "Cancel", label, (4 + card_w + gap, y1, w - 4, y2), w, h, key_num=2)
        self._countdown = c.create_text(w / 2, h - 18, fill=pal["muted"], font=self.font_sub)

    def _build_confirmation_card(
        self, c: tk.Canvas, role: str, req_label: str, box: Tuple[float, float, float, float],
        w: int, h: int, *, key_num: int,
    ) -> None:
        pal = self._palette()
        x1, y1, x2, y2 = box
        cx = (x1 + x2) / 2
        ch = y2 - y1
        is_confirm = role == "Confirm"
        fill = pal["confirm_bg"] if is_confirm else pal["cancel_bg"]
        border = pal["confirm_accent"] if is_confirm else pal["cancel_accent"]
        fg = "#FFFFFF" if is_confirm else ("#732B2B" if self.theme_name == "light" else "#F8FAFC")
        sub_fg = "#D1FAE5" if is_confirm else pal["hindi"]
        shape = _draw_rounded_rect(c, x1, y1, x2, y2, radius=18, fill=fill, outline=border, width=2)

        # Show request photo cleanly in upper Confirm card (or large Check/Cross circle)
        photo = self._get_card_photo(req_label, max(120, round((x2 - x1) * 0.56)), max(70, round(ch * 0.30)), fill) if is_confirm else None
        if photo is not None:
            c.create_image(cx, y1 + ch * 0.23, image=photo)
        else:
            c.create_oval(cx - 34, y1 + ch * 0.22 - 34, cx + 34, y1 + ch * 0.22 + 34, fill="#FFFFFF", outline="")
            _draw_vector_icon(c, role, cx, y1 + ch * 0.22, 18, "#0C6B68" if is_confirm else "#B92525")

        if is_confirm:
            c.create_text(cx, y1 + ch * 0.48, text="CONFIRM REQUEST", fill=pal["lime"], font=(self.ui_font_family, 12, "bold"))
            c.create_text(cx, y1 + ch * 0.59, text=req_label, fill=fg, font=self.font_title)
            self._draw_hindi(c, cx, y1 + ch * 0.71, HINDI_ONLY_MAP.get(req_label, req_label), sub_fg)
            _draw_rounded_rect(c, cx - 72, y1 + ch * 0.79, cx + 72, y1 + ch * 0.89, radius=14, fill="", outline="#FFFFFF", width=1)
            c.create_text(cx, y1 + ch * 0.84, text="Hold to send", fill="#FFFFFF", font=self.font_small)
        else:
            c.create_text(cx, y1 + ch * 0.52, text="Cancel", fill=fg, font=self.font_title)
            self._draw_hindi(c, cx, y1 + ch * 0.65, HINDI_ONLY_MAP["Cancel"], sub_fg)

        # Keycap badge + progress strip
        _draw_rounded_rect(c, x2 - 38, y2 - 38, x2 - 14, y2 - 14, radius=6, fill=pal["bg"], outline=pal["card_border"], width=1)
        c.create_text(x2 - 26, y2 - 26, text=str(key_num), fill=pal["muted"], font=self.font_small)
        bar_y = y2 - 18
        track_col = "#1D4D42" if is_confirm else "#D6D1CD"
        c.create_line(x1 + 28, bar_y, x2 - 52, bar_y, fill=track_col, width=6, capstyle=tk.ROUND)
        prog_line = c.create_line(0, 0, 0, 0, fill=pal["lime"], width=6, capstyle=tk.ROUND, state="hidden")
        ring_bg = c.create_oval(x2 - 56, y1 + 12, x2 - 16, y1 + 52, outline="#145E58", fill=fill, width=2, state="hidden")
        ring_arc = c.create_arc(x2 - 54, y1 + 14, x2 - 18, y1 + 50, start=90, extent=0, style=tk.ARC, outline=pal["lime"], width=5, state="hidden")
        self._cards[role] = (shape, (), prog_line, (x1 + 28, bar_y, x2 - 52), fill, border, fg, border, (ring_bg, ring_arc))
        self._card_bounds_norm.append(StickyTargetRect(role, x1 / w, y1 / h, x2 / w, y2 / h))

    def _build_card(
        self, c: tk.Canvas, label: str, box: Tuple[float, float, float, float], w: int, h: int, *, key_num: int = 1,
    ) -> None:
        pal = self._palette()
        x1, y1, x2, y2 = box
        cw = x2 - x1
        ch = y2 - y1
        cx = (x1 + x2) / 2
        is_urgent = label in ("Pain", "Help")
        fill = pal["card"]
        border = pal["danger"] if is_urgent else pal["card_border"]
        accent = pal["lime"] if not is_urgent else pal["danger"]
        shape = _draw_rounded_rect(c, x1, y1, x2, y2, radius=18, fill=fill, outline=border, width=2 if is_urgent else 1)

        # Photographic image pane in top ~66% of card
        img_pad = 6
        img_h = max(48, round(ch * 0.64))
        img_w = max(80, round(cw - 2 * img_pad))
        photo = self._get_card_photo(label, img_w, img_h, pal["card"])
        if photo is not None:
            c.create_image(cx, y1 + img_pad + img_h / 2, image=photo)
        else:
            c.create_rectangle(x1 + img_pad, y1 + img_pad, x2 - img_pad, y1 + img_pad + img_h, fill=pal["photo_bg"], outline="")
            _draw_vector_icon(c, label, cx, y1 + img_pad + img_h / 2, min(24, img_h * 0.25), pal["accent"])

        if is_urgent:
            _draw_rounded_rect(c, x1 + 14, y1 + 12, x1 + 92, y1 + 36, radius=6, fill=pal["urgent_bg"], outline="", width=0)
            c.create_text(x1 + 53, y1 + 24, text="● Priority", fill=pal["urgent_fg"], font=(self.ui_font_family, 11, "bold"))

        # English & Hindi labels cleanly placed in lower white band
        label_top = y1 + img_pad + img_h + 6
        label_h = max(40, y2 - label_top)
        lang = self.app.settings.language
        if lang != "hi":
            c.create_text(x1 + 20, label_top + label_h * 0.36, anchor="w", text=label, fill=pal["text"], font=self.font_card)
        if lang != "en" and not getattr(self.app.settings, "simple_mode", False):
            hy = label_top + label_h * (0.42 if lang == "hi" else 0.72)
            # Draw left-aligned Hindi cleanly
            if self._hindi_face is not None:
                key_h = (HINDI_ONLY_MAP[label], pal["hindi"])
                if key_h not in self._hindi_bitmaps:
                    left, top, right, bottom = self._hindi_face.getbbox(key_h[0], language="hi")
                    bitmap = Image.new("RGBA", (right - left + 4, bottom - top + 4))
                    ImageDraw.Draw(bitmap).text((2 - left, 2 - top), key_h[0], fill=pal["hindi"], font=self._hindi_face, language="hi")
                    self._hindi_bitmaps[key_h] = ImageTk.PhotoImage(bitmap, master=self.root)
                c.create_image(x1 + 20, hy, anchor="w", image=self._hindi_bitmaps[key_h])
            else:
                c.create_text(x1 + 20, hy, anchor="w", text=HINDI_ONLY_MAP[label], fill=pal["hindi"], font=self.font_hindi)

        # Subtle keyboard shortcut badge on bottom right
        _draw_rounded_rect(c, x2 - 38, y1 + label_top - y1 + label_h * 0.32, x2 - 14, y1 + label_top - y1 + label_h * 0.72, radius=5, fill=pal["bg"], outline=pal["card_border"], width=1)
        c.create_text(x2 - 26, label_top + label_h * 0.52, text=str(key_num), fill=pal["muted"], font=self.font_small)

        # Top-right circular dwell badge + bottom bar
        ring_bg = c.create_oval(x2 - 56, y1 + 12, x2 - 16, y1 + 52, outline="#145E58", fill=pal["surface"], width=2, state="hidden")
        ring_arc = c.create_arc(x2 - 54, y1 + 14, x2 - 18, y1 + 50, start=90, extent=0, style=tk.ARC, outline=pal["lime"], width=5, state="hidden")
        bar = (x1 + 20, y2 - 8, x2 - 50)
        prog_line = c.create_line(0, 0, 0, 0, fill=pal["accent"], width=5, capstyle=tk.ROUND, state="hidden")

        self._cards[label] = (shape, (), prog_line, bar, fill, border, pal["muted"], pal["accent"], (ring_bg, ring_arc))
        self._card_bounds_norm.append(StickyTargetRect(label, x1 / w, y1 / h, x2 / w, y2 / h))

    def _update_ask_items(self, c: tk.Canvas, w: int, h: int, calibration: Any) -> None:
        gs = self._latest_gaze_state
        pal = self._palette()
        if calibration:
            title, hint, meta, halo, ring, center = self._cal_items
            status = (calibration.mode, calibration.stage, calibration.target_index, calibration.target_xy,
                      calibration.total_targets, calibration.status_text, calibration.samples_collected,
                      calibration.samples_needed, calibration.sampling, calibration.face_detected,
                      calibration.lighting_note, calibration.rejection_reason)
            if status != self._cal_signature:
                self._cal_signature = status
                x, y = calibration.target_xy[0] * w, calibration.target_xy[1] * h
                frac = min(1.0, calibration.samples_collected / max(1, calibration.samples_needed))
                c.itemconfigure(title, text=f"Eye Calibration ({calibration.mode.replace('_', ' ')}) · {calibration.stage} {calibration.target_index + 1}/{calibration.total_targets}")
                c.itemconfigure(hint, text=f"{calibration.status_text}  ·  {calibration.samples_collected}/{calibration.samples_needed} samples")
                face_s = "Face visible" if calibration.face_detected else "Look at camera"
                light_s = f" · {calibration.lighting_note}" if calibration.lighting_note else ""
                rej_s = f" · Skip: {calibration.rejection_reason}" if calibration.rejection_reason else ""
                c.itemconfigure(meta, text=f"{face_s}{light_s}{rej_s}  ·  Keep head steady  ·  Esc to cancel")
                if self._cal_progress_bar is not None:
                    bar_fill, bx1, by, bx2, _ = self._cal_progress_bar
                    c.coords(bar_fill, bx1, by, bx1 + max(4, (bx2 - bx1) * frac), by)
                outer_r = 34 - 12 * frac
                c.coords(halo, x - 38, y - 38, x + 38, y + 38)
                c.coords(ring, x - outer_r, y - outer_r, x + outer_r, y + outer_r)
                c.itemconfigure(ring, outline=pal["lime"] if calibration.sampling else pal["warn"])
                c.coords(center, x - 7, y - 7, x + 7, y + 7)
                c.itemconfigure(center, fill=pal["lime"] if calibration.sampling else pal["accent"])
                for item_top in (halo, ring, center):
                    c.tag_raise(item_top)
            return
        eff_lay = self._gaze_layout()
        gaze_enabled = bool(eff_lay) and not self._previewing()
        guided_active = gaze_enabled and eff_lay == "guided4" and not self.confirmation_target and len(self._cards) == 4
        card_keys = list(self._cards.keys())
        hovered_row: Optional[int] = None
        focused: Optional[str] = None
        if guided_active:
            if self._guided_stage == 1:
                if gs.active_target == "__ROW_TOP__":
                    hovered_row = 0
                elif gs.active_target == "__ROW_BOTTOM__":
                    hovered_row = 1
            elif self._guided_stage == 2 and self._guided_row in (0, 1):
                row_cards = card_keys[self._guided_row * 2 : self._guided_row * 2 + 2]
                if gs.active_target in row_cards:
                    focused = str(gs.active_target)
                elif self._keyboard_card in row_cards:
                    focused = self._keyboard_card
        else:
            focused = (gs.active_target if gaze_enabled else None) or self._keyboard_card

        focus_sig = (focused or "", guided_active, self._guided_stage, self._guided_row)
        if self._card_focus != focus_sig:
            self._card_focus = focus_sig
            for idx_c, (label, (shape, _icons, _progress, _bar, fill, border, _icon, accent, _rings)) in enumerate(self._cards.items()):
                in_dim_row = guided_active and self._guided_stage == 2 and self._guided_row in (0, 1) and (idx_c // 2) != self._guided_row
                active = (focused == label)
                card_fill = pal["bg"] if in_dim_row else (pal["card_active"] if active and not self.confirmation_target else fill)
                c.itemconfigure(
                    shape,
                    fill=card_fill,
                    outline=accent if active else border,
                    width=3 if active else (2 if label in ("Pain", "Help") else 1),
                )

        # Stage 1 Guided 4-Card: ONE unified row outline + ONE shared row dwell indicator (never two card indicators)
        row_prog = round(gs.dwell_progress, 2) if (guided_active and self._guided_stage == 1 and hovered_row is not None) else 0.0
        row_sig = (hovered_row, row_prog)
        if self._guided_row_ui is not None and row_sig != self._guided_row_sig:
            self._guided_row_sig = row_sig
            (row_outline, badge_bg, badge_txt, bar_bg, bar_fill, ring_bg, ring_arc,
             rw, row_h, gap, bx1, bx2, rh) = self._guided_row_ui
            if hovered_row is None:
                for item_id in (row_outline, badge_bg, badge_txt, bar_bg, bar_fill, ring_bg, ring_arc):
                    c.itemconfigure(item_id, state="hidden")
            else:
                ry1 = 2.0 + hovered_row * (row_h + gap)
                ry2 = ry1 + row_h
                pts = _rounded_rect_points(2.0, ry1, rw - 2.0, ry2, 20.0)
                c.coords(row_outline, *pts)
                c.coords(badge_bg, *_rounded_rect_points(rw / 2 - 125, ry1 + 6, rw / 2 + 125, ry1 + 32, 10.0))
                c.coords(badge_txt, rw / 2, ry1 + 19)
                c.itemconfigure(badge_txt, text="TOP ROW · STEP 1/2" if hovered_row == 0 else "BOTTOM ROW · STEP 1/2")
                bar_y = ry2 - 12.0
                c.coords(bar_bg, bx1, bar_y, bx2, bar_y)
                c.coords(bar_fill, bx1, bar_y, bx1 + max(4.0, (bx2 - bx1) * row_prog), bar_y)
                cx_r, cy_r = rw - 38.0, ry1 + 32.0
                c.coords(ring_bg, cx_r - 20, cy_r - 20, cx_r + 20, cy_r + 20)
                c.coords(ring_arc, cx_r - 18, cy_r - 18, cx_r + 18, cy_r + 18)
                c.itemconfigure(ring_arc, extent=-359.0 * min(1.0, row_prog))
                for item_id in (row_outline, badge_bg, badge_txt):
                    c.itemconfigure(item_id, state="normal")
                    c.tag_raise(item_id)
                prog_state = "normal" if row_prog > 0 else "hidden"
                for item_id in (bar_bg, bar_fill, ring_bg, ring_arc):
                    c.itemconfigure(item_id, state=prog_state)
                    if row_prog > 0:
                        c.tag_raise(item_id)

        ind_target = focused if (gaze_enabled and not (guided_active and self._guided_stage == 1) and gs.active_target == focused) else None
        ind_amt = round(gs.dwell_progress, 2) if ind_target else 0.0
        prog_sig = (ind_target or "", ind_amt)
        if self._card_progress != prog_sig:
            self._card_progress = prog_sig
            for label, (_shape, _icons, progress, (x1, y, x2), _fill, _border, _icon, _accent, (ring_bg, ring_arc)) in self._cards.items():
                amount = ind_amt if label == ind_target else 0.0
                state = "normal" if amount > 0 else "hidden"
                c.itemconfigure(progress, state=state)
                c.itemconfigure(ring_bg, state=state)
                c.itemconfigure(ring_arc, state=state)
                if amount > 0:
                    c.coords(progress, x1, y, x1 + (x2 - x1) * amount, y)
                    c.itemconfigure(ring_arc, extent=-359.0 * min(1.0, amount))
        if self._countdown is not None:
            seconds = max(0, math.ceil(self.app.settings.confirmation_timeout_s - (time.monotonic() - self.confirmation_started_s)))
            value = f"Confirmation expires automatically in {seconds}s."
            if c.itemcget(self._countdown, "text") != value:
                c.itemconfigure(self._countdown, text=value)

        val4_mode = bool(self.gaze_controller and self.gaze_controller.val4.active)
        now_m = time.monotonic()
        xy = (gs.unconstrained_filtered_xy or gs.filtered_xy) if self.diagnostic_2d_mode else (gs.visual_xy or gs.filtered_xy)
        show_live_cursor = (
            (not self._previewing() or self.diagnostic_2d_mode or val4_mode)
            and not self.rest_eyes_paused
            and not self.app.settings.minimal_cursor
            and (bool(self._cards) or val4_mode)
            and gs.tracking_state == "ACTIVE"
            and xy is not None
        )
        if show_live_cursor and xy is not None:
            if self._cursor_render_xy is None:
                self._cursor_render_xy = xy
            else:
                dx = xy[0] - self._cursor_render_xy[0]
                dy = xy[1] - self._cursor_render_xy[1]
                alpha = 1.0 if math.hypot(dx, dy) > 0.18 else 0.62
                self._cursor_render_xy = (
                    self._cursor_render_xy[0] + alpha * dx,
                    self._cursor_render_xy[1] + alpha * dy,
                )
            render_xy = self._cursor_render_xy
        else:
            self._cursor_render_xy = None
            render_xy = None

        dwell_pct = round(gs.dwell_progress, 2) if (val4_mode or (gaze_enabled and gs.active_target)) else 0.0
        pulsing = now_m < self._selection_pulse_until
        cur_sig = (
            (round(render_xy[0], 4), round(render_xy[1], 4)) if render_xy else None,
            dwell_pct,
            gaze_enabled,
            pulsing,
        ) if show_live_cursor else None
        if cur_sig != self._cursor_xy:
            self._cursor_xy = cur_sig
            ring_out, ring_fill_arc, center_dot = self._cursor
            if cur_sig and render_xy:
                gx, gy = render_xy[0] * w, render_xy[1] * h
                r_out = 24 if pulsing else (20 if dwell_pct > 0 else (18 if gaze_enabled else 14))
                c.coords(ring_out, gx - r_out, gy - r_out, gx + r_out, gy + r_out)
                c.itemconfigure(
                    ring_out,
                    outline=(pal["lime"] if pulsing else ("#145E58" if gaze_enabled else "#38BDF8")),
                    width=3 if gaze_enabled else 2,
                    state="normal",
                )
                c.coords(ring_fill_arc, gx - 16, gy - 16, gx + 16, gy + 16)
                c.itemconfigure(
                    ring_fill_arc,
                    extent=-359.0 * dwell_pct if dwell_pct > 0 else 0,
                    state="normal" if dwell_pct > 0 else "hidden",
                )
                r_dot = 6 if pulsing else (4 if gaze_enabled else 3)
                c.coords(center_dot, gx - r_dot, gy - r_dot, gx + r_dot, gy + r_dot)
                c.itemconfigure(center_dot, fill=pal["lime"] if pulsing else pal["accent"], state="normal")
            else:
                for item in self._cursor:
                    c.itemconfigure(item, state="hidden")

        if self._diagnostics_enabled and self._diag_items:
            _bg, diag_txt = self._diag_items
            lat = self.app.latency_profiler.summary()
            age_ms = lat.get("frame_age_ms", {}).get("median_ms", 0.0)
            cal_sum = self.gaze_controller.cal_state.last_summary if self.gaze_controller else "None"
            cal_s = f"({gs.calibrated_xy[0]:.2f},{gs.calibrated_xy[1]:.2f})" if gs.calibrated_xy else "--"
            f2d_s = f"({gs.unconstrained_filtered_xy[0]:.2f},{gs.unconstrained_filtered_xy[1]:.2f})" if gs.unconstrained_filtered_xy else "--"
            int_s = f"({gs.filtered_xy[0]:.2f},{gs.filtered_xy[1]:.2f})" if gs.filtered_xy else "--"
            fail_s = gs.failure_reason or (self.gaze_controller.last_failure_reason if self.gaze_controller else "") or "none"
            diag_lines = (
                f"FPS {self.app.telemetry.fps:.1f}  |  Gaze {gs.gaze_latency_ms:.1f}ms  |  Age {age_ms:.1f}ms",
                f"State: {gs.tracking_state}  |  Face: {gs.face_detected}  |  Conf: {gs.confidence:.2f}",
                f"Profile: {cal_sum[:32]}",
                f"Mode: {self._interaction_mode()}  |  Filter: {self.app.settings.filter_profile}",
                f"Cal2D: {cal_s}  |  Filt2D: {f2d_s}  |  Interact: {int_s}",
                f"Focus: {gs.active_target or '-'} ({dwell_pct * 100:.0f}%)  |  Last skip/fail: {fail_s}",
            )
            diag_sig = "\n".join(diag_lines)
            if diag_sig != self._diag_signature:
                self._diag_signature = diag_sig
                c.itemconfigure(diag_txt, text=diag_sig)

    def compute_card_rects(self) -> List[StickyTargetRect]:
        """Return the actual rendered Canvas bounds."""
        if self._ask_canvas is not None:
            self.root.update_idletasks()
            self._redraw_ask_canvas()
        return list(self._card_bounds_norm)

    def _step_page(self, delta: int) -> None:
        now = time.monotonic()
        if now - self._last_nav_advance_s < 0.25:
            return
        self._last_nav_advance_s = now
        total = len(ASK_SIX_PAGES) if self._cards_per_page() == 4 else len(ASK_HORIZONTAL_ITEMS)
        self.ask_page = (self.ask_page + delta) % total
        self._keyboard_card = None
        self._reset_guided_stage()
        self.app.ask_feedback = ""
        self._reset_ask_dwell()
        self._redraw_ask_canvas()

    def _reset_ask_dwell(self) -> None:
        self.app.sticky_focus.reset()
        if self.gaze_controller is not None:
            self.gaze_controller.reset_dwell()

    def _toggle_rest_eyes(self) -> None:
        self.rest_eyes_paused = not self.rest_eyes_paused
        self._reset_guided_stage()
        self.cancel_confirmation(reason="eyes_resting")
        self.render_current_section()
        self._ask_canvas.focus_set()

    def begin_confirmation(self, label: str, *, source: str = "ui_click") -> None:
        if source == "gaze" and (self.diagnostic_2d_mode or self._previewing() or not self._gaze_layout()):
            return
        self._reset_guided_stage()
        if label in ("Next", "Previous"):
            if source == "gaze":
                self._selection_pulse_until = time.monotonic() + 0.30
                self._require_release(label)
            self._step_page(1 if label == "Next" else -1)
            return
        if label == "Rest Eyes":
            self._toggle_rest_eyes()
            return
        if label == "Repeat":
            if not self._previewing():
                self.app.dispatch_ask_card(label, source=source)
            if source == "gaze":
                self._require_release(label)
            self._reset_ask_dwell()
            return
        if label == "Cancel":
            self.cancel_confirmation(reason="user_cancel")
            return
        if label not in CONFIRMATION_QUESTIONS:
            self.app.ask_feedback = "This option is unavailable. Choose another request."
            return
        if self.confirmation_target is not None or self._pending_dispatch is not None:
            return
        self.app.ask_feedback = ""
        if source == "gaze":
            self._selection_pulse_until = time.monotonic() + 0.30
            self._require_release(label, horizontal=True)
        self.confirmation_target = label
        self._confirmation_source = source
        self.confirmation_started_s = time.monotonic()
        self._keyboard_card = None
        self.app.sticky_focus.reset()
        if self.gaze_controller is not None:
            self.gaze_controller.arm_confirmation_release(label)
        self.app.patient_ui.pending_confirm_label = label
        self.app.patient_ui.dwell_elapsed_s = 0.0
        self.app.record_interaction_state(now_s=self.confirmation_started_s)
        self._redraw_ask_canvas()

    def confirm_pending(self, *, source: str = "ui_click") -> bool:
        label = self.confirmation_target
        if label is None:
            return False
        if time.monotonic() - self.confirmation_started_s >= self.app.settings.confirmation_timeout_s:
            self.cancel_confirmation(reason="timeout")
            return False
        if source == "gaze" and not self._gaze_layout():
            self.cancel_confirmation(reason="calibration_required")
            return False
        self.confirmation_target = None
        self.app.patient_ui.pending_confirm_label = None
        self._keyboard_card = None
        if source == "gaze":
            self._selection_pulse_until = time.monotonic() + 0.35
        self._require_release("Confirm" if source == "gaze" else "", horizontal=True)
        self._reset_ask_dwell()
        self._redraw_ask_canvas()
        if self._previewing():
            ok = source != "gaze"
            self.app.ask_feedback = "SIMULATED confirmation · No request sent."
            self.app.record_interaction_state(completed=ok)
            return ok
        if self._dispatch_executor is not None:
            job = self._dispatch_executor.submit(self.app.dispatch_ask_card, label, source=source)
            self._pending_dispatch = (label, job)
            return True
        return self._finish_dispatch(label, self.app.dispatch_ask_card(label, source=source))

    def _finish_dispatch(self, label: str, ok: bool) -> bool:
        if ok:
            self.app.sticky_focus.mark_confirmed(label)
        self.app.record_interaction_state(completed=ok, rejection_reason=None if ok else "dispatch_failed")
        return ok

    def cancel_confirmation(self, *, reason: str = "manual_cancel") -> None:
        if self.confirmation_target is not None:
            self.confirmation_failure_reasons.append(reason)
        self.confirmation_target = None
        self._keyboard_card = None
        self.app.patient_ui.pending_confirm_label = None
        self._require_release("Cancel" if reason == "gaze_cancel" else "", horizontal=True)
        self._reset_ask_dwell()
        self.app.record_interaction_state(rejection_reason=reason)
        self._redraw_ask_canvas()

    def _label(self, parent: tk.Misc, text: str, font: Any, *, tone: str = "text", background: str = "card") -> tk.Label:
        pal = self._palette()
        return tk.Label(parent, text=text, font=font, fg=pal[tone], bg=pal[background], anchor="w", justify="left")

    def _button(self, parent: tk.Misc, text: str, command: Callable[[], None], *,
                width: int = 126, height: int = 38, tone: str = "text", selected: bool = False, background: str = "bg") -> tk.Canvas:
        pal = self._palette()
        c = tk.Canvas(parent, width=width, height=height, bg=pal[background], highlightthickness=0,
                      takefocus=True, cursor="hand2")
        border = pal["danger"] if tone == "danger" else (pal["accent"] if selected else pal["card_border"])
        fill = pal["danger"] if tone == "danger" else (pal["accent"] if selected else pal["surface"])
        fg = "#FFFFFF" if (tone == "danger" or (selected and self.theme_name == "light")) else (
            "#0E1521" if (selected and self.theme_name == "high_contrast") else pal[tone]
        )
        shape = _draw_rounded_rect(c, 1, 1, width - 1, height - 1, radius=9, fill=fill, outline=border, width=1)
        c.create_text(width / 2, height / 2, text=text, font=self.font_small, fill=fg, tags=("caption",))
        for key in ("<Button-1>", "<Return>", "<space>"):
            c.bind(key, lambda _e: (command(), "break")[1])
        c.bind("<Enter>", lambda _e: c.itemconfigure(shape, outline=pal["accent"], width=2))
        c.bind("<Leave>", lambda _e: c.itemconfigure(shape, outline=border, width=1))
        c.bind("<FocusIn>", lambda _e: c.itemconfigure(shape, outline=pal["accent_bright"], width=2))
        c.bind("<FocusOut>", lambda _e: c.itemconfigure(shape, outline=border, width=1))
        return c

    def _panel(self, parent: tk.Misc, *, padding: int = 14) -> tk.Frame:
        pal = self._palette()
        return tk.Frame(parent, bg=pal["card"], padx=padding, pady=padding,
                        highlightthickness=1, highlightbackground=pal["card_border"])

    def _section_heading(self, title: str, description: str) -> None:
        self._label(self.body, title, self.font_section, background="bg").pack(anchor="w", pady=(4, 2))
        self._label(self.body, description, self.font_small, tone="muted", background="bg").pack(anchor="w", pady=(0, 8))

    def _render_drive_view(self) -> None:
        pal = self._palette()
        sim = self.app.simulator.snapshot()
        strip = tk.Frame(self.body, bg=pal["bg"])
        strip.pack(fill="x", pady=(2, 8))
        self._drive_arm_pill = tk.Label(strip, font=self.font_small, padx=10, pady=4,
                                        bg=pal["status_bg"], fg=pal["status_fg"])
        self._drive_arm_pill.pack(side="left", padx=(0, 8))
        tk.Label(strip, text="● Physical motor: STOP", font=self.font_small, padx=10, pady=4,
                 bg=pal["card"], fg=pal["muted"], highlightthickness=1, highlightbackground=pal["card_border"]).pack(side="left", padx=(0, 8))
        self._drive_collision_pill = tk.Label(strip, font=self.font_small, padx=10, pady=4,
                                              bg=pal["status_bg"], fg=pal["status_fg"])
        self._drive_collision_pill.pack(side="left")

        top = tk.Frame(self.body, bg=pal["bg"])
        top.pack(fill="both", expand=True)
        top.columnconfigure(0, weight=5, uniform="drive")
        top.columnconfigure(1, weight=3, uniform="drive")
        top.rowconfigure(0, weight=1)

        # Left Panel: Simulated arena with room obstacles, wheelchair trail & legend
        arena_card = self._panel(top, padding=14)
        arena_card.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        arena_hdr = tk.Frame(arena_card, bg=pal["card"])
        arena_hdr.pack(fill="x")
        self._label(arena_hdr, "Simulated arena", self.font_section).pack(side="left")
        self._drive_cmd_hdr = self._label(arena_hdr, "Accepted STOP · intent NONE", self.font_small, tone="muted")
        self._drive_cmd_hdr.pack(side="right")
        self._label(arena_card, "room course · single-hand & keyboard (SIMULATED)", self.font_small, tone="muted").pack(anchor="w", pady=(0, 6))

        self._drive_sim_canvas = tk.Canvas(arena_card, bg="#FAFBF7" if self.theme_name == "light" else "#101720",
                                           width=1, height=1, highlightthickness=1, highlightbackground=pal["card_border"])
        self._drive_sim_canvas.pack(fill="both", expand=True)
        self._drive_sim_canvas.bind("<Configure>", lambda _e: self._draw_drive_sim_canvas())

        self._label(
            arena_card,
            "GESTURES:   Open Palm → STOP   |   Closed Fist → E-STOP   |   ↑ Forward   ↓ Back   ← Left   → Right   |   [K] Arm   [R] Reset",
            self.font_small, tone="muted",
        ).pack(anchor="w", pady=(8, 0))

        # Right Panel: Speed/Distance metrics, webcam hand skeleton, Arm/Disarm, E-STOP, Reset
        right_col = tk.Frame(top, bg=pal["bg"])
        right_col.grid(row=0, column=1, sticky="nsew")

        metrics_card = self._panel(right_col, padding=12)
        metrics_card.pack(fill="x", pady=(0, 10))
        mrow = tk.Frame(metrics_card, bg=pal["card"])
        mrow.pack(fill="x")
        mrow.columnconfigure(0, weight=1)
        mrow.columnconfigure(1, weight=1)
        self._label(mrow, "Speed (sim)", self.font_small, tone="muted").grid(row=0, column=0, sticky="w")
        self._label(mrow, "Distance (sim)", self.font_small, tone="muted").grid(row=0, column=1, sticky="w")
        self._drive_speed_lbl = self._label(mrow, f"{sim.linear_speed_mps:.2f} m/s", self.font_section)
        self._drive_speed_lbl.grid(row=1, column=0, sticky="w")
        self._drive_dist_lbl = self._label(mrow, f"{sim.distance_traveled_m:.1f} m", self.font_section)
        self._drive_dist_lbl.grid(row=1, column=1, sticky="w")

        cam_card = self._panel(right_col, padding=12)
        cam_card.pack(fill="both", expand=True, pady=(0, 10))
        self._drive_preview_label = tk.Canvas(cam_card, bg="#0E1521", highlightthickness=0, width=1, height=140)
        self._drive_preview_label.pack(fill="both", expand=True, pady=(0, 6))
        self._drive_preview_label.bind("<Configure>", lambda _e: self._update_drive_view())
        self._drive_image = self._drive_preview_label.create_image(0, 0)
        self._drive_placeholder = self._drive_preview_label.create_text(0, 0, fill=pal["muted"], font=self.font_small)
        self._drive_details = self._label(cam_card, "No hand detected", self.font_small)
        self._drive_details.pack(fill="x")
        self._drive_metrics = self._label(cam_card, "", self.font_small, tone="muted")
        self._drive_metrics.pack(fill="x")
        self._displayed_frame = None
        self._preview_size = (0, 0)

        ctrl_card = self._panel(right_col, padding=10)
        ctrl_card.pack(fill="x")
        self._drive_arm_button = self._button(
            ctrl_card, "Disarm simulator [K]" if self._drive_armed else "Arm simulator [K]",
            self._toggle_drive_arm, width=280, background="card", selected=self._drive_armed,
        )
        self._drive_arm_button.pack(fill="x", pady=(0, 6))
        self._button(
            ctrl_card, "EMERGENCY STOP  ·  Latching", self._stop_drive,
            width=280, tone="danger", background="card",
        ).pack(fill="x", pady=(0, 6))
        self._button(
            ctrl_card, "Reset to disarmed [R]", self._reset_drive,
            width=280, background="card",
        ).pack(fill="x", pady=(0, 6))
        hw_t = self.app.hardware_bridge.telemetry
        hw_row = tk.Frame(ctrl_card, bg=self._palette()["card"])
        hw_row.pack(fill="x", pady=(0, 4))
        for col_idx in range(3):
            hw_row.grid_columnconfigure(col_idx, weight=1)
        self._button(
            hw_row, "Physical" if hw_t.mode == "PHYSICAL" else "Simulation",
            self._toggle_hw_mode, width=88, height=28, background="card",
            selected=(hw_t.mode == "PHYSICAL"),
        ).grid(row=0, column=0, sticky="ew", padx=(0, 3))
        self._button(
            hw_row, "Disconnect" if hw_t.connected else "Connect",
            self._toggle_hw_connect, width=88, height=28, background="card",
            selected=hw_t.connected,
        ).grid(row=0, column=1, sticky="ew", padx=(0, 3))
        self._button(
            hw_row, f"PWM {self.app.hardware_bridge.config.speed_limit_pwm}",
            self._cycle_hw_speed, width=88, height=28, background="card",
        ).grid(row=0, column=2, sticky="ew")
        self._drive_hw_lbl = self._label(ctrl_card, "", (self.ui_font_family, 9), tone="muted")
        self._drive_hw_lbl.pack(anchor="w")
        self._last_sim_state = None
        self._update_drive_view()

    def _toggle_hw_mode(self) -> None:
        cur = self.app.hardware_bridge.mode
        self._drive_armed = False
        self.app.set_drive_armed(False)
        self.app.hardware_bridge.set_mode("PHYSICAL" if cur == "SIMULATION" else "SIMULATION")
        self.render_current_section()

    def _toggle_hw_connect(self) -> None:
        if self.app.hardware_bridge.telemetry.connected:
            self._drive_armed = False
            self.app.set_drive_armed(False)
            self.app.hardware_bridge.disconnect()
        else:
            if self.app.hardware_bridge.mode == "PHYSICAL":
                self.app.hardware_bridge.connect_async()
            else:
                self.app.hardware_bridge.connect()
        self.render_current_section()

    def _cycle_hw_speed(self) -> None:
        steps = (100, 140, 180, 220)
        cur = self.app.hardware_bridge.config.speed_limit_pwm
        nxt = steps[(steps.index(cur) + 1) % len(steps)] if cur in steps else 140
        self.app.hardware_bridge.set_speed_limit(nxt)
        self.render_current_section()

    def _toggle_drive_arm(self) -> None:
        if not self.app.estop_latched:
            self._drive_armed = self.app.set_drive_armed(not self._drive_armed)
            self.render_current_section()

    def _stop_drive(self) -> None:
        self._drive_armed = False
        self.app.trigger_emergency_stop("ui_estop")
        self.render_current_section()

    def _reset_drive(self) -> None:
        self._drive_armed = False
        self.app.reset_emergency_stop()
        self.render_current_section()

    def _virtual_movement(self) -> str:
        if self.app.estop_latched or not self._drive_armed or self._camera_status_text != "CAMERA ACTIVE":
            return "STOP"
        return self.app.drive_command.value

    def _draw_drive_sim_canvas(self) -> None:
        c = self._drive_sim_canvas
        if c is None or c.winfo_height() < 2:
            return
        w, h = c.winfo_width(), c.winfo_height()
        sim = self.app.simulator.snapshot()
        cmd = self._virtual_movement()
        signature = (cmd, self.app.estop_latched, self._drive_armed, sim.x_m, sim.y_m, sim.theta_rad, sim.collision_reason, w, h, self.theme_name)
        if signature == self._last_sim_state:
            return
        self._last_sim_state = signature
        c.delete("all")
        pal = self._palette()
        arena_w_m = self.app.simulator.config.arena_width_m
        arena_h_m = self.app.simulator.config.arena_height_m
        grid_col = "#E4E7DF" if self.theme_name == "light" else "#222E3C"
        for gx in range(1, int(arena_w_m)):
            px = (gx / arena_w_m) * w
            c.create_line(px, 0, px, h, fill=grid_col, width=1)
        for gy in range(1, int(arena_h_m) + 1):
            py = (gy / arena_h_m) * h
            c.create_line(0, py, w, py, fill=grid_col, width=1)

        # Draw labeled furniture obstacles
        for obs in self.app.simulator.obstacles:
            ox1, oy1 = (obs.x_min / arena_w_m) * w, (obs.y_min / arena_h_m) * h
            ox2, oy2 = (obs.x_max / arena_w_m) * w, (obs.y_max / arena_h_m) * h
            hit = sim.collision_reason == f"obstacle:{obs.label}"
            obs_fill = pal["urgent_bg"] if hit else ("#E5E8E1" if self.theme_name == "light" else "#263240")
            obs_out = pal["danger"] if hit else ("#C6CDC0" if self.theme_name == "light" else "#3E4C5E")
            _draw_rounded_rect(c, ox1, oy1, ox2, oy2, radius=8, fill=obs_fill, outline=obs_out, width=2 if hit else 1)
            c.create_text((ox1 + ox2) / 2, (oy1 + oy2) / 2, text=obs.label.upper(), fill=pal["danger"] if hit else pal["muted"], font=self.font_small)

        # Draw trajectory trail
        if len(sim.trajectory) >= 2:
            pts = []
            for tx, ty in sim.trajectory:
                pts.extend(((tx / arena_w_m) * w, (ty / arena_h_m) * h))
            c.create_line(*pts, fill=pal["accent"], width=3, smooth=True)

        # Draw virtual wheelchair icon at pose (x_m, y_m, theta_rad)
        wx = (sim.x_m / arena_w_m) * w
        wy = (sim.y_m / arena_h_m) * h
        rad = max(12.0, (self.app.simulator.config.wheelchair_radius_m / arena_w_m) * w)
        col = pal["danger"] if self.app.estop_latched else pal["accent"]
        _draw_rounded_rect(c, wx - rad, wy - rad, wx + rad, wy + rad, radius=8, fill=col, outline="#FFFFFF", width=2)
        hx = wx + math.cos(sim.theta_rad) * rad * 1.45
        hy = wy + math.sin(sim.theta_rad) * rad * 1.45
        c.create_line(wx, wy, hx, hy, fill=pal["lime"], width=3, arrow=tk.LAST)
        tag = "E-STOP" if self.app.estop_latched else (cmd if self._drive_armed else "STOP")
        c.create_text(wx, wy - rad - 10, text=tag, fill=col, font=(self.ui_font_family, 10, "bold"))

    def _update_drive_view(self) -> None:
        active = self._camera_status_text == "CAMERA ACTIVE"
        self.app.step_simulator(camera_active=active)
        sim = self.app.simulator.snapshot()
        frame, pred = self._drive_sample if active and self._drive_sample is not None else (None, None)
        if self.app.estop_latched and self._drive_armed:
            self._drive_armed = False
            self._drive_arm_button.itemconfigure("caption", text="Arm simulator [K]")
        pal = self._palette()
        intent = pred.command_intent if (pred and pred.hand_detected) else "NONE"
        cmd_str = self._virtual_movement()
        hw_t = self.app.hardware_bridge.telemetry
        if hasattr(self, "_drive_hw_lbl") and self._drive_hw_lbl.winfo_exists():
            dist_txt = f"{hw_t.obstacle_distance_cm:.0f}cm" if hw_t.obstacle_distance_cm is not None else "--"
            sim_tag = "SIMULATED" if hw_t.is_simulated else "PHYSICAL"
            hw_line = (
                f"[{sim_tag}] {hw_t.connection_state} · Ack:{hw_t.acknowledged_command} · "
                f"Dist:{dist_txt} ({hw_t.obstacle_status}) · RTT:{hw_t.latency_ms:.1f}ms · "
                f"HB:{hw_t.heartbeat_age_ms:.0f}ms · {hw_t.firmware_version}"
            )
            if self._drive_hw_lbl.cget("text") != hw_line:
                self._drive_hw_lbl.configure(text=hw_line)
        hdr_sig = (
            self.app.estop_latched, self._drive_armed, cmd_str, intent,
            sim.collision_prevented, sim.collision_reason,
            round(sim.linear_speed_mps, 2), round(sim.distance_traveled_m, 1), self.theme_name,
        )
        if hdr_sig != self._drive_hdr_sig:
            self._drive_hdr_sig = hdr_sig
            arm_txt = "● E-STOP LATCHED" if self.app.estop_latched else ("● ARMED" if self._drive_armed else "● DISARMED")
            self._drive_arm_pill.configure(text=arm_txt, bg=pal["urgent_bg"] if self.app.estop_latched else pal["status_bg"],
                                           fg=pal["danger"] if self.app.estop_latched else pal["status_fg"])
            col_txt = f"Collision guard: {sim.collision_reason}" if sim.collision_prevented else "Collision guard clear"
            self._drive_collision_pill.configure(text=col_txt, bg=pal["urgent_bg"] if sim.collision_prevented else pal["status_bg"],
                                                 fg=pal["danger"] if sim.collision_prevented else pal["status_fg"])
            self._drive_cmd_hdr.configure(text=f"Accepted {cmd_str}  ·  intent {intent}")
            self._drive_speed_lbl.configure(text=f"{sim.linear_speed_mps:.2f} m/s")
            self._drive_dist_lbl.configure(text=f"{sim.distance_traveled_m:.1f} m")
        self._draw_drive_sim_canvas()

        if not active or pred is None or not pred.hand_detected:
            gesture = "No hand detected"
        elif pred.rejected_reason == "multi_hand_ambiguity":
            gesture = "Use only one hand -> STOP"
        else:
            gesture = f"{pred.stable_label.replace('_', ' ').title()}  ·  {pred.handedness}  ·  {pred.confidence:.0%}"
        telemetry = self.app.telemetry
        for widget, value in (
            (self._drive_details, gesture),
            (self._drive_metrics, f"{telemetry.fps:.1f} FPS  ·  {telemetry.hand_latency_ms:.1f} ms inference"),
        ):
            if widget.cget("text") != value:
                widget.configure(text=value)
        c = self._drive_preview_label
        w, h = c.winfo_width(), c.winfo_height()
        if frame is self._displayed_frame and (w, h) == self._preview_size:
            return
        self._displayed_frame, self._preview_size = frame, (w, h)
        if frame is None or min(w, h) < 2:
            c.itemconfigure(self._drive_image, state="hidden")
            c.coords(self._drive_placeholder, w / 2, h / 2)
            c.itemconfigure(self._drive_placeholder, text="Webcam unavailable" if not active else "Waiting for camera frame", state="normal")
            return
        src_h, src_w = frame.shape[:2]
        scale = min(w / src_w, h / src_h)
        dims = (max(1, round(src_w * scale)), max(1, round(src_h * scale)))
        small_bgr = cv2.flip(cv2.resize(frame, dims, interpolation=cv2.INTER_NEAREST if scale < 1 else cv2.INTER_LINEAR), 1)
        vis = self._render_hand_skeleton_frame(small_bgr, pred, include_status=False, preflipped=True)
        rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
        self._preview_photo = ImageTk.PhotoImage(Image.fromarray(rgb), master=self.root)
        c.coords(self._drive_image, w / 2, h / 2)
        c.itemconfigure(self._drive_image, image=self._preview_photo, state="normal")
        c.itemconfigure(self._drive_placeholder, state="hidden")

    def _render_hand_skeleton_frame(self, frame_bgr: np.ndarray, pred: Optional[HandGesturePrediction], *, include_status: bool = True, preflipped: bool = False) -> np.ndarray:
        canvas = frame_bgr if preflipped else cv2.flip(frame_bgr, 1)
        h, w = canvas.shape[:2]
        if pred is not None:
            is_multi = pred.rejected_reason == "multi_hand_ambiguity"
            if not is_multi and pred.landmarks_norm is not None:
                pts_px = [(int(round((1.0 - float(x)) * w)), int(round(float(y) * h))) for x, y, _ in pred.landmarks_norm]
                for a, b in HAND_CONNECTIONS:
                    cv2.line(canvas, pts_px[a], pts_px[b], (0, 255, 160), 2)
                for j_idx, (px, py) in enumerate(pts_px):
                    r = 4 if j_idx in (4, 8, 12, 16, 20) else 2
                    cv2.circle(canvas, (px, py), r, (255, 255, 255) if r == 2 else (0, 255, 160), -1)
        if pred is not None and include_status:
            cv2.rectangle(canvas, (0, 0), (w, 58), (11, 25, 44), -1)
            status = "Use only one hand -> STOP" if is_multi else f"{pred.stable_label.upper()} -> {pred.command_intent} | Conf: {pred.confidence:.2f} | Hand: {pred.handedness}"
            cv2.putText(canvas, status, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (0, 120, 255) if is_multi else (248, 250, 252), 2 if is_multi else 1, cv2.LINE_AA)
            cv2.putText(canvas, f"FPS: {self.app.telemetry.fps:.1f} | Lat: {pred.landmark_ms + pred.infer_ms:.1f} ms", (12, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (20, 184, 166), 1, cv2.LINE_AA)
        return canvas

    def _copy_to_clipboard(self, value: str, feedback: str) -> None:
        if value:
            self.root.clipboard_clear()
            self.root.clipboard_append(value)
            self._care_message.configure(text=feedback)

    def _open_care(self) -> None:
        url = self.app.care_view.local_url
        if not url:
            self._care_message.configure(text="Care server is unavailable.")
            return
        opened, _ = open_url_in_brave_once(url)
        self._care_message.configure(text="Care opened in Brave." if opened else "Brave is unavailable. Copy the dashboard URL to open it.")

    def _render_care_view(self) -> None:
        pal = self._palette()
        care = self.app.care_view
        self._section_heading("Care", "Local caregiver dashboard · Live requests, LAN pairing & acknowledgement sync")
        connection = self._panel(self.body)
        connection.pack(fill="x")
        self._label(connection, "Local Dashboard URL", self.font_small, tone="muted").pack(anchor="w")
        self._label(connection, care.local_url or "Unavailable", self.font_section).pack(anchor="w", pady=(2, 4))
        lan_txt = f"LAN URL (same Wi-Fi): {care.lan_url}" if care.lan_url else "LAN access: Loopback-only (pass --enable-lan for Wi-Fi)"
        self._label(connection, lan_txt, self.font_small, tone="accent" if care.lan_url else "muted").pack(anchor="w")
        self._care_token_lbl = self._label(connection, f"Authentication token: {care.masked_token()}", self.font_small, tone="muted")
        self._care_token_lbl.pack(anchor="w", pady=(2, 4))
        self._care_status = self._label(connection, "", self.font_small, tone="muted")
        self._care_status.pack(anchor="w")
        row = tk.Frame(connection, bg=pal["card"])
        row.pack(fill="x", pady=(9, 0))
        self._button(row, "Open in Brave", self._open_care, width=124, selected=True, background="card").pack(side="left")
        self._button(row, "Copy Local URL", lambda: self._copy_to_clipboard(care.local_url, "Local dashboard URL copied."),
                     width=120, background="card").pack(side="left", padx=(8, 0))
        if care.lan_url:
            self._button(row, "Copy LAN URL", lambda: self._copy_to_clipboard(care.lan_url or "", "LAN URL copied."),
                         width=112, background="card").pack(side="left", padx=(8, 0))
        if care.access_token:
            self._button(row, "Hide token" if care.token_visible else "Reveal token",
                         lambda: (self.app.toggle_care_token_visibility(), self.render_current_section()),
                         width=110, background="card").pack(side="left", padx=(8, 0))
            self._button(row, "Copy token",
                         lambda: self._copy_to_clipboard(self.app.copy_care_token(), "Sign-in token copied."),
                         width=102, background="card").pack(side="left", padx=(8, 0))
        self._care_message = self._label(row, "", self.font_small, tone="muted")
        self._care_message.pack(side="left", padx=8)
        cv_st = self.app.carevision.status
        self._carevision_lbl = self._label(
            connection,
            f"CareVision IP Camera: {cv_st.active_indicator}" + (f" ({cv_st.masked_url})" if cv_st.masked_url else " (optional, disabled by default)"),
            self.font_small,
            tone="muted",
        )
        self._carevision_lbl.pack(anchor="w", pady=(6, 0))

        activity = self._panel(self.body)
        activity.pack(fill="both", expand=True, pady=(10, 0))
        self._label(activity, "Recent requests", self.font_sub).pack(anchor="w")
        self._care_rows = tk.Frame(activity, bg=pal["card"])
        self._care_rows.pack(fill="x", pady=(6, 0))
        self._care_signature = None
        self._update_care_view()

    def _update_care_view(self) -> None:
        connected = self.app.care_view.connected
        server = "Server running" if connected else "Server offline"
        heartbeat = self.app.store.connection_status()
        age_s = heartbeat.get("heartbeat_age_s")
        age_suffix = f" ({age_s:.1f}s)" if isinstance(age_s, (int, float)) else ""
        peer = {"heartbeat_ok": f"Device connected{age_suffix}", "awaiting_first_heartbeat": "Awaiting device heartbeat",
                "heartbeat_timeout": "Device heartbeat expired"}.get(heartbeat["reason"], heartbeat["status"])
        status = f"{server} · {peer}"
        if self.app.care_view.lan_url:
            status += " · LAN ready"
        if self._care_status.cget("text") != status:
            self._care_status.configure(text=status)
        if self._pending_dispatch is not None:
            return
        requests = self.app.get_care_history(limit=6)
        if requests == self._care_signature:
            return
        self._care_signature = requests
        for widget in self._care_rows.winfo_children():
            widget.destroy()
        if not requests:
            self._label(self._care_rows, "No requests in this session", self.font_small, tone="muted").pack(anchor="w")
            return
        for req in requests:
            row = tk.Frame(self._care_rows, bg=self._palette()["card"])
            row.pack(fill="x", pady=3)
            prio = " · HIGH PRIORITY" if req.get("priority") == "HIGH" else ""
            tag = " · SIMULATED" if "SIMULATED" in str(req.get("source", "")).upper() else ""
            ts = str(req.get("created_utc", ""))[:19].replace("T", " ")
            self._label(row, f"{req['request_type']}   ·   {req['status'].capitalize()}{prio}{tag}   ·   {ts}", self.font_small).pack(side="left")
            if req["status"] != "RESOLVED":
                def resolve_req(request_id: str = req["request_id"]) -> None:
                    self.app.resolve_care_request(request_id)
                    self._update_care_view()
                self._button(row, "Resolve", resolve_req, width=90, background="card").pack(side="right", padx=(6, 0))
            if req["status"] == "PENDING":
                def acknowledge(request_id: str = req["request_id"]) -> None:
                    self.app.acknowledge_care_request(request_id)
                    self._update_care_view()
                self._button(row, "Acknowledge", acknowledge, width=112, selected=True, background="card").pack(side="right")

    def _render_settings_view(self) -> None:
        pal = self._palette()
        self._section_heading("Settings", "Everything here already exists in ARGUS Assist. Changes apply immediately.")
        grid = tk.Frame(self.body, bg=pal["bg"])
        grid.pack(fill="both", expand=True)
        for c_i in range(3):
            grid.columnconfigure(c_i, weight=1, uniform="settings_grid")
        for r_i in range(4):
            grid.rowconfigure(r_i, weight=1, uniform="settings_rows")

        def card(r: int, c: int, kicker: str, title: str) -> tk.Frame:
            p = self._panel(grid, padding=8)
            p.grid(row=r, column=c, sticky="nsew", padx=5, pady=3)
            self._label(p, kicker.upper(), (self.ui_font_family, 9, "bold"), tone="muted").pack(anchor="w")
            self._label(p, title, self.font_sub).pack(anchor="w", pady=(0, 4))
            return p

        def opt_row(parent: tk.Frame, items: Tuple[Tuple[str, Callable[[], None], bool], ...]) -> None:
            row = tk.Frame(parent, bg=pal["card"])
            row.pack(fill="x", pady=(1, 0))
            for idx, (lbl, cmd, sel) in enumerate(items):
                row.columnconfigure(idx, weight=1)
                btn = self._button(row, lbl, cmd, width=96, height=32, selected=sel, background="card")
                btn.grid(row=0, column=idx, sticky="ew", padx=(0 if idx == 0 else 4, 0))

        # Row 0: Theme | Language | Text size
        p00 = card(0, 0, "Appearance", "Theme")
        opt_row(p00, (
            ("Light", lambda: self._set_theme("light"), self.theme_name == "light"),
            ("Dark", lambda: self._set_theme("dark"), self.theme_name in ("dark", "navy_teal")),
            ("High contrast", lambda: self._set_theme("high_contrast"), self.theme_name == "high_contrast"),
        ))

        p01 = card(0, 1, "Language", "Language")
        opt_row(p01, (
            ("EN + HI", lambda: self._set_language("en_hi"), self.app.settings.language == "en_hi"),
            ("English", lambda: self._set_language("en"), self.app.settings.language == "en"),
            ("हिन्दी", lambda: self._set_language("hi"), self.app.settings.language == "hi"),
        ))

        p02 = card(0, 2, "Type", "Text size")
        opt_row(p02, (
            ("100%", lambda: self._set_text_scale(100), self.app.settings.text_scale_pct == 100),
            ("115%", lambda: self._set_text_scale(115), self.app.settings.text_scale_pct == 115),
            ("130%", lambda: self._set_text_scale(130), self.app.settings.text_scale_pct == 130),
        ))

        # Row 1: Hold to select | Card layout | Auto page scan
        p10 = card(1, 0, "Selection", "Hold to select")
        opt_row(p10, (
            ("1.0s Fast", lambda: self._set_dwell(1.0), abs(self.app.settings.dwell_seconds - 1.0) < 0.05),
            ("1.5s Bal", lambda: self._set_dwell(1.5), abs(self.app.settings.dwell_seconds - 1.5) < 0.05),
            ("2.5s Stbl", lambda: self._set_dwell(2.5), abs(self.app.settings.dwell_seconds - 2.5) < 0.05),
        ))

        p11 = card(1, 1, "Board", "Card layout")
        req_lay = self.app.settings.requested_layout
        eff_lay, eff_kind, eff_reason = self.app.effective_ask_layout()
        opt_row(p11, (
            ("Direct 4-Card", lambda: self._set_card_layout("reach3"), req_lay in ("reach3", "focus4")),
            ("Guided 4-Card", lambda: self._set_card_layout("guided4"), req_lay == "guided4"),
            ("Horiz 2-Card", lambda: self._set_card_layout("reach_horizontal"), req_lay in ("reach_horizontal", "horizontal2")),
        ))
        self._settings_layout_info = self._label(p11, "", self.font_small, tone="muted")
        self._settings_layout_info.configure(font=(self.ui_font_family, 10))
        self._settings_layout_info.pack(anchor="w", pady=(3, 0))
        if eff_kind not in ("LIVE_FOUR_CARD",):
            self._button(p11, "Recalibrate 4-Card [4]", lambda: self.start_calibration("four_target"),
                         width=170, height=26, background="card").pack(anchor="w", pady=(2, 0))

        p12 = card(1, 2, "Scanning", "Auto page scan")
        opt_row(p12, (
            ("Off", lambda: self._set_bool_setting("auto_scan_enabled", False), not self.app.settings.auto_scan_enabled),
            ("On", lambda: self._set_bool_setting("auto_scan_enabled", True), self.app.settings.auto_scan_enabled),
        ))

        # Row 2: Camera preview | Spoken requests | Simple mode
        p20 = card(2, 0, "Camera", "Camera preview")
        opt_row(p20, (
            ("Off", lambda: self._set_bool_setting("camera_preview_enabled", False), not self.app.settings.camera_preview_enabled),
            ("On", lambda: self._set_bool_setting("camera_preview_enabled", True), self.app.settings.camera_preview_enabled),
        ))
        self._settings_preview_label = None
        if self.app.settings.camera_preview_enabled:
            self._settings_preview_label = tk.Canvas(p20, width=180, height=54, bg="#0E1521", highlightthickness=0)
            self._settings_preview_label.pack(pady=(4, 0))
            self._settings_preview_img_id = self._settings_preview_label.create_image(90, 27)
            if self._camera_step_fn is None:
                self._settings_preview_label.create_text(90, 27, text="Camera offline", fill="#94A3B8", font=(self.ui_font_family, 10))

        p21 = card(2, 1, "Voice", "Spoken requests")
        opt_row(p21, (
            ("Off", lambda: self._set_bool_setting("tts_enabled", False), not self.app.settings.tts_enabled),
            ("On", lambda: self._set_bool_setting("tts_enabled", True), self.app.settings.tts_enabled),
        ))

        p22 = card(2, 2, "Board", "Simple mode")
        opt_row(p22, (
            ("Off", lambda: self._set_bool_setting("simple_mode", False), not self.app.settings.simple_mode),
            ("On", lambda: self._set_bool_setting("simple_mode", True), self.app.settings.simple_mode),
        ))

        # Row 3: Diagnostics & Calibration | Care dashboard | Emergency stop
        p30 = card(3, 0, "Tools", "Diagnostics & Filter")
        self._settings_metrics = self._label(p30, "", (self.ui_font_family, 10), tone="muted")
        self._settings_metrics.pack(anchor="w")
        self._settings_gaze = self._label(p30, "", (self.ui_font_family, 10), tone="muted")
        self._settings_gaze.pack(anchor="w")
        opt_row(p30, (
            ("4-Card [4]", lambda: self.start_calibration("four_target"), False),
            ("Weak [W]", lambda: self.start_calibration("weak_regions"), False),
            ("Horiz [H]", lambda: self.start_calibration("horizontal"), False),
            ("Val [V]", lambda: self.start_4card_validation(), bool(self.gaze_controller and self.gaze_controller.val4.active)),
            ("2D [T]", self._toggle_diagnostic_2d, self.diagnostic_2d_mode),
            ("Diag [D]", self._toggle_diagnostics, self._diagnostics_enabled),
        ))
        opt_row(p30, tuple(
            (p, (lambda prof=p: self._set_filter_profile(prof)), self.app.settings.filter_profile == p)
            for p in ("Original", "Balanced", "Stable", "Smooth", "Responsive")
        ))

        p31 = card(3, 1, "Dashboard", "Care dashboard")
        self._label(p31, self.app.care_view.local_url or "Localhost active", self.font_small, tone="accent").pack(anchor="w")
        self._label(p31, "Open in browser on this machine", (self.ui_font_family, 10), tone="muted").pack(anchor="w", pady=(0, 2))
        self._button(p31, "Open in Brave", self._open_care, width=156, height=32, selected=True, background="card").pack(anchor="w")

        p32 = card(3, 2, "Safety", "Hardware & Emergency stop")
        hw_cfg = self.app.hardware_bridge.config
        hw_t = self.app.hardware_bridge.telemetry
        self._settings_hw_lbl = self._label(
            p32,
            f"Mode: {hw_t.mode} · ESP {hw_cfg.host}:{hw_cfg.port} · {hw_t.connection_state}",
            (self.ui_font_family, 10),
            tone="muted",
        )
        self._settings_hw_lbl.pack(anchor="w", pady=(0, 3))
        opt_row(p32, (
            ("Sim/Phys", self._toggle_hw_mode, hw_t.mode == "PHYSICAL"),
            ("Connect" if not hw_t.connected else "Disconn", self._toggle_hw_connect, hw_t.connected),
            ("E-STOP", self._stop_drive, False),
            ("Reset [R]", self._reset_drive, False),
            ("Defaults", self._reset_settings_defaults, False),
        ))
        self._update_settings_view()

    def _update_settings_view(self) -> None:
        controller = self.gaze_controller
        summary = controller.cal_state.last_summary if controller else ""
        eff_lay, eff_kind, eff_reason = self.app.effective_ask_layout()
        req_lay = self.app.settings.requested_layout
        names = {
            "reach3": "Four Cards",
            "focus4": "Four Cards",
            "guided4": "Guided 4 Cards",
            "reach_horizontal": "Two Cards",
            "horizontal2": "Two Cards",
            "continuous": "Four Cards",
        }
        req_name = names.get(req_lay, req_lay)
        eff_name = {
            "LIVE_FOUR_CARD": "Live Four Cards",
            "GUIDED_FOUR_CARD": "Guided Four Cards",
            "LIVE_HORIZONTAL": "Live Horizontal Two Cards",
        }.get(eff_kind, "Calibration Required")
        layout_msg = f"Req: {req_name} · Eff: {eff_name}" + (f" ({eff_reason})" if eff_reason else "")
        qualification = {"reach3": "Four targets qualified", "focus4": "Four targets qualified",
                         "continuous": "Vertical and horizontal qualified", "horizontal2": "Horizontal qualified",
                         "reach_horizontal": "Horizontal qualified", "guided4": "Guided 4 (horizontal qualified)"}.get(eff_lay, "Calibration required")
        telemetry = self.app.telemetry
        values = [
            (self._settings_gaze, f"{qualification} · {summary or 'Uncalibrated'}"),
            (self._settings_metrics, f"{self._camera_status_text} · {telemetry.fps:.1f} FPS · Gaze {telemetry.gaze_latency_ms:.1f}ms · RAM {telemetry.ram_mb:.0f}MB"),
        ]
        if hasattr(self, "_settings_layout_info") and self._settings_layout_info.winfo_exists():
            values.append((self._settings_layout_info, layout_msg))
        for widget, value in values:
            if widget.cget("text") != value:
                widget.configure(text=value)

    def _reset_settings_defaults(self) -> None:
        self.app.reset_settings_to_defaults()
        self.theme_name = self.app.settings.theme
        self._apply_text_scale()
        self._reset_guided_stage()
        self.render_current_section()

    def _toggle_mouse_preview(self) -> None:
        self.mouse_preview_four_card = not self._previewing()
        if self.mouse_preview_four_card and self.diagnostic_2d_mode:
            self.diagnostic_2d_mode = False
            if self.gaze_controller is not None:
                self.gaze_controller.set_diagnostic_2d_mode(False)
        self._preview_dismissed = True
        self.ask_page = 0
        self.cancel_confirmation(reason="mode_change")
        self.render_current_section()
        if self._ask_canvas is not None:
            self._ask_canvas.focus_set()

    def _toggle_diagnostic_2d(self) -> None:
        self.diagnostic_2d_mode = not self.diagnostic_2d_mode
        if self.diagnostic_2d_mode:
            self.mouse_preview_four_card = False
            self._preview_dismissed = True
            self._diagnostics_enabled = True
            self._diag_signature = None
        if self.gaze_controller is not None:
            self.gaze_controller.set_diagnostic_2d_mode(self.diagnostic_2d_mode)
        self.cancel_confirmation(reason="diagnostic_2d_mode")
        self._reset_guided_stage()
        if self.app.active_section != "ASK" and self.diagnostic_2d_mode:
            self.app.switch_section("ASK")
        self.render_current_section()
        if self._ask_canvas is not None:
            self._ask_canvas.focus_set()

    def _set_theme(self, theme: str) -> None:
        self.theme_name = theme if theme in THEMES else "light"
        self.app.settings.theme = self.theme_name
        self.app.save_settings()
        self.render_current_section()

    def _set_language(self, lang: str) -> None:
        self.app.settings.language = lang
        self.app.save_settings()
        self.render_current_section()

    def _set_text_scale(self, pct: int) -> None:
        self.app.settings.text_scale_pct = int(pct)
        self._apply_text_scale()
        self.app.save_settings()
        self.render_current_section()

    def _set_dwell(self, secs: float) -> None:
        self.app.set_dwell_and_timeout(dwell_seconds=secs)
        self.app.save_settings()
        self.render_current_section()

    def _set_card_layout(self, layout: str) -> None:
        if layout == "guided4":
            self.app.settings.guided_four_card_enabled = True
        elif layout == "reach_horizontal":
            self.app.settings.guided_four_card_enabled = False
        ok = self.app.select_ask_layout(layout)
        eff_lay, _kind, reason = self.app.effective_ask_layout()
        self.app.save_settings()
        self._reset_guided_stage()
        if not ok:
            self.app.ask_feedback = reason or f"Using {eff_lay or 'horizontal/preview'} until 4-card calibration passes."
        else:
            self.app.ask_feedback = ""
        self.render_current_section()

    def _set_bool_setting(self, attr: str, value: bool) -> None:
        setattr(self.app.settings, attr, bool(value))
        self.app.save_settings()
        self.render_current_section()

    def _tick(self) -> None:
        self._tick_job = None
        if self._stop_event.is_set():
            return
        try:
            with self._gaze_lock:
                trigger, self._gaze_trigger = self._gaze_trigger, None
                gs = self._latest_gaze_state
            if self._pending_dispatch is not None:
                label, job = self._pending_dispatch
                if job.done():
                    self._pending_dispatch = None
                    try:
                        ok = job.result()
                    except Exception:
                        self.app.ask_feedback = "Request could not be saved. Please try again."
                        ok = False
                    self._finish_dispatch(label, ok)
            now = time.monotonic()
            section = self.app.active_section
            if section == "ASK":
                if self.confirmation_target is not None:
                    if now - self.confirmation_started_s >= self.app.settings.confirmation_timeout_s:
                        self.cancel_confirmation(reason="timeout")
                        trigger = None
                    elif self._confirmation_source == "gaze" and gs.tracking_state == "TRACKING_LOST":
                        self.cancel_confirmation(reason="tracking_loss")
                        trigger = None
                calibrating = self.gaze_controller and self.gaze_controller.cal_state.active
                if self.app.settings.auto_scan_enabled and not calibrating and not self.rest_eyes_paused and self.confirmation_target is None:
                    if now - self._last_auto_scan_s >= 2.2:
                        self._last_auto_scan_s = now
                        self._move_card_focus(1)
                if self._gaze_layout() == "guided4" and self._guided_stage == 2 and self.confirmation_target is None:
                    if gs.tracking_state == "TRACKING_LOST" or (now - self._guided_stage2_started_s) >= 12.0:
                        self._reset_guided_stage()
                if trigger and not self.diagnostic_2d_mode and not self.rest_eyes_paused and not calibrating and self._gaze_layout() and not self._previewing():
                    if self.confirmation_target is None and trigger in ("__ROW_TOP__", "__ROW_BOTTOM__"):
                        self._guided_row = 0 if trigger == "__ROW_TOP__" else 1
                        self._guided_stage = 2
                        self._guided_stage2_started_s = now
                        self._selection_pulse_until = now + 0.25
                        self._require_release(trigger, horizontal=True)
                        self._reset_ask_dwell()
                    elif self.confirmation_target is None and any(r.label == trigger for r in self._card_bounds_norm):
                        self.begin_confirmation(trigger, source="gaze")
                    elif self.confirmation_target is not None and trigger == "Confirm":
                        self.confirm_pending(source="gaze")
                    elif self.confirmation_target is not None and trigger == "Cancel":
                        self.cancel_confirmation(reason="gaze_cancel")
                self._redraw_ask_canvas()
            elif section == "DRIVE":
                self._update_drive_view()
            elif section == "SETTINGS" and self._settings_preview_label is not None and self._drive_sample is not None:
                frame = self._drive_sample[0]
                if frame is not None and self._settings_preview_label.winfo_exists():
                    rgb = cv2.cvtColor(cv2.resize(cv2.flip(frame, 1), (180, 54)), cv2.COLOR_BGR2RGB)
                    self._settings_preview_photo = ImageTk.PhotoImage(Image.fromarray(rgb), master=self.root)
                    self._settings_preview_label.itemconfigure(self._settings_preview_img_id, image=self._settings_preview_photo)
            if now - self._last_telemetry_refresh >= .5:
                self._last_telemetry_refresh = now
                if self._camera_step_fn is None:
                    self.app.refresh_telemetry(fps=self.app.telemetry.fps, gaze_latency_ms=gs.gaze_latency_ms)
                else:
                    self.app.push_care_heartbeat(rest_eyes_mode=self.rest_eyes_paused, camera_active=(not self._has_critical_error()))
                _fb, resume_now = self.app.poll_care_updates()
                if resume_now and self.rest_eyes_paused:
                    self.rest_eyes_paused = False
                    self.render_current_section()
                if section == "CARE":
                    self._update_care_view()
                elif section == "SETTINGS":
                    self._update_settings_view()
            self._refresh_footer()
        finally:
            if not self._stop_event.is_set() and self._tick_job is None:
                self._tick_job = self.root.after(40, self._tick)

    def run(self) -> None:
        """Start the background camera worker and 25 Hz GUI refresh loop."""
        if self._camera_step_fn is not None:
            def worker() -> None:
                while not self._stop_event.is_set():
                    try:
                        section = self.app.active_section
                        frame = self._camera_step_fn()
                        if frame is not None and section == self.app.active_section and (
                            section == "DRIVE" or (section == "SETTINGS" and self.app.settings.camera_preview_enabled)
                        ):
                            self._drive_sample = (frame, self.app.last_hand_pred)
                    except Exception:
                        self._camera_status_text = "CAMERA WORKER ERROR"
                    self._stop_event.wait(.002)

            self._worker_thread = threading.Thread(target=worker, daemon=True)
            self._worker_thread.start()

        self._dispatch_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="argus-care")
        self._tick_job = self.root.after(40, self._tick)
        try:
            self.root.mainloop()
        finally:
            self._stop_event.set()
            if self._worker_thread is not None:
                self._worker_thread.join(timeout=1.5)
            self._dispatch_executor.shutdown()
            self._dispatch_executor = None

    def close(self) -> None:
        self._stop_event.set()
        try:
            if self._tick_job is not None:
                self.root.after_cancel(self._tick_job)
            self.root.destroy()
        except tk.TclError:
            pass
