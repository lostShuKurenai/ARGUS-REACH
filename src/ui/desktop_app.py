"""Professional Unicode-capable Native Desktop UI (Tkinter Canvas + Noto Sans Devanagari).

Features genuinely rounded custom-drawn cards, crisp vector icons (zero broken emojis),
Deep Navy & Teal healthcare styling, in-app calibration wizard (16-pt / 4-pt / Horizontal),
live V4 gaze cursor + dwell progress bar, dedicated Confirm(LEFT)/Cancel(RIGHT) screen,
strict single-hand 21-landmark skeleton visualization, and live telemetry.
"""

from __future__ import annotations

import math
from pathlib import Path
import threading
import time
import tkinter as tk
from tkinter import font as tkfont
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageTk

from src.hand.hand_v2_numpy import HAND_CONNECTIONS, HandGesturePrediction
from src.runtime.live_gaze_controller import LiveGazeController, LiveGazeFrameState
from src.runtime.sticky_focus import StickyTargetRect
from src.runtime.unified_app import SECTIONS, ArgusUnifiedApp

THEMES: Dict[str, Dict[str, str]] = {
    "navy_teal": {
        "bg": "#0E1521",
        "surface": "#0E1521",
        "nav": "#192637",
        "nav_active": "#154C60",
        "card": "#182436",
        "card_active": "#143E50",
        "card_border": "#2C3B4E",
        "next_card": "#182436",
        "accent": "#154C60",
        "accent_bright": "#22D3EE",
        "text": "#F8FAFC",
        "hindi": "#94A3B8",
        "muted": "#94A3B8",
        "danger": "#B91C1C",
        "warn": "#D97706",
        "success": "#15803D",
    },
    "high_contrast": {
        "bg": "#000000",
        "surface": "#111827",
        "nav": "#111827",
        "nav_active": "#1E3A8A",
        "card": "#1F2937",
        "card_active": "#143E50",
        "card_border": "#FACC15",
        "next_card": "#0284C7",
        "accent": "#00E5FF",
        "accent_bright": "#FACC15",
        "text": "#F8FAFC",
        "hindi": "#FDE047",
        "muted": "#E5E7EB",
        "danger": "#DC2626",
        "warn": "#F59E0B",
        "success": "#16A34A",
    },
    "light": {
        "bg": "#E2E8F0",
        "surface": "#FFFFFF",
        "nav": "#F1F5F9",
        "nav_active": "#154C60",
        "card": "#182436",
        "card_active": "#143E50",
        "card_border": "#1E3A5F",
        "next_card": "#0D9488",
        "accent": "#0D9488",
        "accent_bright": "#22D3EE",
        "text": "#F8FAFC",
        "hindi": "#CBD5E1",
        "muted": "#475569",
        "danger": "#B91C1C",
        "warn": "#D97706",
        "success": "#15803D",
    },
}

HINDI_ONLY_MAP: Dict[str, str] = {
    "Water": "पानी",
    "Food": "खाना",
    "Medicine": "दवाई",
    "Washroom": "शौचालय",
    "Rest": "आराम",
    "Pain": "दर्द",
    "Help": "मदद",
    "Caregiver": "देखभालकर्ता",
    "Call Caregiver": "देखभालकर्ता को बुलाएं",
    "Garden": "बगीचा",
    "Music": "संगीत",
    "Television": "टीवी",
    "Family": "परिवार",
    "Outside": "बाहर",
    "Sleep": "नींद",
    "Yes": "हाँ",
    "No": "नहीं",
    "Next": "आगे",
    "Previous": "पिछला",
    "Repeat": "दोहराएं",
    "Cancel": "रद्द करें",
    "Confirm": "पुष्टि करें",
    "Rest Eyes": "आंखें आराम",
}

ASK_SIX_PAGES: Tuple[Tuple[str, str, str, str], ...] = (
    ("Water", "Food", "Medicine", "Next"),
    ("Washroom", "Rest", "Pain", "Next"),
    ("Family", "Help", "Caregiver", "Next"),
    ("Yes", "No", "Repeat", "Next"),
    ("Garden", "Outside", "Sleep", "Next"),
    ("Music", "Television", "Rest Eyes", "Next"),
)

ASK_HORIZONTAL_ITEMS: Tuple[str, ...] = tuple(
    item for page in ASK_SIX_PAGES for item in page[:3]
)


def _rounded_rect_points(x1: float, y1: float, x2: float, y2: float, r: float = 24.0) -> List[float]:
    r = min(r, max(2.0, (x2 - x1) * 0.25), max(2.0, (y2 - y1) * 0.25))
    return [
        x1 + r, y1,
        x2 - r, y1,
        x2, y1, x2, y1 + r,
        x2, y2 - r,
        x2, y2, x2 - r, y2,
        x1 + r, y2,
        x1, y2, x1, y2 - r,
        x1, y1 + r,
        x1, y1,
    ]


def _draw_rounded_rect(canvas: tk.Canvas, x1: float, y1: float, x2: float, y2: float, *, radius: float = 24.0, fill: str, outline: str, width: int = 2) -> int:
    pts = _rounded_rect_points(x1, y1, x2, y2, radius)
    return canvas.create_polygon(pts, smooth=True, fill=fill, outline=outline, width=width)


def _draw_vector_icon(canvas: tk.Canvas, label: str, cx: float, cy: float, size: float, color: str) -> None:
    """Draw crisp geometric vector icons on Canvas (never broken emoji glyphs)."""
    s = size
    if label == "Water":
        # Primary droplet + small secondary droplet
        canvas.create_polygon(
            cx - s * 0.12, cy - s * 0.85,
            cx + s * 0.42, cy + s * 0.15,
            cx - s * 0.12, cy + s * 0.78,
            cx - s * 0.66, cy + s * 0.15,
            smooth=True, fill="", outline=color, width=3,
        )
        canvas.create_polygon(
            cx + s * 0.48, cy - s * 0.65,
            cx + s * 0.72, cy - s * 0.15,
            cx + s * 0.48, cy + s * 0.18,
            cx + s * 0.24, cy - s * 0.15,
            smooth=True, fill="", outline=color, width=2,
        )
    elif label == "Food":
        # Fork (left) and knife (right)
        fx = cx - s * 0.34
        canvas.create_line(fx, cy - s * 0.15, fx, cy + s * 0.78, fill=color, width=3)
        canvas.create_line(fx - s * 0.22, cy - s * 0.78, fx - s * 0.22, cy - s * 0.18, fill=color, width=2)
        canvas.create_line(fx, cy - s * 0.78, fx, cy - s * 0.18, fill=color, width=2)
        canvas.create_line(fx + s * 0.22, cy - s * 0.78, fx + s * 0.22, cy - s * 0.18, fill=color, width=2)
        canvas.create_line(fx - s * 0.22, cy - s * 0.18, fx + s * 0.22, cy - s * 0.18, fill=color, width=2)
        kx = cx + s * 0.34
        canvas.create_line(kx, cy - s * 0.75, kx, cy + s * 0.78, fill=color, width=3)
        canvas.create_arc(kx - s * 0.28, cy - s * 0.78, kx + s * 0.28, cy + s * 0.10, start=270, extent=180, style=tk.ARC, outline=color, width=3)
    elif label == "Medicine":
        # Tilted capsule pill with center divider
        canvas.create_line(cx - s * 0.48, cy + s * 0.48, cx + s * 0.48, cy - s * 0.48, fill=color, width=10, capstyle=tk.ROUND)
        canvas.create_line(cx - s * 0.48, cy + s * 0.48, cx + s * 0.48, cy - s * 0.48, fill="#0E1521", width=5, capstyle=tk.ROUND)
        canvas.create_line(cx - s * 0.24, cy - s * 0.24, cx + s * 0.24, cy + s * 0.24, fill=color, width=3)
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
    elif label in ("Caregiver", "Call Caregiver", "Help"):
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
    elif label in ("Garden", "Outside"):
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
    elif label == "ASK":
        canvas.create_polygon(cx - s * 0.8, cy - s * 0.65, cx + s * 0.8, cy - s * 0.65, cx + s * 0.8, cy + s * 0.35, cx - s * 0.1, cy + s * 0.35, cx - s * 0.5, cy + s * 0.75, cx - s * 0.45, cy + s * 0.35, cx - s * 0.8, cy + s * 0.35, outline=color, fill="", width=2)
    elif label == "DRIVE":
        canvas.create_rectangle(cx - s * 0.85, cy - s * 0.55, cx + s * 0.85, cy + s * 0.55, outline=color, width=2)
        canvas.create_line(cx - s * 0.55, cy, cx - s * 0.15, cy, fill=color, width=2)
        canvas.create_line(cx - s * 0.35, cy - s * 0.2, cx - s * 0.35, cy + s * 0.2, fill=color, width=2)
        canvas.create_oval(cx + s * 0.22, cy - s * 0.14, cx + s * 0.38, cy + s * 0.02, fill=color, outline="")
        canvas.create_oval(cx + s * 0.42, cy + s * 0.04, cx + s * 0.58, cy + s * 0.20, fill=color, outline="")
    elif label == "CARE":
        canvas.create_polygon(cx, cy + s * 0.7, cx - s * 0.75, cy - s * 0.1, cx - s * 0.4, cy - s * 0.65, cx, cy - s * 0.25, cx + s * 0.4, cy - s * 0.65, cx + s * 0.75, cy - s * 0.1, outline=color, fill="", width=2)
    elif label == "SETTINGS":
        canvas.create_oval(cx - s * 0.65, cy - s * 0.65, cx + s * 0.65, cy + s * 0.65, outline=color, width=2)
        canvas.create_oval(cx - s * 0.25, cy - s * 0.25, cx + s * 0.25, cy + s * 0.25, fill=color, outline="")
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
        theme: str = "navy_teal",
        fullscreen: bool = False,
        camera_step_fn: Optional[Callable[[], Optional[np.ndarray]]] = None,
        gaze_controller: Optional[LiveGazeController] = None,
    ) -> None:
        self.app = app
        self.theme_name = theme if theme in THEMES else "navy_teal"
        self.fullscreen = bool(fullscreen)
        self._camera_step_fn = camera_step_fn
        self.gaze_controller = gaze_controller

        self.root = tk.Tk()
        self.root.title("ARGUS Reach — Assistive Communication & Mobility Control")
        self.root.geometry("1280x840")
        self.root.minsize(960, 680)
        if self.fullscreen:
            self.root.attributes("-fullscreen", True)

        families = set(tkfont.families(self.root))
        self.ui_font_family = "Noto Sans Devanagari" if "Noto Sans Devanagari" in families else "DejaVu Sans"
        self.font_title = tkfont.Font(family=self.ui_font_family, size=22, weight="bold")
        self.font_card = tkfont.Font(family=self.ui_font_family, size=24, weight="bold")
        self.font_hindi = tkfont.Font(family=self.ui_font_family, size=16)
        self.font_sub = tkfont.Font(family=self.ui_font_family, size=13)
        self.font_small = tkfont.Font(family=self.ui_font_family, size=11)

        self.ask_category: str = "Essentials"
        self.ask_page: int = 0
        self.rest_eyes_paused: bool = False
        self.confirmation_target: Optional[str] = None
        self.confirmation_started_s: float = 0.0
        self.confirmation_failure_reasons: List[str] = []

        self._card_bounds_norm: List[StickyTargetRect] = []
        self._ask_canvas: Optional[tk.Canvas] = None
        self._drive_preview_label: Optional[tk.Label] = None
        self._drive_sim_canvas: Optional[tk.Canvas] = None
        self._settings_preview_label: Optional[tk.Label] = None
        self._latest_preview_bgr: Optional[np.ndarray] = None
        self._preview_photo: Optional[ImageTk.PhotoImage] = None
        self._logo_photo: Optional[ImageTk.PhotoImage] = None
        self._stop_event = threading.Event()
        self._worker_thread: Optional[threading.Thread] = None
        self._last_sim_state: Optional[Tuple[str, bool]] = None
        self._last_nav_advance_s: float = 0.0
        self._latest_gaze_state: LiveGazeFrameState = LiveGazeFrameState()
        self._camera_status_text: str = "CAMERA WAITING"
        self.mouse_preview_four_card: bool = False
        self._last_ask_draw_sig: Optional[Tuple[Any, ...]] = None
        self.nav_canvases: Dict[str, tk.Canvas] = {}

        self._load_brand_logo()
        self._build_shell()
        self._bind_keys()
        self.render_current_section()

    def _load_brand_logo(self) -> None:
        logo_path = Path("assets/brand/argus-wordmark.jpg")
        if logo_path.is_file():
            try:
                img = Image.open(logo_path).resize((150, 38), Image.Resampling.LANCZOS)
                self._logo_photo = ImageTk.PhotoImage(img)
            except Exception:
                self._logo_photo = None

    def _palette(self) -> Dict[str, str]:
        return THEMES[self.theme_name]

    def _build_shell(self) -> None:
        pal = self._palette()
        self.root.configure(bg=pal["bg"])

        # Top header: brand badge + ARGUS REACH left, compact Tracking status right
        self.header = tk.Frame(self.root, bg=pal["bg"], padx=26, pady=12)
        self.header.pack(fill="x", side="top")

        top_row = tk.Frame(self.header, bg=pal["bg"])
        top_row.pack(fill="x", side="top")

        brand_wrap = tk.Frame(top_row, bg=pal["bg"])
        brand_wrap.pack(side="left")
        badge = tk.Canvas(brand_wrap, width=48, height=48, bg=pal["bg"], highlightthickness=0)
        badge.pack(side="left", padx=(0, 12))
        _draw_rounded_rect(badge, 2, 2, 46, 46, radius=14, fill=pal["nav_active"], outline="#1F6A84", width=1)
        _draw_vector_icon(badge, "EYE_BADGE", 24, 24, 13, pal["accent_bright"])

        brand_txt = tk.Frame(brand_wrap, bg=pal["bg"])
        brand_txt.pack(side="left")
        tk.Label(brand_txt, text="ARGUS REACH", font=(self.ui_font_family, 18, "bold"), bg=pal["bg"], fg=pal["text"]).pack(anchor="w")
        tk.Label(brand_txt, text="Assistive communication", font=self.font_small, bg=pal["bg"], fg=pal["muted"]).pack(anchor="w")

        self.status_canvas = tk.Canvas(top_row, width=210, height=28, bg=pal["bg"], highlightthickness=0)
        self.status_canvas.pack(side="right", pady=8)

        # Equal-width 4-card navigation bar spanning full content width
        nav_holder = tk.Frame(self.header, bg=pal["bg"])
        nav_holder.pack(fill="x", side="top", pady=(12, 10))
        self.nav_canvases = {}
        for col_i, sec in enumerate(SECTIONS):
            nav_holder.columnconfigure(col_i, weight=1, uniform="nav")
            nc = tk.Canvas(nav_holder, height=74, bg=pal["bg"], highlightthickness=0, cursor="hand2")
            nc.grid(row=0, column=col_i, sticky="ew", padx=(0 if col_i == 0 else 6, 0 if col_i == 3 else 6))
            nc.bind("<Configure>", lambda _e: self._draw_nav_cards())
            nc.bind("<Button-1>", lambda _e, s=sec: self.select_section(s))
            self.nav_canvases[sec] = nc

        # Thin separator below navigation
        tk.Frame(self.header, bg=pal["card_border"], height=1).pack(fill="x", side="top")

        self.estop_banner = tk.Label(self.root, text="", font=self.font_sub, bg=pal["danger"], fg="#FFFFFF", pady=6)

        self.body = tk.Frame(self.root, bg=pal["bg"], padx=26, pady=8)
        self.body.pack(fill="both", expand=True)

        self.footer = tk.Frame(self.root, bg=pal["bg"], height=32, padx=26, pady=8)
        self.footer.pack(fill="x", side="bottom")
        self.footer_lbl = tk.Label(self.footer, text="", font=self.font_small, bg=pal["bg"], fg=pal["muted"])
        self.footer_lbl.pack(side="left")
        self.footer_right_lbl = tk.Label(self.footer, text="", font=self.font_small, bg=pal["bg"], fg=pal["muted"])
        self.footer_right_lbl.pack(side="right")

    def _draw_nav_cards(self) -> None:
        pal = self._palette()
        for sec, nc in self.nav_canvases.items():
            nc.configure(bg=pal["bg"])
            nc.delete("all")
            w = max(120, nc.winfo_width())
            h = max(68, nc.winfo_height())
            active = sec == self.app.active_section
            fill_c = pal["nav_active"] if active else pal["nav"]
            out_c = "#2A829D" if active else pal["card_border"]
            _draw_rounded_rect(nc, 2, 2, w - 2, h - 2, radius=16, fill=fill_c, outline=out_c, width=2 if active else 1)
            _draw_vector_icon(nc, sec, w * 0.5, h * 0.36, 11, pal["text"] if active else pal["muted"])
            nc.create_text(w * 0.5, h * 0.72, text=sec.title(), fill=pal["text"] if active else pal["muted"], font=(self.ui_font_family, 12, "bold" if active else "normal"))

    def _bind_keys(self) -> None:
        for idx, sec in enumerate(SECTIONS, 1):
            self.root.bind(str(idx), lambda _e, s=sec: self.select_section(s))
        self.root.bind("<F11>", lambda _e: self.toggle_fullscreen())
        self.root.bind("<Escape>", lambda _e: self._handle_escape())
        self.root.bind("r", lambda _e: self.app.reset_emergency_stop() or self.render_current_section())
        self.root.bind("f", lambda _e: self.cycle_filter_profile())
        self.root.bind("c", lambda _e: self.start_calibration("full_16"))
        self.root.bind("C", lambda _e: self.start_calibration("full_16"))
        self.root.bind("h", lambda _e: self.start_calibration("horizontal"))
        self.root.bind("H", lambda _e: self.start_calibration("horizontal"))
        self.root.bind("4", lambda _e: self._handle_key_4())

    def _handle_key_4(self) -> None:
        if self.app.active_section == "ASK":
            self.start_calibration("four_target")
        else:
            self.select_section("SETTINGS")

    def _handle_escape(self) -> None:
        if self.gaze_controller is not None and self.gaze_controller.cal_state.active:
            self.gaze_controller.cancel_calibration()
            self.render_current_section()
        else:
            self.cancel_confirmation(reason="manual_escape")

    def start_calibration(self, mode: str = "full_16") -> None:
        self.select_section("ASK")
        if self.gaze_controller is not None:
            self.gaze_controller.start_calibration(mode)
            self.render_current_section()

    def set_camera_status(self, text: str) -> None:
        self._camera_status_text = text

    def set_gaze_state(self, state: LiveGazeFrameState) -> None:
        self._latest_gaze_state = state

    def toggle_fullscreen(self) -> None:
        self.fullscreen = not self.fullscreen
        self.root.attributes("-fullscreen", self.fullscreen)

    def select_section(self, section: str) -> None:
        self.app.switch_section(section)
        self.render_current_section()

    def cycle_filter_profile(self) -> str:
        prof = self.app.cycle_filter_profile()
        self.render_current_section()
        return prof

    def _clear_body(self) -> None:
        self._ask_canvas = None
        self._drive_preview_label = None
        self._drive_sim_canvas = None
        self._settings_preview_label = None
        for child in self.body.winfo_children():
            child.destroy()
        self._card_bounds_norm.clear()

    def _cards_per_page(self) -> int:
        if self.mouse_preview_four_card and not self.app.settings.gaze_qualified:
            return 4
        layout = self.app.settings.active_layout
        if layout in ("horizontal2", "reach_horizontal"):
            return 2
        if layout in ("focus4", "reach3", "continuous", "paginated9") and self.app.settings.gaze_qualified:
            return 4
        return 2

    def _has_critical_error(self) -> bool:
        txt = (self._camera_status_text or "").upper()
        return any(tok in txt for tok in ("ERROR", "FAILED", "OFFLINE"))

    def _refresh_footer(self) -> None:
        self.app.refresh_telemetry(fps=self.app.telemetry.fps, gaze_latency_ms=self._latest_gaze_state.gaze_latency_ms)
        gs = self._latest_gaze_state
        pal = self._palette()

        # Compact tracking indicator top-right (green dot + clean label)
        self.status_canvas.delete("all")
        if self._has_critical_error():
            dot_c, st_txt, txt_c = "#EF4444", self._camera_status_text[:28], "#FCA5A5"
        elif gs.tracking_state == "ACTIVE":
            dot_c, st_txt, txt_c = "#22C55E", "Tracking active", "#22C55E"
        elif gs.tracking_state == "CALIBRATING":
            dot_c, st_txt, txt_c = "#22D3EE", "Calibrating", "#22D3EE"
        elif gs.tracking_state == "PAUSED":
            dot_c, st_txt, txt_c = "#F59E0B", "Eyes resting", "#FCD34D"
        else:
            dot_c, st_txt, txt_c = "#94A3B8", "Tracking standby", pal["muted"]
        self.status_canvas.create_oval(16, 9, 26, 19, fill=dot_c, outline="")
        self.status_canvas.create_text(34, 14, text=st_txt, fill=txt_c, font=(self.ui_font_family, 11, "bold"), anchor="w")

        mode_tag = "Demo mode" if self.app.demo_mode else "Motors disabled"
        if self.app.active_section == "ASK":
            per_page = self._cards_per_page()
            total_pages = len(ASK_SIX_PAGES) if per_page >= 4 else len(ASK_HORIZONTAL_ITEMS)
            cat_name = "Essentials" if self.ask_page < 3 else ("Responses" if self.ask_page == 3 else "Activities")
            if per_page < 4:
                cat_name = "Horizontal"
            self.footer_lbl.configure(text=f"{cat_name} · Page {self.ask_page + 1} of {total_pages}")
            qual_note = "4-Card Preview" if (self.mouse_preview_four_card and not self.app.settings.gaze_qualified) else mode_tag
            self.footer_right_lbl.configure(text=qual_note)
        else:
            cal_txt = self.gaze_controller.cal_state.last_summary if self.gaze_controller else ("QUALIFIED" if self.app.settings.gaze_qualified else "SIMULATION ONLY")
            self.footer_lbl.configure(
                text=(
                    f"{self._camera_status_text}  |  Tracking: {gs.tracking_state}  |  "
                    f"Filter: {self.app.settings.filter_profile} [F]  |  "
                    f"Calibration: {cal_txt}  |  "
                    f"FPS: {self.app.telemetry.fps:.1f}  |  RAM: {self.app.telemetry.ram_mb:.1f} MB"
                )
            )
            self.footer_right_lbl.configure(text=mode_tag)

        if self.app.estop_latched:
            self.estop_banner.configure(text="EMERGENCY STOP LATCHED — Press [R] or Reset E-STOP in DRIVE", bg=pal["danger"])
            self.estop_banner.pack(fill="x", before=self.body)
        elif self._has_critical_error():
            self.estop_banner.configure(text=f"SYSTEM ALERT: {self._camera_status_text}", bg=pal["danger"])
            self.estop_banner.pack(fill="x", before=self.body)
        else:
            self.estop_banner.pack_forget()

    def render_current_section(self) -> None:
        pal = self._palette()
        self.root.configure(bg=pal["bg"])
        self.body.configure(bg=pal["bg"])
        self._draw_nav_cards()
        self._last_ask_draw_sig = None

        self._clear_body()
        sec = self.app.active_section
        if sec == "ASK":
            self._render_ask_canvas_host()
        elif sec == "DRIVE":
            self._render_drive_view()
        elif sec == "CARE":
            self._render_care_view()
        else:
            self._render_settings_view()

        self._refresh_footer()

    def _render_ask_canvas_host(self) -> None:
        pal = self._palette()
        top_bar = tk.Frame(self.body, bg=pal["bg"])
        top_bar.pack(fill="x", pady=(4, 12))

        title_col = tk.Frame(top_bar, bg=pal["bg"])
        title_col.pack(side="left")
        tk.Label(title_col, text="What do you need?", font=(self.ui_font_family, 20, "bold"), bg=pal["bg"], fg=pal["text"]).pack(anchor="w")
        tk.Label(title_col, text="Look at an option to select it.", font=self.font_small, bg=pal["bg"], fg=pal["muted"]).pack(anchor="w")

        rest_c = tk.Canvas(top_bar, width=108, height=42, bg=pal["bg"], highlightthickness=0, cursor="hand2")
        rest_c.pack(side="right", padx=(8, 0), pady=4)
        _draw_rounded_rect(rest_c, 2, 2, 106, 40, radius=12, fill=pal["warn"] if self.rest_eyes_paused else pal["nav"], outline=pal["card_border"], width=1)
        rest_c.create_text(54, 21, text="Resume" if self.rest_eyes_paused else "Rest Eyes", fill=pal["text"], font=(self.ui_font_family, 11, "bold"))
        rest_c.bind("<Button-1>", lambda _e: self._toggle_rest_eyes())

        cal_c = tk.Canvas(top_bar, width=126, height=42, bg=pal["bg"], highlightthickness=0, cursor="hand2")
        cal_c.pack(side="right", padx=(0, 4), pady=4)
        _draw_rounded_rect(cal_c, 2, 2, 124, 40, radius=12, fill=pal["nav_active"], outline="#25677E", width=1)
        _draw_vector_icon(cal_c, "EYE_BADGE", 26, 21, 9, pal["accent_bright"])
        cal_c.create_text(74, 21, text="Calibrate", fill=pal["text"], font=(self.ui_font_family, 11, "bold"))
        cal_c.bind("<Button-1>", lambda _e: self.start_calibration("full_16"))

        self._ask_canvas = tk.Canvas(self.body, bg=pal["bg"], highlightthickness=0)
        self._ask_canvas.pack(fill="both", expand=True)
        self._ask_canvas.bind("<Configure>", lambda _e: self._redraw_ask_canvas())
        self._ask_canvas.bind("<Button-1>", self._on_ask_canvas_click)
        self.root.update_idletasks()
        self._redraw_ask_canvas()

    def _on_ask_canvas_click(self, event: tk.Event) -> None:
        c = self._ask_canvas
        if c is None:
            return
        w = max(1, c.winfo_width())
        h = max(1, c.winfo_height())
        nx, ny = event.x / w, event.y / h
        if self.rest_eyes_paused:
            self._toggle_rest_eyes()
            return
        for rect in self._card_bounds_norm:
            if rect.contains(nx, ny):
                if self.confirmation_target is not None:
                    if rect.label == "Confirm":
                        self.confirm_pending(source="ui_click")
                    elif rect.label == "Cancel":
                        self.cancel_confirmation(reason="user_cancel")
                else:
                    self.begin_confirmation(rect.label)
                return

    def _redraw_ask_canvas(self) -> None:
        c = self._ask_canvas
        if c is None or not c.winfo_exists():
            return
        pal = self._palette()
        c.delete("all")
        w = max(640, c.winfo_width())
        h = max(420, c.winfo_height())
        self._card_bounds_norm.clear()

        # 1. Calibration overlay takes precedence
        if self.gaze_controller is not None and self.gaze_controller.cal_state.active:
            cs = self.gaze_controller.cal_state
            tx, ty = cs.target_xy[0] * w, cs.target_xy[1] * h
            c.create_text(w * 0.5, 34, text=f"EYE CALIBRATION ({cs.mode.upper()} — {cs.stage} {cs.target_index + 1}/{cs.total_targets})", fill=pal["accent_bright"], font=(self.ui_font_family, 18, "bold"))
            c.create_text(w * 0.5, 66, text=f"{cs.status_text}   |   Samples: {cs.samples_collected}/{cs.samples_needed}   |   [ESC] Cancel", fill=pal["text"], font=(self.ui_font_family, 13))
            ring_col = "#22D3EE" if cs.sampling else "#F59E0B"
            c.create_oval(tx - 26, ty - 26, tx + 26, ty + 26, outline=ring_col, width=4)
            c.create_oval(tx - 8, ty - 8, tx + 8, ty + 8, fill="#FFFFFF", outline="")
            return

        # 2. Rest Eyes pause overlay
        if self.rest_eyes_paused:
            _draw_rounded_rect(c, w * 0.2, h * 0.25, w * 0.8, h * 0.75, fill=pal["surface"], outline=pal["warn"], width=4)
            c.create_text(w * 0.5, h * 0.44, text="EYES RESTING — PAUSED", fill=pal["warn"], font=(self.ui_font_family, 24, "bold"))
            c.create_text(w * 0.5, h * 0.58, text="Click anywhere or press Rest Eyes to resume", fill=pal["text"], font=(self.ui_font_family, 14))
            return

        gs = self._latest_gaze_state

        # 3. Dedicated Confirmation View (Confirm LEFT green, Cancel RIGHT red)
        if self.confirmation_target is not None:
            lbl = self.confirmation_target
            hi = HINDI_ONLY_MAP.get(lbl, lbl)
            rem = max(0.0, self.app.settings.confirmation_timeout_s - (time.monotonic() - self.confirmation_started_s))
            _draw_vector_icon(c, lbl, w * 0.5, h * 0.06, 22, pal["accent_bright"])
            c.create_text(w * 0.5, h * 0.14, text=f"Do you need {lbl}?   |   क्या आपको {hi} चाहिए?", fill=pal["text"], font=(self.ui_font_family, 22, "bold"))
            c.create_text(w * 0.5, h * 0.21, text=f"Hold LEFT to CONFIRM or RIGHT to CANCEL  (Countdown: {rem:.1f}s)", fill=pal["accent_bright"], font=(self.ui_font_family, 14))

            cards = [("Confirm", "पुष्टि करें", pal["success"], 0.04, 0.27, 0.47, 0.93), ("Cancel", "रद्द करें", pal["danger"], 0.53, 0.27, 0.96, 0.93)]
            for clbl, chi, cfill, nx1, ny1, nx2, ny2 in cards:
                x1, y1, x2, y2 = nx1 * w, ny1 * h, nx2 * w, ny2 * h
                is_foc = gs.active_target == clbl
                _draw_rounded_rect(c, x1, y1, x2, y2, radius=28, fill=cfill, outline=pal["accent_bright"] if is_foc else "#FFFFFF", width=5 if is_foc else 2)
                _draw_vector_icon(c, clbl, 0.5 * (x1 + x2), y1 + (y2 - y1) * 0.34, 34, "#FFFFFF")
                c.create_text(0.5 * (x1 + x2), y1 + (y2 - y1) * 0.60, text=clbl.upper(), fill="#FFFFFF", font=(self.ui_font_family, 26, "bold"))
                c.create_text(0.5 * (x1 + x2), y1 + (y2 - y1) * 0.75, text=chi, fill="#F8FAFC", font=(self.ui_font_family, 18))
                if is_foc and gs.dwell_progress > 0.0:
                    c.create_rectangle(x1 + 24, y2 - 22, x1 + 24 + (x2 - x1 - 48) * gs.dwell_progress, y2 - 10, fill="#22D3EE", outline="")
                self._card_bounds_norm.append(StickyTargetRect(clbl, nx1, ny1, nx2, ny2))
        else:
            # 4. Paginated ASK Rounded Cards
            per_page = self._cards_per_page()
            if per_page >= 4:
                self.ask_page = self.ask_page % len(ASK_SIX_PAGES)
                labels = ASK_SIX_PAGES[self.ask_page]
                coords = (
                    (0.01, 0.02, 0.49, 0.47),
                    (0.51, 0.02, 0.99, 0.47),
                    (0.01, 0.51, 0.49, 0.96),
                    (0.51, 0.51, 0.99, 0.96),
                )
            else:
                self.ask_page = self.ask_page % len(ASK_HORIZONTAL_ITEMS)
                labels = (ASK_HORIZONTAL_ITEMS[self.ask_page], "Next")
                coords = (
                    (0.01, 0.10, 0.49, 0.88),
                    (0.51, 0.10, 0.99, 0.88),
                )

            for lbl, (nx1, ny1, nx2, ny2) in zip(labels, coords):
                x1, y1, x2, y2 = nx1 * w, ny1 * h, nx2 * w, ny2 * h
                is_foc = gs.active_target == lbl
                fill_col = pal.get("card_active", pal["accent"]) if is_foc else pal["card"]
                outline_col = pal["accent_bright"] if is_foc else pal["card_border"]
                _draw_rounded_rect(c, x1, y1, x2, y2, radius=20, fill=fill_col, outline=outline_col, width=2 if is_foc else 1)
                _draw_vector_icon(c, lbl, 0.5 * (x1 + x2), y1 + (y2 - y1) * 0.30, 22, pal["accent_bright"] if is_foc else pal["muted"])
                c.create_text(0.5 * (x1 + x2), y1 + (y2 - y1) * 0.57, text=lbl, fill=pal["text"], font=(self.ui_font_family, 22, "bold"))
                if self.app.settings.language != "en":
                    hi = HINDI_ONLY_MAP.get(lbl, lbl)
                    c.create_text(0.5 * (x1 + x2), y1 + (y2 - y1) * 0.74, text=hi, fill=pal["hindi"], font=(self.ui_font_family, 13))
                if is_foc:
                    bar_x1, bar_x2 = x1 + 36, x2 - 36
                    bar_y1, bar_y2 = y2 - 22, y2 - 15
                    _draw_rounded_rect(c, bar_x1, bar_y1, bar_x2, bar_y2, radius=4, fill="#1E3A4C", outline="", width=0)
                    if gs.dwell_progress > 0.0:
                        prog_x2 = max(bar_x1 + 8, bar_x1 + (bar_x2 - bar_x1) * min(1.0, gs.dwell_progress))
                        _draw_rounded_rect(c, bar_x1, bar_y1, prog_x2, bar_y2, radius=4, fill=pal["accent_bright"], outline="", width=0)
                self._card_bounds_norm.append(StickyTargetRect(lbl, nx1, ny1, nx2, ny2))
            self._refresh_footer()

        # 5. Live bounded gaze cursor overlay (visual_xy when active)
        vis_xy = gs.visual_xy or gs.filtered_xy
        if vis_xy is not None and not self.app.settings.minimal_cursor and gs.tracking_state == "ACTIVE":
            gx, gy = vis_xy[0] * w, vis_xy[1] * h
            c.create_oval(gx - 14, gy - 14, gx + 14, gy + 14, outline="#22D3EE", width=3)
            c.create_oval(gx - 4, gy - 4, gx + 4, gy + 4, fill="#FFFFFF", outline="")

    def compute_card_rects(self) -> List[StickyTargetRect]:
        """Return actual rendered Canvas normalized card bounds."""
        if self._ask_canvas is not None and self._ask_canvas.winfo_exists():
            self.root.update_idletasks()
            self._redraw_ask_canvas()
        return list(self._card_bounds_norm)

    def _set_category(self, category: str) -> None:
        self.ask_category = category
        cat_start = {"Essentials": 0, "Activities": 4, "Responses": 3}.get(category, 0)
        self.ask_page = cat_start
        self.app.sticky_focus.reset()
        self.render_current_section()

    def _step_page(self, delta: int) -> None:
        now = time.monotonic()
        if (now - self._last_nav_advance_s) < 0.25:
            return
        self._last_nav_advance_s = now
        total = len(ASK_SIX_PAGES) if self._cards_per_page() >= 4 else len(ASK_HORIZONTAL_ITEMS)
        self.ask_page = (self.ask_page + delta) % total
        self.app.sticky_focus.reset()
        if self.gaze_controller is not None:
            self.gaze_controller.reset_dwell()
        self._redraw_ask_canvas()

    def _toggle_rest_eyes(self) -> None:
        self.rest_eyes_paused = not self.rest_eyes_paused
        self.app.sticky_focus.reset()
        if self.gaze_controller is not None:
            self.gaze_controller.reset_dwell()
        self._redraw_ask_canvas()

    def begin_confirmation(self, label: str) -> None:
        if label == "Next":
            self._step_page(1)
            return
        if label == "Previous":
            self._step_page(-1)
            return
        if label == "Rest Eyes":
            self._toggle_rest_eyes()
            return
        if label == "Repeat":
            self.app.dispatch_ask_card("Repeat", source="ui_click")
            self.app.sticky_focus.reset()
            return
        if label == "Cancel":
            self.cancel_confirmation(reason="user_cancel")
            return
        self.confirmation_target = label
        self.confirmation_started_s = time.monotonic()
        self.app.sticky_focus.reset()
        if self.gaze_controller is not None:
            self.gaze_controller.arm_confirmation_release(label)
        self.app.patient_ui.pending_confirm_label = label
        self.app.patient_ui.dwell_elapsed_s = 0.0
        self.app.record_interaction_state(now_s=self.confirmation_started_s)
        self._redraw_ask_canvas()

    def confirm_pending(self, *, source: str = "ui_click") -> bool:
        if self.confirmation_target is None:
            return False
        lbl = self.confirmation_target
        ok = self.app.dispatch_ask_card(lbl, source=source)
        self.app.sticky_focus.mark_confirmed(lbl)
        self.confirmation_target = None
        self.app.patient_ui.pending_confirm_label = None
        if self.gaze_controller is not None:
            self.gaze_controller.reset_dwell()
        self.app.record_interaction_state(completed=True)
        self._redraw_ask_canvas()
        return ok

    def cancel_confirmation(self, *, reason: str = "manual_cancel") -> None:
        if self.confirmation_target is not None:
            self.confirmation_failure_reasons.append(reason)
        self.confirmation_target = None
        self.app.sticky_focus.reset()
        self.app.patient_ui.pending_confirm_label = None
        if self.gaze_controller is not None:
            self.gaze_controller.reset_dwell()
        self.app.record_interaction_state(rejection_reason=reason)
        self._redraw_ask_canvas()

    def _render_drive_view(self) -> None:
        pal = self._palette()
        top = tk.Frame(self.body, bg=pal["bg"])
        top.pack(fill="both", expand=True)
        top.columnconfigure(0, weight=3)
        top.columnconfigure(1, weight=2)
        top.rowconfigure(0, weight=1)

        cam_frame = tk.Frame(top, bg=pal["surface"], padx=12, pady=12)
        cam_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        tk.Label(cam_frame, text="HAND V2 LIVE SKELETON (STRICT SINGLE-HAND | 104D NUMPY)", font=self.font_sub, bg=pal["surface"], fg=pal["accent_bright"]).pack(anchor="w")
        self._drive_preview_label = tk.Label(cam_frame, bg="#050B14", text="Camera Preview Initializing...", fg=pal["muted"], font=self.font_sub)
        self._drive_preview_label.pack(fill="both", expand=True, pady=(8, 4))

        sim_frame = tk.Frame(top, bg=pal["surface"], padx=14, pady=12)
        sim_frame.grid(row=0, column=1, sticky="nsew")
        tk.Label(sim_frame, text="VIRTUAL WHEELCHAIR SIMULATION\n(PHYSICAL MOTORS DISABLED)", font=self.font_sub, bg=pal["surface"], fg=pal["text"]).pack(pady=(0, 8))
        self._drive_sim_canvas = tk.Canvas(sim_frame, width=280, height=220, bg="#081220", highlightthickness=1, highlightbackground=pal["accent"])
        self._drive_sim_canvas.pack(pady=6)
        self._draw_drive_sim_canvas()

        guide_txt = (
            "Gesture Guide:\n"
            "• Point Up = FORWARD   • Point Down = BACKWARD\n"
            "• Point Left = LEFT      • Point Right = RIGHT\n"
            "• Open Palm = STOP      • Closed Fist = E-STOP LATCH"
        )
        tk.Label(sim_frame, text=guide_txt, font=self.font_small, bg=pal["card"], fg=pal["text"], justify="left", padx=10, pady=8).pack(fill="x", pady=8)

        btn_row = tk.Frame(sim_frame, bg=pal["surface"])
        btn_row.pack(pady=6)
        tk.Button(btn_row, text="EMERGENCY STOP", font=self.font_small, bg=pal["danger"], fg="#FFFFFF", padx=14, pady=10, relief="flat", command=lambda: self.app.trigger_emergency_stop("ui_estop") and self.render_current_section()).pack(side="left", padx=6)
        tk.Button(btn_row, text="Reset E-STOP", font=self.font_small, bg=pal["card"], fg=pal["text"], padx=14, pady=10, relief="flat", command=lambda: self.app.reset_emergency_stop() or self.render_current_section()).pack(side="left", padx=6)

    def _draw_drive_sim_canvas(self) -> None:
        c = self._drive_sim_canvas
        if c is None or not c.winfo_exists():
            return
        c.delete("all")
        cx, cy = 140, 110
        cmd = self.app.drive_command.value
        col = "#DC2626" if self.app.estop_latched else ("#14B8A6" if cmd != "STOP" else "#64748B")
        c.create_oval(cx - 48, cy - 48, cx + 48, cy + 48, outline=col, width=3)
        dx, dy = {"FORWARD": (0, -68), "BACKWARD": (0, 68), "LEFT": (-68, 0), "RIGHT": (68, 0)}.get(cmd, (0, 0))
        if dx or dy:
            c.create_line(cx, cy, cx + dx, cy + dy, fill="#14B8A6", width=6, arrow=tk.LAST)
        lbl = "E-STOP LATCHED" if self.app.estop_latched else cmd
        c.create_text(cx, 200, text=lbl, fill="#F8FAFC", font=(self.ui_font_family, 13, "bold"))

    def _render_hand_skeleton_frame(self, frame_bgr: np.ndarray, pred: Optional[HandGesturePrediction]) -> np.ndarray:
        canvas = cv2.flip(frame_bgr, 1)
        h, w = canvas.shape[:2]
        if pred is not None:
            is_multi = pred.rejected_reason == "multi_hand_ambiguity"
            if not is_multi and pred.landmarks_norm is not None:
                pts_px = [(int(round((1.0 - float(x)) * w)), int(round(float(y) * h))) for x, y, _ in pred.landmarks_norm]
                for a, b in HAND_CONNECTIONS:
                    cv2.line(canvas, pts_px[a], pts_px[b], (0, 255, 160), 2, cv2.LINE_AA)
                for j_idx, (px, py) in enumerate(pts_px):
                    r = 5 if j_idx in (4, 8, 12, 16, 20) else 3
                    cv2.circle(canvas, (px, py), r, (255, 255, 255) if r == 3 else (0, 255, 160), -1, cv2.LINE_AA)
            cv2.rectangle(canvas, (0, 0), (w, 58), (11, 25, 44), -1)
            status = "Use only one hand -> STOP" if is_multi else f"{pred.stable_label.upper()} -> {pred.command_intent} | Conf: {pred.confidence:.2f} | Hand: {pred.handedness}"
            cv2.putText(canvas, status, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (0, 120, 255) if is_multi else (248, 250, 252), 2 if is_multi else 1, cv2.LINE_AA)
            cv2.putText(canvas, f"FPS: {self.app.telemetry.fps:.1f} | Lat: {pred.landmark_ms + pred.infer_ms:.1f} ms", (12, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (20, 184, 166), 1, cv2.LINE_AA)
        return canvas

    def _render_care_view(self) -> None:
        pal = self._palette()
        cv = self.app.care_view
        tk.Label(self.body, text=f"Local Dashboard URL: {cv.local_url}", font=self.font_sub, bg=pal["surface"], fg=pal["text"], anchor="w", padx=16, pady=10).pack(fill="x", pady=4)
        if cv.lan_url:
            tk.Label(self.body, text=f"LAN URL: {cv.lan_url}", font=self.font_sub, bg=pal["surface"], fg=pal["accent_bright"], anchor="w", padx=16, pady=10).pack(fill="x", pady=4)
        tk.Label(self.body, text=f"Access Token: {cv.masked_token()}", font=self.font_sub, bg=pal["surface"], fg=pal["muted"], anchor="w", padx=16, pady=10).pack(fill="x", pady=4)

        btns = tk.Frame(self.body, bg=pal["bg"])
        btns.pack(fill="x", pady=10)
        tk.Button(btns, text="Show/Hide Token", font=self.font_small, bg=pal["card"], fg=pal["text"], padx=14, pady=8, relief="flat", command=lambda: self.app.toggle_care_token_visibility() and self.render_current_section()).pack(side="left", padx=6)
        tk.Button(btns, text="Copy URL", font=self.font_small, bg=pal["card"], fg=pal["text"], padx=14, pady=8, relief="flat", command=self.app.copy_care_url).pack(side="left", padx=6)
        tk.Button(btns, text="Copy Token", font=self.font_small, bg=pal["card"], fg=pal["text"], padx=14, pady=8, relief="flat", command=self.app.copy_care_token).pack(side="left", padx=6)
        tk.Button(btns, text="Open in Browser", font=self.font_small, bg=pal["accent"], fg="#FFFFFF", padx=14, pady=8, relief="flat", command=self.app.open_care_in_browser).pack(side="left", padx=6)

        hist = tk.Frame(self.body, bg=pal["surface"], padx=16, pady=12)
        hist.pack(fill="both", expand=True, pady=(8, 0))
        tk.Label(hist, text="Request History (SIMULATED / DEMO)", font=self.font_sub, bg=pal["surface"], fg=pal["accent_bright"], anchor="w").pack(fill="x")
        for req in self.app.get_care_history(limit=6):
            row = tk.Frame(hist, bg=pal["card"], padx=10, pady=6)
            row.pack(fill="x", pady=4)
            tk.Label(row, text=f"{req.get('request_type')}  [{req.get('status')}]  ({req.get('request_id')})", font=self.font_small, bg=pal["card"], fg=pal["text"]).pack(side="left")
            if req.get("status") == "PENDING":
                rid = str(req.get("request_id"))
                tk.Button(row, text="Acknowledge", font=self.font_small, bg=pal["success"], fg="#FFFFFF", relief="flat", command=lambda r=rid: self.app.acknowledge_care_request(r) and self.render_current_section()).pack(side="right")

    def _render_settings_view(self) -> None:
        pal = self._palette()
        lat = self.app.latency_profiler.summary()
        cal_summary = self.gaze_controller.cal_state.last_summary if self.gaze_controller else "Unavailable"
        cal_status = self.gaze_controller.cal_state.status_text if self.gaze_controller else ""
        model_id = self.gaze_controller.gaze_eng.active_backend if (self.gaze_controller and self.gaze_controller.gaze_eng) else "gazenet_v4_onnx"
        info_lines = [
            f"Camera: {self._camera_status_text} ({self.app.settings.camera_device})  |  FPS: {self.app.telemetry.fps:.1f}  |  RAM: {self.app.telemetry.ram_mb:.1f} MB",
            f"Model: {model_id} (7D Hybrid)  |  Layout: {self.app.settings.active_layout}  |  Gaze Qualified: {self.app.settings.gaze_qualified}",
            f"Calibration: {cal_summary}  ({cal_status})  |  Filter: {self.app.settings.filter_profile}  |  Sticky Focus: {self.app.settings.sticky_focus_enabled}",
            f"Latency Median/P95 (ms) — Capture: {lat['camera_capture_ms']['median_ms']:.1f}/{lat['camera_capture_ms']['p95_ms']:.1f} | Landmark: {lat['face_landmark_ms']['median_ms']:.1f}/{lat['face_landmark_ms']['p95_ms']:.1f} | V4: {lat['v4_onnx_ms']['median_ms']:.1f}/{lat['v4_onnx_ms']['p95_ms']:.1f} | Filter: {lat['cursor_filter_ms']['median_ms']:.3f}",
        ]
        for line in info_lines:
            tk.Label(self.body, text=line, font=self.font_small, bg=pal["surface"], fg=pal["text"], anchor="w", padx=16, pady=7).pack(fill="x", pady=3)

        cal_row = tk.Frame(self.body, bg=pal["bg"])
        cal_row.pack(fill="x", pady=8)
        tk.Button(cal_row, text="16-Point Calibration [C]", font=self.font_small, bg=pal["nav_active"], fg=pal["text"], padx=14, pady=8, relief="flat", command=lambda: self.start_calibration("full_16")).pack(side="left", padx=5)
        tk.Button(cal_row, text="4-Target Calibration [4]", font=self.font_small, bg=pal["card"], fg=pal["text"], padx=14, pady=8, relief="flat", command=lambda: self.start_calibration("four_target")).pack(side="left", padx=5)
        tk.Button(cal_row, text="Horizontal Calibration [H]", font=self.font_small, bg=pal["card"], fg=pal["text"], padx=14, pady=8, relief="flat", command=lambda: self.start_calibration("horizontal")).pack(side="left", padx=5)
        prev_lbl = "4-Card Mouse Preview: ON" if self.mouse_preview_four_card else "4-Card Mouse Preview: OFF"
        tk.Button(cal_row, text=prev_lbl, font=self.font_small, bg=pal["warn"] if self.mouse_preview_four_card else pal["card"], fg=pal["text"], padx=14, pady=8, relief="flat", command=self._toggle_mouse_preview).pack(side="right", padx=5)

        ctrl_row = tk.Frame(self.body, bg=pal["bg"])
        ctrl_row.pack(fill="x", pady=6)
        for prof in ("Original", "Balanced", "Stable", "Responsive"):
            active = prof == self.app.settings.filter_profile
            tk.Button(ctrl_row, text=prof, font=self.font_small, bg=pal["nav_active"] if active else pal["card"], fg=pal["text"], padx=14, pady=8, relief="flat", command=lambda p=prof: self.app.set_filter_profile(p) and self.render_current_section()).pack(side="left", padx=5)

        theme_row = tk.Frame(self.body, bg=pal["bg"])
        theme_row.pack(fill="x", pady=6)
        for th in ("navy_teal", "high_contrast", "light"):
            tk.Button(theme_row, text=f"Theme: {th}", font=self.font_small, bg=pal["surface"], fg=pal["text"], padx=12, pady=6, relief="flat", command=lambda t=th: self._set_theme(t)).pack(side="left", padx=5)
        for lang in ("en_hi", "en", "hi"):
            tk.Button(theme_row, text=f"Lang: {lang}", font=self.font_small, bg=pal["surface"], fg=pal["text"], padx=12, pady=6, relief="flat", command=lambda l=lang: self._set_language(l)).pack(side="left", padx=5)

        self._settings_preview_label = tk.Label(self.body, bg="#050B14", text="Camera Diagnostic Preview (Settings Only)", fg=pal["muted"], font=self.font_small)
        self._settings_preview_label.pack(fill="both", expand=True, pady=(8, 0))

    def _toggle_mouse_preview(self) -> None:
        self.mouse_preview_four_card = not self.mouse_preview_four_card
        self.render_current_section()

    def _set_theme(self, theme: str) -> None:
        self.theme_name = theme
        self.render_current_section()

    def _set_language(self, lang: str) -> None:
        self.app.settings.language = lang
        self.render_current_section()

    def run(self) -> None:
        """Start non-blocking camera worker and 25 Hz GUI refresh loop."""
        if self._camera_step_fn is not None:
            def _bg() -> None:
                while not self._stop_event.is_set():
                    try:
                        frame = self._camera_step_fn()
                        if frame is not None:
                            self._latest_preview_bgr = frame
                    except Exception as exc:
                        self._camera_status_text = f"WORKER ERROR: {exc}"
                    time.sleep(0.002)
            self._worker_thread = threading.Thread(target=_bg, daemon=True)
            self._worker_thread.start()

        def _tick() -> None:
            if self._stop_event.is_set():
                return
            gs = self._latest_gaze_state

            # Handle gaze-driven trigger (dwell completion) on GUI thread
            if gs.trigger_label is not None and not self.rest_eyes_paused:
                lbl = gs.trigger_label
                # Clear trigger immediately so it fires at most once
                self._latest_gaze_state = LiveGazeFrameState(
                    face_detected=gs.face_detected, eyes_open=gs.eyes_open, tracking_state=gs.tracking_state,
                    confidence=gs.confidence, raw_xy=gs.raw_xy, calibrated_xy=gs.calibrated_xy,
                    filtered_xy=gs.filtered_xy, visual_xy=gs.visual_xy, active_target=gs.active_target,
                    dwell_progress=0.0, trigger_label=None, gaze_latency_ms=gs.gaze_latency_ms, error=gs.error,
                )
                if self.confirmation_target is not None:
                    if lbl == "Confirm":
                        self.confirm_pending(source="gaze")
                    elif lbl == "Cancel":
                        self.cancel_confirmation(reason="gaze_cancel")
                else:
                    self.begin_confirmation(lbl)

            if self.confirmation_target is not None:
                elapsed = time.monotonic() - self.confirmation_started_s
                if elapsed >= self.app.settings.confirmation_timeout_s:
                    self.cancel_confirmation(reason="timeout")
                elif gs.tracking_state == "TRACKING_LOST":
                    self.cancel_confirmation(reason="tracking_loss")

            if self.app.active_section == "ASK":
                cs = self.gaze_controller.cal_state if self.gaze_controller is not None else None
                cal_sig = (cs.active, cs.stage, cs.target_index, cs.samples_collected, cs.sampling, cs.status_text) if cs is not None else None
                vis_xy = gs.visual_xy or gs.filtered_xy
                cur_px = (round(vis_xy[0], 3), round(vis_xy[1], 3)) if vis_xy is not None else None
                rem_t = round(max(0.0, self.app.settings.confirmation_timeout_s - (time.monotonic() - self.confirmation_started_s)), 1) if self.confirmation_target is not None else None
                draw_sig = (
                    cal_sig,
                    self.rest_eyes_paused,
                    self.confirmation_target,
                    rem_t,
                    self.ask_page,
                    self._cards_per_page(),
                    gs.active_target,
                    round(gs.dwell_progress, 2),
                    gs.tracking_state,
                    cur_px,
                    self.app.settings.minimal_cursor,
                )
                if draw_sig != self._last_ask_draw_sig:
                    self._last_ask_draw_sig = draw_sig
                    self._redraw_ask_canvas()
            elif self.app.active_section == "DRIVE":
                cur_sim = (self.app.drive_command.value, self.app.estop_latched)
                if cur_sim != self._last_sim_state:
                    self._draw_drive_sim_canvas()
                    self._last_sim_state = cur_sim
                if self._drive_preview_label is not None and self._drive_preview_label.winfo_exists() and self._latest_preview_bgr is not None:
                    vis_bgr = self._render_hand_skeleton_frame(self._latest_preview_bgr, self.app.last_hand_pred)
                    vis_rgb = cv2.cvtColor(cv2.resize(vis_bgr, (640, 480)), cv2.COLOR_BGR2RGB)
                    self._preview_photo = ImageTk.PhotoImage(Image.fromarray(vis_rgb))
                    self._drive_preview_label.configure(image=self._preview_photo, text="")
            elif self.app.active_section == "SETTINGS":
                if self._settings_preview_label is not None and self._settings_preview_label.winfo_exists() and self._latest_preview_bgr is not None:
                    vis_rgb = cv2.cvtColor(cv2.resize(cv2.flip(self._latest_preview_bgr, 1), (320, 240)), cv2.COLOR_BGR2RGB)
                    self._preview_photo = ImageTk.PhotoImage(Image.fromarray(vis_rgb))
                    self._settings_preview_label.configure(image=self._preview_photo, text="")

            self._refresh_footer()
            self.root.after(40, _tick)

        self.root.after(40, _tick)
        try:
            self.root.mainloop()
        finally:
            self._stop_event.set()
            if self._worker_thread is not None:
                self._worker_thread.join(timeout=1.5)

    def close(self) -> None:
        self._stop_event.set()
        try:
            self.root.destroy()
        except Exception:
            pass
