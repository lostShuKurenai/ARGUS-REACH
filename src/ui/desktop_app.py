"""Tkinter Canvas frontend for the unified ARGUS Reach demos."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
import math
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
from src.runtime.live_gaze_controller import LiveGazeController, LiveGazeFrameState
from src.runtime.sticky_focus import StickyTargetRect
from src.iot.care_launcher import open_url_in_brave_once
from src.runtime.unified_app import ASK_LOCAL_LABELS, ASK_PAGE_GROUPS, ASK_SIX_PAGES, SECTIONS, ArgusUnifiedApp, ask_label_hi

THEMES: Dict[str, Dict[str, str]] = {
    "navy_teal": {
        "bg": "#0F1724",
        "surface": "#0F1724",
        "nav": "#192636",
        "nav_active": "#144456",
        "card": "#182436",
        "card_active": "#123D50",
        "card_border": "#304055",
        "next_card": "#182436",
        "accent": "#144456",
        "accent_bright": "#22D3EE",
        "text": "#F8FAFC",
        "hindi": "#94A3B8",
        "muted": "#94A3B8",
        "danger": "#F87171",
        "warn": "#D97706",
        "success": "#34D399",
    },
    "high_contrast": {
        "bg": "#000000",
        "surface": "#111827",
        "nav": "#111827",
        "nav_active": "#1E3A8A",
        "card": "#1F2937",
        "card_active": "#123D50",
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
        "nav_active": "#BCE4EE",
        "card": "#F8FAFC",
        "card_active": "#CBECF4",
        "card_border": "#8299AF",
        "next_card": "#F8FAFC",
        "accent": "#0E7490",
        "accent_bright": "#155E75",
        "text": "#0F172A",
        "hindi": "#334155",
        "muted": "#475569",
        "danger": "#F87171",
        "warn": "#D97706",
        "success": "#34D399",
    },
}

ASK_HORIZONTAL_ITEMS = tuple(label for _, labels in ASK_PAGE_GROUPS for label in labels)
HINDI_ONLY_MAP = {**{label: ask_label_hi(label) for label in ASK_HORIZONTAL_ITEMS}, **ASK_LOCAL_LABELS}
CONFIRMATION_QUESTIONS = {
    "Water": ("Do you need water?", "क्या आपको पानी चाहिए?"),
    "Food": ("Do you need food?", "क्या आपको खाना चाहिए?"),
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
        theme: str = "navy_teal",
        fullscreen: bool = False,
        camera_step_fn: Optional[Callable[[], Optional[np.ndarray]]] = None,
        gaze_controller: Optional[LiveGazeController] = None,
        preview_if_unqualified: bool = False,
    ) -> None:
        self.app = app
        self.theme_name = theme if theme in THEMES else "navy_teal"
        self.fullscreen = bool(fullscreen)
        self._camera_step_fn = camera_step_fn
        self.gaze_controller = gaze_controller

        self.root = tk.Tk()
        self.root.title("ARGUS Reach — Assistive Communication & Mobility Control")
        self.root.geometry("1280x840")
        self.root.minsize(900, 650)
        if self.fullscreen:
            self.root.attributes("-fullscreen", True)

        self.ui_font_family = "DejaVu Sans"
        self.font_title = tkfont.Font(family=self.ui_font_family, size=-29, weight="bold")
        self.font_section = tkfont.Font(family=self.ui_font_family, size=-21, weight="bold")
        self.font_card = tkfont.Font(family=self.ui_font_family, size=-24, weight="bold")
        self.font_hindi = tkfont.Font(family="Noto Sans Devanagari", size=-18)
        self.font_sub = tkfont.Font(family=self.ui_font_family, size=-16)
        self.font_small = tkfont.Font(family=self.ui_font_family, size=-14)
        self._hindi_bitmaps: Dict[Tuple[str, str], ImageTk.PhotoImage] = {}
        self._hindi_face = None
        if features.check_feature("raqm"):
            try:
                filename = subprocess.check_output(
                    ["fc-match", "-f", "%{file}", "Noto Sans Devanagari"], text=True, timeout=1,
                )
                self._hindi_face = ImageFont.truetype(filename, 18, layout_engine=ImageFont.Layout.RAQM)
            except (OSError, subprocess.SubprocessError):
                pass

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
        self._displayed_frame: Optional[np.ndarray] = None
        self._preview_size = (0, 0)
        self._stop_event = threading.Event()
        self._worker_thread: Optional[threading.Thread] = None
        self._dispatch_executor: Optional[ThreadPoolExecutor] = None
        self._pending_dispatch: Optional[Tuple[str, Future[bool]]] = None
        self._last_sim_state: Optional[Tuple[str, bool]] = None
        self._last_nav_advance_s = 0.0
        self._latest_gaze_state = LiveGazeFrameState()
        self._camera_status_text = "CAMERA WAITING"
        self._gaze_lock = threading.Lock()
        self._gaze_revision = 0
        self._gaze_targets: Tuple[StickyTargetRect, ...] = ()
        self._gaze_confirmation: Optional[str] = None
        self._gaze_release_rect: Optional[StickyTargetRect] = None
        self._gaze_trigger: Optional[str] = None
        self.mouse_preview_four_card = False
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
        self.nav_canvases: Dict[str, tk.Canvas] = {}

        self._build_shell()
        self._bind_keys()
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.render_current_section()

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
        self.header = tk.Frame(self.root, bg=pal["bg"], padx=8, pady=12)
        self.header.pack(fill="x", side="top")
        top_row = tk.Frame(self.header, bg=pal["bg"])
        top_row.pack(fill="x")
        badge = tk.Canvas(top_row, width=52, height=52, bg=pal["bg"], highlightthickness=0)
        badge.pack(side="left", padx=(0, 10))
        _draw_rounded_rect(badge, 1, 1, 51, 51, radius=15, fill="#135F74", outline="", width=0)
        _draw_vector_icon(badge, "EYE_BADGE", 26, 26, 14, "#A5F3FC")
        brand = tk.Frame(top_row, bg=pal["bg"])
        brand.pack(side="left")
        brand_title = self._label(brand, "ARGUS REACH", self.font_section, background="bg")
        brand_title.pack(anchor="w")
        brand_subtitle = self._label(brand, "Assistive communication", self.font_small, tone="muted", background="bg")
        brand_subtitle.pack(anchor="w")
        self.status_canvas = tk.Canvas(top_row, width=220, height=30, bg=pal["bg"], highlightthickness=0)
        self.status_canvas.pack(side="right")
        self._status_dot = self.status_canvas.create_oval(0, 0, 0, 0, outline="")
        self._status_text = self.status_canvas.create_text(214, 15, anchor="e", font=self.font_small)

        nav_holder = tk.Frame(self.header, bg=pal["bg"])
        nav_holder.pack(fill="x", pady=(13, 23))
        for i, section in enumerate(SECTIONS):
            nav_holder.columnconfigure(i, weight=1, uniform="nav")
            nc = tk.Canvas(nav_holder, height=67, bg=pal["bg"], highlightthickness=0, cursor="hand2", takefocus=True)
            nc.grid(row=0, column=i, sticky="ew", padx=(0 if i == 0 else 2, 0 if i == 3 else 2))
            for event in ("<Configure>", "<FocusIn>", "<FocusOut>"):
                nc.bind(event, lambda _e: self._draw_nav_cards())
            for event in ("<Button-1>", "<Return>", "<space>"):
                nc.bind(event, lambda _e, sec=section: self.select_section(sec))
            self.nav_canvases[section] = nc
        self._separator = tk.Frame(self.header, bg=pal["card_border"], height=1)
        self._separator.pack(fill="x")
        self.estop_banner = tk.Label(self.root, font=self.font_sub, fg="#FFFFFF", pady=5)
        self.footer = tk.Frame(self.root, bg=pal["bg"], padx=8, pady=5)
        self.footer.pack(fill="x", side="bottom")
        self.footer_lbl = self._label(self.footer, "", self.font_small, tone="muted", background="bg")
        self.footer_lbl.pack(side="left")
        self.footer_right_lbl = self._label(self.footer, "", self.font_small, tone="muted", background="bg")
        self.footer_right_lbl.pack(side="right")
        self.body = tk.Frame(self.root, bg=pal["bg"], padx=8)
        self.body.pack(fill="both", expand=True)
        self._shell_backgrounds = (top_row, badge, brand, nav_holder)
        self._shell_labels = (brand_title, brand_subtitle, self.footer_lbl, self.footer_right_lbl)

    def _draw_nav_cards(self) -> None:
        pal = self._palette()
        focused = self.root.focus_get()
        for section, c in self.nav_canvases.items():
            w, h = c.winfo_width(), c.winfo_height()
            if w < 2 or h < 2:
                continue
            c.configure(bg=pal["bg"])
            c.delete("all")
            active = section == self.app.active_section
            _draw_rounded_rect(c, 1, 1, w - 1, h - 1, radius=15,
                               fill=pal["nav_active"] if active else pal["nav"],
                               outline=pal["accent_bright"] if focused is c else "", width=1)
            _draw_vector_icon(c, section, w / 2, 20, 10, pal["accent_bright"] if active else pal["muted"])
            c.create_text(w / 2, 47, text=section.title(), fill=pal["text"], font=self.font_sub)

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
            self.cancel_confirmation(reason="calibration_started")
            self.gaze_controller.start_calibration(mode)
            self.render_current_section()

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
            self._drive_armed = False
            self._drive_sample = None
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
        for child in self.body.winfo_children():
            child.destroy()
        self._card_bounds_norm = []
        self._publish_gaze_targets(())

    def _gaze_layout(self) -> str:
        settings = self.app.settings
        if not settings.gaze_qualified or settings.active_layout not in settings.qualified_layouts:
            return ""
        return settings.active_layout

    def _previewing(self) -> bool:
        return self.mouse_preview_four_card or (
            self._preview_if_unqualified and not self._gaze_layout() and not self._preview_dismissed
        )

    def _cards_per_page(self) -> int:
        return 4 if self._previewing() or self._gaze_layout() in ("reach3", "focus4", "continuous") else 2

    def _interaction_mode(self) -> str:
        if self._previewing():
            return "SIMULATED preview"
        layout = self._gaze_layout()
        if not layout:
            return "Mouse and keyboard · Calibration required"
        return "Four-card gaze" if self._cards_per_page() == 4 else "Horizontal gaze"

    def _has_critical_error(self) -> bool:
        return any(word in self._camera_status_text.upper() for word in ("ERROR", "FAILED", "OFFLINE"))

    def _refresh_footer(self) -> None:
        pal = self._palette()
        section = self.app.active_section
        gs = self._latest_gaze_state
        if self._has_critical_error():
            status, color = "Camera unavailable", pal["danger"]
        elif section == "DRIVE":
            active = self._camera_status_text == "CAMERA ACTIVE" and bool(
                self.app.last_hand_pred and self.app.last_hand_pred.hand_detected
            )
            status = "Hand tracking active" if active else "Hand tracking standby"
            color = pal["success"] if active else pal["muted"]
        elif section != "ASK":
            status, color = "Eye tracking standby", pal["muted"]
        elif self.rest_eyes_paused:
            status, color = "Eyes resting", pal["warn"]
        else:
            status, color = {
                "ACTIVE": ("Tracking active", pal["success"]),
                "CALIBRATING": ("Calibrating", pal["accent_bright"]),
            }.get(gs.tracking_state, ("Tracking standby", pal["muted"]))
        signature = (status, color, pal["bg"])
        if signature != self._status_signature:
            self._status_signature = signature
            self.status_canvas.configure(bg=pal["bg"])
            self.status_canvas.itemconfigure(self._status_dot, fill=color)
            x = 214 - self.font_small.measure(status)
            self.status_canvas.coords(self._status_dot, x - 16, 10, x - 6, 20)
            self.status_canvas.itemconfigure(self._status_text, text=status, fill=color)

        if section == "ASK":
            per_page = self._cards_per_page()
            total = len(ASK_SIX_PAGES) if per_page == 4 else len(ASK_HORIZONTAL_ITEMS)
            category = ASK_PAGE_GROUPS[self.ask_page % total][0] if per_page == 4 else "Horizontal"
            left = self.app.ask_feedback or f"{category} · Page {self.ask_page % total + 1} of {total}"
            if self._pending_dispatch:
                left = f"Sending {self._pending_dispatch[0]} to Care…"
            right = self._interaction_mode()
            if self.app.demo_mode and not self._previewing():
                right += " · Demo mode"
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
            self.estop_banner.configure(text="EMERGENCY STOP LATCHED  ·  Reset in Drive [R]", bg="#701F30")
            if not self.estop_banner.winfo_manager():
                self.estop_banner.pack(fill="x", before=self.body)
        elif self.estop_banner.winfo_manager():
            self.estop_banner.pack_forget()

    def render_current_section(self) -> None:
        pal = self._palette()
        self.root.configure(bg=pal["bg"])
        for widget in (self.header, self.body, self.footer, *self._shell_backgrounds):
            widget.configure(bg=pal["bg"])
        self._separator.configure(bg=pal["card_border"])
        for widget, fg in zip(self._shell_labels, (pal["text"], pal["muted"], pal["muted"], pal["muted"])):
            widget.configure(bg=pal["bg"], fg=fg)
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
        self._ask_header.pack(fill="x", pady=(6, 12))
        copy = tk.Frame(self._ask_header, bg=pal["bg"])
        copy.pack(side="left")
        self._label(copy, "What do you need?", self.font_section, background="bg").pack(anchor="w")
        self._ask_hint = self._label(copy, "", self.font_sub, tone="muted", background="bg")
        self._ask_hint.pack(anchor="w", pady=(4, 0))
        for label, command, width in (
            ("Resume" if self.rest_eyes_paused else "Rest Eyes", self._toggle_rest_eyes, 90),
            ("Calibrate", lambda: self.start_calibration("full_16"), 85),
            ("Use live mode" if self._previewing() else "4-card preview", self._toggle_mouse_preview, 124),
        ):
            button = self._button(self._ask_header, label, command, width=width)
            button.pack(side="right", padx=(8, 0))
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
            targets = self._gaze_targets if self._gaze_release_rect is None else ()
            return self._gaze_revision, targets, self._gaze_confirmation is not None

    def _require_release(self, label: str, *, horizontal: bool = False) -> None:
        rect = next((r for r in self._card_bounds_norm if r.label == label), None)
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
        overlay = calibrating or self.rest_eyes_paused or self.confirmation_target is not None
        if overlay and self._ask_header.winfo_manager():
            self._ask_header.pack_forget()
        elif not overlay and not self._ask_header.winfo_manager():
            self._ask_header.pack(fill="x", pady=(6, 12), before=c)
        w, h = c.winfo_width(), c.winfo_height()
        if w < 2 or h < 2:
            return
        signature = (w, h, self.theme_name, calibrating, self.rest_eyes_paused, self.confirmation_target,
                     self.ask_page, self._cards_per_page(), self._interaction_mode(), self.app.settings.language)
        if signature != self._ask_geometry:
            self._ask_geometry = signature
            self._build_ask_items(c, w, h, calibrating)
        self._update_ask_items(c, w, h, calibration if calibrating else None)

    def _build_ask_items(self, c: tk.Canvas, w: int, h: int, calibrating: bool) -> None:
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
            c.create_oval(0, 0, 0, 0, outline=pal["accent_bright"], width=2, state="hidden"),
            c.create_oval(0, 0, 0, 0, fill=pal["text"], outline="", state="hidden"),
        )
        self._cal_items = ()
        if calibrating:
            self._cal_items = (
                c.create_text(w / 2, 32, fill=pal["accent_bright"], font=self.font_section),
                c.create_text(w / 2, 62, fill=pal["text"], font=self.font_sub),
                c.create_oval(0, 0, 0, 0, width=4),
                c.create_oval(0, 0, 0, 0, fill=pal["text"], outline=""),
            )
        elif self.rest_eyes_paused:
            c.create_text(w / 2, h * .42, text="Eyes resting", fill=pal["text"], font=self.font_title)
            c.create_text(w / 2, h * .52, text="Click to resume or press Enter", fill=pal["muted"], font=self.font_sub)
        elif self.confirmation_target:
            self._build_confirmation(c, w, h)
        else:
            preview = self._previewing()
            self._preview_button.itemconfigure("caption", text="Use live mode" if preview else "4-card preview")
            self._ask_hint.configure(text="Choose an option with the mouse or keyboard." if preview or not self._gaze_layout()
                                     else "Look at an option to select it.")
            gap = 10
            half = (w - gap) / 2
            if self._cards_per_page() == 4:
                height = (h - gap - 2) / 2
                labels = ASK_SIX_PAGES[self.ask_page % len(ASK_SIX_PAGES)]
                for i, label in enumerate(labels):
                    row, col = divmod(i, 2)
                    x, y = 1 + col * (half + gap), 1 + row * (height + gap)
                    self._build_card(c, label, (x, y, x + half - 2, y + height), w, h)
            else:
                label = ASK_HORIZONTAL_ITEMS[self.ask_page % len(ASK_HORIZONTAL_ITEMS)]
                height = min(224, h - 4)
                y = (h - height) / 2
                for x, name in ((1, label), (half + gap + 1, "Next")):
                    self._build_card(c, name, (x, y, x + half - 2, y + height), w, h)
        targets = tuple(self._card_bounds_norm) if self._gaze_layout() and not self._previewing() else ()
        if self.confirmation_target:
            # Confirmation accepts a horizontal choice for either calibration mode.
            targets = tuple(StickyTargetRect(r.label, r.x1, 0.0, r.x2, 1.0) for r in targets)
        self._publish_gaze_targets(targets)
        for item in self._cursor:
            c.tag_raise(item)

    def _build_confirmation(self, c: tk.Canvas, w: int, h: int) -> None:
        pal = self._palette()
        label = self.confirmation_target
        panel_h = min(h - 4, 500)
        y = (h - panel_h) / 2
        cy = y + panel_h * .14
        c.create_oval(w / 2 - 38, cy - 38, w / 2 + 38, cy + 38, fill=pal["card_active"], outline="")
        _draw_vector_icon(c, label, w / 2, cy, 20, pal["accent_bright"])
        en, hi = CONFIRMATION_QUESTIONS[label]
        c.create_text(w / 2, y + panel_h * .28, text=en, fill=pal["text"], font=self.font_title)
        self._draw_hindi(c, w / 2, y + panel_h * .366, hi, pal["text"])
        c.create_text(w / 2, y + panel_h * .44, text=("Choose Confirm or Cancel" if self._previewing() or not self._gaze_layout()
                                                     else "Look at Confirm or Cancel"), fill=pal["muted"], font=self.font_sub)
        for x1, x2, name in ((1, w / 2 - 7, "Confirm"), (w / 2 + 7, w - 1, "Cancel")):
            self._build_card(c, name, (x1, y + panel_h * .525, x2, y + panel_h * .885), w, h)
        self._countdown = c.create_text(w / 2, y + panel_h * .945, fill=pal["muted"], font=self.font_sub)

    def _build_card(self, c: tk.Canvas, label: str, box: Tuple[float, float, float, float], w: int, h: int) -> None:
        pal = self._palette()
        x1, y1, x2, y2 = box
        height = y2 - y1
        cx = (x1 + x2) / 2
        confirming = label in ("Confirm", "Cancel")
        accent = pal["success"] if label == "Confirm" else pal["danger"] if confirming else pal["accent_bright"]
        fill = pal["card"]
        if confirming:
            if self.theme_name == "light":
                fill = "#DCFCE7" if label == "Confirm" else "#FFE4E6"
            else:
                fill = "#10372D" if label == "Confirm" else "#361E28"
        border = accent if confirming else pal["card_border"]
        icon_color = accent if confirming else pal["muted"]
        shape = _draw_rounded_rect(c, *box, radius=24, fill=fill, outline=border, width=1)
        before_icon = c.find_all()[-1]
        _draw_vector_icon(c, label, cx, y1 + min(height * .22, 55), min(20, height * .125), icon_color)
        icons = tuple(
            (item, option)
            for item in c.find_all() if item > before_icon
            for option in ("fill", "outline") if option in c.itemconfigure(item) and c.itemcget(item, option) == icon_color
        )
        if self.app.settings.language != "hi" or confirming:
            c.create_text(cx, y1 + height * .48, text=label, fill=pal["text"], font=self.font_card)
        if self.app.settings.language != "en" or confirming:
            hindi_y = y1 + height * (.48 if self.app.settings.language == "hi" and not confirming else .715)
            self._draw_hindi(c, cx, hindi_y, HINDI_ONLY_MAP[label], pal["hindi"])
        pad = 22 if confirming else min(40, (x2 - x1) * .10)
        track = "#255346" if label == "Confirm" else "#59303B" if confirming else "#293C4D"
        bar = (x1 + pad, y2 - min(23, height * .12), x2 - pad)
        c.create_line(bar[0], bar[1], bar[2], bar[1], fill=track, width=6, capstyle=tk.ROUND)
        progress = c.create_line(0, 0, 0, 0, fill=accent, width=6, capstyle=tk.ROUND, state="hidden")
        self._cards[label] = (shape, icons, progress, bar, fill, border, icon_color, accent)
        self._card_bounds_norm.append(StickyTargetRect(label, x1 / w, y1 / h, x2 / w, y2 / h))

    def _update_ask_items(self, c: tk.Canvas, w: int, h: int, calibration: Any) -> None:
        gs = self._latest_gaze_state
        if calibration:
            title, hint, ring, center = self._cal_items
            status = (calibration.mode, calibration.stage, calibration.target_index, calibration.target_xy,
                      calibration.total_targets, calibration.status_text, calibration.samples_collected,
                      calibration.samples_needed, calibration.sampling)
            if status != self._cal_signature:
                self._cal_signature = status
                x, y = calibration.target_xy[0] * w, calibration.target_xy[1] * h
                c.itemconfigure(title, text=f"Eye calibration · {calibration.stage} {calibration.target_index + 1}/{calibration.total_targets}")
                c.itemconfigure(hint, text=f"{calibration.status_text}  ·  {calibration.samples_collected}/{calibration.samples_needed} samples  ·  Esc to cancel")
                c.coords(ring, x - 26, y - 26, x + 26, y + 26)
                c.itemconfigure(ring, outline=self._palette()["accent_bright"] if calibration.sampling else self._palette()["warn"])
                c.coords(center, x - 8, y - 8, x + 8, y + 8)
            return
        gaze_enabled = bool(self._gaze_layout()) and not self._previewing()
        focused = (gs.active_target if gaze_enabled else None) or self._keyboard_card
        for label, (shape, icons, progress, (x1, y, x2), fill, border, icon, accent) in self._cards.items():
            active = focused == label
            if self._card_focus is None or label in (focused, self._card_focus):
                if focused != self._card_focus or self._card_focus is None:
                    c.itemconfigure(shape, fill=self._palette()["card_active"] if active and not self.confirmation_target else fill,
                                    outline=accent if active else border, width=2 if active else 1)
                    for item, option in icons:
                        c.itemconfigure(item, {option: accent if active else icon})
            amount = round(gs.dwell_progress, 2) if gaze_enabled and gs.active_target == label else 0.0
            previous = self._card_progress
            if previous is None or previous != (gs.active_target, round(gs.dwell_progress, 2)):
                c.itemconfigure(progress, state="normal" if amount else "hidden")
                if amount:
                    c.coords(progress, x1, y, x1 + (x2 - x1) * amount, y)
        self._card_focus = focused or ""
        self._card_progress = (gs.active_target, round(gs.dwell_progress, 2))
        if self._countdown is not None:
            seconds = max(0, math.ceil(self.app.settings.confirmation_timeout_s - (time.monotonic() - self.confirmation_started_s)))
            value = f"Confirmation expires automatically in {seconds}s."
            if c.itemcget(self._countdown, "text") != value:
                c.itemconfigure(self._countdown, text=value)
        xy = gs.visual_xy or gs.filtered_xy
        visible = xy if gaze_enabled and self._cards and gs.tracking_state == "ACTIVE" and not self.app.settings.minimal_cursor else None
        if visible != self._cursor_xy:
            self._cursor_xy = visible
            for item, radius in zip(self._cursor, (10, 3)):
                if visible:
                    x, y = visible[0] * w, visible[1] * h
                    c.coords(item, x - radius, y - radius, x + radius, y + radius)
                c.itemconfigure(item, state="normal" if visible else "hidden")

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
        self.app.ask_feedback = ""
        self._reset_ask_dwell()
        self._redraw_ask_canvas()

    def _reset_ask_dwell(self) -> None:
        self.app.sticky_focus.reset()
        if self.gaze_controller is not None:
            self.gaze_controller.reset_dwell()

    def _toggle_rest_eyes(self) -> None:
        self.rest_eyes_paused = not self.rest_eyes_paused
        self.cancel_confirmation(reason="eyes_resting")
        self.render_current_section()
        self._ask_canvas.focus_set()

    def begin_confirmation(self, label: str, *, source: str = "ui_click") -> None:
        if source == "gaze" and (self._previewing() or not self._gaze_layout()):
            return
        if label in ("Next", "Previous"):
            if source == "gaze":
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
                width: int = 126, tone: str = "text", selected: bool = False, background: str = "bg") -> tk.Canvas:
        pal = self._palette()
        c = tk.Canvas(parent, width=width, height=38, bg=pal[background], highlightthickness=0,
                      takefocus=True, cursor="hand2")
        border = pal["danger"] if tone == "danger" else pal["card_border"]
        fill = "#43212C" if tone == "danger" else pal["nav_active"] if selected else pal["nav"]
        shape = _draw_rounded_rect(c, 1, 1, width - 1, 37, radius=10, fill=fill, outline=border, width=1)
        c.create_text(width / 2, 19, text=text, font=self.font_small, fill=pal[tone], tags=("caption",))
        for key in ("<Button-1>", "<Return>", "<space>"):
            c.bind(key, lambda _e: (command(), "break")[1])
        c.bind("<FocusIn>", lambda _e: c.itemconfigure(shape, outline=pal["accent_bright"], width=2))
        c.bind("<FocusOut>", lambda _e: c.itemconfigure(shape, outline=border, width=1))
        return c

    def _panel(self, parent: tk.Misc, *, padding: int = 14) -> tk.Frame:
        pal = self._palette()
        return tk.Frame(parent, bg=pal["card"], padx=padding, pady=padding,
                        highlightthickness=1, highlightbackground=pal["card_border"])

    def _section_heading(self, title: str, description: str) -> None:
        self._label(self.body, title, self.font_section, background="bg").pack(anchor="w", pady=(4, 3))
        self._label(self.body, description, self.font_sub, tone="muted", background="bg").pack(anchor="w", pady=(0, 10))

    def _render_drive_view(self) -> None:
        pal = self._palette()
        self._section_heading("Drive", "SIMULATED mobility · Show one hand to the camera")
        top = tk.Frame(self.body, bg=pal["bg"])
        top.pack(fill="both", expand=True)
        top.columnconfigure(0, weight=3, uniform="drive")
        top.columnconfigure(1, weight=2, uniform="drive")
        top.rowconfigure(0, weight=1)
        camera = self._panel(top)
        camera.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        self._label(camera, "Webcam preview", self.font_sub).pack(anchor="w")
        self._drive_preview_label = tk.Canvas(camera, bg="#091321", highlightthickness=0, width=1, height=1)
        self._drive_preview_label.pack(fill="both", expand=True, pady=(8, 8))
        self._drive_image = self._drive_preview_label.create_image(0, 0)
        self._drive_placeholder = self._drive_preview_label.create_text(0, 0, fill=pal["muted"], font=self.font_sub)
        self._drive_details = self._label(camera, "", self.font_small)
        self._drive_details.pack(fill="x")
        self._drive_metrics = self._label(camera, "", self.font_small, tone="muted")
        self._drive_metrics.pack(fill="x", pady=(4, 0))
        self._displayed_frame = None
        self._preview_size = (0, 0)

        controls = self._panel(top)
        controls.grid(row=0, column=1, sticky="nsew")
        self._label(controls, "Virtual wheelchair", self.font_sub).pack(anchor="w")
        self._drive_sim_canvas = tk.Canvas(controls, bg=pal["card"], width=1, height=1, highlightthickness=0)
        self._drive_sim_canvas.pack(fill="both", expand=True)
        self._drive_sim_canvas.bind("<Configure>", lambda _e: self._draw_drive_sim_canvas())
        self._label(controls, "Gesture guide", self.font_sub).pack(anchor="w", pady=(4, 4))
        self._label(
            controls, "Point up / down        Forward / Reverse\n"
                      "Point left / right       Left / Right\n"
                      "Open palm                STOP\n"
                      "Closed fist                Emergency STOP",
            self.font_small, tone="muted",
        ).pack(anchor="w")
        row = tk.Frame(controls, bg=pal["card"])
        row.pack(fill="x", pady=(12, 0))
        self._drive_arm_button = self._button(row, "Disarm" if self._drive_armed else "Arm simulation",
                                              self._toggle_drive_arm, width=108, background="card", selected=True)
        self._drive_arm_button.pack(side="left")
        self._button(row, "Emergency STOP", self._stop_drive, width=119, tone="danger",
                     background="card").pack(side="left", padx=6)
        self._button(row, "Reset E-STOP", self._reset_drive, width=91, background="card").pack(side="left")
        self._last_sim_state = None
        self._update_drive_view()

    def _toggle_drive_arm(self) -> None:
        if not self.app.estop_latched:
            self.app.drive_command = type(self.app.drive_command).STOP
            self._drive_armed = not self._drive_armed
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
        cmd = self._virtual_movement()
        signature = (cmd, self.app.estop_latched, self._drive_armed, w, h)
        if signature == self._last_sim_state:
            return
        self._last_sim_state = signature
        c.delete("all")
        pal = self._palette()
        cx, cy = w / 2, max(29, (h - 35) / 2)
        r = max(13, min(cy * .64, 46))
        color = pal["danger"] if self.app.estop_latched else pal["success"] if cmd != "STOP" else pal["muted"]
        for axis in ((cx - r * 1.6, cy, cx + r * 1.6, cy), (cx, cy - r * 1.42, cx, cy + r * 1.42)):
            c.create_line(*axis, fill=pal["card_border"], width=2)
        c.create_oval(cx - r, cy - r, cx + r, cy + r, fill=pal["nav"], outline=color, width=2)
        dx, dy = {"FORWARD": (0, -1), "BACKWARD": (0, 1), "LEFT": (-1, 0), "RIGHT": (1, 0)}.get(cmd, (0, 0))
        if dx or dy:
            c.create_line(cx, cy, cx + dx * r * .8, cy + dy * r * .8, fill=color, width=4, arrow=tk.LAST)
        else:
            c.create_rectangle(cx - 5, cy - 5, cx + 5, cy + 5, outline="", fill=color)
        movement = "STOP · E-STOP latched" if self.app.estop_latched else (
            cmd if self._drive_armed else "STOP · Disarmed"
        )
        c.create_text(cx, h - 14, text=movement, fill=color, font=self.font_sub)

    def _update_drive_view(self) -> None:
        active = self._camera_status_text == "CAMERA ACTIVE"
        frame, pred = self._drive_sample if active and self._drive_sample is not None else (None, None)
        if self.app.estop_latched and self._drive_armed:
            self._drive_armed = False
            self._drive_arm_button.itemconfigure("caption", text="Arm simulation")
        self._draw_drive_sim_canvas()
        if not active or pred is None or not pred.hand_detected:
            gesture = "No hand detected"
        elif pred.rejected_reason == "multi_hand_ambiguity":
            gesture = "Use only one hand"
        else:
            gesture = f"{pred.stable_label.replace('_', ' ').capitalize()}  ·  {pred.handedness}  ·  {pred.confidence:.0%} confidence"
        telemetry = self.app.telemetry
        for widget, value in (
            (self._drive_details, f"Detected gesture   {gesture}"),
            (self._drive_metrics, f"{telemetry.fps:.1f} FPS   ·   {telemetry.hand_latency_ms:.1f} ms inference"),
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
        vis = self._render_hand_skeleton_frame(frame, pred, include_status=False)
        src_h, src_w = vis.shape[:2]
        scale = min(w / src_w, h / src_h)
        dims = (max(1, round(src_w * scale)), max(1, round(src_h * scale)))
        rgb = cv2.cvtColor(cv2.resize(vis, dims, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
        self._preview_photo = ImageTk.PhotoImage(Image.fromarray(rgb), master=self.root)
        c.coords(self._drive_image, w / 2, h / 2)
        c.itemconfigure(self._drive_image, image=self._preview_photo, state="normal")
        c.itemconfigure(self._drive_placeholder, state="hidden")

    def _render_hand_skeleton_frame(self, frame_bgr: np.ndarray, pred: Optional[HandGesturePrediction], *, include_status: bool = True) -> np.ndarray:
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
        self._section_heading("Care", "Local caregiver dashboard")
        connection = self._panel(self.body)
        connection.pack(fill="x")
        self._label(connection, "Dashboard URL", self.font_small, tone="muted").pack(anchor="w")
        self._label(connection, care.local_url or "Unavailable", self.font_section).pack(anchor="w", pady=(4, 6))
        if care.lan_url:
            self._label(connection, f"LAN · {care.lan_url}", self.font_small, tone="muted").pack(anchor="w")
        self._care_status = self._label(connection, "", self.font_small, tone="muted")
        self._care_status.pack(anchor="w")
        row = tk.Frame(connection, bg=pal["card"])
        row.pack(fill="x", pady=(9, 0))
        self._button(row, "Open in Brave", self._open_care, width=121, selected=True, background="card").pack(side="left")
        self._button(row, "Copy URL", lambda: self._copy_to_clipboard(self.app.copy_care_url(), "Dashboard URL copied."),
                     width=90, background="card").pack(side="left", padx=8)
        if care.access_token:
            self._button(row, "Copy sign-in token",
                         lambda: self._copy_to_clipboard(self.app.copy_care_token(), "Sign-in token copied."),
                         width=146, background="card").pack(side="left")
        self._care_message = self._label(row, "", self.font_small, tone="muted")
        self._care_message.pack(side="left", padx=8)

        activity = self._panel(self.body)
        activity.pack(fill="x", pady=(10, 0))
        self._label(activity, "Latest requests", self.font_sub).pack(anchor="w")
        self._care_rows = tk.Frame(activity, bg=pal["card"])
        self._care_rows.pack(fill="x", pady=(6, 0))
        self._care_signature = None
        self._update_care_view()

    def _update_care_view(self) -> None:
        connected = self.app.care_view.connected
        server = "Server running" if connected else "Server offline"
        heartbeat = self.app.store.connection_status()
        peer = {"heartbeat_ok": "Device connected", "awaiting_first_heartbeat": "Awaiting device heartbeat",
                "heartbeat_timeout": "Device heartbeat expired"}.get(heartbeat["reason"], heartbeat["status"])
        status = f"{server} · {peer}"
        if self._care_status.cget("text") != status:
            self._care_status.configure(text=status)
        if self._pending_dispatch is not None:
            return
        requests = self.app.get_care_history(limit=3)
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
            row.pack(fill="x", pady=2)
            tag = " · SIMULATED" if "SIMULATED" in str(req.get("source", "")).upper() else ""
            self._label(row, f"{req['request_type']}   ·   {req['status'].capitalize()}{tag}", self.font_small).pack(side="left")
            if req["status"] == "PENDING":
                def acknowledge(request_id: str = req["request_id"]) -> None:
                    self.app.acknowledge_care_request(request_id)
                    self._update_care_view()
                self._button(row, "Acknowledge", acknowledge, width=112, background="card").pack(side="right")

    def _render_settings_view(self) -> None:
        pal = self._palette()
        self._section_heading("Settings", "Calibration, accessibility and camera diagnostics")
        columns = tk.Frame(self.body, bg=pal["bg"])
        columns.pack(fill="x")
        columns.columnconfigure(0, weight=1, uniform="settings")
        columns.columnconfigure(1, weight=1, uniform="settings")
        gaze = self._panel(columns)
        gaze.grid(column=0, row=0, sticky="nsew", padx=(0, 10))
        self._label(gaze, "Eye tracking", self.font_section).pack(anchor="w")
        self._settings_gaze = self._label(gaze, "", self.font_small, tone="muted")
        self._settings_gaze.pack(fill="x", pady=(6, 9))
        row = tk.Frame(gaze, bg=pal["card"])
        row.pack(fill="x")
        for label, mode, width in (("16 points [C]", "full_16", 108), ("4 targets [4]", "four_target", 106),
                                   ("Horizontal [H]", "horizontal", 117)):
            self._button(row, label, lambda m=mode: self.start_calibration(m), width=width,
                         background="card").pack(side="left", padx=(0, 5))
        self._label(gaze, "Filter profile", self.font_small, tone="muted").pack(anchor="w", pady=(12, 4))
        row = tk.Frame(gaze, bg=pal["card"])
        row.pack(fill="x")
        for name in ("Original", "Balanced", "Stable", "Responsive"):
            self._button(row, name, lambda n=name: self.app.set_filter_profile(n) and self.render_current_section(),
                         width=84, selected=name == self.app.settings.filter_profile, background="card").pack(side="left", padx=(0, 5))

        access = self._panel(columns)
        access.grid(column=1, row=0, sticky="nsew")
        self._label(access, "Accessibility", self.font_section).pack(anchor="w")
        self._label(access, "Appearance", self.font_small, tone="muted").pack(anchor="w", pady=(6, 4))
        row = tk.Frame(access, bg=pal["card"])
        row.pack(fill="x")
        for label, theme, width in (("Navy", "navy_teal", 73), ("High contrast", "high_contrast", 112), ("Light", "light", 73)):
            self._button(row, label, lambda t=theme: self._set_theme(t), width=width,
                         selected=self.theme_name == theme, background="card").pack(side="left", padx=(0, 5))
        self._label(access, "Card labels", self.font_small, tone="muted").pack(anchor="w", pady=(10, 4))
        row = tk.Frame(access, bg=pal["card"])
        row.pack(fill="x")
        for label, lang, width in (("English + Hindi", "en_hi", 124), ("English", "en", 80), ("Hindi", "hi", 70)):
            self._button(row, label, lambda l=lang: self._set_language(l), width=width,
                         selected=self.app.settings.language == lang, background="card").pack(side="left", padx=(0, 5))

        diagnostics = self._panel(self.body)
        diagnostics.pack(fill="x", pady=(10, 0))
        self._label(diagnostics, "Camera diagnostics", self.font_section).pack(anchor="w")
        self._settings_metrics = self._label(diagnostics, "", self.font_small, tone="muted")
        self._settings_metrics.pack(anchor="w", pady=(6, 0))
        self._update_settings_view()

    def _update_settings_view(self) -> None:
        controller = self.gaze_controller
        summary = controller.cal_state.last_summary if controller else ""
        layout = self._gaze_layout()
        qualification = {"reach3": "Four targets qualified", "focus4": "Four targets qualified",
                         "continuous": "Vertical and horizontal qualified", "horizontal2": "Horizontal qualified",
                         "reach_horizontal": "Horizontal qualified"}.get(layout, "Calibration required")
        telemetry = self.app.telemetry
        values = (
            (self._settings_gaze, f"{qualification}   ·   {self._interaction_mode()}\n{summary or 'No calibration summary'}"),
            (self._settings_metrics, f"{self._camera_status_text}   ·   {self.app.settings.camera_device}\n"
             f"{telemetry.fps:.1f} FPS   ·   Gaze {telemetry.gaze_latency_ms:.1f} ms   ·   "
             f"Hand {telemetry.hand_latency_ms:.1f} ms   ·   RAM {telemetry.ram_mb:.1f} MB"),
        )
        for widget, value in values:
            if widget.cget("text") != value:
                widget.configure(text=value)

    def _toggle_mouse_preview(self) -> None:
        self.mouse_preview_four_card = not self._previewing()
        self._preview_dismissed = True
        self.ask_page = 0
        self.cancel_confirmation(reason="mode_change")
        self.render_current_section()
        if self._ask_canvas is not None:
            self._ask_canvas.focus_set()

    def _set_theme(self, theme: str) -> None:
        self.theme_name = theme
        self.render_current_section()

    def _set_language(self, lang: str) -> None:
        self.app.settings.language = lang
        self.render_current_section()

    def _tick(self) -> None:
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
                if trigger and not self.rest_eyes_paused and not calibrating and self._gaze_layout() and not self._previewing():
                    if self.confirmation_target is None and any(r.label == trigger for r in self._card_bounds_norm):
                        self.begin_confirmation(trigger, source="gaze")
                    elif self.confirmation_target is not None and trigger == "Confirm":
                        self.confirm_pending(source="gaze")
                    elif self.confirmation_target is not None and trigger == "Cancel":
                        self.cancel_confirmation(reason="gaze_cancel")
                self._redraw_ask_canvas()
            elif section == "DRIVE":
                self._update_drive_view()
            if now - self._last_telemetry_refresh >= .5:
                self._last_telemetry_refresh = now
                if self._camera_step_fn is None:
                    self.app.refresh_telemetry(fps=self.app.telemetry.fps, gaze_latency_ms=gs.gaze_latency_ms)
                if section == "CARE":
                    self._update_care_view()
                elif section == "SETTINGS":
                    self._update_settings_view()
            self._refresh_footer()
        finally:
            if not self._stop_event.is_set():
                self._tick_job = self.root.after(40, self._tick)

    def run(self) -> None:
        """Start the background camera worker and 25 Hz GUI refresh loop."""
        if self._camera_step_fn is not None:
            def worker() -> None:
                while not self._stop_event.is_set():
                    try:
                        section = self.app.active_section
                        frame = self._camera_step_fn()
                        if frame is not None and section == self.app.active_section == "DRIVE":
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
