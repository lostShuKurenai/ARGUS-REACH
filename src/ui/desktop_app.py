"""Professional Unicode-capable Native Desktop UI (Tkinter + Noto Sans Devanagari).

Organizes ARGUS Reach into 4 accessible sections (ASK, DRIVE, CARE, SETTINGS),
provides paginated category cards, a dedicated full-sized Confirm/Cancel view,
non-blocking background camera/inference, and theme/language controls.
"""

from __future__ import annotations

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
from src.runtime.sticky_focus import StickyTargetRect
from src.runtime.unified_app import ASK_CARD_CATALOG, SECTIONS, ArgusUnifiedApp

THEMES: Dict[str, Dict[str, str]] = {
    "navy_teal": {
        "bg": "#0B192C",
        "surface": "#102A43",
        "card": "#163A5F",
        "card_hover": "#1D4E7F",
        "accent": "#0D9488",
        "accent_bright": "#14B8A6",
        "text": "#F8FAFC",
        "muted": "#94A3B8",
        "danger": "#DC2626",
        "warn": "#D97706",
        "success": "#16A34A",
    },
    "high_contrast": {
        "bg": "#000000",
        "surface": "#111827",
        "card": "#1F2937",
        "card_hover": "#374151",
        "accent": "#00E5FF",
        "accent_bright": "#FACC15",
        "text": "#FFFFFF",
        "muted": "#E5E7EB",
        "danger": "#FF1744",
        "warn": "#FFEA00",
        "success": "#00E676",
    },
    "light": {
        "bg": "#F1F5F9",
        "surface": "#FFFFFF",
        "card": "#E2E8F0",
        "card_hover": "#CBD5E1",
        "accent": "#0D9488",
        "accent_bright": "#0F766E",
        "text": "#0F172A",
        "muted": "#475569",
        "danger": "#DC2626",
        "warn": "#D97706",
        "success": "#16A34A",
    },
}

CARD_ICONS: Dict[str, str] = {
    "Water": "💧",
    "Food": "🍲",
    "Medicine": "💊",
    "Washroom": "🚻",
    "Rest": "🛋️",
    "Pain": "🩹",
    "Help": "🆘",
    "Call Caregiver": "📞",
    "Garden": "🌿",
    "Music": "🎵",
    "Television": "📺",
    "Family": "👨‍👩‍👧",
    "Outside": "☀️",
    "Sleep": "😴",
    "Yes": "✅",
    "No": "❌",
    "Next": "➡️",
    "Previous": "⬅️",
    "Repeat": "🔁",
    "Cancel": "✖️",
    "Rest Eyes": "😌",
    "Caregiver": "📞",
}

HINDI_ONLY_MAP: Dict[str, str] = {
    "Water": "पानी",
    "Food": "भोजन",
    "Medicine": "दवा",
    "Washroom": "शौचालय",
    "Rest": "आराम",
    "Pain": "दर्द",
    "Help": "मदद",
    "Call Caregiver": "देखभालकर्ता को बुलाएं",
    "Garden": "बगीचा",
    "Music": "संगीत",
    "Television": "टीवी",
    "Family": "परिवार",
    "Outside": "बाहर",
    "Sleep": "नींद",
    "Yes": "हाँ",
    "No": "नहीं",
    "Next": "अगला",
    "Previous": "पिछला",
    "Repeat": "दोहराएं",
    "Cancel": "रद्द करें",
    "Rest Eyes": "आंखें आराम",
    "Caregiver": "देखभालकर्ता",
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


class ArgusDesktopApp:
    """Event-driven Tkinter desktop interface for ARGUS Reach."""

    def __init__(
        self,
        app: ArgusUnifiedApp,
        *,
        theme: str = "navy_teal",
        fullscreen: bool = False,
        camera_step_fn: Optional[Callable[[], Optional[np.ndarray]]] = None,
    ) -> None:
        self.app = app
        self.theme_name = theme if theme in THEMES else "navy_teal"
        self.fullscreen = bool(fullscreen)
        self._camera_step_fn = camera_step_fn

        self.root = tk.Tk()
        self.root.title("ARGUS Reach — Assistive Communication & Mobility Control")
        self.root.geometry("1280x840")
        self.root.minsize(960, 680)
        if self.fullscreen:
            self.root.attributes("-fullscreen", True)

        # Prefer Noto Sans Devanagari for crisp English + Hindi Unicode rendering
        families = set(tkfont.families(self.root))
        self.ui_font_family = "Noto Sans Devanagari" if "Noto Sans Devanagari" in families else "DejaVu Sans"
        self.font_title = tkfont.Font(family=self.ui_font_family, size=20, weight="bold")
        self.font_card = tkfont.Font(family=self.ui_font_family, size=22, weight="bold")
        self.font_sub = tkfont.Font(family=self.ui_font_family, size=13)
        self.font_small = tkfont.Font(family=self.ui_font_family, size=11)

        self.ask_category: str = "Essentials"
        self.ask_page: int = 0
        self._last_nav_advance_s: float = 0.0
        self._last_sim_state: Optional[Tuple[str, bool]] = None
        self.rest_eyes_paused: bool = False
        self.confirmation_target: Optional[str] = None
        self.confirmation_started_s: float = 0.0
        self.confirmation_failure_reasons: List[str] = []

        self._card_widgets: List[Tuple[str, tk.Widget]] = []
        self._latest_preview_bgr: Optional[np.ndarray] = None
        self._drive_preview_label: Optional[tk.Label] = None
        self._drive_sim_canvas: Optional[tk.Canvas] = None
        self._preview_photo: Optional[ImageTk.PhotoImage] = None
        self._logo_photo: Optional[ImageTk.PhotoImage] = None
        self._stop_event = threading.Event()
        self._worker_thread: Optional[threading.Thread] = None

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

        self.header = tk.Frame(self.root, bg=pal["surface"], height=68, padx=16, pady=10)
        self.header.pack(fill="x", side="top")

        if self._logo_photo is not None:
            tk.Label(self.header, image=self._logo_photo, bg=pal["surface"]).pack(side="left", padx=(0, 14))
        else:
            tk.Label(self.header, text="ARGUS REACH", font=self.font_title, bg=pal["surface"], fg=pal["accent_bright"]).pack(side="left", padx=(0, 14))

        self.nav_buttons: Dict[str, tk.Button] = {}
        for idx, sec in enumerate(SECTIONS, 1):
            btn = tk.Button(
                self.header,
                text=f"[{idx}] {sec}",
                font=self.font_sub,
                relief="flat",
                padx=18,
                pady=8,
                cursor="hand2",
                command=lambda s=sec: self.select_section(s),
            )
            btn.pack(side="left", padx=6)
            self.nav_buttons[sec] = btn

        self.status_pill = tk.Label(self.header, text="MOTORS DISABLED | SIMULATION", font=self.font_small, bg=pal["card"], fg=pal["accent_bright"], padx=12, pady=6)
        self.status_pill.pack(side="right")

        self.estop_banner = tk.Label(self.root, text="", font=self.font_sub, bg=pal["danger"], fg="#FFFFFF", pady=6)

        self.body = tk.Frame(self.root, bg=pal["bg"], padx=24, pady=18)
        self.body.pack(fill="both", expand=True)

        self.footer = tk.Frame(self.root, bg=pal["surface"], height=36, padx=16, pady=6)
        self.footer.pack(fill="x", side="bottom")
        self.footer_lbl = tk.Label(self.footer, text="", font=self.font_small, bg=pal["surface"], fg=pal["muted"])
        self.footer_lbl.pack(side="left")

    def _bind_keys(self) -> None:
        for idx, sec in enumerate(SECTIONS, 1):
            self.root.bind(str(idx), lambda _e, s=sec: self.select_section(s))
        self.root.bind("<F11>", lambda _e: self.toggle_fullscreen())
        self.root.bind("<Escape>", lambda _e: self.cancel_confirmation(reason="manual_escape"))
        self.root.bind("r", lambda _e: self.app.reset_emergency_stop() or self.render_current_section())
        self.root.bind("f", lambda _e: self.cycle_filter_profile())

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
        self._drive_preview_label = None
        self._drive_sim_canvas = None
        for child in self.body.winfo_children():
            child.destroy()
        self._card_widgets.clear()

    def _format_card_label(self, en: str) -> str:
        icon = CARD_ICONS.get(en, "•")
        hi = HINDI_ONLY_MAP.get(en, en)
        lang = self.app.settings.language
        if lang == "en":
            return f"{icon}  {en}"
        if lang == "hi":
            return f"{icon}  {hi}"
        return f"{icon}  {en}\n{hi}"

    def _cards_per_page(self) -> int:
        layout = self.app.settings.active_layout
        if layout in ("horizontal2", "reach_horizontal"):
            return 2
        if layout in ("continuous", "paginated9") and self.app.settings.gaze_qualified:
            return 6
        if layout in ("focus4", "reach3") and self.app.settings.gaze_qualified:
            return 4
        return 2  # Default safe horizontal-only 2-card layout

    def render_current_section(self) -> None:
        pal = self._palette()
        self.root.configure(bg=pal["bg"])
        self.body.configure(bg=pal["bg"])
        for sec, btn in self.nav_buttons.items():
            active = sec == self.app.active_section
            btn.configure(bg=pal["accent"] if active else pal["card"], fg="#FFFFFF" if active else pal["text"])

        if self.app.estop_latched:
            self.estop_banner.configure(text="EMERGENCY STOP LATCHED — Press [R] or Reset E-STOP in DRIVE")
            self.estop_banner.pack(fill="x", before=self.body)
        else:
            self.estop_banner.pack_forget()

        self._clear_body()
        sec = self.app.active_section
        if sec == "ASK":
            if self.confirmation_target is not None:
                self._render_confirmation_view()
            else:
                self._render_ask_view()
        elif sec == "DRIVE":
            self._render_drive_view()
        elif sec == "CARE":
            self._render_care_view()
        else:
            self._render_settings_view()

        self.footer_lbl.configure(
            text=(
                f"Filter: {self.app.settings.filter_profile} [F]  |  "
                f"Sticky Focus: {'ON' if self.app.settings.sticky_focus_enabled else 'OFF'}  |  "
                f"Gaze Qualified: {'YES' if self.app.settings.gaze_qualified else 'SIMULATION ONLY'}  |  "
                f"FPS: {self.app.telemetry.fps:.1f}  |  RAM: {self.app.telemetry.ram_mb:.1f} MB"
            )
        )

    def _render_ask_view(self) -> None:
        pal = self._palette()
        top_bar = tk.Frame(self.body, bg=pal["bg"])
        top_bar.pack(fill="x", pady=(0, 14))

        for cat in ASK_CARD_CATALOG:
            active = cat == self.ask_category
            tk.Button(
                top_bar,
                text=cat,
                font=self.font_sub,
                bg=pal["accent"] if active else pal["surface"],
                fg="#FFFFFF" if active else pal["text"],
                relief="flat",
                padx=16,
                pady=8,
                command=lambda c=cat: self._set_category(c),
            ).pack(side="left", padx=6)

        rest_txt = "RESUME EYES" if self.rest_eyes_paused else "REST EYES (Pause)"
        tk.Button(
            top_bar,
            text=rest_txt,
            font=self.font_sub,
            bg=pal["warn"] if self.rest_eyes_paused else pal["card"],
            fg="#FFFFFF" if self.rest_eyes_paused else pal["text"],
            relief="flat",
            padx=16,
            pady=8,
            command=self._toggle_rest_eyes,
        ).pack(side="right", padx=6)

        if self.rest_eyes_paused:
            tk.Label(self.body, text="EYES RESTING — GAZE SELECTION PAUSED", font=self.font_title, bg=pal["warn"], fg="#FFFFFF", pady=16).pack(fill="x", pady=10)
            tk.Button(self.body, text="RESUME EYES", font=self.font_card, bg=pal["accent"], fg="#FFFFFF", padx=28, pady=16, relief="flat", command=self._toggle_rest_eyes).pack(pady=24)
            return

        per_page = self._cards_per_page()
        if per_page >= 4:
            max_page = len(ASK_SIX_PAGES) - 1
            self.ask_page = self.ask_page % len(ASK_SIX_PAGES)
            page_labels = ASK_SIX_PAGES[self.ask_page]
            cols, rows = 2, 2
        else:
            max_page = len(ASK_HORIZONTAL_ITEMS) - 1
            self.ask_page = self.ask_page % len(ASK_HORIZONTAL_ITEMS)
            page_labels = (ASK_HORIZONTAL_ITEMS[self.ask_page], "Next")
            cols, rows = 2, 1

        grid = tk.Frame(self.body, bg=pal["bg"])
        grid.pack(fill="both", expand=True)
        for r in range(rows):
            grid.rowconfigure(r, weight=1)
        for c in range(cols):
            grid.columnconfigure(c, weight=1)

        sticky_active = self.app.sticky_focus.active_target
        for idx, en in enumerate(page_labels):
            r, c = divmod(idx, cols)
            is_focused = en == sticky_active
            is_next = en == "Next"
            bg_col = pal["accent"] if is_focused else (pal["surface"] if is_next else pal["card"])
            btn = tk.Button(
                grid,
                text=self._format_card_label(en),
                font=self.font_card,
                bg=bg_col,
                fg="#FFFFFF" if is_focused else pal["text"],
                activebackground=pal["card_hover"],
                relief="flat",
                bd=0,
                cursor="hand2",
                command=lambda lbl=en: self.begin_confirmation(lbl),
            )
            btn.grid(row=r, column=c, sticky="nsew", padx=12, pady=12)
            self._card_widgets.append((en, btn))

        pager = tk.Frame(self.body, bg=pal["bg"])
        pager.pack(fill="x", pady=(10, 0))
        tk.Label(pager, text=f"Page {self.ask_page + 1} / {max_page + 1}  ({'4-CARD QUALIFIED' if per_page >= 4 else 'HORIZONTAL MODE'} | {'QUALIFIED' if self.app.settings.gaze_qualified else 'SIMULATION ONLY'})", font=self.font_sub, bg=pal["bg"], fg=pal["muted"]).pack(side="left", padx=6)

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
        self.app.patient_ui.dwell_elapsed_s = 0.0
        self.render_current_section()

    def _toggle_rest_eyes(self) -> None:
        self.rest_eyes_paused = not self.rest_eyes_paused
        self.app.sticky_focus.reset()
        self.render_current_section()

    def begin_confirmation(self, label: str) -> None:
        """Handle navigation/rest/repeat directly, or open Confirm(LEFT)/Cancel(RIGHT) view."""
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
        self.app.patient_ui.pending_confirm_label = label
        self.app.patient_ui.dwell_elapsed_s = 0.0
        self.app.record_interaction_state(now_s=self.confirmation_started_s)
        self.render_current_section()

    def confirm_pending(self, *, source: str = "ui_click") -> bool:
        """Confirm selected card exactly once and return to ASK."""
        if self.confirmation_target is None:
            return False
        lbl = self.confirmation_target
        ok = self.app.dispatch_ask_card(lbl, source=source)
        self.app.sticky_focus.mark_confirmed(lbl)
        self.confirmation_target = None
        self.app.patient_ui.pending_confirm_label = None
        self.app.record_interaction_state(completed=True)
        self.render_current_section()
        return ok

    def cancel_confirmation(self, *, reason: str = "manual_cancel") -> None:
        """Cancel pending confirmation cleanly and record reason."""
        if self.confirmation_target is not None:
            self.confirmation_failure_reasons.append(reason)
        self.confirmation_target = None
        self.app.sticky_focus.reset()
        self.app.patient_ui.pending_confirm_label = None
        self.app.patient_ui.dwell_elapsed_s = 0.0
        self.app.record_interaction_state(rejection_reason=reason)
        self.render_current_section()

    def _render_confirmation_view(self) -> None:
        pal = self._palette()
        lbl = self.confirmation_target or ""
        icon = CARD_ICONS.get(lbl, "•")
        hi = HINDI_ONLY_MAP.get(lbl, lbl)
        rem = max(0.0, self.app.settings.confirmation_timeout_s - (time.monotonic() - self.confirmation_started_s))
        tk.Label(
            self.body,
            text=f"{icon}\nDo you need {lbl}?\nक्या आपको {hi} चाहिए?\n(Countdown: {rem:.1f}s)",
            font=self.font_title,
            bg=pal["surface"],
            fg=pal["text"],
            pady=20,
        ).pack(fill="x", pady=(0, 20))

        row = tk.Frame(self.body, bg=pal["bg"])
        row.pack(fill="both", expand=True)
        row.columnconfigure(0, weight=1)
        row.columnconfigure(1, weight=1)
        row.rowconfigure(0, weight=1)

        btn_confirm = tk.Button(
            row,
            text="✔  CONFIRM\nपुष्टि करें",
            font=self.font_card,
            bg=pal["success"],
            fg="#FFFFFF",
            relief="flat",
            command=lambda: self.confirm_pending(source="ui_click"),
        )
        btn_confirm.grid(row=0, column=0, sticky="nsew", padx=16, pady=16)

        btn_cancel = tk.Button(
            row,
            text="✖  CANCEL\nरद्द करें",
            font=self.font_card,
            bg=pal["danger"],
            fg="#FFFFFF",
            relief="flat",
            command=lambda: self.cancel_confirmation(reason="user_cancel"),
        )
        btn_cancel.grid(row=0, column=1, sticky="nsew", padx=16, pady=16)
        self._card_widgets.extend([("Confirm", btn_confirm), ("Cancel", btn_cancel)])

    def _render_drive_view(self) -> None:
        pal = self._palette()
        top = tk.Frame(self.body, bg=pal["bg"])
        top.pack(fill="both", expand=True)
        top.columnconfigure(0, weight=3)
        top.columnconfigure(1, weight=2)
        top.rowconfigure(0, weight=1)

        # Left: Live mirrored webcam + 21-landmark skeleton overlay
        cam_frame = tk.Frame(top, bg=pal["surface"], padx=12, pady=12)
        cam_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        tk.Label(cam_frame, text="HAND V2 LIVE SKELETON (21 LANDMARKS | 104D NUMPY)", font=self.font_sub, bg=pal["surface"], fg=pal["accent_bright"]).pack(anchor="w")
        self._drive_preview_label = tk.Label(cam_frame, bg="#050B14", text="Camera Preview Initializing...", fg=pal["muted"], font=self.font_sub)
        self._drive_preview_label.pack(fill="both", expand=True, pady=(8, 4))

        # Right: Virtual wheelchair simulation + gesture guide + E-STOP controls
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
            if is_multi:
                status = "Use only one hand -> STOP"
            else:
                status = f"{pred.stable_label.upper()} -> {pred.command_intent} | Conf: {pred.confidence:.2f} | Hand: {pred.handedness}"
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
        info_lines = [
            f"Camera: {self.app.settings.camera_device}  |  Layout: {self.app.settings.active_layout}  |  Gaze Qualified: {self.app.settings.gaze_qualified}",
            f"Active Filter Profile: {self.app.settings.filter_profile}  |  Controller: StickyFocusController ({'ON' if self.app.settings.sticky_focus_enabled else 'OFF'})",
            f"Dwell: {self.app.settings.dwell_seconds:.1f}s  |  Confirm Timeout: {self.app.settings.confirmation_timeout_s:.1f}s  |  Language: {self.app.settings.language}",
            f"Latency Median (ms) — Capture: {lat['camera_capture_ms']['median_ms']:.1f} | Landmark: {lat['face_landmark_ms']['median_ms']:.1f} | V4 ONNX: {lat['v4_onnx_ms']['median_ms']:.1f} | Filter: {lat['cursor_filter_ms']['median_ms']:.3f}",
        ]
        for line in info_lines:
            tk.Label(self.body, text=line, font=self.font_sub, bg=pal["surface"], fg=pal["text"], anchor="w", padx=16, pady=8).pack(fill="x", pady=4)

        ctrl_row = tk.Frame(self.body, bg=pal["bg"])
        ctrl_row.pack(fill="x", pady=12)
        for prof in ("Original", "Balanced", "Stable", "Responsive"):
            active = prof == self.app.settings.filter_profile
            tk.Button(ctrl_row, text=prof, font=self.font_small, bg=pal["accent"] if active else pal["card"], fg="#FFFFFF" if active else pal["text"], padx=14, pady=8, relief="flat", command=lambda p=prof: self.app.set_filter_profile(p) and self.render_current_section()).pack(side="left", padx=5)

        theme_row = tk.Frame(self.body, bg=pal["bg"])
        theme_row.pack(fill="x", pady=6)
        for th in ("navy_teal", "high_contrast", "light"):
            tk.Button(theme_row, text=f"Theme: {th}", font=self.font_small, bg=pal["surface"], fg=pal["text"], padx=12, pady=6, relief="flat", command=lambda t=th: self._set_theme(t)).pack(side="left", padx=5)
        for lang in ("en_hi", "en", "hi"):
            tk.Button(theme_row, text=f"Lang: {lang}", font=self.font_small, bg=pal["surface"], fg=pal["text"], padx=12, pady=6, relief="flat", command=lambda l=lang: self._set_language(l)).pack(side="left", padx=5)

    def _set_theme(self, theme: str) -> None:
        self.theme_name = theme
        self.render_current_section()

    def _set_language(self, lang: str) -> None:
        self.app.settings.language = lang
        self.render_current_section()

    def compute_card_rects(self) -> List[StickyTargetRect]:
        """Compute normalized StickyTargetRects from actual rendered Tkinter widget bounds."""
        self.root.update_idletasks()
        rw = max(1, self.root.winfo_width())
        rh = max(1, self.root.winfo_height())
        rx0 = self.root.winfo_rootx()
        ry0 = self.root.winfo_rooty()
        rects: List[StickyTargetRect] = []
        for label, w in self._card_widgets:
            if not w.winfo_exists():
                continue
            x1 = max(0.0, min(1.0, (w.winfo_rootx() - rx0) / rw))
            y1 = max(0.0, min(1.0, (w.winfo_rooty() - ry0) / rh))
            x2 = max(0.0, min(1.0, (w.winfo_rootx() + w.winfo_width() - rx0) / rw))
            y2 = max(0.0, min(1.0, (w.winfo_rooty() + w.winfo_height() - ry0) / rh))
            if x2 > x1 and y2 > y1:
                rects.append(StickyTargetRect(label=label, x1=x1, y1=y1, x2=x2, y2=y2))
        return rects

    def run(self) -> None:
        """Start event-driven GUI loop (non-blocking)."""
        if self._camera_step_fn is not None:
            def _bg() -> None:
                while not self._stop_event.is_set():
                    try:
                        frame = self._camera_step_fn()
                        if frame is not None:
                            self._latest_preview_bgr = frame
                    except Exception:
                        pass
                    time.sleep(0.005)
            self._worker_thread = threading.Thread(target=_bg, daemon=True)
            self._worker_thread.start()

        def _tick() -> None:
            if self._stop_event.is_set():
                return
            if self.confirmation_target is not None:
                elapsed = time.monotonic() - self.confirmation_started_s
                if elapsed >= self.app.settings.confirmation_timeout_s:
                    self.cancel_confirmation(reason="timeout")
            if self.app.active_section == "DRIVE":
                cur_sim = (self.app.drive_command.value, self.app.estop_latched)
                if cur_sim != self._last_sim_state:
                    self._draw_drive_sim_canvas()
                    self._last_sim_state = cur_sim
                if self._drive_preview_label is not None and self._drive_preview_label.winfo_exists() and self._latest_preview_bgr is not None:
                    vis_bgr = self._render_hand_skeleton_frame(self._latest_preview_bgr, self.app.last_hand_pred)
                    vis_rgb = cv2.cvtColor(cv2.resize(vis_bgr, (640, 480)), cv2.COLOR_BGR2RGB)
                    self._preview_photo = ImageTk.PhotoImage(Image.fromarray(vis_rgb))
                    self._drive_preview_label.configure(image=self._preview_photo, text="")
            self.root.after(40, _tick)

        self.root.after(50, _tick)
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
