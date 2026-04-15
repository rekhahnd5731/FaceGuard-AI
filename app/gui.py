"""
gui.py — FaceGuard GUI (CustomTkinter, dark theme).

Enhancements over v1:
  - Alert History tab: view last 50 unauthorized access events with timestamps
  - Shoulder-surf visual alert: animated warning banner when extra faces in view
  - Liveness indicator: shows LIVE / SPOOF status badge on confidence bar
  - Enroll samples configurable from Settings (enroll_samples_needed)
  - Log auto-trimmed to 200 lines (was 150)
  - Thread-safe callbacks use _safe_after() to avoid Tk errors after window close
  - Settings card: new Liveness Threshold slider + Shoulder Surf toggle
  - Tab navigation: Monitor / Alert Log / About
"""

import customtkinter as ctk
import cv2
import numpy as np
import threading
import time
import logging
from PIL import Image
from datetime import datetime
from typing import Optional

from app.face_engine import FaceEngine, DetectionResult
from app.lock_system import LockSystem
from app.monitor import MonitorThread
from utils.settings import Settings
from utils.logger_setup import setup_logging

logger = logging.getLogger("FaceGuard.GUI")

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

C_BG     = "#0f172a"
C_SURF   = "#1e293b"
C_SURF2  = "#0f1f35"
C_ACCENT = "#3b82f6"
C_GREEN  = "#22c55e"
C_RED    = "#ef4444"
C_ORANGE = "#f97316"
C_YELLOW = "#eab308"
C_MUTED  = "#64748b"
C_TEXT   = "#f1f5f9"
C_BORDER = "#334155"


class FaceGuardApp:
    VIDEO_MS = 40   # ~25 fps

    def __init__(self):
        setup_logging()
        self.settings = Settings()
        self.engine   = FaceEngine()
        self.lock_sys = LockSystem(
            on_countdown_tick=self._cb_tick,
            on_locked=self._cb_locked,
            on_cancelled=self._cb_cancelled,
        )
        self.monitor = MonitorThread(
            engine=self.engine, lock=self.lock_sys,
            on_frame=self._cb_frame,
            on_status=self._cb_status,
            on_alert_start=self._cb_alert,
            on_alert_clear=self._cb_alert_clear,
            on_shoulder_surf=self._cb_shoulder_surf,
        )

        self._frame_lock   = threading.Lock()
        self._latest_frame: Optional[np.ndarray] = None
        self._enrolling    = False
        self._enroll_count = 0
        self._monitoring   = False
        self._video_active = False
        self._stop_video   = threading.Event()
        self._alive        = True   # False after window destroy
        self._shoulder_warn_active = False

        self._build_ui()

    def _safe_after(self, fn, *args):
        """Schedule fn(*args) on main thread only if window still alive."""
        if self._alive:
            try:
                self.root.after(0, fn, *args)
            except Exception:
                pass

    # ═══ BUILD UI ════════════════════════════════════════════════════════

    def _build_ui(self):
        self.root = ctk.CTk()
        self.root.title("FaceGuard — AI Face Authentication")
        self.root.geometry("1100x720")
        self.root.minsize(980, 620)
        self.root.configure(fg_color=C_BG)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        try:
            self.root.iconbitmap("assets/icon.ico")
        except Exception:
            pass
        self._mk_header()
        self._mk_body()
        self._mk_statusbar()

    def _mk_header(self):
        h = ctk.CTkFrame(self.root, fg_color=C_SURF, height=54, corner_radius=0)
        h.pack(fill="x")
        h.pack_propagate(False)
        row = ctk.CTkFrame(h, fg_color="transparent")
        row.pack(fill="both", expand=True, padx=20)
        ctk.CTkLabel(row, text="🛡️ FaceGuard",
                     font=ctk.CTkFont(size=20, weight="bold"),
                     text_color=C_ACCENT).pack(side="left", pady=12)
        ctk.CTkLabel(row, text="  AI Face Authentication  •  Windows",
                     font=ctk.CTkFont(size=12), text_color=C_MUTED).pack(side="left")
        self._cam_ind = ctk.CTkLabel(row, text="⬤  Camera OFF",
                                      font=ctk.CTkFont(size=12), text_color=C_MUTED)
        self._cam_ind.pack(side="right")

    def _mk_body(self):
        body = ctk.CTkFrame(self.root, fg_color="transparent")
        body.pack(fill="both", expand=True, padx=14, pady=10)
        body.columnconfigure(0, weight=3, minsize=420)
        body.columnconfigure(1, weight=2, minsize=320)  # FIX: side panel gets guaranteed space
        body.rowconfigure(0, weight=1)
        self._mk_video_panel(body)
        self._mk_side_panel(body)

    def _mk_video_panel(self, parent):
        vp = ctk.CTkFrame(parent, fg_color=C_SURF, corner_radius=12)
        vp.grid(row=0, column=0, sticky="nsew", padx=(0, 8))

        top = ctk.CTkFrame(vp, fg_color="transparent")
        top.pack(fill="x", padx=14, pady=(10, 0))
        ctk.CTkLabel(top, text="📷  Live Camera Feed",
                     font=ctk.CTkFont(size=13, weight="bold"),
                     text_color=C_TEXT).pack(side="left")
        self._rec_dot = ctk.CTkLabel(top, text="● REC",
                                      font=ctk.CTkFont(size=11), text_color=C_MUTED)
        self._rec_dot.pack(side="right")

        self._vid_lbl = ctk.CTkLabel(vp, text="", fg_color="#000000", corner_radius=8)
        self._vid_lbl.pack(fill="both", expand=True, padx=10, pady=8)

        self._placeholder = ctk.CTkLabel(self._vid_lbl,
            text="Camera preview will appear here\n\nEnter your name and click\n'Register My Face' to begin",
            font=ctk.CTkFont(size=14), text_color=C_MUTED)
        self._placeholder.place(relx=0.5, rely=0.5, anchor="center")

        # Shoulder-surf warning banner (hidden by default)
        self._shoulder_banner = ctk.CTkLabel(vp,
            text="⚠  EXTRA PERSON DETECTED — SHOULDER SURFING?",
            fg_color="#7c2d12", text_color="#fed7aa",
            font=ctk.CTkFont(size=11, weight="bold"), corner_radius=0)
        # Not packed yet — shown dynamically

        bot = ctk.CTkFrame(vp, fg_color="transparent")
        bot.pack(fill="x", padx=14, pady=(0, 10))
        ctk.CTkLabel(bot, text="Identity Match Confidence",
                     font=ctk.CTkFont(size=11), text_color=C_MUTED).pack(side="left")
        self._liveness_badge = ctk.CTkLabel(bot, text="",
            font=ctk.CTkFont(size=10, weight="bold"), text_color=C_MUTED)
        self._liveness_badge.pack(side="right", padx=(0, 8))
        self._conf_pct = ctk.CTkLabel(bot, text="—",
                                       font=ctk.CTkFont(size=11, weight="bold"),
                                       text_color=C_ACCENT)
        self._conf_pct.pack(side="right")
        self._conf_bar = ctk.CTkProgressBar(vp, height=8,
                                             fg_color=C_SURF2, progress_color=C_GREEN)
        self._conf_bar.set(0)
        self._conf_bar.pack(fill="x", padx=14, pady=(0, 12))

    def _mk_side_panel(self, parent):
        side = ctk.CTkFrame(parent, fg_color="transparent")
        side.grid(row=0, column=1, sticky="nsew")
        side.rowconfigure(1, weight=1)
        side.columnconfigure(0, weight=1)  # FIX: side panel column must expand
        self._mk_enroll_card(side)

        # Tab view for Log / Alert History / Settings / About
        self._tabs = ctk.CTkTabview(side, fg_color=C_SURF,
                                     segmented_button_fg_color=C_SURF2,
                                     segmented_button_selected_color=C_ACCENT,
                                     segmented_button_selected_hover_color="#2563eb",
                                     text_color=C_TEXT)
        self._tabs.grid(row=1, column=0, sticky="nsew", pady=(8, 0))
        self._tabs.add("📋 Log")
        self._tabs.add("⚠ Alerts")
        self._tabs.add("⚙ Settings")
        self._tabs.add("ℹ About")
        self._mk_log_tab()
        self._mk_alert_tab()
        self._mk_settings_tab()
        self._mk_about_tab()

    # ── Enrollment card ──────────────────────────────────────────────────

    def _mk_enroll_card(self, parent):
        card = ctk.CTkFrame(parent, fg_color=C_SURF, corner_radius=12)
        card.grid(row=0, column=0, sticky="nsew", pady=(0, 0))  # FIX: nsew fills full width

        ctk.CTkLabel(card, text="OWNER ENROLLMENT",
                     font=ctk.CTkFont(size=10, weight="bold"),
                     text_color=C_MUTED).pack(anchor="w", padx=14, pady=(10, 2))
        ctk.CTkFrame(card, fg_color=C_BORDER, height=1).pack(fill="x", padx=14)

        self._owner_box = ctk.CTkFrame(card, fg_color=C_SURF2, corner_radius=8)
        self._owner_box.pack(fill="x", padx=12, pady=(8, 0))
        self._owner_name_lbl = ctk.CTkLabel(self._owner_box,
            text="No owner enrolled",
            font=ctk.CTkFont(size=13, weight="bold"), text_color=C_MUTED)
        self._owner_name_lbl.pack(pady=(7, 2))
        self._owner_sub_lbl = ctk.CTkLabel(self._owner_box, text="",
            font=ctk.CTkFont(size=11), text_color=C_MUTED)
        self._owner_sub_lbl.pack(pady=(0, 7))

        self._name_entry = ctk.CTkEntry(card, placeholder_text="Enter your name…",
            fg_color=C_SURF2, border_color=C_BORDER, font=ctk.CTkFont(size=13))
        self._name_entry.pack(fill="x", padx=12, pady=(8, 4))

        self._enroll_btn = ctk.CTkButton(card, text="📸  Register My Face",
            fg_color=C_ACCENT, hover_color="#2563eb",
            font=ctk.CTkFont(size=13, weight="bold"),
            command=self._start_enroll, height=38)
        self._enroll_btn.pack(fill="x", padx=12, pady=(4, 2))

        needed = self.settings.get_int("enroll_samples_needed", 5)
        dots_row = ctk.CTkFrame(card, fg_color="transparent")
        dots_row.pack(fill="x", padx=12, pady=(4, 0))
        self._dots: list = []
        for _ in range(needed):
            d = ctk.CTkLabel(dots_row, text="○",
                              font=ctk.CTkFont(size=20), text_color=C_BORDER)
            d.pack(side="left", expand=True)
            self._dots.append(d)

        self._enroll_hint = ctk.CTkLabel(card, text="",
            font=ctk.CTkFont(size=11), text_color=C_MUTED)
        self._enroll_hint.pack(pady=(2, 2))

        self._instruct = ctk.CTkLabel(card, text="",
            font=ctk.CTkFont(size=10), text_color=C_MUTED,
            justify="left", wraplength=0)
        self._instruct.pack(fill="x", padx=14, anchor="w", pady=(0, 4))
        # Make wraplength dynamic on resize
        self._instruct.bind("<Configure>",
            lambda e: self._instruct.configure(wraplength=e.width - 4))

        btn_row = ctk.CTkFrame(card, fg_color="transparent")
        btn_row.pack(fill="x", padx=12, pady=(4, 10))

        self._start_btn = ctk.CTkButton(btn_row, text="▶  Monitor",
            fg_color=C_GREEN, hover_color="#16a34a",
            font=ctk.CTkFont(size=13, weight="bold"),
            command=self._start_monitoring, height=36, state="disabled")
        self._start_btn.pack(side="left", expand=True, fill="x", padx=(0, 4))

        self._stop_btn = ctk.CTkButton(btn_row, text="⏹  Stop",
            fg_color="transparent", border_color=C_RED, border_width=1,
            text_color=C_RED, hover_color="#450a0a",
            font=ctk.CTkFont(size=13),
            command=self._stop_monitoring, height=36, state="disabled")
        self._stop_btn.pack(side="left", expand=True, fill="x", padx=(4, 0))

        self._clear_btn = ctk.CTkButton(card, text="🗑  Delete Owner & Re-enroll",
            fg_color="transparent", border_color=C_BORDER, border_width=1,
            text_color=C_MUTED, hover_color=C_SURF2,
            font=ctk.CTkFont(size=11),
            command=self._clear_owner, height=28, state="disabled")
        self._clear_btn.pack(fill="x", padx=12, pady=(0, 10))

        if self.engine.has_owner():
            self._refresh_owner_ui()

    # ── Tabs ─────────────────────────────────────────────────────────────

    def _mk_log_tab(self):
        tab = self._tabs.tab("📋 Log")
        tab.rowconfigure(0, weight=1)
        tab.columnconfigure(0, weight=1)
        self._log_box = ctk.CTkTextbox(tab,
            fg_color=C_SURF2, text_color=C_TEXT,
            font=ctk.CTkFont(family="Consolas", size=11),
            border_width=0, corner_radius=8, state="disabled")
        self._log_box.grid(row=0, column=0, sticky="nsew", padx=4, pady=4)

    def _mk_alert_tab(self):
        tab = self._tabs.tab("⚠ Alerts")
        tab.rowconfigure(1, weight=1)
        tab.columnconfigure(0, weight=1)

        top = ctk.CTkFrame(tab, fg_color="transparent")
        top.grid(row=0, column=0, sticky="ew", padx=4, pady=(4, 2))
        ctk.CTkLabel(top, text="Unauthorized access attempts",
                     font=ctk.CTkFont(size=11), text_color=C_MUTED).pack(side="left")
        ctk.CTkButton(top, text="Refresh", width=70, height=24,
                      fg_color=C_SURF2, hover_color=C_BORDER,
                      font=ctk.CTkFont(size=11),
                      command=self._refresh_alert_tab).pack(side="right")

        self._alert_box = ctk.CTkTextbox(tab,
            fg_color=C_SURF2, text_color="#fca5a5",
            font=ctk.CTkFont(family="Consolas", size=11),
            border_width=0, corner_radius=8, state="disabled")
        self._alert_box.grid(row=1, column=0, sticky="nsew", padx=4, pady=(0, 4))

    def _mk_settings_tab(self):
        tab = self._tabs.tab("⚙ Settings")
        inner = ctk.CTkScrollableFrame(tab, fg_color="transparent")
        inner.pack(fill="both", expand=True, padx=4, pady=4)

        def row_label(text):
            ctk.CTkLabel(inner, text=text, font=ctk.CTkFont(size=11),
                         text_color=C_MUTED, anchor="w").pack(fill="x", pady=(6, 0))

        # Lock delay
        row_label("Lock delay (seconds)")
        r1 = ctk.CTkFrame(inner, fg_color="transparent")
        r1.pack(fill="x")
        self._delay_lbl = ctk.CTkLabel(r1, text=f"{self.settings.get_int('lock_delay_seconds')}s",
                                        font=ctk.CTkFont(size=12, weight="bold"),
                                        text_color=C_ACCENT, width=36)
        self._delay_lbl.pack(side="right")
        ctk.CTkSlider(r1, from_=3, to=15, number_of_steps=12,
                      fg_color=C_SURF2, progress_color=C_ACCENT,
                      command=self._on_delay).pack(side="left", fill="x", expand=True)

        # Strictness
        row_label("Recognition strictness")
        r2 = ctk.CTkFrame(inner, fg_color="transparent")
        r2.pack(fill="x")
        tol = self.settings.get_float("match_tolerance", 0.50)
        init_pct = int((1 - tol) * 100)
        self._thresh_lbl = ctk.CTkLabel(r2, text=f"{init_pct}%",
                                         font=ctk.CTkFont(size=12, weight="bold"),
                                         text_color=C_ACCENT, width=36)
        self._thresh_lbl.pack(side="right")
        ctk.CTkSlider(r2, from_=35, to=75, number_of_steps=40,
                      fg_color=C_SURF2, progress_color=C_ACCENT,
                      command=self._on_thresh).pack(side="left", fill="x", expand=True)

        # Liveness threshold (NEW)
        row_label("Anti-spoofing sensitivity")
        r3 = ctk.CTkFrame(inner, fg_color="transparent")
        r3.pack(fill="x")
        lv = self.settings.get_float("liveness_threshold", 0.15)
        self._lv_lbl = ctk.CTkLabel(r3, text=f"{int(lv*100)}%",
                                     font=ctk.CTkFont(size=12, weight="bold"),
                                     text_color=C_ACCENT, width=36)
        self._lv_lbl.pack(side="right")
        ctk.CTkSlider(r3, from_=5, to=50, number_of_steps=45,
                      fg_color=C_SURF2, progress_color=C_ACCENT,
                      command=self._on_liveness).pack(side="left", fill="x", expand=True)

        # Camera index
        row_label("Camera index")
        r4 = ctk.CTkFrame(inner, fg_color="transparent")
        r4.pack(fill="x")
        self._cam_var = ctk.StringVar(value=str(self.settings.get_int("camera_index", 0)))
        ctk.CTkOptionMenu(r4, values=["0", "1", "2", "3"], variable=self._cam_var,
                           command=lambda v: self.settings.set("camera_index", int(v)),
                           fg_color=C_SURF2, button_color=C_BORDER,
                           font=ctk.CTkFont(size=12), width=70).pack(side="right")

        # Shoulder-surf alert toggle (NEW)
        row_label("Shoulder-surf warning")
        r5 = ctk.CTkFrame(inner, fg_color="transparent")
        r5.pack(fill="x", pady=(0, 4))
        ss_var = ctk.BooleanVar(value=self.settings.get_bool("shoulder_surf_alert", True))
        ctk.CTkSwitch(r5, text="Warn when extra people in view",
                      variable=ss_var, onvalue=True, offvalue=False,
                      progress_color=C_ACCENT, font=ctk.CTkFont(size=11),
                      command=lambda: self.settings.set("shoulder_surf_alert", ss_var.get())
                      ).pack(side="left")

        ctk.CTkFrame(inner, fg_color=C_BORDER, height=1).pack(fill="x", pady=8)
        ctk.CTkButton(inner, text="Reset to Defaults", height=28,
                      fg_color="transparent", border_color=C_BORDER, border_width=1,
                      text_color=C_MUTED, hover_color=C_SURF2,
                      font=ctk.CTkFont(size=11),
                      command=self._reset_settings).pack(fill="x")

    def _mk_about_tab(self):
        tab = self._tabs.tab("ℹ About")
        ctk.CTkLabel(tab,
            text="🛡️ FaceGuard v2.0",
            font=ctk.CTkFont(size=16, weight="bold"),
            text_color=C_ACCENT).pack(pady=(18, 4))
        ctk.CTkLabel(tab,
            text="AI-powered face authentication\nfor Windows workstations",
            font=ctk.CTkFont(size=12), text_color=C_MUTED,
            justify="center").pack()
        ctk.CTkFrame(tab, fg_color=C_BORDER, height=1).pack(fill="x", padx=16, pady=12)
        features = [
            "✔  LBPH face recognition (fully offline)",
            "✔  Anti-spoofing texture analysis",
            "✔  Multi-face / shoulder-surf detection",
            "✔  Confidence smoothing (6-frame avg)",
            "✔  Windows auto-lock on intruder",
            "✔  Alert history logging",
        ]
        for f in features:
            ctk.CTkLabel(tab, text=f, font=ctk.CTkFont(size=11),
                         text_color=C_TEXT, anchor="w").pack(anchor="w", padx=20, pady=1)
        ctk.CTkFrame(tab, fg_color=C_BORDER, height=1).pack(fill="x", padx=16, pady=12)
        ctk.CTkLabel(tab, text="MIT License  •  github.com/YOUR_USERNAME/faceguard",
                     font=ctk.CTkFont(size=10), text_color=C_MUTED).pack()

    def _mk_statusbar(self):
        bar = ctk.CTkFrame(self.root, fg_color=C_SURF, height=36, corner_radius=0)
        bar.pack(fill="x", side="bottom")
        bar.pack_propagate(False)
        inner = ctk.CTkFrame(bar, fg_color="transparent")
        inner.pack(fill="both", expand=True, padx=16)
        self._st_dot = ctk.CTkLabel(inner, text="⬤",
                                     font=ctk.CTkFont(size=10), text_color=C_MUTED)
        self._st_dot.pack(side="left", pady=8)
        self._st_lbl = ctk.CTkLabel(inner,
            text="Ready — enroll your face to begin",
            font=ctk.CTkFont(size=12), text_color=C_MUTED)
        self._st_lbl.pack(side="left", padx=6, pady=8)
        self._cd_lbl = ctk.CTkLabel(inner, text="",
            font=ctk.CTkFont(size=14, weight="bold"), text_color=C_RED)
        self._cd_lbl.pack(side="right", pady=8)

    # ═══ ENROLLMENT ══════════════════════════════════════════════════════

    def _start_enroll(self):
        if self._enrolling or self._monitoring:
            return
        name = self._name_entry.get().strip()
        if not name:
            self._name_entry.configure(border_color=C_RED)
            self.root.after(1400, lambda: self._name_entry.configure(border_color=C_BORDER))
            self._log("Please enter your name first.", "orange")
            return
        cam_idx = int(self._cam_var.get())
        self._enroll_btn.configure(state="disabled", text="Opening camera…")
        self._set_status("Opening camera — please wait…", C_ACCENT)
        self._log(f"Opening camera {cam_idx}…", "blue")
        threading.Thread(
            target=self._open_camera_then_enroll,
            args=(name, cam_idx), daemon=True).start()

    def _open_camera_then_enroll(self, name: str, cam_idx: int):
        ok = self.engine.open_camera(cam_idx)
        self._safe_after(self._camera_open_failed if not ok else self._begin_enroll,
                         *([name] if ok else []))

    def _camera_open_failed(self):
        self._enroll_btn.configure(state="normal", text="📸  Register My Face")
        self._log("Cannot open camera! Try changing Camera index in Settings.", "red")
        self._set_status("Camera error — check Settings > Camera index", C_RED)

    def _begin_enroll(self, name: str):
        needed = self.settings.get_int("enroll_samples_needed", 5)
        self.engine.owner_samples = []
        self._enroll_count = 0
        self._enrolling    = True

        self._name_entry.configure(state="disabled")
        self._enroll_btn.configure(state="disabled", text="📸  Enrolling…")
        self._placeholder.place_forget()
        self._cam_ind.configure(text="⬤  Camera ON", text_color=C_GREEN)
        for d in self._dots:
            d.configure(text="○", text_color=C_BORDER)
        self._instruct.configure(
            text="Tips:\n• Face camera directly\n"
                 "• Good lighting on your face\n"
                 "• Try slight head angles between captures")
        self._set_status("Enrolling — look at camera and stay still", C_ACCENT)
        self._log(f"Enrolling '{name}' — capturing {needed} samples…", "blue")
        self._start_video_loop()
        threading.Thread(target=self._enroll_worker, args=(name, needed), daemon=True).start()

    def _enroll_worker(self, name: str, needed: int):
        angle_hints = [
            "Look straight at camera",
            "Slight left tilt",
            "Slight right tilt",
            "Chin slightly down",
            "Back to centre — final capture",
        ]
        while self._enroll_count < needed and self._enrolling:
            if not self.engine.is_camera_open():
                self._safe_after(self._log, "Camera disconnected during enrollment.", "red")
                break
            frame = self.engine.read_frame()
            if frame is None:
                time.sleep(0.1)
                continue
            hint = angle_hints[min(self._enroll_count, len(angle_hints) - 1)]
            ok, quality, face_found = self.engine.enroll_from_frame(frame)
            annotated = self.engine.draw_enrollment_overlay(
                frame, self._enroll_count, needed, quality, face_found)
            with self._frame_lock:
                self._latest_frame = annotated
            if ok:
                n = self._enroll_count
                self._enroll_count += 1
                self._safe_after(self._dot_ok, n, quality)
                self._safe_after(self._enroll_hint.configure,
                                 {"text": f"✔ Sample {self._enroll_count}/{needed}  —  {hint}"})
                self._safe_after(self._log,
                                 f"Sample {self._enroll_count} captured  (quality={quality:.0f})", "green")
            else:
                msg = (f"Quality too low ({quality:.0f}) — better lighting?"
                       if face_found else "No face detected — centre your face in frame")
                self._safe_after(self._enroll_hint.configure, {"text": msg})
            time.sleep(0.8)

        if self._enrolling and self._enroll_count >= needed:
            self._enrolling = False
            self.engine.finalize_enrollment(name)
            self._safe_after(self._enroll_done, name)
        else:
            self._enrolling = False

    def _dot_ok(self, idx: int, quality: float):
        if idx < len(self._dots):
            c = C_GREEN if quality > 50 else C_YELLOW if quality > 30 else C_ORANGE
            self._dots[idx].configure(text="●", text_color=c)

    def _enroll_done(self, name: str):
        raw   = len(self.engine.owner_samples)
        total = raw * 7
        self._log(f"✔ '{name}' enrolled — {raw} samples × 7 = {total} training images", "green")
        self._set_status("Enrollment complete — start monitoring!", C_GREEN)
        self._enroll_hint.configure(
            text=f"✔ {raw} raw → {total} training images (LBPH trained)")
        self._instruct.configure(text="")
        self._enroll_btn.configure(text="📸  Register My Face")
        self._refresh_owner_ui()

    def _refresh_owner_ui(self):
        name = self.engine.owner_name
        n    = len(self.engine.owner_samples)
        self._owner_name_lbl.configure(text=f"✔  {name}", text_color=C_GREEN)
        self._owner_sub_lbl.configure(
            text=f"{n} samples  •  {n*7} training images  •  LBPH v2",
            text_color=C_MUTED)
        self._enroll_btn.configure(state="disabled")
        self._name_entry.configure(state="disabled")
        self._start_btn.configure(state="normal")
        self._clear_btn.configure(state="normal")

    def _clear_owner(self):
        self._stop_monitoring()
        self.engine.clear_owner()
        self.engine.release_camera()
        self._owner_name_lbl.configure(text="No owner enrolled", text_color=C_MUTED)
        self._owner_sub_lbl.configure(text="")
        self._enroll_btn.configure(state="normal", text="📸  Register My Face")
        self._name_entry.configure(state="normal")
        self._name_entry.delete(0, "end")
        self._start_btn.configure(state="disabled")
        self._stop_btn.configure(state="disabled")
        self._clear_btn.configure(state="disabled")
        self._enroll_hint.configure(text="")
        self._instruct.configure(text="")
        for d in self._dots:
            d.configure(text="○", text_color=C_BORDER)
        self._cam_ind.configure(text="⬤  Camera OFF", text_color=C_MUTED)
        self._stop_video_loop()
        self._show_placeholder()
        self._log("Owner data deleted.", "orange")
        self._set_status("Cleared — enroll again to begin", C_MUTED)

    # ═══ MONITORING ══════════════════════════════════════════════════════

    def _start_monitoring(self):
        if not self.engine.has_owner():
            return
        cam_idx = int(self._cam_var.get())
        self._start_btn.configure(state="disabled", text="▶  Starting…")
        self._set_status("Opening camera…", C_ACCENT)
        threading.Thread(
            target=self._open_camera_then_monitor, args=(cam_idx,), daemon=True).start()

    def _open_camera_then_monitor(self, cam_idx: int):
        ok = self.engine.open_camera(cam_idx)
        self._safe_after(self._monitor_camera_failed if not ok else self._begin_monitoring)

    def _monitor_camera_failed(self):
        self._start_btn.configure(state="normal", text="▶  Monitor")
        self._log("Cannot open camera for monitoring.", "red")
        self._set_status("Camera error", C_RED)

    def _begin_monitoring(self):
        self._placeholder.place_forget()
        self._cam_ind.configure(text="⬤  Camera ON", text_color=C_GREEN)
        self._rec_dot.configure(text_color=C_RED)
        self._monitoring = True
        self._start_btn.configure(state="disabled", text="▶  Monitor")
        self._stop_btn.configure(state="normal")
        self._clear_btn.configure(state="disabled")
        self._enroll_btn.configure(state="disabled")
        self._start_video_loop()
        self.monitor.start()
        self._log("Monitoring started.", "blue")
        self._set_status("Monitoring active — watching for your face", C_GREEN)

    def _stop_monitoring(self):
        self.monitor.stop()
        self._monitoring = False
        self._stop_video_loop()
        self._cd_lbl.configure(text="")
        self._hide_shoulder_banner()
        self._start_btn.configure(
            state="normal" if self.engine.has_owner() else "disabled",
            text="▶  Monitor")
        self._stop_btn.configure(state="disabled")
        self._clear_btn.configure(state="normal" if self.engine.has_owner() else "disabled")
        self._enroll_btn.configure(state="disabled" if self.engine.has_owner() else "normal")
        self._rec_dot.configure(text_color=C_MUTED)
        self._conf_bar.set(0)
        self._conf_pct.configure(text="—")
        self._liveness_badge.configure(text="")
        self._log("Monitoring stopped.", "orange")
        self._set_status("Monitoring stopped", C_MUTED)

    # ═══ VIDEO LOOP ══════════════════════════════════════════════════════

    def _start_video_loop(self):
        if self._video_active:
            return
        self._video_active = True
        self._stop_video.clear()
        self._video_tick()

    def _stop_video_loop(self):
        self._video_active = False
        self._stop_video.set()
        with self._frame_lock:
            self._latest_frame = None

    def _show_placeholder(self):
        self._vid_lbl.configure(image="")
        self._placeholder.place(relx=0.5, rely=0.5, anchor="center")

    def _video_tick(self):
        if not self._video_active or self._stop_video.is_set():
            return
        frame = None
        with self._frame_lock:
            if self._latest_frame is not None:
                frame = self._latest_frame.copy()
                self._latest_frame = None
        if frame is None and self.engine.is_camera_open():
            frame = self.engine.read_frame()
        if frame is not None:
            try:
                frame = cv2.flip(frame, 1)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                pil = Image.fromarray(rgb)
                w = max(self._vid_lbl.winfo_width(),  380)
                h = max(self._vid_lbl.winfo_height(), 280)
                pil = pil.resize((w, h), Image.BILINEAR)
                img = ctk.CTkImage(light_image=pil, dark_image=pil, size=(w, h))
                self._vid_lbl.configure(image=img)
                self._vid_lbl.image = img
            except Exception:
                pass
        if self._video_active and not self._stop_video.is_set():
            self.root.after(self.VIDEO_MS, self._video_tick)
        else:
            self._video_active = False

    # ═══ MONITOR CALLBACKS ═══════════════════════════════════════════════

    def _cb_frame(self, annotated: np.ndarray, result: DetectionResult):
        with self._frame_lock:
            self._latest_frame = annotated
        conf = result.confidence if result.face_found else 0.0
        self._safe_after(self._update_conf, conf, result.is_owner,
                         result.face_found, result.liveness_ok)

    def _update_conf(self, conf: float, is_owner: bool, face_found: bool, liveness_ok: bool):
        self._conf_bar.set(conf)
        self._conf_pct.configure(text=f"{int(conf*100)}%")
        if not face_found:
            self._conf_bar.configure(progress_color=C_ORANGE)
            self._liveness_badge.configure(text="", text_color=C_MUTED)
        elif is_owner:
            self._conf_bar.configure(progress_color=C_GREEN)
            if liveness_ok:
                self._liveness_badge.configure(text="● LIVE", text_color=C_GREEN)
            else:
                self._liveness_badge.configure(text="⚠ SPOOF?", text_color=C_ORANGE)
        else:
            self._conf_bar.configure(progress_color=C_RED)
            self._liveness_badge.configure(text="", text_color=C_MUTED)

    def _cb_status(self, msg: str, color: str):
        cm = {"green": C_GREEN, "red": C_RED, "orange": C_ORANGE, "blue": C_ACCENT}
        self._safe_after(self._set_status, msg, cm.get(color, C_MUTED))

    def _cb_alert(self, reason: str):
        self._safe_after(self._log, f"⚠  ALERT: {reason}", "red")
        self._safe_after(self._refresh_alert_tab)

    def _cb_alert_clear(self):
        self._safe_after(self._cd_lbl.configure, {"text": ""})

    def _cb_tick(self, remaining: int, reason: str):
        self._safe_after(self._cd_lbl.configure, {"text": f"🔒 Locking in {remaining}s"})

    def _cb_locked(self, reason: str):
        self._safe_after(self._on_locked_ui, reason)

    def _on_locked_ui(self, reason: str):
        self._cd_lbl.configure(text="")
        self._log(f"🔒 LOCKED — {reason}", "red")
        self._set_status(f"Locked: {reason}", C_RED)
        self.lock_sys.unlock_state()

    def _cb_cancelled(self):
        self._safe_after(self._cd_lbl.configure, {"text": ""})

    def _cb_shoulder_surf(self, msg: str):
        """Called when extra face(s) detected while owner is present."""
        if self.settings.get_bool("shoulder_surf_alert", True):
            self._safe_after(self._show_shoulder_banner)
            self._safe_after(self._log, f"👁  Shoulder surf: {msg}", "orange")

    def _show_shoulder_banner(self):
        if not self._shoulder_warn_active:
            self._shoulder_banner.pack(fill="x", padx=10, pady=(0, 4))
            self._shoulder_warn_active = True
        self.root.after(4000, self._hide_shoulder_banner)

    def _hide_shoulder_banner(self):
        if self._shoulder_warn_active:
            self._shoulder_banner.pack_forget()
            self._shoulder_warn_active = False

    # ═══ ALERT TAB ═══════════════════════════════════════════════════════

    def _refresh_alert_tab(self):
        history = self.monitor.get_alert_history()
        self._alert_box.configure(state="normal")
        self._alert_box.delete("1.0", "end")
        if history:
            self._alert_box.insert("end", "\n".join(reversed(history)) + "\n")
        else:
            self._alert_box.insert("end", "No alerts yet.\n")
        self._alert_box.configure(state="disabled")

    # ═══ SETTINGS CALLBACKS ══════════════════════════════════════════════

    def _on_delay(self, v):
        iv = int(v)
        self._delay_lbl.configure(text=f"{iv}s")
        self.settings.set("lock_delay_seconds", iv)

    def _on_thresh(self, v):
        iv = int(v)
        self._thresh_lbl.configure(text=f"{iv}%")
        tol = round(1 - iv / 100, 2)
        self.settings.set("match_tolerance", tol)
        self.engine.MATCH_THRESHOLD = round(tol * 120, 1)

    def _on_liveness(self, v):
        fv = round(int(v) / 100, 2)
        self._lv_lbl.configure(text=f"{int(v)}%")
        self.settings.set("liveness_threshold", fv)
        self.engine.LIVENESS_THRESHOLD = fv

    def _reset_settings(self):
        self.settings.reset()
        self._log("Settings reset to defaults.", "orange")

    # ═══ HELPERS ═════════════════════════════════════════════════════════

    def _set_status(self, msg: str, color=C_MUTED):
        self._st_lbl.configure(text=msg, text_color=color)
        self._st_dot.configure(text_color=color)

    def _log(self, msg: str, color: str = "white"):
        ts   = datetime.now().strftime("%H:%M:%S")
        line = f"{ts}  {msg}\n"
        self._log_box.configure(state="normal")
        self._log_box.insert("end", line)
        self._log_box.configure(state="disabled")
        self._log_box.see("end")
        # Trim to 200 lines
        content = self._log_box.get("1.0", "end").split("\n")
        if len(content) > 210:
            self._log_box.configure(state="normal")
            self._log_box.delete("1.0", "20.0")
            self._log_box.configure(state="disabled")
        logger.info(msg)

    def _on_close(self):
        self._alive = False
        self.monitor.stop()
        self._stop_video_loop()
        self.engine.release_camera()
        self.root.destroy()

    # ═══ RUN ═════════════════════════════════════════════════════════════

    def run(self):
        self._log("FaceGuard v2.0 started.", "blue")
        if self.engine.has_owner():
            self._refresh_owner_ui()
            self._log(
                f"Owner '{self.engine.owner_name}' loaded "
                f"({len(self.engine.owner_samples)} samples).", "green")
        self.root.mainloop()
