"""Professional Tkinter + Pillow desktop studio interface for GestureDrum Vision."""

from collections import deque
from dataclasses import dataclass
from pathlib import Path
import queue
import sys
import threading
import time
import tkinter as tk
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageTk

from config.settings import Settings
from src.camera import CameraDisconnectedError, CameraError, CameraManager
from src.drum_zone_mapper import DrumZone, DrumZoneMapper
from src.event_logger import EventLogger
from src.event_manager import GestureEvent
from src.hand_tracker import HandTracker, HandTrackerError, ModelAssetError
from src.local_audio import LocalDrumAudioEngine, is_udp_port_in_use
from src.osc_sender import OscEventSender
from src.strike_detector import StrikeState
from src.visualizer import Visualizer

# Visual Design System: Dark Navy / Charcoal + Purple, Electric Blue & Cyan
THEME = {
    "bg_root": "#0B0F1A",
    "bg_nav": "#101627",
    "bg_glass": "#141C30",
    "bg_card": "#19223B",
    "bg_card_hi": "#202C4D",
    "bg_stage": "#0D1322",
    "border": "#28365A",
    "border_glow": "#00D2FF",
    "accent_purple": "#7C5CFF",
    "accent_blue": "#3B82F6",
    "accent_cyan": "#00D2FF",
    "accent_mint": "#2EE59D",
    "accent_gold": "#FFC857",
    "accent_coral": "#FF5C77",
    "text_primary": "#F4F7FF",
    "text_secondary": "#A7B7D9",
    "text_muted": "#6E81A8",
    "status_green": "#2EE59D",
    "status_yellow": "#FFD166",
    "status_red": "#FF5C77",
}

KIT_PAD_ORDER: Tuple[Tuple[str, str, int, str, str], ...] = (
    ("crash_cymbal", "Crash Cymbal", 49, "cymbal", "#FFC857"),
    ("hi_hat", "Hi-Hat", 42, "cymbal", "#FFD97D"),
    ("high_tom", "High Tom", 50, "drum", "#00D2FF"),
    ("low_tom", "Floor Tom", 43, "drum", "#4F9DFF"),
    ("snare", "Snare", 38, "drum", "#2EE59D"),
    ("kick", "Kick", 36, "kick", "#B56BFF"),
    ("ride_cymbal", "Ride Cymbal", 51, "cymbal", "#F4B942"),
)

ONBOARDING_STEPS: Tuple[Tuple[str, str, str], ...] = (
    ("Step 1", "Connect your camera.", "Your webcam streams directly to the studio stage."),
    ("Step 2", "Position your hands in front of the camera.", "Keep 1 or 2 hands comfortably visible above your lap."),
    ("Step 3", "Wait until hand tracking is detected.", "Cyan (Left) and Green (Right) rings lock onto your hands."),
    ("Step 4", "Move your hand to trigger drum gestures.", "Strike downward cleanly inside any virtual drum or cymbal."),
    ("Step 5", "Enjoy playing your virtual drum kit.", "Adjust volume, pads, or sensitivity anytime in Audio & Settings."),
)


@dataclass
class GestureFeedbackState:
    """Human-readable live gesture & instrument feedback state."""

    left_hand_active: bool = False
    right_hand_active: bool = False
    detected_hand_text: str = "Waiting for hands"
    action_text: str = "Ready to play"
    status_text: str = "Position your hands in front of the camera."
    triggered_instrument: str = "-"
    last_instrument: str = "-"
    confidence: float = 0.0
    velocity: int = 0
    activity_active: bool = False
    ml_mode_label: str = "Checking AI..."
    fps: float = 0.0
    total_hits: int = 0


def format_event_feedback(
    event: GestureEvent,
    sound_ok: bool = True,
    total_hits: int = 1,
) -> GestureFeedbackState:
    """Build beginner-friendly feedback fields from a real GestureEvent."""
    hand_upper = f"{event.hand.upper()} HAND"
    return GestureFeedbackState(
        left_hand_active=(event.hand.lower() == "left"),
        right_hand_active=(event.hand.lower() == "right"),
        detected_hand_text=f"Gesture detected: {hand_upper}",
        action_text=f"Action: {event.instrument.upper()} HIT",
        status_text=(
            "Status: Sound triggered successfully."
            if sound_ok
            else "Status: Hit detected (audio muted or offline)."
        ),
        triggered_instrument=event.instrument,
        last_instrument=event.instrument,
        confidence=float(event.confidence),
        velocity=int(event.velocity),
        activity_active=True,
        total_hits=total_hits,
    )


class GestureDrumStudioApp:
    """Interactive Tkinter music-studio desktop interface wired to live backend."""

    def __init__(
        self,
        settings: Settings,
        model_arg: Optional[str] = None,
        use_ml: bool = True,
        external_audio_only: bool = False,
        pipeline_cls: Optional[type] = None,
        show_onboarding: bool = True,
    ) -> None:
        self.settings = settings
        self.model_arg = model_arg
        self.use_ml = use_ml
        self.external_audio_only = external_audio_only
        self._pipeline_cls = pipeline_cls
        self.show_onboarding_on_start = show_onboarding

        self.root = tk.Tk()
        self.root.title("GestureDrum Vision - Virtual Electronic Drum Studio")
        sw = self.root.winfo_screenwidth()
        sh = self.root.winfo_screenheight()
        init_w = max(920, min(1320, sw - 48))
        init_h = max(590, min(800, sh - 72))
        self.root.geometry(f"{init_w}x{init_h}+16+10")
        self.root.minsize(900, 580)
        self.root.configure(bg=THEME["bg_root"])

        # Shared thread-safe state updated by camera/ML worker
        self._state_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._command_queue: "queue.SimpleQueue[Tuple[str, Any]]" = queue.SimpleQueue()
        self._worker_thread: Optional[threading.Thread] = None

        self._latest_rgb_frame: Optional[Any] = None
        self._photo_image: Optional[ImageTk.PhotoImage] = None
        self._video_dims: Tuple[int, int] = (860, 480)
        self._last_frame_geom: Optional[Tuple[float, float, float, float]] = None

        self._stage_mapper = DrumZoneMapper.from_json(
            self.settings.drum_mapping_path,
            zone_scale=self.settings.zone_scale,
        )
        self._offline_visualizer = Visualizer(
            display_fps=False,
            max_hands=self.settings.max_num_hands,
            zone_scale=self.settings.zone_scale,
        )
        self._edit_layout_mode: bool = False
        self._drag_zone_id: Optional[str] = None
        self._drag_orig_pos: Optional[Tuple[float, float]] = None
        self._swap_target_zone_id: Optional[str] = None
        self._layout_dirty: bool = False
        self._layout_status_text: str = "Drag any pad to move • Drop onto another pad to swap"

        self._camera_status_level = "yellow"  # green | yellow | red
        self._camera_status_text = "Camera: Initializing..."
        self._camera_error = ""
        self._audio_status_level = "yellow"
        self._audio_status_text = "Audio: Starting..."
        self._audio_device_text = "Detecting output device..."
        self._audio_error = ""
        self._sample_status_text = "Drum Kit: Loading..."

        self._feedback = GestureFeedbackState()
        self._recent_hits: Deque[str] = deque(maxlen=6)
        self._pad_flash_until: Dict[str, Tuple[float, int]] = {}
        self._last_hit_flash_until: float = 0.0

        # Backend audio + OSC created on UI/controller side so Test/Mute/Volume work anytime
        self._osc_sender: Optional[OscEventSender] = None
        self._local_audio: Optional[LocalDrumAudioEngine] = None
        self._pipeline_ref = None
        self._settings_win: Optional[tk.Toplevel] = None
        self._onboarding_overlay: Optional[tk.Frame] = None

        self._volume_var = tk.DoubleVar(value=135.0)
        self._muted_var = tk.BooleanVar(value=False)

        self._init_audio_backend()
        self._build_ui()
        if self.show_onboarding_on_start:
            self._show_onboarding_overlay()

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    # ------------------------------------------------------------------ Audio backend
    def _init_audio_backend(self) -> None:
        self._osc_sender = OscEventSender(
            host=self.settings.osc_host,
            port=self.settings.osc_port,
            enabled=self.settings.enable_audio_output,
            address=self.settings.osc_address,
        )
        if not self.settings.enable_audio_output:
            self._audio_status_level = "red"
            self._audio_status_text = "Audio: Disabled"
            self._audio_device_text = "Audio disabled via --no-audio"
            self._sample_status_text = "0/7 WAVs (Disabled)"
            return

        self._osc_sender.send_ping()
        if not self.external_audio_only and not is_udp_port_in_use(
            self.settings.osc_host, self.settings.osc_port
        ):
            self._local_audio = LocalDrumAudioEngine(master_volume=1.35)
            if self._local_audio.start():
                info = self._local_audio.get_device_info()
                self._audio_status_level = "green"
                self._audio_status_text = "Audio Engine: Ready"
                dev_short = str(info["device_name"])[:24]
                self._audio_device_text = (
                    f"{dev_short} • {info['sample_rate'] // 1000}kHz"
                )
                self._sample_status_text = f"{info['sample_count']}/7 Drum WAVs Loaded"
                self._audio_error = ""
            else:
                self._audio_status_level = "red"
                self._audio_status_text = "Audio Engine: Error"
                self._audio_error = (
                    self._local_audio.last_error
                    or "Could not open speaker output device."
                )
                self._audio_device_text = "Check speakers/headphones and click Reconnect Audio"
                self._sample_status_text = f"{self._local_audio.sample_count}/7 WAVs"
        else:
            self._audio_status_level = "green"
            self._audio_status_text = f"External Audio (UDP :{self.settings.osc_port})"
            self._audio_device_text = f"Streaming OSC to {self.settings.osc_host}:{self.settings.osc_port}"
            self._sample_status_text = "External Engine Active"

    def _reconnect_audio(self) -> None:
        if self._local_audio is not None:
            self._local_audio.close()
            self._local_audio = None
        if self._osc_sender is not None:
            self._osc_sender.close()
        self._init_audio_backend()
        if self._local_audio is not None:
            self._local_audio.set_volume(float(self._volume_var.get()) / 100.0)
            self._local_audio.set_muted(bool(self._muted_var.get()))
        self._refresh_audio_panel_ui()

    def _trigger_sound(self, midi_note: int, velocity: int, zone_id: str, instrument: str) -> bool:
        played = False
        if self._local_audio is not None and self._local_audio.active:
            played = self._local_audio.trigger(midi_note, velocity)
        elif self._osc_sender is not None and not self._muted_var.get():
            played = True
        now = time.perf_counter()
        with self._state_lock:
            self._pad_flash_until[zone_id] = (now + 0.30, velocity)
            self._last_hit_flash_until = now + 0.45
            self._feedback.triggered_instrument = instrument
            self._feedback.last_instrument = instrument
            self._feedback.velocity = velocity
            self._feedback.activity_active = True
            self._recent_hits.appendleft(f"{instrument} • Vel {velocity}")
        return played

    # ------------------------------------------------------------------ UI Building
    def _build_ui(self) -> None:
        self.root.grid_rowconfigure(1, weight=1)
        self.root.grid_columnconfigure(0, weight=1)

        self._build_top_nav()
        self._build_main_workspace()
        self._build_bottom_audio_panel()

    def _build_top_nav(self) -> None:
        nav = tk.Frame(
            self.root,
            bg=THEME["bg_nav"],
            height=58,
            highlightthickness=1,
            highlightbackground=THEME["border"],
        )
        nav.grid(row=0, column=0, sticky="ew")
        nav.grid_propagate(False)

        # Left: Custom drawn studio logo + title
        brand_frame = tk.Frame(nav, bg=THEME["bg_nav"])
        brand_frame.pack(side="left", padx=(14, 10), pady=6)

        logo_cv = tk.Canvas(
            brand_frame,
            width=38,
            height=38,
            bg=THEME["bg_nav"],
            highlightthickness=0,
        )
        logo_cv.pack(side="left", padx=(0, 8))
        logo_cv.create_oval(3, 3, 35, 35, fill="#1E2747", outline=THEME["accent_purple"], width=2)
        logo_cv.create_oval(9, 9, 29, 29, outline=THEME["accent_cyan"], width=2)
        logo_cv.create_oval(15, 15, 23, 23, fill=THEME["accent_mint"], outline="")

        title_col = tk.Frame(brand_frame, bg=THEME["bg_nav"])
        title_col.pack(side="left")
        tk.Label(
            title_col,
            text="GestureDrum Vision",
            font=("Segoe UI", 13, "bold"),
            fg=THEME["text_primary"],
            bg=THEME["bg_nav"],
        ).pack(anchor="w")
        tk.Label(
            title_col,
            text="Virtual Electronic Drum Studio",
            font=("Segoe UI", 8),
            fg=THEME["accent_cyan"],
            bg=THEME["bg_nav"],
        ).pack(anchor="w")

        # Pack Right buttons before center status pills so controls stay visible on smaller screens
        btn_row = tk.Frame(nav, bg=THEME["bg_nav"])
        btn_row.pack(side="right", padx=(8, 14))

        self._edit_layout_btn = tk.Button(
            btn_row,
            text="🎛 Edit Pads",
            command=self._toggle_edit_layout_mode,
            font=("Segoe UI", 9, "bold"),
            fg=THEME["text_primary"],
            bg=THEME["bg_card"],
            activebackground=THEME["bg_card_hi"],
            activeforeground=THEME["accent_cyan"],
            relief="flat",
            padx=10,
            pady=5,
            cursor="hand2",
            bd=0,
        )
        self._edit_layout_btn.pack(side="left", padx=(0, 6))

        self._settings_btn = tk.Button(
            btn_row,
            text="⚙ Settings",
            command=self._open_settings_dialog,
            font=("Segoe UI", 9, "bold"),
            fg=THEME["text_primary"],
            bg=THEME["bg_card"],
            activebackground=THEME["bg_card_hi"],
            activeforeground=THEME["accent_cyan"],
            relief="flat",
            padx=10,
            pady=5,
            cursor="hand2",
            bd=0,
        )
        self._settings_btn.pack(side="left", padx=(0, 6))

        self._help_btn = tk.Button(
            btn_row,
            text="? Help",
            command=self._show_onboarding_overlay,
            font=("Segoe UI", 9, "bold"),
            fg="#09101D",
            bg=THEME["accent_cyan"],
            activebackground="#47E0FF",
            activeforeground="#09101D",
            relief="flat",
            padx=11,
            pady=5,
            cursor="hand2",
            bd=0,
        )
        self._help_btn.pack(side="left")

        # Center: Connection, Camera & Audio status pills
        status_row = tk.Frame(nav, bg=THEME["bg_nav"])
        status_row.pack(side="left", expand=True, padx=6)

        self._overall_dot, self._overall_lbl = self._make_status_pill(
            status_row, "Starting..."
        )
        self._cam_dot, self._cam_lbl = self._make_status_pill(
            status_row, self._camera_status_text
        )
        self._aud_dot, self._aud_lbl = self._make_status_pill(
            status_row, self._audio_status_text
        )

    def _make_status_pill(self, parent: tk.Widget, initial_text: str) -> Tuple[tk.Canvas, tk.Label]:
        pill = tk.Frame(
            parent,
            bg=THEME["bg_card"],
            highlightthickness=1,
            highlightbackground=THEME["border"],
            padx=10,
            pady=5,
        )
        pill.pack(side="left", padx=5)
        dot = tk.Canvas(pill, width=12, height=12, bg=THEME["bg_card"], highlightthickness=0)
        dot.pack(side="left", padx=(0, 6))
        dot.create_oval(2, 2, 10, 10, fill=THEME["status_yellow"], outline="", tags="led")
        lbl = tk.Label(
            pill,
            text=initial_text,
            font=("Segoe UI", 9, "bold"),
            fg=THEME["text_primary"],
            bg=THEME["bg_card"],
        )
        lbl.pack(side="left")
        return dot, lbl

    def _set_pill_state(
        self,
        dot: tk.Canvas,
        lbl: tk.Label,
        level: str,
        text: str,
    ) -> None:
        color = {
            "green": THEME["status_green"],
            "yellow": THEME["status_yellow"],
            "red": THEME["status_red"],
        }.get(level, THEME["status_yellow"])
        dot.itemconfig("led", fill=color)
        lbl.configure(text=text)

    def _build_main_workspace(self) -> None:
        body = tk.Frame(self.root, bg=THEME["bg_root"])
        body.grid(row=1, column=0, sticky="nsew", padx=12, pady=(10, 8))
        body.grid_rowconfigure(0, weight=1)
        body.grid_columnconfigure(0, weight=1)
        body.grid_columnconfigure(1, weight=0)

        # LEFT/CENTER: Studio Webcam Stage + Visual Virtual Drum Kit Strip
        center_stage = tk.Frame(body, bg=THEME["bg_root"])
        center_stage.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        center_stage.grid_rowconfigure(0, weight=1)
        center_stage.grid_rowconfigure(1, weight=0)
        center_stage.grid_columnconfigure(0, weight=1)

        self._video_card = tk.Frame(
            center_stage,
            bg=THEME["bg_stage"],
            highlightthickness=1,
            highlightbackground=THEME["border"],
        )
        self._video_card.grid(row=0, column=0, sticky="nsew")
        self._video_card.grid_rowconfigure(0, weight=0)
        self._video_card.grid_rowconfigure(1, weight=1)
        self._video_card.grid_columnconfigure(0, weight=1)

        # Collapsible Pad Layout Toolbar (shown only when Edit Pads is active)
        self._layout_toolbar = tk.Frame(
            self._video_card,
            bg=THEME["bg_nav"],
            highlightthickness=1,
            highlightbackground=THEME["accent_purple"],
            padx=10,
            pady=5,
        )
        self._layout_hint_lbl = tk.Label(
            self._layout_toolbar,
            text=self._layout_status_text,
            font=("Segoe UI", 8, "bold"),
            fg=THEME["accent_cyan"],
            bg=THEME["bg_nav"],
            anchor="w",
        )
        self._layout_hint_lbl.pack(side="left", fill="x", expand=True)

        layout_btns = tk.Frame(self._layout_toolbar, bg=THEME["bg_nav"])
        layout_btns.pack(side="right")

        self._preset_right_btn = tk.Button(
            layout_btns,
            text="Right-Handed",
            command=lambda: self._apply_layout_preset("right_handed"),
            font=("Segoe UI", 8, "bold"),
            fg=THEME["text_primary"],
            bg=THEME["bg_card"],
            activebackground=THEME["bg_card_hi"],
            relief="flat",
            padx=8,
            pady=3,
            cursor="hand2",
            bd=0,
        )
        self._preset_right_btn.pack(side="left", padx=(0, 4))

        self._preset_left_btn = tk.Button(
            layout_btns,
            text="Left-Handed",
            command=lambda: self._apply_layout_preset("left_handed"),
            font=("Segoe UI", 8, "bold"),
            fg=THEME["text_primary"],
            bg=THEME["bg_card"],
            activebackground=THEME["bg_card_hi"],
            relief="flat",
            padx=8,
            pady=3,
            cursor="hand2",
            bd=0,
        )
        self._preset_left_btn.pack(side="left", padx=(0, 4))

        self._preset_custom_btn = tk.Button(
            layout_btns,
            text="Custom",
            command=lambda: self._apply_layout_preset("custom"),
            font=("Segoe UI", 8, "bold"),
            fg=THEME["text_primary"],
            bg=THEME["bg_card"],
            activebackground=THEME["bg_card_hi"],
            relief="flat",
            padx=8,
            pady=3,
            cursor="hand2",
            bd=0,
        )
        self._preset_custom_btn.pack(side="left", padx=(0, 4))

        self._flip_layout_btn = tk.Button(
            layout_btns,
            text="Flip L↔R",
            command=self._flip_layout_horizontal,
            font=("Segoe UI", 8, "bold"),
            fg=THEME["accent_gold"],
            bg=THEME["bg_card"],
            activebackground=THEME["bg_card_hi"],
            relief="flat",
            padx=8,
            pady=3,
            cursor="hand2",
            bd=0,
        )
        self._flip_layout_btn.pack(side="left", padx=(0, 6))

        self._save_layout_btn = tk.Button(
            layout_btns,
            text="Save Layout",
            command=self._save_layout_to_file,
            font=("Segoe UI", 8, "bold"),
            fg="#09101D",
            bg=THEME["accent_mint"],
            activebackground="#5CF2B8",
            relief="flat",
            padx=9,
            pady=3,
            cursor="hand2",
            bd=0,
        )
        self._save_layout_btn.pack(side="left", padx=(0, 4))

        self._done_layout_btn = tk.Button(
            layout_btns,
            text="Done",
            command=lambda: self._set_edit_layout_mode(False),
            font=("Segoe UI", 8, "bold"),
            fg=THEME["text_primary"],
            bg=THEME["accent_purple"],
            activebackground="#937AFF",
            relief="flat",
            padx=9,
            pady=3,
            cursor="hand2",
            bd=0,
        )
        self._done_layout_btn.pack(side="left")

        self._video_canvas = tk.Canvas(
            self._video_card,
            bg=THEME["bg_stage"],
            highlightthickness=0,
        )
        self._video_canvas.grid(row=1, column=0, sticky="nsew", padx=4, pady=4)
        self._video_canvas.bind("<Configure>", self._on_video_resize)
        self._video_canvas.bind("<ButtonPress-1>", self._on_stage_press)
        self._video_canvas.bind("<B1-Motion>", self._on_stage_drag)
        self._video_canvas.bind("<ButtonRelease-1>", self._on_stage_release)
        self._video_canvas.bind("<Motion>", self._on_stage_motion)

        # Friendly prompt & recovery footer inside stage when hands missing or camera error
        self._stage_banner = tk.Frame(
            self._video_card,
            bg=THEME["bg_card"],
            highlightthickness=1,
            highlightbackground=THEME["accent_purple"],
            padx=12,
            pady=6,
        )
        self._stage_banner_lbl = tk.Label(
            self._stage_banner,
            text="Show 1 or 2 hands in front of your camera to start playing.",
            font=("Segoe UI", 10, "bold"),
            fg=THEME["text_primary"],
            bg=THEME["bg_card"],
        )
        self._stage_banner_lbl.pack(side="left")
        self._cam_retry_btn = tk.Button(
            self._stage_banner,
            text="Retry Camera",
            command=lambda: self._command_queue.put(("retry_camera", None)),
            font=("Segoe UI", 9, "bold"),
            fg="#09101D",
            bg=THEME["accent_gold"],
            relief="flat",
            padx=10,
            pady=3,
            cursor="hand2",
        )
        self._stage_banner.place(relx=0.5, rely=0.95, anchor="s")

        # Interactive Electronic Drum Kit Pad Strip below webcam
        kit_frame = tk.Frame(
            center_stage,
            bg=THEME["bg_glass"],
            height=96,
            highlightthickness=1,
            highlightbackground=THEME["border"],
        )
        kit_frame.grid(row=1, column=0, sticky="ew", pady=(6, 0))
        kit_frame.grid_propagate(False)

        kit_hdr = tk.Frame(kit_frame, bg=THEME["bg_glass"])
        kit_hdr.pack(fill="x", padx=12, pady=(6, 2))
        tk.Label(
            kit_hdr,
            text="VIRTUAL ELECTRONIC DRUM KIT",
            font=("Segoe UI", 9, "bold"),
            fg=THEME["accent_cyan"],
            bg=THEME["bg_glass"],
        ).pack(side="left")
        tk.Label(
            kit_hdr,
            text="Glows on gesture hit  •  Click any pad to audition sound",
            font=("Segoe UI", 8),
            fg=THEME["text_muted"],
            bg=THEME["bg_glass"],
        ).pack(side="right")

        self._kit_canvas = tk.Canvas(
            kit_frame,
            height=84,
            bg=THEME["bg_glass"],
            highlightthickness=0,
            cursor="hand2",
        )
        self._kit_canvas.pack(fill="both", expand=True, padx=10, pady=(0, 6))
        self._kit_canvas.bind("<Button-1>", self._on_kit_pad_click)
        self._kit_pad_regions: List[Tuple[float, float, str, str, int]] = []

        # RIGHT PANEL: Real-Time Gesture Feedback
        self._build_right_feedback_panel(body)

    def _build_right_feedback_panel(self, parent: tk.Widget) -> None:
        right = tk.Frame(
            parent,
            bg=THEME["bg_glass"],
            width=295,
            highlightthickness=1,
            highlightbackground=THEME["border"],
        )
        right.grid(row=0, column=1, sticky="ns")
        right.grid_propagate(False)

        tk.Label(
            right,
            text="LIVE GESTURE FEEDBACK",
            font=("Segoe UI", 9, "bold"),
            fg=THEME["accent_cyan"],
            bg=THEME["bg_glass"],
        ).pack(anchor="w", padx=12, pady=(10, 6))

        # Card 1: Detected Hand (Left / Right)
        hands_card = tk.Frame(
            right,
            bg=THEME["bg_card"],
            highlightthickness=1,
            highlightbackground=THEME["border"],
            padx=10,
            pady=7,
        )
        hands_card.pack(fill="x", padx=12, pady=(0, 7))
        tk.Label(
            hands_card,
            text="DETECTED HANDS",
            font=("Segoe UI", 8, "bold"),
            fg=THEME["text_muted"],
            bg=THEME["bg_card"],
        ).pack(anchor="w", pady=(0, 4))

        lr_row = tk.Frame(hands_card, bg=THEME["bg_card"])
        lr_row.pack(fill="x")
        self._left_badge = tk.Label(
            lr_row,
            text="● LEFT HAND",
            font=("Segoe UI", 8, "bold"),
            fg=THEME["text_muted"],
            bg="#12182A",
            padx=8,
            pady=5,
        )
        self._left_badge.pack(side="left", expand=True, fill="x", padx=(0, 5))
        self._right_badge = tk.Label(
            lr_row,
            text="● RIGHT HAND",
            font=("Segoe UI", 8, "bold"),
            fg=THEME["text_muted"],
            bg="#12182A",
            padx=8,
            pady=5,
        )
        self._right_badge.pack(side="left", expand=True, fill="x")

        # Card 2: Action & Status Hero Card
        action_card = tk.Frame(
            right,
            bg=THEME["bg_card"],
            highlightthickness=1,
            highlightbackground=THEME["accent_purple"],
            padx=12,
            pady=8,
        )
        action_card.pack(fill="x", padx=12, pady=(0, 7))

        act_hdr = tk.Frame(action_card, bg=THEME["bg_card"])
        act_hdr.pack(fill="x")
        tk.Label(
            act_hdr,
            text="CURRENT GESTURE",
            font=("Segoe UI", 8, "bold"),
            fg=THEME["text_muted"],
            bg=THEME["bg_card"],
        ).pack(side="left")
        self._activity_lbl = tk.Label(
            act_hdr,
            text="○ IDLE",
            font=("Segoe UI", 8, "bold"),
            fg=THEME["text_muted"],
            bg=THEME["bg_card"],
        )
        self._activity_lbl.pack(side="right")

        self._fb_hand_lbl = tk.Label(
            action_card,
            text="Gesture detected: Waiting",
            font=("Segoe UI", 10, "bold"),
            fg=THEME["accent_cyan"],
            bg=THEME["bg_card"],
            anchor="w",
        )
        self._fb_hand_lbl.pack(fill="x", pady=(6, 2))

        self._fb_action_lbl = tk.Label(
            action_card,
            text="Action: Ready to play",
            font=("Segoe UI", 13, "bold"),
            fg=THEME["text_primary"],
            bg=THEME["bg_card"],
            anchor="w",
        )
        self._fb_action_lbl.pack(fill="x", pady=2)

        self._fb_status_lbl = tk.Label(
            action_card,
            text="Show hands to trigger drums.",
            font=("Segoe UI", 9),
            fg=THEME["accent_mint"],
            bg=THEME["bg_card"],
            anchor="w",
            wraplength=280,
            justify="left",
        )
        self._fb_status_lbl.pack(fill="x", pady=(2, 0))

        # Card 3: Triggered & Last Instrument + Confidence Meter
        inst_card = tk.Frame(
            right,
            bg=THEME["bg_card"],
            highlightthickness=1,
            highlightbackground=THEME["border"],
            padx=12,
            pady=7,
        )
        inst_card.pack(fill="x", padx=12, pady=(0, 7))

        row_a = tk.Frame(inst_card, bg=THEME["bg_card"])
        row_a.pack(fill="x", pady=(0, 3))
        tk.Label(
            row_a, text="Triggered Drum", font=("Segoe UI", 9), fg=THEME["text_secondary"], bg=THEME["bg_card"]
        ).pack(side="left")
        self._fb_trig_lbl = tk.Label(
            row_a, text="-", font=("Segoe UI", 10, "bold"), fg=THEME["accent_gold"], bg=THEME["bg_card"]
        )
        self._fb_trig_lbl.pack(side="right")

        row_b = tk.Frame(inst_card, bg=THEME["bg_card"])
        row_b.pack(fill="x", pady=(0, 5))
        tk.Label(
            row_b, text="Last Instrument", font=("Segoe UI", 9), fg=THEME["text_secondary"], bg=THEME["bg_card"]
        ).pack(side="left")
        self._fb_last_lbl = tk.Label(
            row_b, text="-", font=("Segoe UI", 9, "bold"), fg=THEME["text_primary"], bg=THEME["bg_card"]
        )
        self._fb_last_lbl.pack(side="right")

        row_c = tk.Frame(inst_card, bg=THEME["bg_card"])
        row_c.pack(fill="x")
        tk.Label(
            row_c, text="Recognition Confidence", font=("Segoe UI", 9), fg=THEME["text_secondary"], bg=THEME["bg_card"]
        ).pack(side="left")
        self._fb_conf_lbl = tk.Label(
            row_c, text="-", font=("Segoe UI", 9, "bold"), fg=THEME["accent_cyan"], bg=THEME["bg_card"]
        )
        self._fb_conf_lbl.pack(side="right")

        self._conf_bar = tk.Canvas(inst_card, height=8, bg="#0F1422", highlightthickness=0)
        self._conf_bar.pack(fill="x", pady=(4, 8))

        row_d = tk.Frame(inst_card, bg=THEME["bg_card"])
        row_d.pack(fill="x")
        tk.Label(
            row_d, text="Hit Power (Velocity)", font=("Segoe UI", 9), fg=THEME["text_secondary"], bg=THEME["bg_card"]
        ).pack(side="left")
        self._fb_vel_lbl = tk.Label(
            row_d, text="-", font=("Segoe UI", 9, "bold"), fg=THEME["accent_mint"], bg=THEME["bg_card"]
        )
        self._fb_vel_lbl.pack(side="right")

        self._vel_bar = tk.Canvas(inst_card, height=8, bg="#0F1422", highlightthickness=0)
        self._vel_bar.pack(fill="x", pady=(4, 2))

        # Card 4: AI Mode + Recent Hits Activity Log
        hist_card = tk.Frame(
            right,
            bg=THEME["bg_card"],
            highlightthickness=1,
            highlightbackground=THEME["border"],
            padx=12,
            pady=7,
        )
        hist_card.pack(fill="both", expand=True, padx=12, pady=(0, 8))

        hist_hdr = tk.Frame(hist_card, bg=THEME["bg_card"])
        hist_hdr.pack(fill="x", pady=(0, 6))
        tk.Label(
            hist_hdr,
            text="RECENT ACTIVITY",
            font=("Segoe UI", 8, "bold"),
            fg=THEME["text_muted"],
            bg=THEME["bg_card"],
        ).pack(side="left")
        self._ml_badge_lbl = tk.Label(
            hist_hdr,
            text="AI Ready",
            font=("Segoe UI", 8, "bold"),
            fg=THEME["accent_mint"],
            bg=THEME["bg_card"],
        )
        self._ml_badge_lbl.pack(side="right")

        self._recent_lbl = tk.Label(
            hist_card,
            text="No hits yet — move your hands down over any pad.",
            font=("Segoe UI", 9),
            fg=THEME["text_secondary"],
            bg=THEME["bg_card"],
            anchor="nw",
            justify="left",
        )
        self._recent_lbl.pack(fill="both", expand=True)

    def _build_bottom_audio_panel(self) -> None:
        bottom = tk.Frame(
            self.root,
            bg=THEME["bg_nav"],
            height=64,
            highlightthickness=1,
            highlightbackground=THEME["border"],
        )
        bottom.grid(row=2, column=0, sticky="ew")
        bottom.grid_propagate(False)

        # Left: Master Volume Slider + Mute/Unmute
        vol_group = tk.Frame(bottom, bg=THEME["bg_nav"])
        vol_group.pack(side="left", padx=(14, 8), pady=8)

        tk.Label(
            vol_group,
            text="VOLUME",
            font=("Segoe UI", 8, "bold"),
            fg=THEME["text_muted"],
            bg=THEME["bg_nav"],
        ).pack(side="left", padx=(0, 6))

        self._vol_slider = tk.Scale(
            vol_group,
            from_=0,
            to=150,
            orient="horizontal",
            variable=self._volume_var,
            command=self._on_volume_change,
            showvalue=False,
            length=135,
            sliderlength=16,
            bg=THEME["bg_card"],
            fg=THEME["accent_cyan"],
            troughcolor="#0B0F1A",
            activebackground=THEME["accent_purple"],
            highlightthickness=0,
            bd=0,
        )
        self._vol_slider.pack(side="left", padx=(0, 6))

        self._vol_pct_lbl = tk.Label(
            vol_group,
            text="135%",
            width=4,
            font=("Segoe UI", 9, "bold"),
            fg=THEME["accent_cyan"],
            bg=THEME["bg_nav"],
        )
        self._vol_pct_lbl.pack(side="left", padx=(0, 8))

        self._mute_btn = tk.Button(
            vol_group,
            text="🔊 Mute",
            command=self._on_toggle_mute,
            font=("Segoe UI", 9, "bold"),
            fg=THEME["text_primary"],
            bg=THEME["bg_card"],
            activebackground=THEME["bg_card_hi"],
            relief="flat",
            padx=10,
            pady=5,
            cursor="hand2",
            bd=0,
        )
        self._mute_btn.pack(side="left")

        # Pack Right device/reconnect group before expandable Center so Reconnect never clips
        dev_group = tk.Frame(bottom, bg=THEME["bg_nav"])
        dev_group.pack(side="right", padx=(8, 14))

        info_col = tk.Frame(dev_group, bg=THEME["bg_nav"])
        info_col.pack(side="left", padx=(0, 10))
        self._audio_state_lbl = tk.Label(
            info_col,
            text=self._audio_status_text,
            font=("Segoe UI", 9, "bold"),
            fg=THEME["status_green"],
            bg=THEME["bg_nav"],
            anchor="e",
        )
        self._audio_state_lbl.pack(anchor="e")
        self._audio_dev_lbl = tk.Label(
            info_col,
            text=self._audio_device_text,
            font=("Segoe UI", 8),
            fg=THEME["text_secondary"],
            bg=THEME["bg_nav"],
            anchor="e",
        )
        self._audio_dev_lbl.pack(anchor="e")

        self._retry_audio_btn = tk.Button(
            dev_group,
            text="Reconnect Audio",
            command=self._reconnect_audio,
            font=("Segoe UI", 8, "bold"),
            fg=THEME["text_primary"],
            bg=THEME["accent_purple"],
            relief="flat",
            padx=10,
            pady=5,
            cursor="hand2",
            bd=0,
        )
        self._retry_audio_btn.pack(side="left")

        # Center: Test Sound button + Drum sound status
        mid_group = tk.Frame(bottom, bg=THEME["bg_nav"])
        mid_group.pack(side="left", expand=True, padx=8)

        self._test_sound_btn = tk.Button(
            mid_group,
            text="▶ Test Drum Sound",
            command=self._on_test_sound,
            font=("Segoe UI", 9, "bold"),
            fg="#09101D",
            bg=THEME["accent_mint"],
            activebackground="#5CF2B8",
            relief="flat",
            padx=12,
            pady=5,
            cursor="hand2",
            bd=0,
        )
        self._test_sound_btn.pack(side="left", padx=(0, 10))

        self._sample_status_lbl = tk.Label(
            mid_group,
            text=self._sample_status_text,
            font=("Segoe UI", 9, "bold"),
            fg=THEME["text_primary"],
            bg=THEME["bg_nav"],
        )
        self._sample_status_lbl.pack(side="left")
        self._refresh_audio_panel_ui()

    # ------------------------------------------------------------------ Onboarding & Settings
    def _show_onboarding_overlay(self) -> None:
        if self._onboarding_overlay is not None and self._onboarding_overlay.winfo_exists():
            return

        overlay = tk.Frame(
            self.root,
            bg=THEME["bg_glass"],
            highlightthickness=2,
            highlightbackground=THEME["accent_purple"],
            padx=22,
            pady=16,
        )
        overlay.place(relx=0.5, rely=0.5, anchor="center")
        self._onboarding_overlay = overlay

        tk.Label(
            overlay,
            text="Welcome to GestureDrum Vision Studio",
            font=("Segoe UI", 15, "bold"),
            fg=THEME["text_primary"],
            bg=THEME["bg_glass"],
        ).pack(anchor="w")
        tk.Label(
            overlay,
            text="Follow these 5 simple steps to play electronic drums with your hands:",
            font=("Segoe UI", 9),
            fg=THEME["accent_cyan"],
            bg=THEME["bg_glass"],
        ).pack(anchor="w", pady=(2, 10))

        icons = ("📷", "🙌", "✨", "🥁", "🎵")
        for idx, (step_num, headline, detail) in enumerate(ONBOARDING_STEPS):
            row = tk.Frame(
                overlay,
                bg=THEME["bg_card"],
                highlightthickness=1,
                highlightbackground=THEME["border"],
                padx=10,
                pady=6,
            )
            row.pack(fill="x", pady=3)
            tk.Label(
                row,
                text=f"{icons[idx]}  {step_num}",
                width=9,
                anchor="w",
                font=("Segoe UI", 9, "bold"),
                fg=THEME["accent_gold"],
                bg=THEME["bg_card"],
            ).pack(side="left")
            text_col = tk.Frame(row, bg=THEME["bg_card"])
            text_col.pack(side="left", fill="x", expand=True)
            tk.Label(
                text_col,
                text=headline,
                font=("Segoe UI", 10, "bold"),
                fg=THEME["text_primary"],
                bg=THEME["bg_card"],
                anchor="w",
            ).pack(anchor="w")
            tk.Label(
                text_col,
                text=detail,
                font=("Segoe UI", 8),
                fg=THEME["text_secondary"],
                bg=THEME["bg_card"],
                anchor="w",
            ).pack(anchor="w")

        footer = tk.Frame(overlay, bg=THEME["bg_glass"])
        footer.pack(fill="x", pady=(14, 0))
        tk.Button(
            footer,
            text="Start Playing  ▶",
            command=self._dismiss_onboarding_overlay,
            font=("Segoe UI", 11, "bold"),
            fg="#09101D",
            bg=THEME["accent_mint"],
            activebackground="#5CF2B8",
            relief="flat",
            padx=22,
            pady=8,
            cursor="hand2",
            bd=0,
        ).pack(side="right")

    def _dismiss_onboarding_overlay(self) -> None:
        if self._onboarding_overlay is not None and self._onboarding_overlay.winfo_exists():
            self._onboarding_overlay.destroy()
        self._onboarding_overlay = None

    def _open_settings_dialog(self) -> None:
        if self._settings_win is not None and self._settings_win.winfo_exists():
            self._settings_win.lift()
            return

        win = tk.Toplevel(self.root)
        win.title("Studio Settings & Sensitivity")
        win.geometry("430x360")
        win.configure(bg=THEME["bg_glass"])
        win.resizable(False, False)
        win.transient(self.root)
        self._settings_win = win

        tk.Label(
            win,
            text="Drum Sensitivity & Layout Settings",
            font=("Segoe UI", 13, "bold"),
            fg=THEME["text_primary"],
            bg=THEME["bg_glass"],
        ).pack(anchor="w", padx=20, pady=(16, 4))
        tk.Label(
            win,
            text="Adjust how light or fast your hand strikes trigger sounds.",
            font=("Segoe UI", 9),
            fg=THEME["text_secondary"],
            bg=THEME["bg_glass"],
        ).pack(anchor="w", padx=20, pady=(0, 14))

        spd_var = tk.DoubleVar(value=self.settings.strike_speed_threshold)
        scale_var = tk.DoubleVar(value=self.settings.zone_scale)
        saved_lbl = tk.Label(win, text="", font=("Segoe UI", 9, "bold"), fg=THEME["accent_mint"], bg=THEME["bg_glass"])

        def _apply_live(*_args) -> None:
            self.settings.strike_speed_threshold = round(float(spd_var.get()), 2)
            self.settings.zone_scale = round(float(scale_var.get()), 2)
            self._command_queue.put(("apply_calibration", None))

        tk.Label(
            win,
            text="Strike Sensitivity (Lower = easier light taps)",
            font=("Segoe UI", 9, "bold"),
            fg=THEME["accent_cyan"],
            bg=THEME["bg_glass"],
        ).pack(anchor="w", padx=20)
        tk.Scale(
            win,
            from_=0.12,
            to=0.80,
            resolution=0.02,
            orient="horizontal",
            variable=spd_var,
            command=_apply_live,
            bg=THEME["bg_card"],
            fg=THEME["text_primary"],
            troughcolor="#0B0F1A",
            highlightthickness=0,
            length=380,
        ).pack(padx=20, pady=(4, 14))

        tk.Label(
            win,
            text="Virtual Drum Pad Size",
            font=("Segoe UI", 9, "bold"),
            fg=THEME["accent_cyan"],
            bg=THEME["bg_glass"],
        ).pack(anchor="w", padx=20)
        tk.Scale(
            win,
            from_=0.70,
            to=1.35,
            resolution=0.05,
            orient="horizontal",
            variable=scale_var,
            command=_apply_live,
            bg=THEME["bg_card"],
            fg=THEME["text_primary"],
            troughcolor="#0B0F1A",
            highlightthickness=0,
            length=380,
        ).pack(padx=20, pady=(4, 14))

        saved_lbl.pack(anchor="w", padx=20, pady=(0, 8))

        def _save_cal() -> None:
            _apply_live()
            path = self.settings.save_calibration()
            saved_lbl.configure(text=f"Saved preferences to {path.name}")

        btn_row = tk.Frame(win, bg=THEME["bg_glass"])
        btn_row.pack(fill="x", padx=20, pady=(6, 16))
        tk.Button(
            btn_row,
            text="Save Settings",
            command=_save_cal,
            font=("Segoe UI", 10, "bold"),
            fg="#09101D",
            bg=THEME["accent_mint"],
            relief="flat",
            padx=16,
            pady=6,
            cursor="hand2",
        ).pack(side="left")
        tk.Button(
            btn_row,
            text="Close",
            command=win.destroy,
            font=("Segoe UI", 10, "bold"),
            fg=THEME["text_primary"],
            bg=THEME["bg_card"],
            relief="flat",
            padx=16,
            pady=6,
            cursor="hand2",
        ).pack(side="right")

    # ------------------------------------------------------------------ Interactive Audio Controls
    def _on_volume_change(self, val: str) -> None:
        pct = int(round(float(val)))
        self._vol_pct_lbl.configure(text=f"{pct}%")
        if self._local_audio is not None:
            self._local_audio.set_volume(pct / 100.0)

    def _on_toggle_mute(self) -> None:
        muted = not bool(self._muted_var.get())
        self._muted_var.set(muted)
        if self._local_audio is not None:
            self._local_audio.set_muted(muted)
        self._refresh_audio_panel_ui()

    def _on_test_sound(self) -> None:
        note_map = {
            36: ("kick", "Kick"),
            38: ("snare", "Snare"),
            42: ("hi_hat", "Hi-Hat"),
            49: ("crash_cymbal", "Crash Cymbal"),
        }
        if self._local_audio is not None and self._local_audio.active:
            if self._muted_var.get():
                self._muted_var.set(False)
                self._local_audio.set_muted(False)
                self._refresh_audio_panel_ui()

            def _flash(midi_note: int, vel: int) -> None:
                zid, name = note_map.get(midi_note, ("snare", "Snare"))
                now = time.perf_counter()
                with self._state_lock:
                    self._pad_flash_until[zid] = (now + 0.28, vel)
                    self._last_hit_flash_until = now + 0.35
                    self._feedback.action_text = f"Action: {name.upper()} TEST"
                    self._feedback.status_text = "Status: Test drum sound played."
                    self._feedback.triggered_instrument = name
                    self._feedback.velocity = vel
                    self._feedback.activity_active = True

            self._local_audio.play_test_sequence(on_note=_flash)
        elif self._osc_sender is not None:
            self._trigger_sound(38, 108, "snare", "Snare")

    def _on_kit_pad_click(self, event: tk.Event) -> None:
        for x1, x2, zid, name, midi_note in self._kit_pad_regions:
            if x1 <= event.x <= x2:
                self._trigger_sound(midi_note, 110, zid, name)
                if self._local_audio is not None:
                    with self._state_lock:
                        self._feedback.detected_hand_text = "Studio Pad Click"
                        self._feedback.action_text = f"Action: {name.upper()} HIT"
                        self._feedback.status_text = "Status: Sound triggered successfully."
                break

    def _refresh_audio_panel_ui(self) -> None:
        muted = bool(self._muted_var.get())
        if muted:
            self._mute_btn.configure(text="🔇 Unmute", bg=THEME["accent_coral"], fg="#FFFFFF")
            self._audio_status_level = "red"
            self._audio_status_text = "Audio: Muted"
            self._audio_state_lbl.configure(text="Audio Muted", fg=THEME["status_red"])
        else:
            self._mute_btn.configure(text="🔊 Mute", bg=THEME["bg_card"], fg=THEME["text_primary"])
            if self._local_audio is not None and self._local_audio.active:
                self._audio_status_level = "green"
                self._audio_status_text = "Audio: Speakers Ready"
                self._audio_state_lbl.configure(text="Built-in Audio Running", fg=THEME["status_green"])
            elif self._local_audio is None and self.settings.enable_audio_output and not self._audio_error:
                self._audio_status_level = "green"
                self._audio_status_text = f"External UDP :{self.settings.osc_port}"
                self._audio_state_lbl.configure(text=self._audio_status_text, fg=THEME["status_green"])
            else:
                self._audio_status_level = "red"
                self._audio_status_text = "Audio: Error"
                self._audio_state_lbl.configure(text="Audio Disconnected", fg=THEME["status_red"])

        self._sample_status_lbl.configure(text=self._sample_status_text)
        self._audio_dev_lbl.configure(text=self._audio_error or self._audio_device_text)
        self._set_pill_state(self._aud_dot, self._aud_lbl, self._audio_status_level, self._audio_status_text)

    # ------------------------------------------------------------------ Rendering & Pad Layout Editing
    def _on_video_resize(self, event: tk.Event) -> None:
        self._video_dims = (max(320, int(event.width)), max(200, int(event.height)))
        if self._edit_layout_mode:
            self._render_stage_now()

    def _compute_stage_rect(
        self, img_w: int, img_h: int
    ) -> Tuple[float, float, float, float]:
        cw, ch = self._video_dims
        scale = min(cw / max(1, img_w), ch / max(1, img_h))
        nw = max(160.0, round(img_w * scale))
        nh = max(120.0, round(img_h * scale))
        ox = (cw - nw) * 0.5
        oy = (ch - nh) * 0.5
        return ox, oy, nw, nh

    def _canvas_to_normalized(self, cx: float, cy: float) -> Tuple[float, float]:
        ox, oy, nw, nh = self._last_frame_geom or self._compute_stage_rect(
            self.settings.frame_width, self.settings.frame_height
        )
        nx = (float(cx) - ox) / max(1.0, nw)
        ny = (float(cy) - oy) / max(1.0, nh)
        return max(0.08, min(0.92, nx)), max(0.14, min(0.88, ny))

    def _normalized_to_canvas(self, nx: float, ny: float) -> Tuple[float, float]:
        ox, oy, nw, nh = self._last_frame_geom or self._compute_stage_rect(
            self.settings.frame_width, self.settings.frame_height
        )
        return ox + float(nx) * nw, oy + float(ny) * nh

    def _sync_pipeline_zones(self) -> None:
        self._stage_mapper.zone_scale = self.settings.zone_scale
        snapshot = self._stage_mapper.get_zones_snapshot()
        if self._pipeline_ref is not None:
            self._pipeline_ref.zone_mapper.replace_zones(snapshot)
        self._command_queue.put(("sync_zones", snapshot))

    def _toggle_edit_layout_mode(self) -> None:
        self._set_edit_layout_mode(not self._edit_layout_mode)

    def _set_edit_layout_mode(self, enabled: bool) -> None:
        with self._state_lock:
            self._edit_layout_mode = bool(enabled)
            if not enabled:
                self._drag_zone_id = None
                self._drag_orig_pos = None
                self._swap_target_zone_id = None

        if enabled:
            self._stage_banner.place_forget()
            self._edit_layout_btn.configure(
                text="✓ Done Editing",
                bg=THEME["accent_purple"],
                fg="#FFFFFF",
            )
            self._layout_toolbar.grid(row=0, column=0, sticky="ew", padx=4, pady=(4, 0))
            if not self._layout_dirty:
                self._layout_status_text = (
                    "Drag any pad to move • Drop onto another pad to swap"
                )
            self._layout_hint_lbl.configure(
                text=self._layout_status_text,
                fg=THEME["accent_cyan"],
            )
        else:
            self._edit_layout_btn.configure(
                text="🎛 Edit Pads",
                bg=THEME["bg_card"],
                fg=THEME["text_primary"],
            )
            self._layout_toolbar.grid_remove()
            self._video_canvas.configure(cursor="")

        self._render_stage_now()

    def _apply_layout_preset(self, preset_name: str) -> None:
        if preset_name == "custom" and "custom" not in self._stage_mapper.saved_presets:
            self._layout_status_text = (
                "No custom layout yet — drag any pad on the stage first"
            )
            self._layout_hint_lbl.configure(
                text=self._layout_status_text,
                fg=THEME["accent_gold"],
            )
            return

        self._stage_mapper.apply_preset(preset_name)
        self._layout_dirty = True
        if "left" in preset_name.lower():
            label = "Left-Handed (Flipped)"
        elif "right" in preset_name.lower():
            label = "Right-Handed (Default)"
        else:
            label = "Saved Custom"
        self._layout_status_text = (
            f"Applied {label} layout — click Save Layout to persist"
        )
        self._layout_hint_lbl.configure(
            text=self._layout_status_text,
            fg=THEME["accent_gold"],
        )
        self._sync_pipeline_zones()
        self._render_stage_now()

    def _flip_layout_horizontal(self) -> None:
        self._stage_mapper.flip_horizontal()
        self._layout_dirty = True
        self._layout_status_text = (
            "Flipped left/right positions — click Save Layout to persist"
        )
        self._layout_hint_lbl.configure(
            text=self._layout_status_text,
            fg=THEME["accent_gold"],
        )
        self._sync_pipeline_zones()
        self._render_stage_now()

    def _save_layout_to_file(self, path: Optional[Path] = None) -> Path:
        target = Path(path) if path is not None else Path(self.settings.drum_mapping_path)
        saved_path = self._stage_mapper.save_to_json(target)
        self._layout_dirty = False
        self._layout_status_text = f"Saved layout to {saved_path.name}"
        self._layout_hint_lbl.configure(
            text=self._layout_status_text,
            fg=THEME["accent_mint"],
        )
        self._sync_pipeline_zones()
        self._render_stage_now()
        return saved_path

    def _on_stage_motion(self, event: tk.Event) -> None:
        if not self._edit_layout_mode:
            self._video_canvas.configure(cursor="")
            return
        nx, ny = self._canvas_to_normalized(event.x, event.y)
        hit = self._stage_mapper.detect_zone((nx, ny))
        self._video_canvas.configure(cursor="fleur" if hit is not None else "")

    def _on_stage_press(self, event: tk.Event) -> None:
        if not self._edit_layout_mode:
            return
        nx, ny = self._canvas_to_normalized(event.x, event.y)
        hit = self._stage_mapper.detect_zone((nx, ny))
        if hit is None:
            return
        with self._state_lock:
            self._drag_zone_id = hit.id
            self._drag_orig_pos = (hit.x, hit.y)
            self._swap_target_zone_id = None
        self._layout_status_text = (
            f"Moving {hit.instrument} — drop onto another pad to swap"
        )
        self._layout_hint_lbl.configure(
            text=self._layout_status_text,
            fg=THEME["accent_gold"],
        )
        self._render_stage_now()

    def _on_stage_drag(self, event: tk.Event) -> None:
        if not self._edit_layout_mode or self._drag_zone_id is None:
            return
        nx, ny = self._canvas_to_normalized(event.x, event.y)
        drag_id = self._drag_zone_id
        target = self._stage_mapper.find_swap_candidate(drag_id, nx, ny)
        moved = self._stage_mapper.move_zone(drag_id, nx, ny)
        with self._state_lock:
            self._swap_target_zone_id = target.id if target is not None else None
        if target is not None:
            self._layout_status_text = (
                f"Release to swap {moved.instrument} <-> {target.instrument}"
            )
            self._layout_hint_lbl.configure(
                text=self._layout_status_text,
                fg=THEME["accent_mint"],
            )
        else:
            self._layout_status_text = (
                f"Positioning {moved.instrument} ({moved.x:.2f}, {moved.y:.2f})"
            )
            self._layout_hint_lbl.configure(
                text=self._layout_status_text,
                fg=THEME["accent_cyan"],
            )
        self._sync_pipeline_zones()
        self._render_stage_now()

    def _on_stage_release(self, event: tk.Event) -> None:
        if not self._edit_layout_mode or self._drag_zone_id is None:
            return
        nx, ny = self._canvas_to_normalized(event.x, event.y)
        drag_id = self._drag_zone_id
        orig_pos = self._drag_orig_pos
        target = self._stage_mapper.find_swap_candidate(drag_id, nx, ny)
        if target is not None and orig_pos is not None:
            new_a, new_b = self._stage_mapper.swap_zones(
                drag_id,
                target.id,
                override_pos_a=orig_pos,
            )
            self._layout_status_text = (
                f"Swapped {new_a.instrument} <-> {new_b.instrument} (click Save Layout)"
            )
            self._layout_hint_lbl.configure(
                text=self._layout_status_text,
                fg=THEME["accent_mint"],
            )
        else:
            moved = self._stage_mapper.move_zone(drag_id, nx, ny)
            self._layout_status_text = (
                f"Moved {moved.instrument} (click Save Layout to keep)"
            )
            self._layout_hint_lbl.configure(
                text=self._layout_status_text,
                fg=THEME["accent_gold"],
            )

        self._layout_dirty = True
        with self._state_lock:
            self._drag_zone_id = None
            self._drag_orig_pos = None
            self._swap_target_zone_id = None
        self._sync_pipeline_zones()
        self._render_stage_now()

    def _render_offline_stage_rgb(self) -> np.ndarray:
        frame_w = max(640, int(self.settings.frame_width))
        frame_h = max(360, int(self.settings.frame_height))
        blank_bgr = np.full((frame_h, frame_w, 3), (34, 19, 13), dtype=np.uint8)
        self._offline_visualizer.zone_scale = self.settings.zone_scale
        with self._state_lock:
            drag_id = self._drag_zone_id
            swap_id = self._swap_target_zone_id
            edit_on = self._edit_layout_mode
        rendered_bgr = self._offline_visualizer.render(
            frame_bgr=blank_bgr,
            processed_hands=[],
            movement_metrics={},
            fps=0.0,
            zones=self._stage_mapper.get_zones_snapshot(),
            zone_scale=self.settings.zone_scale,
            studio_mode=True,
            highlighted_zone_id=drag_id,
            swap_target_zone_id=swap_id,
            edit_layout_mode=edit_on,
        )
        return cv2.cvtColor(rendered_bgr, cv2.COLOR_BGR2RGB)

    def _draw_edit_canvas_guides(self) -> None:
        if not self._edit_layout_mode:
            return
        ox, oy, nw, nh = self._last_frame_geom or self._compute_stage_rect(
            self.settings.frame_width, self.settings.frame_height
        )
        zones = self._stage_mapper.get_zones_snapshot()
        scale = self.settings.zone_scale
        with self._state_lock:
            drag_id = self._drag_zone_id
            swap_id = self._swap_target_zone_id

        drag_zone = self._stage_mapper.get_zone_by_id(drag_id) if drag_id else None

        for zone in zones:
            if not zone.enabled:
                continue
            x_min, y_min, x_max, y_max = zone.bounds(zone_scale=scale)
            x1 = ox + x_min * nw
            y1 = oy + y_min * nh
            x2 = ox + x_max * nw
            y2 = oy + y_max * nh
            is_drag = zone.id == drag_id
            is_swap = zone.id == swap_id
            outline = (
                THEME["accent_gold"]
                if is_drag
                else (THEME["accent_mint"] if is_swap else THEME["border_glow"])
            )
            width = 3 if (is_drag or is_swap) else 1
            dash = (6, 4) if not (is_drag or is_swap) else (8, 3)
            self._video_canvas.create_rectangle(
                x1,
                y1,
                x2,
                y2,
                outline=outline,
                width=width,
                dash=dash,
                tags="edit_guide",
            )
            if is_swap and drag_zone is not None:
                cx, _ = self._normalized_to_canvas(zone.x, zone.y)
                badge_y = max(16.0, y1 - 14)
                txt = f"DROP TO SWAP: {drag_zone.instrument} <-> {zone.instrument}"
                half_pill = max(92.0, len(txt) * 3.5)
                self._video_canvas.create_rectangle(
                    cx - half_pill,
                    badge_y - 10,
                    cx + half_pill,
                    badge_y + 10,
                    fill="#102922",
                    outline=THEME["accent_mint"],
                    width=1,
                    tags="edit_guide",
                )
                self._video_canvas.create_text(
                    cx,
                    badge_y,
                    text=txt,
                    fill=THEME["accent_mint"],
                    font=("Segoe UI", 8, "bold"),
                    tags="edit_guide",
                )
            elif is_drag and swap_id is None:
                cx, _ = self._normalized_to_canvas(zone.x, zone.y)
                badge_y = max(16.0, y1 - 14)
                txt = f"MOVING: {zone.instrument}"
                half_pill = max(62.0, len(txt) * 3.7)
                self._video_canvas.create_rectangle(
                    cx - half_pill,
                    badge_y - 10,
                    cx + half_pill,
                    badge_y + 10,
                    fill="#261E0E",
                    outline=THEME["accent_gold"],
                    width=1,
                    tags="edit_guide",
                )
                self._video_canvas.create_text(
                    cx,
                    badge_y,
                    text=txt,
                    fill=THEME["accent_gold"],
                    font=("Segoe UI", 8, "bold"),
                    tags="edit_guide",
                )

    def _render_stage_now(self, rgb_override: Optional[Any] = None) -> None:
        with self._state_lock:
            rgb = rgb_override if rgb_override is not None else self._latest_rgb_frame
            edit_on = self._edit_layout_mode

        if rgb is None and edit_on:
            rgb = self._render_offline_stage_rgb()

        if rgb is not None:
            cw, ch = self._video_dims
            ih, iw = rgb.shape[:2]
            ox, oy, nw_f, nh_f = self._compute_stage_rect(iw, ih)
            nw, nh = int(nw_f), int(nh_f)
            self._last_frame_geom = (ox, oy, float(nw), float(nh))
            pil_img = Image.fromarray(rgb).resize((nw, nh), Image.Resampling.BILINEAR)
            self._photo_image = ImageTk.PhotoImage(image=pil_img)
            self._video_canvas.delete("all")
            self._video_canvas.create_image(
                cw // 2, ch // 2, image=self._photo_image, anchor="center"
            )

        if edit_on:
            self._draw_edit_canvas_guides()

    def _draw_kit_strip(self) -> None:
        cv = self._kit_canvas
        w = max(400, cv.winfo_width())
        h = max(60, cv.winfo_height())
        cv.delete("all")
        self._kit_pad_regions.clear()

        now = time.perf_counter()
        with self._state_lock:
            flashes = dict(self._pad_flash_until)

        count = len(KIT_PAD_ORDER)
        gap = 10
        cell_w = max(72.0, (w - gap * (count + 1)) / count)
        cy = h * 0.44

        for idx, (zid, label, midi_note, kind, accent) in enumerate(KIT_PAD_ORDER):
            x1 = gap + idx * (cell_w + gap)
            x2 = x1 + cell_w
            cx = (x1 + x2) * 0.5
            self._kit_pad_regions.append((x1, x2, zid, label, midi_note))

            flash = flashes.get(zid)
            is_hit = flash is not None and flash[0] > now
            fill_bg = "#253156" if is_hit else THEME["bg_card"]
            border = "#FFFFFF" if is_hit else accent
            bw = 3 if is_hit else 1

            cv.create_rectangle(x1, 4, x2, h - 4, fill=fill_bg, outline=border, width=bw)

            if kind == "cymbal":
                rx = min(cell_w * 0.30, 34)
                ry = min(h * 0.24, 15)
                cv.create_oval(cx - rx, cy - ry, cx + rx, cy + ry, outline=accent, width=2, fill="#2A261F" if not is_hit else "#4B4126")
                cv.create_oval(cx - 6, cy - 3, cx + 6, cy + 3, fill=accent, outline="")
            elif kind == "kick":
                r = min(cell_w * 0.22, h * 0.30, 22)
                cv.create_oval(cx - r, cy - r, cx + r, cy + r, outline=accent, width=2, fill="#22193B" if not is_hit else "#452E7A")
                cv.create_oval(cx - r * 0.38, cy - r * 0.38, cx + r * 0.38, cy + r * 0.38, fill=accent, outline="")
            else:
                r = min(cell_w * 0.21, h * 0.29, 21)
                cv.create_oval(cx - r, cy - r, cx + r, cy + r, outline=accent, width=2, fill="#162238" if not is_hit else "#24476B")
                cv.create_oval(cx - r * 0.65, cy - r * 0.65, cx + r * 0.65, cy + r * 0.65, outline=accent, width=1)

            if is_hit:
                ring_r = min(cell_w * 0.36, h * 0.38)
                cv.create_oval(cx - ring_r, cy - ring_r * 0.85, cx + ring_r, cy + ring_r * 0.85, outline="#FFFFFF", width=1)

            cv.create_text(
                cx,
                h - 14,
                text=label,
                fill="#FFFFFF" if is_hit else THEME["text_primary"],
                font=("Segoe UI", 8, "bold"),
            )

    def _draw_meter(self, canvas: tk.Canvas, ratio: float, color: str) -> None:
        canvas.delete("all")
        w = max(80, canvas.winfo_width())
        h = max(6, canvas.winfo_height())
        r = max(0.0, min(1.0, float(ratio)))
        canvas.create_rectangle(0, 0, w, h, fill="#0D1220", outline="")
        if r > 0.0:
            canvas.create_rectangle(0, 0, int(round(w * r)), h, fill=color, outline="")

    def _ui_refresh_tick(self) -> None:
        if self._stop_event.is_set():
            return

        now = time.perf_counter()
        with self._state_lock:
            rgb = self._latest_rgb_frame
            cam_lvl = self._camera_status_level
            cam_txt = self._camera_status_text
            cam_err = self._camera_error
            fb = GestureFeedbackState(
                left_hand_active=self._feedback.left_hand_active,
                right_hand_active=self._feedback.right_hand_active,
                detected_hand_text=self._feedback.detected_hand_text,
                action_text=self._feedback.action_text,
                status_text=self._feedback.status_text,
                triggered_instrument=self._feedback.triggered_instrument,
                last_instrument=self._feedback.last_instrument,
                confidence=self._feedback.confidence,
                velocity=self._feedback.velocity,
                activity_active=now < self._last_hit_flash_until,
                ml_mode_label=self._feedback.ml_mode_label,
                fps=self._feedback.fps,
                total_hits=self._feedback.total_hits,
            )
            recent = list(self._recent_hits)

        # Update Top Navigation pills
        self._set_pill_state(self._cam_dot, self._cam_lbl, cam_lvl, cam_txt)
        aud_lvl = self._audio_status_level
        if cam_lvl == "red" or aud_lvl == "red":
            overall_lvl, overall_txt = ("red", "Action Needed") if cam_lvl == "red" else ("yellow", "Audio Muted/Offline")
        elif cam_lvl == "yellow":
            overall_lvl, overall_txt = "yellow", "Connecting..."
        else:
            overall_lvl, overall_txt = "green", f"Studio Live • {fb.fps:.0f} FPS"
        self._set_pill_state(self._overall_dot, self._overall_lbl, overall_lvl, overall_txt)

        # Render live camera preview (or offline Edit Pads stage preview) inside stage canvas
        self._render_stage_now(rgb_override=rgb)

        # Bottom prompt/recovery inside video card
        if cam_err and not self._edit_layout_mode:
            self._stage_banner.place(relx=0.5, rely=0.5, anchor="center")
            self._stage_banner_lbl.configure(text=cam_err, fg=THEME["status_red"])
            self._cam_retry_btn.pack(side="left", padx=(10, 0))
        elif not self._edit_layout_mode and not (fb.left_hand_active or fb.right_hand_active):
            self._cam_retry_btn.pack_forget()
            self._stage_banner.place(relx=0.5, rely=0.96, anchor="s")
            self._stage_banner_lbl.configure(
                text="Show 1 or 2 hands in front of your camera to start playing.",
                fg=THEME["text_primary"],
            )
        else:
            self._stage_banner.place_forget()

        # Right Panel: Live Gesture Feedback
        self._left_badge.configure(
            fg=THEME["accent_cyan"] if fb.left_hand_active else THEME["text_muted"],
            bg="#172A45" if fb.left_hand_active else "#12182A",
        )
        self._right_badge.configure(
            fg=THEME["accent_mint"] if fb.right_hand_active else THEME["text_muted"],
            bg="#15322C" if fb.right_hand_active else "#12182A",
        )
        self._activity_lbl.configure(
            text="● TRIGGERED" if fb.activity_active else ("● TRACKING" if (fb.left_hand_active or fb.right_hand_active) else "○ IDLE"),
            fg=THEME["accent_mint"] if fb.activity_active else (THEME["accent_cyan"] if (fb.left_hand_active or fb.right_hand_active) else THEME["text_muted"]),
        )
        self._fb_hand_lbl.configure(text=fb.detected_hand_text)
        self._fb_action_lbl.configure(text=fb.action_text)
        self._fb_status_lbl.configure(
            text=fb.status_text,
            fg=THEME["status_red"] if self._muted_var.get() else THEME["accent_mint"],
        )
        self._fb_trig_lbl.configure(text=fb.triggered_instrument)
        self._fb_last_lbl.configure(text=fb.last_instrument)
        self._fb_conf_lbl.configure(text=f"{fb.confidence:.0%}" if fb.confidence > 0 else "-")
        self._fb_vel_lbl.configure(text=f"{fb.velocity} / 127" if fb.velocity > 0 else "-")
        self._draw_meter(self._conf_bar, fb.confidence, THEME["accent_cyan"])
        self._draw_meter(self._vel_bar, fb.velocity / 127.0, THEME["accent_mint"])
        self._ml_badge_lbl.configure(text=fb.ml_mode_label)
        if recent:
            self._recent_lbl.configure(text="\n".join(f"• {item}" for item in recent))

        self._draw_kit_strip()
        self.root.after(22, self._ui_refresh_tick)

    # ------------------------------------------------------------------ Background Worker Thread
    def _resolve_model_dir(self) -> Optional[Path]:
        if self.model_arg is None:
            return None
        candidate = Path(self.model_arg)
        if candidate.exists():
            return candidate
        return self.settings.ml_models_dir / self.model_arg

    def _worker_loop(self) -> None:
        from main import GestureDrumPipeline

        pipeline_cls = self._pipeline_cls or GestureDrumPipeline
        camera: Optional[CameraManager] = None
        tracker: Optional[HandTracker] = None
        event_logger: Optional[EventLogger] = None

        try:
            model_dir = self._resolve_model_dir()
            pipeline = pipeline_cls(
                self.settings,
                model_dir=model_dir,
                use_ml=self.use_ml,
            )
            pipeline.zone_mapper.replace_zones(self._stage_mapper.get_zones_snapshot())
            self._pipeline_ref = pipeline
            with self._state_lock:
                self._feedback.ml_mode_label = (
                    "AI Smart Mode" if pipeline.classifier is not None else "Drum Pad Mode"
                )

            tracker = HandTracker(
                model_path=self.settings.model_path,
                max_num_hands=self.settings.max_num_hands,
                min_detection_confidence=self.settings.min_detection_confidence,
                min_presence_confidence=self.settings.min_presence_confidence,
                min_tracking_confidence=self.settings.min_tracking_confidence,
                mirror_mode=self.settings.mirror_mode,
                model_url=self.settings.model_url,
            )

            visualizer = Visualizer(
                display_fps=False,
                max_hands=self.settings.max_num_hands,
                zone_scale=self.settings.zone_scale,
            )
            if self.settings.enable_event_logging:
                event_logger = EventLogger(output_dir=self.settings.recordings_dir)

            def _open_cam() -> Optional[CameraManager]:
                cam = CameraManager(
                    camera_index=self.settings.camera_index,
                    width=self.settings.frame_width,
                    height=self.settings.frame_height,
                    mirror_mode=self.settings.mirror_mode,
                )
                cam.open()
                return cam

            try:
                camera = _open_cam()
                with self._state_lock:
                    self._camera_status_level = "green"
                    self._camera_status_text = (
                        f"Camera: Connected ({camera.actual_width}x{camera.actual_height})"
                    )
                    self._camera_error = ""
            except (CameraError, CameraDisconnectedError) as exc:
                with self._state_lock:
                    self._camera_status_level = "red"
                    self._camera_status_text = "Camera: Disconnected"
                    self._camera_error = f"Camera could not connect: {exc}"

            prev_t = time.perf_counter()
            smoothed_fps = 0.0
            active_strikes: Dict[str, Tuple[GestureEvent, float]] = {}

            while not self._stop_event.is_set():
                while not self._command_queue.empty():
                    cmd, payload = self._command_queue.get_nowait()
                    if cmd == "apply_calibration":
                        pipeline.apply_calibration()
                        self._stage_mapper.zone_scale = self.settings.zone_scale
                        visualizer.zone_scale = self.settings.zone_scale
                    elif cmd == "sync_zones" and payload is not None:
                        pipeline.zone_mapper.replace_zones(payload)
                    elif cmd == "retry_camera":
                        if camera is not None:
                            camera.release()
                            camera = None
                        try:
                            camera = _open_cam()
                            with self._state_lock:
                                self._camera_status_level = "green"
                                self._camera_status_text = (
                                    f"Camera: Connected ({camera.actual_width}x{camera.actual_height})"
                                )
                                self._camera_error = ""
                        except (CameraError, CameraDisconnectedError) as exc:
                            with self._state_lock:
                                self._camera_status_level = "red"
                                self._camera_status_text = "Camera: Disconnected"
                                self._camera_error = f"Camera error: {exc}"

                if camera is None:
                    time.sleep(0.05)
                    continue

                try:
                    ok, frame = camera.read_frame()
                except (CameraDisconnectedError, CameraError) as exc:
                    with self._state_lock:
                        self._camera_status_level = "red"
                        self._camera_status_text = "Camera: Disconnected"
                        self._camera_error = f"Camera disconnected: {exc}"
                    camera.release()
                    camera = None
                    continue

                if not ok or frame is None:
                    continue

                loop_start = time.perf_counter()
                tracked_hands = tracker.detect(frame)
                (
                    processed_hands,
                    movement_metrics,
                    kinematics,
                    decisions,
                    emitted_events,
                    _,
                    predictions,
                ) = pipeline.process_tracked_hands(tracked_hands, timestamp=loop_start)

                for event in emitted_events:
                    active_strikes[event.zone_id] = (
                        event,
                        loop_start + self.settings.strike_flash_duration_s,
                    )
                    played_local = False
                    if self._local_audio is not None and self._local_audio.active:
                        played_local = self._local_audio.trigger(
                            event.midi_note, event.velocity
                        )
                    if self._osc_sender is not None:
                        self._osc_sender.send_event(event)
                    if event_logger is not None:
                        event_logger.log(event)

                    fb_ev = format_event_feedback(
                        event,
                        sound_ok=(played_local or not self._muted_var.get()),
                        total_hits=pipeline.event_manager.total_events,
                    )
                    with self._state_lock:
                        self._pad_flash_until[event.zone_id] = (
                            loop_start + 0.30,
                            event.velocity,
                        )
                        self._last_hit_flash_until = loop_start + 0.45
                        self._feedback.triggered_instrument = fb_ev.triggered_instrument
                        self._feedback.last_instrument = fb_ev.last_instrument
                        self._feedback.detected_hand_text = fb_ev.detected_hand_text
                        self._feedback.action_text = fb_ev.action_text
                        self._feedback.status_text = fb_ev.status_text
                        self._feedback.confidence = fb_ev.confidence
                        self._feedback.velocity = fb_ev.velocity
                        self._feedback.total_hits = fb_ev.total_hits
                        self._recent_hits.appendleft(
                            f"{event.instrument} • {event.hand} Hand (Vel {event.velocity})"
                        )

                for zid in [
                    z for z, (_, exp) in active_strikes.items() if loop_start >= exp
                ]:
                    del active_strikes[zid]

                dt = max(1e-6, loop_start - prev_t)
                prev_t = loop_start
                inst_fps = 1.0 / dt
                smoothed_fps = (
                    inst_fps
                    if smoothed_fps == 0.0
                    else (0.2 * inst_fps + 0.8 * smoothed_fps)
                )

                left_on = any(h.handedness.lower() == "left" for h in processed_hands)
                right_on = any(h.handedness.lower() == "right" for h in processed_hands)

                with self._state_lock:
                    drag_id = self._drag_zone_id
                    swap_id = self._swap_target_zone_id
                    edit_on = self._edit_layout_mode

                rendered_bgr = visualizer.render(
                    frame_bgr=frame,
                    processed_hands=processed_hands,
                    movement_metrics=movement_metrics,
                    fps=smoothed_fps,
                    zones=pipeline.zone_mapper.get_zones_snapshot(),
                    kinematics=kinematics,
                    strike_decisions=decisions,
                    active_strikes=active_strikes,
                    latest_event=pipeline.event_manager.latest_event,
                    event_count=pipeline.event_manager.total_events,
                    zone_scale=self.settings.zone_scale,
                    ml_predictions=predictions,
                    studio_mode=True,
                    highlighted_zone_id=drag_id,
                    swap_target_zone_id=swap_id,
                    edit_layout_mode=edit_on,
                )
                rendered_rgb = cv2.cvtColor(rendered_bgr, cv2.COLOR_BGR2RGB)

                with self._state_lock:
                    self._latest_rgb_frame = rendered_rgb
                    self._feedback.left_hand_active = left_on
                    self._feedback.right_hand_active = right_on
                    self._feedback.fps = smoothed_fps
                    if not emitted_events and (left_on or right_on) and loop_start > self._last_hit_flash_until:
                        active_names = " & ".join(
                            x for x, ok in (("LEFT", left_on), ("RIGHT", right_on)) if ok
                        )
                        self._feedback.detected_hand_text = f"Gesture detected: {active_names} HAND"
                        aimed = [
                            d.zone.instrument
                            for d in decisions.values()
                            if d.zone is not None
                        ]
                        self._feedback.action_text = (
                            f"Aiming: {aimed[0]}" if aimed else "Action: Tracking smoothly"
                        )
                        self._feedback.status_text = "Strike downward to play sound."
        except (ModelAssetError, HandTrackerError, Exception) as exc:
            with self._state_lock:
                self._camera_status_level = "red"
                self._camera_status_text = "Studio Error"
                self._camera_error = str(exc)
        finally:
            if event_logger is not None:
                event_logger.close()
            if tracker is not None:
                tracker.close()
            if camera is not None:
                camera.release()

    def _on_close(self) -> None:
        self._stop_event.set()
        if self._worker_thread is not None and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=2.0)
        if self._local_audio is not None:
            self._local_audio.close()
        if self._osc_sender is not None:
            self._osc_sender.close()
        try:
            self.root.destroy()
        except tk.TclError:
            pass

    def run(self) -> int:
        """Start the background tracking thread and run the desktop Studio loop."""
        self._worker_thread = threading.Thread(target=self._worker_loop, daemon=True)
        self._worker_thread.start()
        self.root.after(20, self._ui_refresh_tick)
        self.root.mainloop()
        return 0
