"""Centralized configuration for GestureDrum Vision (Phase 1, 2 & 3)."""

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Dict, Optional, Tuple

BASE_DIR = Path(__file__).resolve().parent.parent

GESTURE_LABELS: Tuple[str, ...] = (
    "snare",
    "hihat",
    "high_tom",
    "low_tom",
    "crash",
    "ride",
    "no_strike",
    "kick",
)

# Maps Phase 3 ML gesture class names to Phase 2 drum_mapping.json zone IDs.
GESTURE_TO_ZONE_ID: Dict[str, str] = {
    "kick": "kick",
    "snare": "snare",
    "hihat": "hi_hat",
    "high_tom": "high_tom",
    "low_tom": "low_tom",
    "crash": "crash_cymbal",
    "ride": "ride_cymbal",
}

CALIBRATION_KEYS = (
    "strike_speed_threshold",
    "strike_acceleration_threshold",
    "strike_cooldown_s",
    "rearm_speed_threshold",
    "rearm_min_lift",
    "velocity_min",
    "velocity_max",
    "velocity_min_speed",
    "velocity_max_speed",
    "landmark_smoothing",
    "min_hand_confidence",
    "zone_scale",
)


@dataclass
class Settings:
    """Application settings for camera, tracking, zones, ML, and logging."""

    # Camera settings (Phase 1)
    camera_index: int = 0
    frame_width: int = 1280
    frame_height: int = 720
    mirror_mode: bool = True

    # MediaPipe HandLandmarker settings (Phase 1)
    max_num_hands: int = 2
    min_detection_confidence: float = 0.5
    min_presence_confidence: float = 0.5
    min_tracking_confidence: float = 0.5
    model_path: Path = BASE_DIR / "models" / "hand_landmarker.task"
    model_url: str = (
        "https://storage.googleapis.com/mediapipe-models/"
        "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
    )

    # Movement & smoothing settings (Phase 1 & Phase 2)
    landmark_smoothing: float = 0.55
    movement_deadzone: float = 0.004
    stale_hand_timeout_s: float = 0.75

    # Phase 2: Hand confidence & strike state-machine settings
    min_hand_confidence: float = 0.5
    moving_speed_threshold: float = 0.08
    strike_speed_threshold: float = 0.27
    strike_acceleration_threshold: float = 0.30
    downward_dominance_ratio: float = 0.72
    strike_cooldown_s: float = 0.17
    rearm_speed_threshold: float = 0.05
    rearm_min_lift: float = 0.015
    approach_lookahead_s: float = 0.04

    # Phase 2: Velocity estimation settings (MIDI 1..127)
    velocity_min: int = 32
    velocity_max: int = 127
    velocity_min_speed: float = 0.22
    velocity_max_speed: float = 0.95
    velocity_smoothing: float = 0.75
    velocity_curve_gamma: float = 1.0

    # Phase 2: Virtual drum zone & event logging settings
    drum_mapping_path: Path = BASE_DIR / "config" / "drum_mapping.json"
    calibration_path: Path = BASE_DIR / "config" / "calibration.json"
    recordings_dir: Path = BASE_DIR / "data" / "recordings"
    default_zone_width: float = 0.20
    default_zone_height: float = 0.20
    zone_scale: float = 1.0
    enable_event_logging: bool = True

    # Phase 3: ML dataset, model storage, and real-time classification settings
    ml_dir: Path = BASE_DIR / "ml"
    ml_models_dir: Path = BASE_DIR / "ml" / "models"
    ml_datasets_dir: Path = BASE_DIR / "ml" / "datasets"
    ml_processed_dir: Path = BASE_DIR / "ml" / "processed"
    ml_reports_dir: Path = BASE_DIR / "ml" / "reports"
    ml_experiments_dir: Path = BASE_DIR / "ml" / "experiments"
    production_model_manifest: Path = BASE_DIR / "ml" / "models" / "production_model.json"
    sequence_window_size: int = 12
    sequence_stride: int = 2
    ml_confidence_threshold: float = 0.60
    ml_smoothing_window: int = 4
    ml_fallback_to_zone: bool = True
    min_sequences_per_class_recommended: int = 100

    # Phase 4: OSC/UDP audio engine transmission settings
    enable_audio_output: bool = True
    osc_host: str = "127.0.0.1"
    osc_port: int = 9005
    osc_address: str = "/gesturedrum/strike"

    # Visualization & UI settings
    display_fps: bool = True
    fps_smoothing: float = 0.2
    strike_flash_duration_s: float = 0.25
    window_name: str = "GestureDrum Vision - Phase 4"

    def validate(self) -> None:
        """Validate configuration bounds and raise ValueError on invalid values."""
        if self.camera_index < 0:
            raise ValueError(
                f"camera_index must be >= 0, got {self.camera_index}"
            )
        if self.frame_width <= 0 or self.frame_height <= 0:
            raise ValueError(
                f"Camera resolution must be positive, got "
                f"{self.frame_width}x{self.frame_height}"
            )
        if self.max_num_hands < 1 or self.max_num_hands > 2:
            raise ValueError(
                f"max_num_hands must be 1 or 2, got {self.max_num_hands}"
            )
        for name, value in (
            ("min_detection_confidence", self.min_detection_confidence),
            ("min_presence_confidence", self.min_presence_confidence),
            ("min_tracking_confidence", self.min_tracking_confidence),
            ("min_hand_confidence", self.min_hand_confidence),
            ("ml_confidence_threshold", self.ml_confidence_threshold),
        ):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be between 0.0 and 1.0, got {value}")
        for name, value in (
            ("landmark_smoothing", self.landmark_smoothing),
            ("velocity_smoothing", self.velocity_smoothing),
        ):
            if not 0.0 < value <= 1.0:
                raise ValueError(f"{name} must be in (0.0, 1.0], got {value}")
        if self.movement_deadzone < 0.0:
            raise ValueError(
                f"movement_deadzone must be >= 0.0, got {self.movement_deadzone}"
            )
        if self.strike_speed_threshold <= 0.0:
            raise ValueError(
                f"strike_speed_threshold must be > 0.0, got {self.strike_speed_threshold}"
            )
        if self.strike_acceleration_threshold < 0.0:
            raise ValueError(
                "strike_acceleration_threshold must be >= 0.0, "
                f"got {self.strike_acceleration_threshold}"
            )
        if self.strike_cooldown_s < 0.0:
            raise ValueError(
                f"strike_cooldown_s must be >= 0.0, got {self.strike_cooldown_s}"
            )
        if not 1 <= self.velocity_min <= self.velocity_max <= 127:
            raise ValueError(
                "Velocity bounds must satisfy 1 <= velocity_min <= velocity_max <= 127, "
                f"got [{self.velocity_min}, {self.velocity_max}]"
            )
        if self.velocity_max_speed <= self.velocity_min_speed:
            raise ValueError(
                "velocity_max_speed must be greater than velocity_min_speed, "
                f"got {self.velocity_min_speed}..{self.velocity_max_speed}"
            )
        if self.zone_scale <= 0.0:
            raise ValueError(f"zone_scale must be > 0.0, got {self.zone_scale}")
        if self.sequence_window_size < 2:
            raise ValueError(
                f"sequence_window_size must be >= 2, got {self.sequence_window_size}"
            )
        if self.sequence_stride < 1:
            raise ValueError(
                f"sequence_stride must be >= 1, got {self.sequence_stride}"
            )
        if self.ml_smoothing_window < 1:
            raise ValueError(
                f"ml_smoothing_window must be >= 1, got {self.ml_smoothing_window}"
            )
        if not self.osc_host:
            raise ValueError("osc_host must be non-empty.")
        if not 1 <= int(self.osc_port) <= 65535:
            raise ValueError(f"osc_port must be in [1, 65535], got {self.osc_port}")
        if not self.osc_address.startswith("/"):
            raise ValueError(
                f"osc_address must start with '/', got '{self.osc_address}'"
            )

    def save_calibration(self, path: Optional[Path] = None) -> Path:
        """Persist calibrated threshold and zone parameters to JSON."""
        target = Path(path) if path is not None else Path(self.calibration_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        raw = asdict(self)
        payload = {key: raw[key] for key in CALIBRATION_KEYS}
        target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return target

    def load_calibration(self, path: Optional[Path] = None) -> bool:
        """Load calibrated overrides from JSON if the file exists."""
        target = Path(path) if path is not None else Path(self.calibration_path)
        if not target.exists():
            return False
        data = json.loads(target.read_text(encoding="utf-8"))
        for key in CALIBRATION_KEYS:
            if key in data:
                setattr(self, key, data[key])
        self.validate()
        return True


default_settings = Settings()
