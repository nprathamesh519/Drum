"""Dataset collection module for recording labeled hand movement sequences."""

from dataclasses import asdict, dataclass
from datetime import datetime
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple
import uuid

from config.settings import GESTURE_LABELS
from src.gesture_detector import GestureKinematics
from src.landmark_processor import EXPECTED_LANDMARK_COUNT, ProcessedHand


@dataclass(frozen=True)
class RecordingMetadata:
    """Camera and session configuration stored alongside recorded samples."""

    session_id: str
    created_at: str
    camera_index: int
    frame_width: int
    frame_height: int
    mirror_mode: bool
    participant_id: str = "default"
    notes: str = ""


class DatasetCollector:
    """Records consecutive labeled hand-tracking frames to JSONL datasets."""

    def __init__(
        self,
        output_dir: Path,
        session_id: Optional[str] = None,
        camera_config: Optional[Dict[str, Any]] = None,
        participant_id: str = "default",
        notes: str = "",
        allowed_labels: Sequence[str] = GESTURE_LABELS,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.allowed_labels = tuple(allowed_labels)

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        short_uid = uuid.uuid4().hex[:6]
        self.session_id = session_id or f"session_{stamp}_{short_uid}"

        cfg = camera_config or {}
        self.metadata = RecordingMetadata(
            session_id=self.session_id,
            created_at=datetime.now().isoformat(timespec="seconds"),
            camera_index=int(cfg.get("camera_index", 0)),
            frame_width=int(cfg.get("frame_width", 1280)),
            frame_height=int(cfg.get("frame_height", 720)),
            mirror_mode=bool(cfg.get("mirror_mode", True)),
            participant_id=participant_id,
            notes=notes,
        )

        self.dataset_path = self.output_dir / f"{self.session_id}.jsonl"
        self.metadata_path = self.output_dir / f"{self.session_id}_meta.json"
        self.metadata_path.write_text(
            json.dumps(asdict(self.metadata), indent=2),
            encoding="utf-8",
        )

        self._file = self.dataset_path.open("a", encoding="utf-8")
        self._is_recording = False
        self._current_label: str = self.allowed_labels[0]
        self._sequence_counter = 0
        self._current_sequence_id: Optional[str] = None
        self._frame_index_in_seq = 0
        self._seen_keys: Set[Tuple[str, str, float]] = set()
        self._last_signature: Dict[str, Tuple[float, ...]] = {}

        self.recorded_frames = 0
        self.class_frame_counts: Dict[str, int] = {lbl: 0 for lbl in self.allowed_labels}
        self.class_sequence_counts: Dict[str, int] = {lbl: 0 for lbl in self.allowed_labels}

    @property
    def is_recording(self) -> bool:
        """Return True while an active gesture sequence is being recorded."""
        return self._is_recording

    @property
    def current_label(self) -> str:
        """Currently selected gesture label."""
        return self._current_label

    @property
    def current_sequence_id(self) -> Optional[str]:
        """Sequence ID for the active recording burst, or None when paused."""
        return self._current_sequence_id

    def set_label(self, label: str) -> str:
        """Select a valid gesture label (stops any active recording first)."""
        normalized = label.strip().lower()
        if normalized not in self.allowed_labels:
            raise ValueError(
                f"Invalid gesture label '{label}'. Allowed: {self.allowed_labels}"
            )
        if self._is_recording and normalized != self._current_label:
            self.stop_recording()
        self._current_label = normalized
        return self._current_label

    def start_recording(self, label: Optional[str] = None) -> str:
        """Begin recording a new consecutive gesture sequence."""
        if label is not None:
            self.set_label(label)
        if not self._is_recording:
            self._sequence_counter += 1
            self._current_sequence_id = (
                f"{self.session_id}_seq_{self._sequence_counter:04d}"
            )
            self._frame_index_in_seq = 0
            self._is_recording = True
            self.class_sequence_counts[self._current_label] = (
                self.class_sequence_counts.get(self._current_label, 0) + 1
            )
        return self._current_sequence_id  # type: ignore[return-value]

    def stop_recording(self) -> None:
        """Safely finish and flush the active gesture sequence."""
        self._is_recording = False
        self._current_sequence_id = None
        self._frame_index_in_seq = 0
        if not self._file.closed:
            self._file.flush()

    @staticmethod
    def _landmarks_valid(landmarks: Sequence[Sequence[float]]) -> bool:
        if len(landmarks) != EXPECTED_LANDMARK_COUNT:
            return False
        for pt in landmarks:
            if len(pt) != 3:
                return False
            if not all(math.isfinite(float(v)) for v in pt):
                return False
            if not (-0.25 <= float(pt[0]) <= 1.25 and -0.25 <= float(pt[1]) <= 1.25):
                return False
        return True

    def record_frame(
        self,
        processed_hands: Sequence[ProcessedHand],
        kinematics_by_hand: Dict[str, GestureKinematics],
        timestamp: float,
    ) -> int:
        """Record valid hand observations for the current frame if recording is active.

        Returns the number of hand sample records written for this frame.
        """
        if not self._is_recording or self._current_sequence_id is None:
            return 0
        if self._file.closed:
            raise RuntimeError("DatasetCollector is closed.")
        if not processed_hands:
            return 0

        left_landmarks: Optional[List[List[float]]] = None
        right_landmarks: Optional[List[List[float]]] = None
        for hand in processed_hands:
            if not self._landmarks_valid(hand.landmarks):
                continue
            serialized = [[round(float(x), 6), round(float(y), 6), round(float(z), 6)] for x, y, z in hand.landmarks]
            if hand.handedness == "Left" and left_landmarks is None:
                left_landmarks = serialized
            elif hand.handedness == "Right" and right_landmarks is None:
                right_landmarks = serialized

        written = 0
        ts_rounded = round(float(timestamp), 6)

        for hand in processed_hands:
            if not self._landmarks_valid(hand.landmarks):
                continue
            if hand.handedness not in ("Left", "Right"):
                continue

            dedup_key = (self._current_sequence_id, hand.hand_id, ts_rounded)
            if dedup_key in self._seen_keys:
                continue

            kin = kinematics_by_hand.get(hand.hand_id)
            if kin is None:
                continue

            # Guard against frozen/duplicate frames with identical rounded landmarks.
            sig = (
                round(hand.wrist[0], 5),
                round(hand.wrist[1], 5),
                round(hand.index_tip[0], 5),
                round(hand.index_tip[1], 5),
                round(kin.speed, 5),
            )
            if self._last_signature.get(hand.hand_id) == sig and self._frame_index_in_seq > 0:
                continue

            self._seen_keys.add(dedup_key)
            self._last_signature[hand.hand_id] = sig

            record = {
                "session_id": self.session_id,
                "participant_id": self.metadata.participant_id,
                "sequence_id": self._current_sequence_id,
                "frame_index": self._frame_index_in_seq,
                "timestamp": ts_rounded,
                "gesture_label": self._current_label,
                "hand": hand.handedness,
                "hand_id": hand.hand_id,
                "confidence": round(float(hand.confidence), 4)
                if hand.confidence is not None
                else 1.0,
                "landmarks": [
                    [round(float(x), 6), round(float(y), 6), round(float(z), 6)]
                    for x, y, z in hand.landmarks
                ],
                "left_landmarks": left_landmarks,
                "right_landmarks": right_landmarks,
                "wrist": [round(float(v), 6) for v in hand.wrist],
                "palm_center": [round(float(v), 6) for v in hand.hand_center],
                "finger_tips": {
                    "thumb": [round(float(v), 6) for v in hand.thumb_tip],
                    "index": [round(float(v), 6) for v in hand.index_tip],
                    "middle": [round(float(v), 6) for v in hand.middle_tip],
                    "ring": [round(float(v), 6) for v in hand.ring_tip],
                    "pinky": [round(float(v), 6) for v in hand.pinky_tip],
                },
                "speed": round(float(kin.speed), 6),
                "acceleration": round(float(kin.acceleration), 6),
                "vx": round(float(kin.vx), 6),
                "vy": round(float(kin.vy), 6),
                "ax": round(float(kin.ax), 6),
                "ay": round(float(kin.ay), 6),
                "direction": kin.direction,
                "camera_config": {
                    "frame_width": self.metadata.frame_width,
                    "frame_height": self.metadata.frame_height,
                    "mirror_mode": self.metadata.mirror_mode,
                },
            }

            self._file.write(json.dumps(record, separators=(",", ":")) + "\n")
            self.recorded_frames += 1
            self.class_frame_counts[self._current_label] = (
                self.class_frame_counts.get(self._current_label, 0) + 1
            )
            written += 1

        if written > 0:
            self._frame_index_in_seq += 1

        return written

    def close(self) -> None:
        """Stop recording, close stream, and remove empty 0-frame session files."""
        self.stop_recording()
        if hasattr(self, "_file") and self._file is not None and not self._file.closed:
            self._file.flush()
            self._file.close()
        if self.recorded_frames == 0:
            if (
                hasattr(self, "dataset_path")
                and self.dataset_path.exists()
                and self.dataset_path.stat().st_size == 0
            ):
                self.dataset_path.unlink(missing_ok=True)
            if hasattr(self, "metadata_path") and self.metadata_path.exists():
                self.metadata_path.unlink(missing_ok=True)

    def __enter__(self) -> "DatasetCollector":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
