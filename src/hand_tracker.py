"""MediaPipe Hand Landmarker wrapper for real-time 21-point hand tracking."""

from dataclasses import dataclass
from pathlib import Path
import time
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np


class HandTrackerError(RuntimeError):
    """Raised when MediaPipe HandLandmarker fails to initialize or run."""


class ModelAssetError(HandTrackerError):
    """Raised when the hand_landmarker.task model asset is missing or unreadable."""


# Standard 21-landmark hand skeleton connections (0..20).
HAND_CONNECTIONS: Tuple[Tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),        # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # Index
    (5, 9), (9, 10), (10, 11), (11, 12),   # Middle
    (9, 13), (13, 14), (14, 15), (15, 16), # Ring
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),  # Little / Palm
)

LANDMARK_NAMES = {
    0: "WRIST",
    1: "THUMB_CMC",
    2: "THUMB_MCP",
    3: "THUMB_IP",
    4: "THUMB_TIP",
    5: "INDEX_FINGER_MCP",
    6: "INDEX_FINGER_PIP",
    7: "INDEX_FINGER_DIP",
    8: "INDEX_FINGER_TIP",
    9: "MIDDLE_FINGER_MCP",
    10: "MIDDLE_FINGER_PIP",
    11: "MIDDLE_FINGER_DIP",
    12: "MIDDLE_FINGER_TIP",
    13: "RING_FINGER_MCP",
    14: "RING_FINGER_PIP",
    15: "RING_FINGER_DIP",
    16: "RING_FINGER_TIP",
    17: "PINKY_MCP",
    18: "PINKY_PIP",
    19: "PINKY_DIP",
    20: "PINKY_TIP",
}


@dataclass(frozen=True)
class TrackedHand:
    """Raw normalized hand tracking result for a single detected hand."""

    hand_index: int
    handedness: str
    confidence: Optional[float]
    landmarks: List[Tuple[float, float, float]]


class HandTracker:
    """Detects up to two hands and tracks 21 normalized landmarks per hand."""

    def __init__(
        self,
        model_path: Path,
        max_num_hands: int = 2,
        min_detection_confidence: float = 0.5,
        min_presence_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        mirror_mode: bool = True,
        model_url: str = "",
    ) -> None:
        self.model_path = Path(model_path)
        self.max_num_hands = max_num_hands
        self.min_detection_confidence = min_detection_confidence
        self.min_presence_confidence = min_presence_confidence
        self.min_tracking_confidence = min_tracking_confidence
        self.mirror_mode = mirror_mode
        self.model_url = model_url

        self._mp = None
        self._landmarker = None
        self._last_timestamp_ms = -1
        self._connections = HAND_CONNECTIONS

        self._initialize()

    def _initialize(self) -> None:
        """Validate model asset and initialize MediaPipe HandLandmarker."""
        if not self.model_path.exists() or self.model_path.stat().st_size == 0:
            url_hint = (
                f"\nDownload it from: {self.model_url}"
                if self.model_url
                else ""
            )
            raise ModelAssetError(
                f"Missing MediaPipe model asset at '{self.model_path}'.{url_hint}\n"
                "Place 'hand_landmarker.task' in the 'models/' directory and retry."
            )

        try:
            import mediapipe as mp
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision
        except Exception as exc:
            raise HandTrackerError(
                f"Failed to import MediaPipe Tasks API ({exc}). "
                "Install dependencies with: pip install -r requirements.txt"
            ) from exc

        try:
            base_options = mp_python.BaseOptions(
                model_asset_path=str(self.model_path)
            )
            options = vision.HandLandmarkerOptions(
                base_options=base_options,
                running_mode=vision.RunningMode.VIDEO,
                num_hands=self.max_num_hands,
                min_hand_detection_confidence=self.min_detection_confidence,
                min_hand_presence_confidence=self.min_presence_confidence,
                min_tracking_confidence=self.min_tracking_confidence,
            )
            self._landmarker = vision.HandLandmarker.create_from_options(options)
            self._mp = mp

            # Use MediaPipe's official connection list when available.
            if hasattr(vision, "HandLandmarksConnections"):
                self._connections = tuple(
                    (conn.start, conn.end)
                    for conn in vision.HandLandmarksConnections.HAND_CONNECTIONS
                )
        except Exception as exc:
            raise HandTrackerError(
                f"Failed to initialize MediaPipe HandLandmarker: {exc}"
            ) from exc

    def _next_timestamp_ms(self, timestamp_ms: Optional[int]) -> int:
        """Ensure timestamps are strictly monotonically increasing for VIDEO mode."""
        if timestamp_ms is None:
            candidate = time.perf_counter_ns() // 1_000_000
        else:
            candidate = int(timestamp_ms)
        if candidate <= self._last_timestamp_ms:
            candidate = self._last_timestamp_ms + 1
        self._last_timestamp_ms = candidate
        return candidate

    def _resolve_handedness(self, raw_label: str) -> str:
        """Adjust Left/Right label when the input frame was horizontally mirrored.

        MediaPipe's hand classifier expects an unflipped camera orientation
        matching a mirrored selfie view. When OpenCV flips the frame first
        (mirror_mode=True), MediaPipe's 'Left'/'Right' output is inverted
        relative to the user's anatomical hand on screen, so we swap them.
        """
        normalized = raw_label.strip().capitalize()
        if normalized not in ("Left", "Right"):
            return "Unknown"
        if self.mirror_mode:
            return "Right" if normalized == "Left" else "Left"
        return normalized

    def detect(
        self,
        frame_bgr: np.ndarray,
        timestamp_ms: Optional[int] = None,
    ) -> List[TrackedHand]:
        """Run hand landmark detection on a BGR OpenCV frame."""
        if self._landmarker is None or self._mp is None:
            raise HandTrackerError("HandTracker is closed or not initialized.")
        if frame_bgr is None or frame_bgr.size == 0:
            return []

        rgb_frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = self._mp.Image(
            image_format=self._mp.ImageFormat.SRGB,
            data=rgb_frame,
        )
        ts = self._next_timestamp_ms(timestamp_ms)

        try:
            result = self._landmarker.detect_for_video(mp_image, ts)
        except Exception as exc:
            raise HandTrackerError(
                f"Hand landmark inference failed on frame: {exc}"
            ) from exc

        if not result.hand_landmarks:
            return []

        tracked_hands: List[TrackedHand] = []
        handedness_list = result.handedness or []

        for idx, hand_landmarks in enumerate(result.hand_landmarks):
            label = "Unknown"
            confidence: Optional[float] = None
            if idx < len(handedness_list) and handedness_list[idx]:
                category = handedness_list[idx][0]
                raw_name = (
                    getattr(category, "category_name", None)
                    or getattr(category, "display_name", None)
                    or "Unknown"
                )
                label = self._resolve_handedness(raw_name)
                score = getattr(category, "score", None)
                if score is not None:
                    confidence = float(score)

            coords = [
                (float(lm.x), float(lm.y), float(lm.z))
                for lm in hand_landmarks
            ]
            tracked_hands.append(
                TrackedHand(
                    hand_index=idx,
                    handedness=label,
                    confidence=confidence,
                    landmarks=coords,
                )
            )

        return tracked_hands

    def draw_landmarks(
        self,
        frame_bgr: np.ndarray,
        hands: Sequence[TrackedHand],
        color_by_label: Optional[dict] = None,
    ) -> np.ndarray:
        """Draw hand skeleton connections and 21 landmark points onto the frame."""
        height, width = frame_bgr.shape[:2]
        palette = color_by_label or {
            "Left": (255, 200, 0),    # Cyan-blue (BGR)
            "Right": (80, 230, 80),   # Green (BGR)
            "Unknown": (200, 200, 200),
        }

        for hand in hands:
            color = palette.get(hand.handedness, palette["Unknown"])
            pixel_points = [
                (int(round(x * width)), int(round(y * height)))
                for x, y, _ in hand.landmarks
            ]

            for start_idx, end_idx in self._connections:
                if start_idx < len(pixel_points) and end_idx < len(pixel_points):
                    cv2.line(
                        frame_bgr,
                        pixel_points[start_idx],
                        pixel_points[end_idx],
                        color,
                        2,
                        cv2.LINE_AA,
                    )

            for lm_idx, (px, py) in enumerate(pixel_points):
                radius = 6 if lm_idx in (0, 4, 8, 12, 16, 20) else 4
                cv2.circle(frame_bgr, (px, py), radius, color, -1, cv2.LINE_AA)
                cv2.circle(
                    frame_bgr,
                    (px, py),
                    radius,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )

        return frame_bgr

    def close(self) -> None:
        """Release MediaPipe HandLandmarker resources."""
        if self._landmarker is not None:
            try:
                self._landmarker.close()
            finally:
                self._landmarker = None

    def __enter__(self) -> "HandTracker":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
