"""Resolution-independent landmark extraction and basic spatial calculations."""

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.hand_tracker import TrackedHand

# Key anatomical landmark indices in MediaPipe's 21-point hand model.
WRIST_IDX = 0
THUMB_TIP_IDX = 4
INDEX_TIP_IDX = 8
MIDDLE_TIP_IDX = 12
RING_TIP_IDX = 16
PINKY_TIP_IDX = 20

# Palm anchor landmarks used to compute a stable hand center.
PALM_CENTER_INDICES = (0, 5, 9, 13, 17)
EXPECTED_LANDMARK_COUNT = 21


def normalized_to_pixel(
    point: Tuple[float, float, float],
    frame_width: int,
    frame_height: int,
) -> Tuple[int, int]:
    """Convert normalized [0..1] coordinates into clamped pixel (x, y) coordinates."""
    px = int(round(point[0] * frame_width))
    py = int(round(point[1] * frame_height))
    px = max(0, min(frame_width - 1, px))
    py = max(0, min(frame_height - 1, py))
    return px, py


def classify_direction(
    dx: float,
    dy: float,
    deadzone: float = 0.004,
) -> str:
    """Classify normalized 2D displacement (dx, dy) into a readable direction.

    In image coordinates, x increases to the right and y increases downward.
    """
    horizontal = ""
    vertical = ""

    if dx > deadzone:
        horizontal = "Right"
    elif dx < -deadzone:
        horizontal = "Left"

    if dy < -deadzone:
        vertical = "Up"
    elif dy > deadzone:
        vertical = "Down"

    if vertical and horizontal:
        return f"{vertical}-{horizontal}"
    if vertical:
        return vertical
    if horizontal:
        return horizontal
    return "Stationary"


@dataclass(frozen=True)
class ProcessedHand:
    """Normalized key landmarks and per-frame spatial deltas for one hand."""

    hand_id: str
    handedness: str
    confidence: Optional[float]
    landmarks: List[Tuple[float, float, float]]
    wrist: Tuple[float, float, float]
    thumb_tip: Tuple[float, float, float]
    index_tip: Tuple[float, float, float]
    middle_tip: Tuple[float, float, float]
    ring_tip: Tuple[float, float, float]
    pinky_tip: Tuple[float, float, float]
    hand_center: Tuple[float, float, float]
    delta_position: Tuple[float, float]
    step_distance: float
    direction: str


class LandmarkProcessor:
    """Extracts key hand points, hand center, and frame-to-frame normalized deltas."""

    def __init__(self, deadzone: float = 0.004) -> None:
        self.deadzone = deadzone
        self._previous_centers: Dict[str, Tuple[float, float]] = {}

    @staticmethod
    def _clamp_normalized(
        landmark: Tuple[float, float, float],
    ) -> Tuple[float, float, float]:
        """Keep x, y within [0.0, 1.0] while preserving relative depth z."""
        x = float(min(1.0, max(0.0, landmark[0])))
        y = float(min(1.0, max(0.0, landmark[1])))
        z = float(landmark[2])
        return (x, y, z)

    @staticmethod
    def compute_hand_center(
        landmarks: Sequence[Tuple[float, float, float]],
    ) -> Tuple[float, float, float]:
        """Compute the palm centroid from wrist and MCP knuckles."""
        palm_points = np.array(
            [landmarks[idx] for idx in PALM_CENTER_INDICES],
            dtype=np.float64,
        )
        mean = palm_points.mean(axis=0)
        return (float(mean[0]), float(mean[1]), float(mean[2]))

    def _assign_hand_ids(
        self,
        tracked_hands: Sequence[TrackedHand],
    ) -> List[str]:
        """Create stable per-hand tracking IDs even if two hands share a label."""
        counts: Dict[str, int] = {}
        ids: List[str] = []
        for hand in tracked_hands:
            base = hand.handedness if hand.handedness != "Unknown" else "Hand"
            seen = counts.get(base, 0)
            counts[base] = seen + 1
            ids.append(base if seen == 0 else f"{base}_{seen + 1}")
        return ids

    def process(self, tracked_hands: Sequence[TrackedHand]) -> List[ProcessedHand]:
        """Process all detected hands for the current frame.

        Raises:
            ValueError: If any detected hand does not contain exactly 21 landmarks.
        """
        if not tracked_hands:
            self._previous_centers.clear()
            return []

        hand_ids = self._assign_hand_ids(tracked_hands)
        active_ids = set(hand_ids)
        for stale_id in list(self._previous_centers.keys()):
            if stale_id not in active_ids:
                del self._previous_centers[stale_id]

        processed: List[ProcessedHand] = []
        for hand_id, hand in zip(hand_ids, tracked_hands):
            if len(hand.landmarks) != EXPECTED_LANDMARK_COUNT:
                raise ValueError(
                    f"Expected {EXPECTED_LANDMARK_COUNT} landmarks per hand, "
                    f"got {len(hand.landmarks)} for '{hand_id}'."
                )

            norm_landmarks = [
                self._clamp_normalized(lm) for lm in hand.landmarks
            ]
            hand_center = self.compute_hand_center(norm_landmarks)
            cx, cy, _ = hand_center

            prev_center = self._previous_centers.get(hand_id)
            if prev_center is None:
                dx, dy = 0.0, 0.0
                distance = 0.0
            else:
                dx = cx - prev_center[0]
                dy = cy - prev_center[1]
                distance = math.hypot(dx, dy)

            self._previous_centers[hand_id] = (cx, cy)
            direction = classify_direction(dx, dy, deadzone=self.deadzone)

            processed.append(
                ProcessedHand(
                    hand_id=hand_id,
                    handedness=hand.handedness,
                    confidence=hand.confidence,
                    landmarks=norm_landmarks,
                    wrist=norm_landmarks[WRIST_IDX],
                    thumb_tip=norm_landmarks[THUMB_TIP_IDX],
                    index_tip=norm_landmarks[INDEX_TIP_IDX],
                    middle_tip=norm_landmarks[MIDDLE_TIP_IDX],
                    ring_tip=norm_landmarks[RING_TIP_IDX],
                    pinky_tip=norm_landmarks[PINKY_TIP_IDX],
                    hand_center=hand_center,
                    delta_position=(dx, dy),
                    step_distance=distance,
                    direction=direction,
                )
            )

        return processed

    def reset(self) -> None:
        """Clear stored previous positions."""
        self._previous_centers.clear()
