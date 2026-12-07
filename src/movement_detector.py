"""Timestamp-based hand movement tracking, smoothing, and speed estimation."""

from dataclasses import dataclass
import math
import time
from typing import Dict, Optional, Sequence, Tuple

from src.landmark_processor import ProcessedHand, classify_direction


@dataclass(frozen=True)
class MovementMetrics:
    """Smoothed movement diagnostics for a single tracked hand."""

    hand_id: str
    handedness: str
    smoothed_wrist: Tuple[float, float]
    smoothed_center: Tuple[float, float]
    wrist_distance: float
    center_distance: float
    dx: float
    dy: float
    speed: float
    vertical_direction: str
    horizontal_direction: str
    direction: str
    dt: float


@dataclass
class _HandState:
    """Internal per-hand state for EMA smoothing and timestamped deltas."""

    smoothed_wrist: Tuple[float, float]
    smoothed_center: Tuple[float, float]
    last_timestamp: float
    smoothed_speed: float = 0.0


class MovementDetector:
    """Tracks wrist and hand-center motion using real timestamps and EMA smoothing."""

    def __init__(
        self,
        smoothing_alpha: float = 0.35,
        deadzone: float = 0.004,
        stale_timeout_s: float = 0.75,
    ) -> None:
        if not 0.0 < smoothing_alpha <= 1.0:
            raise ValueError(
                f"smoothing_alpha must be in (0.0, 1.0], got {smoothing_alpha}"
            )
        if deadzone < 0.0:
            raise ValueError(f"deadzone must be >= 0.0, got {deadzone}")

        self.smoothing_alpha = smoothing_alpha
        self.deadzone = deadzone
        self.stale_timeout_s = stale_timeout_s
        self._states: Dict[str, _HandState] = {}

    def _ema_point(
        self,
        previous: Tuple[float, float],
        current: Tuple[float, float],
    ) -> Tuple[float, float]:
        """Apply Exponential Moving Average smoothing to a 2D point."""
        a = self.smoothing_alpha
        return (
            a * current[0] + (1.0 - a) * previous[0],
            a * current[1] + (1.0 - a) * previous[1],
        )

    def _prune_stale_hands(self, now: float) -> None:
        """Remove tracking state for hands absent longer than stale_timeout_s."""
        stale_keys = [
            hand_id
            for hand_id, state in self._states.items()
            if (now - state.last_timestamp) > self.stale_timeout_s
        ]
        for key in stale_keys:
            del self._states[key]

    def update(
        self,
        processed_hands: Sequence[ProcessedHand],
        timestamp: Optional[float] = None,
    ) -> Dict[str, MovementMetrics]:
        """Update movement metrics for all currently visible hands.

        Args:
            processed_hands: Hands returned by LandmarkProcessor.process().
            timestamp: Monotonic timestamp in seconds. Uses time.perf_counter()
                when omitted so speed does not depend on a fixed FPS.
        """
        now = time.perf_counter() if timestamp is None else float(timestamp)
        self._prune_stale_hands(now)

        results: Dict[str, MovementMetrics] = {}

        for hand in processed_hands:
            raw_wrist = (hand.wrist[0], hand.wrist[1])
            raw_center = (hand.hand_center[0], hand.hand_center[1])
            prev_state = self._states.get(hand.hand_id)

            if prev_state is None:
                self._states[hand.hand_id] = _HandState(
                    smoothed_wrist=raw_wrist,
                    smoothed_center=raw_center,
                    last_timestamp=now,
                    smoothed_speed=0.0,
                )
                results[hand.hand_id] = MovementMetrics(
                    hand_id=hand.hand_id,
                    handedness=hand.handedness,
                    smoothed_wrist=raw_wrist,
                    smoothed_center=raw_center,
                    wrist_distance=0.0,
                    center_distance=0.0,
                    dx=0.0,
                    dy=0.0,
                    speed=0.0,
                    vertical_direction="None",
                    horizontal_direction="None",
                    direction="Stationary",
                    dt=0.0,
                )
                continue

            dt = max(1e-6, now - prev_state.last_timestamp)
            smoothed_wrist = self._ema_point(prev_state.smoothed_wrist, raw_wrist)
            smoothed_center = self._ema_point(prev_state.smoothed_center, raw_center)

            wrist_dx = smoothed_wrist[0] - prev_state.smoothed_wrist[0]
            wrist_dy = smoothed_wrist[1] - prev_state.smoothed_wrist[1]
            wrist_distance = math.hypot(wrist_dx, wrist_dy)

            dx = smoothed_center[0] - prev_state.smoothed_center[0]
            dy = smoothed_center[1] - prev_state.smoothed_center[1]
            center_distance = math.hypot(dx, dy)

            # Ignore micro-jitter below deadzone when reporting direction and speed.
            direction = classify_direction(dx, dy, deadzone=self.deadzone)
            if direction == "Stationary":
                instant_speed = 0.0
            else:
                instant_speed = center_distance / dt

            smoothed_speed = (
                self.smoothing_alpha * instant_speed
                + (1.0 - self.smoothing_alpha) * prev_state.smoothed_speed
            )

            vertical_dir = "None"
            if dy < -self.deadzone:
                vertical_dir = "Up"
            elif dy > self.deadzone:
                vertical_dir = "Down"

            horizontal_dir = "None"
            if dx > self.deadzone:
                horizontal_dir = "Right"
            elif dx < -self.deadzone:
                horizontal_dir = "Left"

            prev_state.smoothed_wrist = smoothed_wrist
            prev_state.smoothed_center = smoothed_center
            prev_state.last_timestamp = now
            prev_state.smoothed_speed = smoothed_speed

            results[hand.hand_id] = MovementMetrics(
                hand_id=hand.hand_id,
                handedness=hand.handedness,
                smoothed_wrist=smoothed_wrist,
                smoothed_center=smoothed_center,
                wrist_distance=wrist_distance,
                center_distance=center_distance,
                dx=dx,
                dy=dy,
                speed=smoothed_speed,
                vertical_direction=vertical_dir,
                horizontal_direction=horizontal_dir,
                direction=direction,
                dt=dt,
            )

        return results

    def reset(self, hand_id: Optional[str] = None) -> None:
        """Reset state for a specific hand or all tracked hands."""
        if hand_id is None:
            self._states.clear()
        else:
            self._states.pop(hand_id, None)
