"""Gesture-based strike strength estimation mapped to MIDI velocity (1..127)."""

from typing import Dict, Optional


class VelocityEstimator:
    """Maps downward hand movement speed to smoothed MIDI velocity values.

    Note: This estimates gesture-based strike strength from camera-space
    kinematics rather than measuring physical impact force.
    """

    def __init__(
        self,
        velocity_min: int = 1,
        velocity_max: int = 127,
        min_speed: float = 0.35,
        max_speed: float = 2.40,
        smoothing_alpha: float = 0.40,
        curve_gamma: float = 1.0,
    ) -> None:
        if not 1 <= velocity_min <= velocity_max <= 127:
            raise ValueError(
                "Velocity bounds must satisfy 1 <= velocity_min <= velocity_max <= 127."
            )
        if max_speed <= min_speed:
            raise ValueError("max_speed must be greater than min_speed.")
        if not 0.0 < smoothing_alpha <= 1.0:
            raise ValueError("smoothing_alpha must be in (0.0, 1.0].")
        if curve_gamma <= 0.0:
            raise ValueError("curve_gamma must be > 0.0.")

        self.velocity_min = velocity_min
        self.velocity_max = velocity_max
        self.min_speed = min_speed
        self.max_speed = max_speed
        self.smoothing_alpha = smoothing_alpha
        self.curve_gamma = curve_gamma
        self._smoothed_velocities: Dict[str, float] = {}

    def estimate(
        self,
        speed: float,
        hand_id: Optional[str] = None,
    ) -> int:
        """Estimate MIDI velocity in [1, 127] from movement speed."""
        clamped_speed = max(0.0, float(speed))
        norm = (clamped_speed - self.min_speed) / (self.max_speed - self.min_speed)
        norm = max(0.0, min(1.0, norm))
        curved = norm ** self.curve_gamma

        raw_velocity = self.velocity_min + curved * (
            self.velocity_max - self.velocity_min
        )

        if hand_id is not None:
            prev = self._smoothed_velocities.get(hand_id)
            if prev is None:
                smoothed = raw_velocity
            else:
                a = self.smoothing_alpha
                smoothed = a * raw_velocity + (1.0 - a) * prev
            self._smoothed_velocities[hand_id] = smoothed
        else:
            smoothed = raw_velocity

        return int(max(1, min(127, round(smoothed))))

    def reset(self, hand_id: Optional[str] = None) -> None:
        """Clear smoothed velocity history for one or all hands."""
        if hand_id is None:
            self._smoothed_velocities.clear()
        else:
            self._smoothed_velocities.pop(hand_id, None)
