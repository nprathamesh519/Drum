"""Hand kinematics and gesture feature extraction for Phase 2."""

from dataclasses import dataclass
import math
import time
from typing import Dict, Optional, Sequence, Tuple

from src.landmark_processor import (
    EXPECTED_LANDMARK_COUNT,
    ProcessedHand,
    classify_direction,
)


@dataclass(frozen=True)
class GestureKinematics:
    """Timestamped position, velocity, acceleration, and duration for one hand."""

    hand_id: str
    handedness: str
    confidence: Optional[float]
    wrist: Tuple[float, float, float]
    palm_center: Tuple[float, float, float]
    index_tip: Tuple[float, float, float]
    middle_tip: Tuple[float, float, float]
    hand_center: Tuple[float, float, float]
    strike_point: Tuple[float, float]
    previous_strike_point: Optional[Tuple[float, float]]
    dx: float
    dy: float
    step_distance: float
    vx: float
    vy: float
    speed: float
    ax: float
    ay: float
    acceleration: float
    peak_downward_accel: float
    direction: str
    movement_duration_s: float
    dt: float
    timestamp: float


@dataclass
class _KinematicsState:
    """Internal per-hand state for adaptive One-Euro smoothing and derivatives."""

    strike_point: Tuple[float, float]
    vx: float
    vy: float
    ax: float
    ay: float
    dx_filt: float
    dy_filt: float
    peak_downward_accel: float
    movement_duration_s: float
    last_timestamp: float


class GestureDetector:
    """Computes smoothed velocity, acceleration, direction, and duration per hand."""

    def __init__(
        self,
        smoothing_alpha: float = 0.35,
        deadzone: float = 0.004,
        moving_speed_threshold: float = 0.08,
        stale_timeout_s: float = 0.75,
        accel_decay: float = 0.85,
    ) -> None:
        if not 0.0 < smoothing_alpha <= 1.0:
            raise ValueError(
                f"smoothing_alpha must be in (0.0, 1.0], got {smoothing_alpha}"
            )
        if deadzone < 0.0:
            raise ValueError(f"deadzone must be >= 0.0, got {deadzone}")

        self.smoothing_alpha = smoothing_alpha
        self.deadzone = deadzone
        self.moving_speed_threshold = moving_speed_threshold
        self.stale_timeout_s = stale_timeout_s
        self.accel_decay = accel_decay
        self._states: Dict[str, _KinematicsState] = {}

    @staticmethod
    def compute_strike_point(hand: ProcessedHand) -> Tuple[float, float]:
        """Compute a fingertip-responsive normalized strike point."""
        px = (
            0.40 * hand.hand_center[0]
            + 0.30 * hand.index_tip[0]
            + 0.30 * hand.middle_tip[0]
        )
        py = (
            0.40 * hand.hand_center[1]
            + 0.30 * hand.index_tip[1]
            + 0.30 * hand.middle_tip[1]
        )
        return (float(px), float(py))

    @staticmethod
    def _one_euro_alpha(dt: float, cutoff_hz: float) -> float:
        tau = 1.0 / (2.0 * math.pi * max(1e-3, cutoff_hz))
        return max(0.01, min(1.0, dt / (dt + tau)))

    def _ema(self, prev: float, curr: float, alpha: Optional[float] = None) -> float:
        a = self.smoothing_alpha if alpha is None else alpha
        return a * curr + (1.0 - a) * prev

    def _prune_stale(self, now: float) -> None:
        stale = [
            hand_id
            for hand_id, st in self._states.items()
            if (now - st.last_timestamp) > self.stale_timeout_s
        ]
        for hand_id in stale:
            del self._states[hand_id]

    def update(
        self,
        processed_hands: Sequence[ProcessedHand],
        timestamp: Optional[float] = None,
    ) -> Dict[str, GestureKinematics]:
        """Compute gesture kinematics for all valid detected hands."""
        now = time.perf_counter() if timestamp is None else float(timestamp)
        self._prune_stale(now)

        results: Dict[str, GestureKinematics] = {}

        for hand in processed_hands:
            if hand is None or len(hand.landmarks) != EXPECTED_LANDMARK_COUNT:
                continue

            raw_point = self.compute_strike_point(hand)
            prev_state = self._states.get(hand.hand_id)

            if prev_state is None:
                self._states[hand.hand_id] = _KinematicsState(
                    strike_point=raw_point,
                    vx=0.0,
                    vy=0.0,
                    ax=0.0,
                    ay=0.0,
                    dx_filt=0.0,
                    dy_filt=0.0,
                    peak_downward_accel=0.0,
                    movement_duration_s=0.0,
                    last_timestamp=now,
                )
                results[hand.hand_id] = GestureKinematics(
                    hand_id=hand.hand_id,
                    handedness=hand.handedness,
                    confidence=hand.confidence,
                    wrist=hand.wrist,
                    palm_center=hand.hand_center,
                    index_tip=hand.index_tip,
                    middle_tip=hand.middle_tip,
                    hand_center=hand.hand_center,
                    strike_point=raw_point,
                    previous_strike_point=None,
                    dx=0.0,
                    dy=0.0,
                    step_distance=0.0,
                    vx=0.0,
                    vy=0.0,
                    speed=0.0,
                    ax=0.0,
                    ay=0.0,
                    acceleration=0.0,
                    peak_downward_accel=0.0,
                    direction="Stationary",
                    movement_duration_s=0.0,
                    dt=0.0,
                    timestamp=now,
                )
                continue

            dt = max(1e-6, now - prev_state.last_timestamp)
            raw_dx = raw_point[0] - prev_state.strike_point[0]
            raw_dy = raw_point[1] - prev_state.strike_point[1]
            raw_step = math.hypot(raw_dx, raw_dy)

            # Guard against single-frame tracking teleports (e.g. brief hand-label swap).
            if self.smoothing_alpha < 0.999 and dt <= 0.12 and raw_step > 0.45:
                prev_state.strike_point = raw_point
                prev_state.vx = 0.0
                prev_state.vy = 0.0
                prev_state.ax = 0.0
                prev_state.ay = 0.0
                prev_state.dx_filt = 0.0
                prev_state.dy_filt = 0.0
                prev_state.peak_downward_accel = 0.0
                prev_state.movement_duration_s = 0.0
                prev_state.last_timestamp = now
                results[hand.hand_id] = GestureKinematics(
                    hand_id=hand.hand_id,
                    handedness=hand.handedness,
                    confidence=hand.confidence,
                    wrist=hand.wrist,
                    palm_center=hand.hand_center,
                    index_tip=hand.index_tip,
                    middle_tip=hand.middle_tip,
                    hand_center=hand.hand_center,
                    strike_point=raw_point,
                    previous_strike_point=None,
                    dx=0.0,
                    dy=0.0,
                    step_distance=0.0,
                    vx=0.0,
                    vy=0.0,
                    speed=0.0,
                    ax=0.0,
                    ay=0.0,
                    acceleration=0.0,
                    peak_downward_accel=0.0,
                    direction="Stationary",
                    movement_duration_s=0.0,
                    dt=dt,
                    timestamp=now,
                )
                continue

            if self.smoothing_alpha >= 0.999:
                smoothed_x = raw_point[0]
                smoothed_y = raw_point[1]
                dx_filt = raw_dx / dt
                dy_filt = raw_dy / dt
                vel_alpha = 1.0
            else:
                # Adaptive One-Euro filtering: low jitter at rest, near-zero lag on fast strikes.
                a_d = self._one_euro_alpha(dt, 1.6)
                dx_filt = self._ema(prev_state.dx_filt, raw_dx / dt, alpha=a_d)
                dy_filt = self._ema(prev_state.dy_filt, raw_dy / dt, alpha=a_d)
                deriv_speed = math.hypot(dx_filt, dy_filt)
                min_cutoff = 1.5 + 3.0 * self.smoothing_alpha
                beta = 2.0 + 6.0 * self.smoothing_alpha
                pos_alpha = self._one_euro_alpha(dt, min_cutoff + beta * deriv_speed)
                smoothed_x = prev_state.strike_point[0] + pos_alpha * raw_dx
                smoothed_y = prev_state.strike_point[1] + pos_alpha * raw_dy
                vel_alpha = min(0.92, 0.45 + 0.50 * self.smoothing_alpha)

            smoothed_point = (smoothed_x, smoothed_y)
            dx = smoothed_x - prev_state.strike_point[0]
            dy = smoothed_y - prev_state.strike_point[1]
            step_distance = math.hypot(dx, dy)

            direction = classify_direction(dx, dy, deadzone=self.deadzone)
            if direction == "Stationary":
                inst_vx = 0.0
                inst_vy = 0.0
            else:
                inst_vx = dx / dt
                inst_vy = dy / dt

            vx = self._ema(prev_state.vx, inst_vx, alpha=vel_alpha)
            vy = self._ema(prev_state.vy, inst_vy, alpha=vel_alpha)
            speed = math.hypot(vx, vy)

            inst_ax = (vx - prev_state.vx) / dt
            inst_ay = (vy - prev_state.vy) / dt
            ax = self._ema(prev_state.ax, inst_ax, alpha=vel_alpha)
            ay = self._ema(prev_state.ay, inst_ay, alpha=vel_alpha)
            acceleration = math.hypot(ax, ay)

            # Retain recent downward acceleration peak across windup-to-impact frames.
            peak_downward_accel = max(
                max(0.0, ay),
                prev_state.peak_downward_accel * self.accel_decay,
            )

            if speed > self.moving_speed_threshold:
                movement_duration_s = prev_state.movement_duration_s + dt
            else:
                movement_duration_s = 0.0

            prev_point = prev_state.strike_point
            prev_state.strike_point = smoothed_point
            prev_state.vx = vx
            prev_state.vy = vy
            prev_state.ax = ax
            prev_state.ay = ay
            prev_state.dx_filt = dx_filt
            prev_state.dy_filt = dy_filt
            prev_state.peak_downward_accel = peak_downward_accel
            prev_state.movement_duration_s = movement_duration_s
            prev_state.last_timestamp = now

            results[hand.hand_id] = GestureKinematics(
                hand_id=hand.hand_id,
                handedness=hand.handedness,
                confidence=hand.confidence,
                wrist=hand.wrist,
                palm_center=hand.hand_center,
                index_tip=hand.index_tip,
                middle_tip=hand.middle_tip,
                hand_center=hand.hand_center,
                strike_point=smoothed_point,
                previous_strike_point=prev_point,
                dx=dx,
                dy=dy,
                step_distance=step_distance,
                vx=vx,
                vy=vy,
                speed=speed,
                ax=ax,
                ay=ay,
                acceleration=acceleration,
                peak_downward_accel=peak_downward_accel,
                direction=direction,
                movement_duration_s=movement_duration_s,
                dt=dt,
                timestamp=now,
            )

        return results

    def reset(self, hand_id: Optional[str] = None) -> None:
        """Reset stored kinematics state for one hand or all hands."""
        if hand_id is None:
            self._states.clear()
        else:
            self._states.pop(hand_id, None)
