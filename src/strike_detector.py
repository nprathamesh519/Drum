"""Multi-condition downward drum-strike detection state machine."""

from dataclasses import dataclass
from enum import Enum
from typing import Dict, Optional

from src.drum_zone_mapper import DrumZone, DrumZoneMapper
from src.gesture_detector import GestureKinematics


class StrikeState(str, Enum):
    """Finite state machine states for downward drum-strike detection."""

    IDLE = "IDLE"
    MOVING = "MOVING"
    STRIKE_CANDIDATE = "STRIKE_CANDIDATE"
    STRIKE_DETECTED = "STRIKE_DETECTED"
    COOLDOWN = "COOLDOWN"
    REARMED = "REARMED"


@dataclass(frozen=True)
class StrikeDecision:
    """Strike evaluation result for a single hand on the current frame."""

    hand_id: str
    handedness: str
    state: StrikeState
    strike_detected: bool
    zone: Optional[DrumZone]
    speed: float
    acceleration: float
    confidence: float
    timestamp: float


@dataclass
class _HandStrikeContext:
    """Internal per-hand state tracking for strike debouncing and re-arming."""

    state: StrikeState = StrikeState.IDLE
    cooldown_until: float = 0.0
    last_strike_y: float = 0.0
    last_seen: float = 0.0


class StrikeDetector:
    """Detects valid downward drum strikes while preventing duplicate triggers."""

    def __init__(
        self,
        zone_mapper: DrumZoneMapper,
        min_hand_confidence: float = 0.5,
        moving_speed_threshold: float = 0.08,
        strike_speed_threshold: float = 0.45,
        acceleration_threshold: float = 0.60,
        downward_dominance_ratio: float = 1.15,
        cooldown_s: float = 0.22,
        rearm_speed_threshold: float = 0.16,
        rearm_min_lift: float = 0.015,
        approach_lookahead_s: float = 0.04,
        stale_timeout_s: float = 0.75,
    ) -> None:
        self.zone_mapper = zone_mapper
        self.min_hand_confidence = min_hand_confidence
        self.moving_speed_threshold = moving_speed_threshold
        self.strike_speed_threshold = strike_speed_threshold
        self.acceleration_threshold = acceleration_threshold
        self.downward_dominance_ratio = downward_dominance_ratio
        self.cooldown_s = cooldown_s
        self.rearm_speed_threshold = rearm_speed_threshold
        self.rearm_min_lift = rearm_min_lift
        self.approach_lookahead_s = approach_lookahead_s
        self.stale_timeout_s = stale_timeout_s
        self._contexts: Dict[str, _HandStrikeContext] = {}

    def _is_downward_strike_kinematics(self, kin: GestureKinematics) -> bool:
        """Check direction, downward velocity, speed, and acceleration for a strike."""
        if kin.vy <= 0.0:
            return False
        if kin.vy < abs(kin.vx) * self.downward_dominance_ratio:
            return False
        if kin.vy < self.strike_speed_threshold * 0.65:
            return False
        if kin.speed < self.strike_speed_threshold:
            return False
        if self.acceleration_threshold > 0.0:
            effective_accel = max(kin.peak_downward_accel, max(0.0, kin.ay))
            if effective_accel < self.acceleration_threshold:
                return False
        return True

    def _can_rearm(self, ctx: _HandStrikeContext, kin: GestureKinematics) -> bool:
        """Check whether the previous downward stroke has finished or lifted."""
        lifted = (ctx.last_strike_y - kin.strike_point[1]) >= self.rearm_min_lift
        slowed_or_upward = kin.vy <= self.rearm_speed_threshold
        return lifted or slowed_or_upward

    def _prune_missing_hands(
        self,
        active_hand_ids: set,
        now: Optional[float],
    ) -> None:
        """Reset contexts when a hand disappears past stale_timeout_s."""
        for hand_id in list(self._contexts.keys()):
            if hand_id not in active_hand_ids:
                ctx = self._contexts[hand_id]
                if now is None or (now - ctx.last_seen) > self.stale_timeout_s:
                    del self._contexts[hand_id]

    def update(
        self,
        kinematics_by_hand: Dict[str, GestureKinematics],
        timestamp: Optional[float] = None,
    ) -> Dict[str, StrikeDecision]:
        """Evaluate the strike state machine for every currently tracked hand."""
        now_fallback = timestamp
        self._prune_missing_hands(set(kinematics_by_hand.keys()), now_fallback)

        decisions: Dict[str, StrikeDecision] = {}

        for hand_id, kin in kinematics_by_hand.items():
            now = kin.timestamp if timestamp is None else float(timestamp)
            ctx = self._contexts.setdefault(
                hand_id, _HandStrikeContext(last_seen=now)
            )
            ctx.last_seen = now

            confidence = 1.0 if kin.confidence is None else float(kin.confidence)

            # 1. Confidence / tracking guard: sudden low confidence resets state.
            if confidence < self.min_hand_confidence:
                ctx.state = StrikeState.IDLE
                decisions[hand_id] = StrikeDecision(
                    hand_id=hand_id,
                    handedness=kin.handedness,
                    state=ctx.state,
                    strike_detected=False,
                    zone=None,
                    speed=kin.speed,
                    acceleration=kin.acceleration,
                    confidence=confidence,
                    timestamp=now,
                )
                continue

            # Advance from STRIKE_DETECTED into COOLDOWN on the subsequent frame.
            if ctx.state == StrikeState.STRIKE_DETECTED:
                ctx.state = StrikeState.COOLDOWN

            # Handle COOLDOWN -> REARMED transition.
            if ctx.state == StrikeState.COOLDOWN:
                if now >= ctx.cooldown_until and self._can_rearm(ctx, kin):
                    ctx.state = StrikeState.REARMED
                decisions[hand_id] = StrikeDecision(
                    hand_id=hand_id,
                    handedness=kin.handedness,
                    state=ctx.state,
                    strike_detected=False,
                    zone=None,
                    speed=kin.speed,
                    acceleration=kin.acceleration,
                    confidence=confidence,
                    timestamp=now,
                )
                continue

            # Evaluate target zone and downward strike kinematics.
            target_zone, entered_zone = self.zone_mapper.find_target_zone(
                current_pos=kin.strike_point,
                previous_pos=kin.previous_strike_point,
                vx=kin.vx,
                vy=kin.vy,
                lookahead_s=self.approach_lookahead_s,
                hand=kin.handedness,
            )

            is_moving = kin.speed > self.moving_speed_threshold
            strike_kinematics_ok = self._is_downward_strike_kinematics(kin)

            if not is_moving:
                ctx.state = StrikeState.IDLE
                decisions[hand_id] = StrikeDecision(
                    hand_id=hand_id,
                    handedness=kin.handedness,
                    state=ctx.state,
                    strike_detected=False,
                    zone=target_zone if entered_zone else None,
                    speed=kin.speed,
                    acceleration=kin.acceleration,
                    confidence=confidence,
                    timestamp=now,
                )
                continue

            if strike_kinematics_ok and target_zone is not None:
                if entered_zone:
                    ctx.state = StrikeState.STRIKE_DETECTED
                    ctx.cooldown_until = now + self.cooldown_s
                    ctx.last_strike_y = kin.strike_point[1]
                    decisions[hand_id] = StrikeDecision(
                        hand_id=hand_id,
                        handedness=kin.handedness,
                        state=ctx.state,
                        strike_detected=True,
                        zone=target_zone,
                        speed=kin.speed,
                        acceleration=kin.acceleration,
                        confidence=confidence,
                        timestamp=now,
                    )
                    continue

                ctx.state = StrikeState.STRIKE_CANDIDATE
            else:
                ctx.state = StrikeState.MOVING

            decisions[hand_id] = StrikeDecision(
                hand_id=hand_id,
                handedness=kin.handedness,
                state=ctx.state,
                strike_detected=False,
                zone=target_zone,
                speed=kin.speed,
                acceleration=kin.acceleration,
                confidence=confidence,
                timestamp=now,
            )

        return decisions

    def get_state(self, hand_id: str) -> StrikeState:
        """Return the current StrikeState for the specified hand."""
        ctx = self._contexts.get(hand_id)
        return ctx.state if ctx is not None else StrikeState.IDLE

    def reset(self, hand_id: Optional[str] = None) -> None:
        """Reset strike state for one hand or all hands."""
        if hand_id is None:
            self._contexts.clear()
        else:
            self._contexts.pop(hand_id, None)
