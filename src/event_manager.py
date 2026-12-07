"""Structured GestureEvent schema and event generation manager."""

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional

from src.drum_zone_mapper import DrumZone

VALID_HANDS = {"Left", "Right"}


@dataclass(frozen=True)
class GestureEvent:
    """Timestamped drum-strike event formatted for downstream JUCE/MIDI engines."""

    event_id: str
    timestamp: float
    hand: str
    gesture_type: str
    instrument: str
    zone_id: str
    midi_note: int
    velocity: int
    movement_speed: float
    confidence: float
    model_name: str = "phase2_rule_based"

    def __post_init__(self) -> None:
        if not self.event_id:
            raise ValueError("event_id must be non-empty.")
        if self.hand not in VALID_HANDS:
            raise ValueError(
                f"hand must be one of {sorted(VALID_HANDS)}, got '{self.hand}'"
            )
        if not 0 <= self.midi_note <= 127:
            raise ValueError(
                f"midi_note must be in [0, 127], got {self.midi_note}"
            )
        if not 1 <= self.velocity <= 127:
            raise ValueError(
                f"velocity must be in [1, 127], got {self.velocity}"
            )
        if self.movement_speed < 0.0:
            raise ValueError(
                f"movement_speed must be >= 0.0, got {self.movement_speed}"
            )
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(
                f"confidence must be in [0.0, 1.0], got {self.confidence}"
            )
        if not self.model_name:
            raise ValueError("model_name must be non-empty.")

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-serializable dictionary matching the Phase 2/3 schema."""
        return asdict(self)


class EventManager:
    """Creates validated GestureEvent instances with sequential unique IDs."""

    def __init__(self, max_history: int = 200) -> None:
        self._counter = 0
        self._total_events = 0
        self._max_history = max(1, max_history)
        self._history: List[GestureEvent] = []

    @property
    def total_events(self) -> int:
        """Total number of events generated during this session."""
        return self._total_events

    @property
    def latest_event(self) -> Optional[GestureEvent]:
        """Most recently generated GestureEvent, or None if none yet."""
        return self._history[-1] if self._history else None

    @property
    def history(self) -> List[GestureEvent]:
        """Copy of recent GestureEvent objects."""
        return list(self._history)

    def create_event(
        self,
        timestamp: float,
        hand: str,
        zone: DrumZone,
        velocity: int,
        movement_speed: float,
        confidence: float,
        gesture_type: str = "downward_strike",
        model_name: str = "phase2_rule_based",
    ) -> GestureEvent:
        """Build, validate, and record a new GestureEvent."""
        self._counter += 1
        self._total_events += 1
        event_id = f"event_{self._counter:03d}"

        clamped_velocity = int(max(1, min(127, round(velocity))))
        clamped_confidence = float(max(0.0, min(1.0, confidence)))
        normalized_hand = hand.strip().capitalize()

        event = GestureEvent(
            event_id=event_id,
            timestamp=round(float(timestamp), 6),
            hand=normalized_hand,
            gesture_type=gesture_type,
            instrument=zone.instrument,
            zone_id=zone.id,
            midi_note=zone.midi_note,
            velocity=clamped_velocity,
            movement_speed=round(float(movement_speed), 4),
            confidence=round(clamped_confidence, 4),
            model_name=model_name,
        )

        self._history.append(event)
        if len(self._history) > self._max_history:
            self._history.pop(0)

        return event

    def reset(self) -> None:
        """Reset event history and sequential ID counter."""
        self._counter = 0
        self._total_events = 0
        self._history.clear()
