"""Temporal prediction smoothing and Phase 2/3 strike-event arbitration."""

from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, Optional

from config.settings import GESTURE_TO_ZONE_ID
from src.drum_zone_mapper import DrumZone, DrumZoneMapper
from src.gesture_classifier import ClassificationResult
from src.strike_detector import StrikeDecision, StrikeState


@dataclass(frozen=True)
class ManagedPrediction:
    """Smoothed ML prediction plus validated strike emission decision."""

    hand_id: str
    predicted_label: str
    confidence: float
    model_name: str
    emit_event: bool
    target_zone: Optional[DrumZone]
    suppression_reason: Optional[str] = None


class PredictionManager:
    """Combines temporal ML smoothing with Phase 2 StrikeDetector validation."""

    def __init__(
        self,
        zone_mapper: DrumZoneMapper,
        smoothing_window: int = 4,
        confidence_threshold: float = 0.60,
        fallback_to_zone_when_no_model: bool = True,
        gesture_to_zone_id: Optional[Dict[str, str]] = None,
    ) -> None:
        if smoothing_window < 1:
            raise ValueError("smoothing_window must be >= 1.")
        self.zone_mapper = zone_mapper
        self.smoothing_window = smoothing_window
        self.confidence_threshold = confidence_threshold
        self.fallback_to_zone_when_no_model = fallback_to_zone_when_no_model
        self.gesture_to_zone_id = gesture_to_zone_id or dict(GESTURE_TO_ZONE_ID)

        self._prob_histories: Dict[str, Deque[Dict[str, float]]] = {}
        self._last_emitted_strike_ts: Dict[str, float] = {}

    def _update_smoothed_probabilities(
        self,
        hand_id: str,
        classification: ClassificationResult,
    ) -> Dict[str, float]:
        history = self._prob_histories.get(hand_id)
        if history is None:
            history = deque(maxlen=self.smoothing_window)
            self._prob_histories[hand_id] = history
        history.append(classification.probabilities)

        keys = classification.probabilities.keys()
        averaged: Dict[str, float] = {}
        for key in keys:
            averaged[key] = sum(item.get(key, 0.0) for item in history) / len(history)
        return averaged

    def resolve(
        self,
        hand_id: str,
        strike_decision: StrikeDecision,
        classification: Optional[ClassificationResult],
        ml_model_loaded: bool,
    ) -> ManagedPrediction:
        """Arbitrate smoothed ML class and Phase 2 strike validation."""
        # Reset prediction history if tracking confidence dropped or hand is idle.
        if strike_decision.state == StrikeState.IDLE and classification is None:
            self._prob_histories.pop(hand_id, None)

        # Case 1: No trained ML model loaded -> Phase 2 rule-based fallback.
        if not ml_model_loaded:
            if not self.fallback_to_zone_when_no_model:
                return ManagedPrediction(
                    hand_id=hand_id,
                    predicted_label="no_model",
                    confidence=0.0,
                    model_name="none",
                    emit_event=False,
                    target_zone=None,
                    suppression_reason="no_ml_model_loaded",
                )

            zone = strike_decision.zone
            emit = bool(strike_decision.strike_detected and zone is not None)
            label = zone.id if zone is not None else "no_strike"
            return ManagedPrediction(
                hand_id=hand_id,
                predicted_label=label,
                confidence=strike_decision.confidence,
                model_name="phase2_rule_based",
                emit_event=emit,
                target_zone=zone if emit else None,
                suppression_reason=None if emit else "waiting_for_strike",
            )

        # Case 2: ML model loaded, compute smoothed label & confidence.
        if classification is None:
            return ManagedPrediction(
                hand_id=hand_id,
                predicted_label="no_strike",
                confidence=0.0,
                model_name="ml_pending",
                emit_event=False,
                target_zone=None,
                suppression_reason="insufficient_frames_or_invalid_landmarks",
            )

        averaged = self._update_smoothed_probabilities(hand_id, classification)
        best_label = max(averaged.items(), key=lambda pair: pair[1])[0]
        best_conf = float(averaged[best_label])
        model_name = classification.model_name

        # Suppress if Phase 2 strike detector did not validate a physical strike.
        if not strike_decision.strike_detected:
            return ManagedPrediction(
                hand_id=hand_id,
                predicted_label=best_label,
                confidence=best_conf,
                model_name=model_name,
                emit_event=False,
                target_zone=None,
                suppression_reason="strike_not_validated",
            )

        # Deduplicate if the same strike timestamp already emitted an event.
        last_ts = self._last_emitted_strike_ts.get(hand_id)
        if last_ts is not None and abs(strike_decision.timestamp - last_ts) < 1e-6:
            return ManagedPrediction(
                hand_id=hand_id,
                predicted_label=best_label,
                confidence=best_conf,
                model_name=model_name,
                emit_event=False,
                target_zone=None,
                suppression_reason="duplicate_strike_suppressed",
            )

        zone = strike_decision.zone

        # Block gestures that ML confidently classifies as resting / non-strikes,
        # without letting uncertain low-score 'no_strike' ties drop physical pad hits.
        no_strike_cutoff = max(0.55, self.confidence_threshold * 0.90)
        if best_label == "no_strike" and (
            best_conf >= no_strike_cutoff or zone is None or not self.fallback_to_zone_when_no_model
        ):
            reason = (
                "ml_classified_no_strike"
                if best_conf >= self.confidence_threshold
                else "low_ml_confidence"
            )
            return ManagedPrediction(
                hand_id=hand_id,
                predicted_label=best_label,
                confidence=best_conf,
                model_name=model_name,
                emit_event=False,
                target_zone=None,
                suppression_reason=reason,
            )

        zone_in_ml = zone is not None and any(
            self.gesture_to_zone_id.get(lbl, lbl) == zone.id
            for lbl in classification.probabilities
        )

        # Support zones absent from the trained ML class set (e.g. Kick before training Key 8).
        if zone is not None and not zone_in_ml and zone.matches_hand(strike_decision.handedness):
            self._last_emitted_strike_ts[hand_id] = strike_decision.timestamp
            return ManagedPrediction(
                hand_id=hand_id,
                predicted_label=zone.id,
                confidence=strike_decision.confidence,
                model_name=f"{model_name}+zone",
                emit_event=True,
                target_zone=zone,
                suppression_reason=None,
            )

        ml_zone_id = self.gesture_to_zone_id.get(best_label, best_label)

        # If the user physically struck inside a visible drum pad, honor that pad
        # when ML is below threshold or disagrees on boundary neighbors.
        if (
            zone is not None
            and zone.matches_hand(strike_decision.handedness)
            and self.fallback_to_zone_when_no_model
        ):
            self._last_emitted_strike_ts[hand_id] = strike_decision.timestamp
            agreed = (ml_zone_id == zone.id) and (best_conf >= self.confidence_threshold)
            return ManagedPrediction(
                hand_id=hand_id,
                predicted_label=best_label if agreed else zone.id,
                confidence=best_conf if agreed else strike_decision.confidence,
                model_name=model_name,
                emit_event=True,
                target_zone=zone,
                suppression_reason=None,
            )

        # Fallback strict ML mode when fallback_to_zone_when_no_model is disabled or no zone.
        if best_conf < self.confidence_threshold:
            return ManagedPrediction(
                hand_id=hand_id,
                predicted_label=best_label,
                confidence=best_conf,
                model_name=model_name,
                emit_event=False,
                target_zone=None,
                suppression_reason="low_ml_confidence",
            )

        target_zone = self.zone_mapper.get_zone_by_id(ml_zone_id)
        if target_zone is None or not target_zone.matches_hand(strike_decision.handedness):
            return ManagedPrediction(
                hand_id=hand_id,
                predicted_label=best_label,
                confidence=best_conf,
                model_name=model_name,
                emit_event=False,
                target_zone=None,
                suppression_reason="zone_unavailable_or_hand_mismatch",
            )

        self._last_emitted_strike_ts[hand_id] = strike_decision.timestamp
        return ManagedPrediction(
            hand_id=hand_id,
            predicted_label=best_label,
            confidence=best_conf,
            model_name=model_name,
            emit_event=True,
            target_zone=target_zone,
            suppression_reason=None,
        )

    def reset(self, hand_id: Optional[str] = None) -> None:
        """Clear temporal probability histories and deduplication state."""
        if hand_id is None:
            self._prob_histories.clear()
            self._last_emitted_strike_ts.clear()
        else:
            self._prob_histories.pop(hand_id, None)
            self._last_emitted_strike_ts.pop(hand_id, None)
