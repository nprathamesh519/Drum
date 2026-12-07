"""Unit tests for StrikeDetector state machine, cooldown, and re-arming."""

import unittest

from src.drum_zone_mapper import DrumZone, DrumZoneMapper
from src.gesture_detector import GestureDetector
from src.hand_tracker import TrackedHand
from src.landmark_processor import LandmarkProcessor
from src.strike_detector import StrikeDetector, StrikeState
from tests.test_landmarks import make_mock_landmarks


class TestStrikeDetector(unittest.TestCase):
    """Tests valid strikes, duplicate suppression, cooldown, re-arming, and loss."""

    def setUp(self) -> None:
        self.snare = DrumZone("snare", "Snare", 38, 0.50, 0.60, 0.24, 0.24)
        self.mapper = DrumZoneMapper([self.snare])
        self.processor = LandmarkProcessor(deadzone=0.002)
        self.gesture = GestureDetector(
            smoothing_alpha=1.0,
            deadzone=0.002,
            moving_speed_threshold=0.08,
        )
        self.detector = StrikeDetector(
            zone_mapper=self.mapper,
            min_hand_confidence=0.5,
            moving_speed_threshold=0.08,
            strike_speed_threshold=0.45,
            acceleration_threshold=0.50,
            cooldown_s=0.20,
            rearm_speed_threshold=0.15,
            rearm_min_lift=0.02,
            approach_lookahead_s=0.06,
        )

    def _step(self, y: float, timestamp: float, confidence: float = 0.95):
        # Adjust base_y so strike_point lands cleanly around y
        tracked = TrackedHand(
            hand_index=0,
            handedness="Right",
            confidence=confidence,
            landmarks=make_mock_landmarks(base_x=0.50, base_y=y),
        )
        processed = self.processor.process([tracked])
        kin = self.gesture.update(processed, timestamp=timestamp)
        return self.detector.update(kin, timestamp=timestamp)["Right"]

    def test_valid_strike_cooldown_suppression_and_rearming(self) -> None:
        # 1. Start stationary above snare -> IDLE
        d0 = self._step(y=0.35, timestamp=0.00)
        self.assertEqual(d0.state, StrikeState.IDLE)
        self.assertFalse(d0.strike_detected)

        # 2. Accelerate downward approaching snare -> STRIKE_CANDIDATE
        d1 = self._step(y=0.47, timestamp=0.05)
        self.assertEqual(d1.state, StrikeState.STRIKE_CANDIDATE)
        self.assertFalse(d1.strike_detected)

        # 3. Enter snare at high downward speed -> STRIKE_DETECTED
        d2 = self._step(y=0.63, timestamp=0.10)
        self.assertTrue(d2.strike_detected)
        self.assertEqual(d2.state, StrikeState.STRIKE_DETECTED)
        self.assertEqual(d2.zone.id, "snare")

        # 4. Continued downward motion immediately after hit -> COOLDOWN (suppressed)
        d3 = self._step(y=0.72, timestamp=0.15)
        self.assertFalse(d3.strike_detected)
        self.assertEqual(d3.state, StrikeState.COOLDOWN)

        # 5. Still within cooldown window even if inside zone -> suppressed
        d4 = self._step(y=0.70, timestamp=0.25)
        self.assertFalse(d4.strike_detected)
        self.assertEqual(d4.state, StrikeState.COOLDOWN)

        # 6. After cooldown expires AND hand lifts/slows -> REARMED
        d5 = self._step(y=0.40, timestamp=0.35)
        self.assertFalse(d5.strike_detected)
        self.assertEqual(d5.state, StrikeState.REARMED)

        # 7. Second valid downward strike succeeds after re-arming
        self._step(y=0.48, timestamp=0.40)
        d6 = self._step(y=0.64, timestamp=0.45)
        self.assertTrue(d6.strike_detected)
        self.assertEqual(d6.zone.id, "snare")

    def test_rejects_slow_or_upward_or_low_confidence_movements(self) -> None:
        # Slow downward drift inside snare should NOT strike
        self._step(y=0.55, timestamp=0.0)
        slow = self._step(y=0.57, timestamp=0.5)
        self.assertFalse(slow.strike_detected)
        self.assertNotEqual(slow.state, StrikeState.STRIKE_DETECTED)

        # Fast upward motion through snare should NOT strike
        self._step(y=0.75, timestamp=0.6)
        up = self._step(y=0.50, timestamp=0.65)
        self.assertFalse(up.strike_detected)

        # Low confidence hand resets to IDLE
        low_conf = self._step(y=0.62, timestamp=0.70, confidence=0.20)
        self.assertEqual(low_conf.state, StrikeState.IDLE)
        self.assertFalse(low_conf.strike_detected)

    def test_rejects_mostly_horizontal_sweep_across_pad(self) -> None:
        sweep_detector = StrikeDetector(
            zone_mapper=self.mapper,
            strike_speed_threshold=0.27,
            acceleration_threshold=0.30,
            downward_dominance_ratio=0.72,
        )
        proc = LandmarkProcessor(deadzone=0.002)
        gest = GestureDetector(smoothing_alpha=1.0, deadzone=0.002)

        pts = [(0.36, 0.58, 0.00), (0.48, 0.59, 0.05), (0.60, 0.60, 0.10)]
        decisions = []
        for x, y, ts in pts:
            h = TrackedHand(0, "Right", 0.95, make_mock_landmarks(base_x=x, base_y=y))
            p = proc.process([h])
            k = gest.update(p, timestamp=ts)
            decisions.append(sweep_detector.update(k, timestamp=ts)["Right"])

        self.assertFalse(any(d.strike_detected for d in decisions))

    def test_tracking_loss_resets_state_cleanly(self) -> None:
        self._step(y=0.35, timestamp=0.0)
        self._step(y=0.47, timestamp=0.05)
        # Hand disappears for > stale_timeout_s (0.75s)
        self.detector.update({}, timestamp=1.0)
        self.assertEqual(self.detector.get_state("Right"), StrikeState.IDLE)


if __name__ == "__main__":
    unittest.main()
