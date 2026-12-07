"""Unit tests for timestamp-based movement detection and smoothing."""

import unittest

from src.hand_tracker import TrackedHand
from src.landmark_processor import LandmarkProcessor
from src.movement_detector import MovementDetector
from tests.test_landmarks import make_mock_landmarks


class TestMovementDetector(unittest.TestCase):
    """Tests for MovementDetector direction, speed, smoothing, and reset logic."""

    def setUp(self) -> None:
        self.processor = LandmarkProcessor(deadzone=0.004)

    def _process_single(self, hand_id: str, x: float, y: float):
        tracked = TrackedHand(
            hand_index=0,
            handedness=hand_id,
            confidence=0.95,
            landmarks=make_mock_landmarks(base_x=x, base_y=y),
        )
        return self.processor.process([tracked])

    def test_detects_up_down_left_right_directions(self) -> None:
        detector = MovementDetector(smoothing_alpha=1.0, deadzone=0.004)

        # Initial frame -> Stationary
        m0 = detector.update(self._process_single("Right", 0.50, 0.50), timestamp=1.0)
        self.assertEqual(m0["Right"].direction, "Stationary")

        # Move Up (y decreases)
        m1 = detector.update(self._process_single("Right", 0.50, 0.40), timestamp=1.1)
        self.assertEqual(m1["Right"].vertical_direction, "Up")
        self.assertEqual(m1["Right"].direction, "Up")

        # Move Down (y increases)
        m2 = detector.update(self._process_single("Right", 0.50, 0.55), timestamp=1.2)
        self.assertEqual(m2["Right"].vertical_direction, "Down")
        self.assertEqual(m2["Right"].direction, "Down")

        # Move Left (x decreases)
        m3 = detector.update(self._process_single("Right", 0.40, 0.55), timestamp=1.3)
        self.assertEqual(m3["Right"].horizontal_direction, "Left")
        self.assertEqual(m3["Right"].direction, "Left")

        # Move Right (x increases)
        m4 = detector.update(self._process_single("Right", 0.52, 0.55), timestamp=1.4)
        self.assertEqual(m4["Right"].horizontal_direction, "Right")
        self.assertEqual(m4["Right"].direction, "Right")

    def test_speed_uses_real_timestamps_not_fixed_fps(self) -> None:
        detector_fast = MovementDetector(smoothing_alpha=1.0, deadzone=0.001)
        detector_slow = MovementDetector(smoothing_alpha=1.0, deadzone=0.001)

        proc_a = LandmarkProcessor()
        proc_b = LandmarkProcessor()

        h_start = [TrackedHand(0, "Left", 0.9, make_mock_landmarks(0.40, 0.50))]
        h_end = [TrackedHand(0, "Left", 0.9, make_mock_landmarks(0.50, 0.50))]

        # Same 0.10 displacement over 0.1s vs 0.5s -> 5x speed difference
        detector_fast.update(proc_a.process(h_start), timestamp=10.0)
        fast = detector_fast.update(proc_a.process(h_end), timestamp=10.1)["Left"]

        detector_slow.update(proc_b.process(h_start), timestamp=10.0)
        slow = detector_slow.update(proc_b.process(h_end), timestamp=10.5)["Left"]

        self.assertAlmostEqual(fast.speed, 1.0, places=4)
        self.assertAlmostEqual(slow.speed, 0.2, places=4)
        self.assertGreater(fast.speed, slow.speed)

    def test_smoothing_reduces_single_frame_spike(self) -> None:
        raw_detector = MovementDetector(smoothing_alpha=1.0, deadzone=0.001)
        smooth_detector = MovementDetector(smoothing_alpha=0.25, deadzone=0.001)

        proc_raw = LandmarkProcessor()
        proc_smooth = LandmarkProcessor()

        start = [TrackedHand(0, "Right", 0.9, make_mock_landmarks(0.50, 0.50))]
        spike = [TrackedHand(0, "Right", 0.9, make_mock_landmarks(0.70, 0.50))]

        raw_detector.update(proc_raw.process(start), timestamp=1.0)
        raw_metrics = raw_detector.update(proc_raw.process(spike), timestamp=1.1)["Right"]

        smooth_detector.update(proc_smooth.process(start), timestamp=1.0)
        smooth_metrics = smooth_detector.update(proc_smooth.process(spike), timestamp=1.1)["Right"]

        self.assertLess(smooth_metrics.center_distance, raw_metrics.center_distance)
        self.assertLess(smooth_metrics.speed, raw_metrics.speed)

    def test_stale_hand_pruning_prevents_reentry_jump(self) -> None:
        detector = MovementDetector(
            smoothing_alpha=1.0,
            deadzone=0.001,
            stale_timeout_s=0.5,
        )
        detector.update(self._process_single("Left", 0.2, 0.2), timestamp=1.0)
        # Hand disappears for 1.0s (> 0.5s) and reappears far away
        reappeared = detector.update(
            self._process_single("Left", 0.8, 0.8),
            timestamp=2.0,
        )["Left"]

        self.assertEqual(reappeared.center_distance, 0.0)
        self.assertEqual(reappeared.speed, 0.0)
        self.assertEqual(reappeared.direction, "Stationary")


if __name__ == "__main__":
    unittest.main()
