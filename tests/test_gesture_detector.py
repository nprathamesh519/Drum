"""Unit tests for GestureDetector kinematics, timestamps, and missing landmarks."""

import unittest

from src.gesture_detector import GestureDetector
from src.hand_tracker import TrackedHand
from src.landmark_processor import LandmarkProcessor, ProcessedHand
from tests.test_landmarks import make_mock_landmarks


class TestGestureDetector(unittest.TestCase):
    """Tests upward/downward/stationary/fast/slow hand movement kinematics."""

    def setUp(self) -> None:
        self.processor = LandmarkProcessor(deadzone=0.003)

    def _make_processed(self, x: float, y: float, hand: str = "Right"):
        tracked = TrackedHand(
            hand_index=0,
            handedness=hand,
            confidence=0.95,
            landmarks=make_mock_landmarks(base_x=x, base_y=y),
        )
        return self.processor.process([tracked])

    def test_stationary_upward_and_downward_movement(self) -> None:
        detector = GestureDetector(
            smoothing_alpha=1.0,
            deadzone=0.003,
            moving_speed_threshold=0.05,
        )

        # Frame 0: initial
        k0 = detector.update(self._make_processed(0.50, 0.50), timestamp=1.0)["Right"]
        self.assertEqual(k0.direction, "Stationary")
        self.assertEqual(k0.speed, 0.0)

        # Frame 1: tiny noise within deadzone -> Stationary
        k1 = detector.update(self._make_processed(0.501, 0.501), timestamp=1.05)["Right"]
        self.assertEqual(k1.direction, "Stationary")
        self.assertEqual(k1.movement_duration_s, 0.0)

        # Frame 2: downward movement (y increases)
        k2 = detector.update(self._make_processed(0.501, 0.58), timestamp=1.10)["Right"]
        self.assertGreater(k2.vy, 0.0)
        self.assertEqual(k2.direction, "Down")
        self.assertGreater(k2.movement_duration_s, 0.0)

        # Frame 3: upward movement (y decreases)
        k3 = detector.update(self._make_processed(0.501, 0.45), timestamp=1.15)["Right"]
        self.assertLess(k3.vy, 0.0)
        self.assertEqual(k3.direction, "Up")

    def test_fast_vs_slow_movement_and_acceleration(self) -> None:
        fast_det = GestureDetector(smoothing_alpha=1.0, deadzone=0.001)
        slow_det = GestureDetector(smoothing_alpha=1.0, deadzone=0.001)

        proc_fast = LandmarkProcessor(deadzone=0.001)
        proc_slow = LandmarkProcessor(deadzone=0.001)

        h0 = [TrackedHand(0, "Right", 0.9, make_mock_landmarks(0.5, 0.2))]
        h1 = [TrackedHand(0, "Right", 0.9, make_mock_landmarks(0.5, 0.4))]
        h2 = [TrackedHand(0, "Right", 0.9, make_mock_landmarks(0.5, 0.7))]

        fast_det.update(proc_fast.process(h0), timestamp=0.0)
        fast_det.update(proc_fast.process(h1), timestamp=0.1)
        k_fast = fast_det.update(proc_fast.process(h2), timestamp=0.2)["Right"]

        slow_det.update(proc_slow.process(h0), timestamp=0.0)
        slow_det.update(proc_slow.process(h1), timestamp=0.5)
        k_slow = slow_det.update(proc_slow.process(h2), timestamp=1.0)["Right"]

        self.assertGreater(k_fast.speed, k_slow.speed)
        self.assertGreater(k_fast.ay, 0.0)
        self.assertGreater(k_fast.peak_downward_accel, k_slow.peak_downward_accel)
        self.assertAlmostEqual(k_fast.movement_duration_s, 0.2, places=5)
        self.assertAlmostEqual(k_slow.movement_duration_s, 1.0, places=5)

    def test_handles_missing_or_incomplete_landmarks_safely(self) -> None:
        detector = GestureDetector()
        invalid_hand = ProcessedHand(
            hand_id="Right",
            handedness="Right",
            confidence=0.9,
            landmarks=[(0.5, 0.5, 0.0)] * 5,  # incomplete (< 21)
            wrist=(0.5, 0.5, 0.0),
            thumb_tip=(0.5, 0.5, 0.0),
            index_tip=(0.5, 0.5, 0.0),
            middle_tip=(0.5, 0.5, 0.0),
            ring_tip=(0.5, 0.5, 0.0),
            pinky_tip=(0.5, 0.5, 0.0),
            hand_center=(0.5, 0.5, 0.0),
            delta_position=(0.0, 0.0),
            step_distance=0.0,
            direction="Stationary",
        )
        result = detector.update([invalid_hand], timestamp=1.0)
        self.assertEqual(result, {})

    def test_one_euro_adaptive_smoothing_and_teleport_guard(self) -> None:
        detector = GestureDetector(smoothing_alpha=0.55, deadzone=0.002)
        proc = LandmarkProcessor(deadzone=0.002)

        # Anchor hand
        detector.update(proc.process([TrackedHand(0, "Right", 0.95, make_mock_landmarks(0.50, 0.40))]), timestamp=0.00)
        # Small micro-jitter should be heavily damped by low cutoff
        k_jitter = detector.update(
            proc.process([TrackedHand(0, "Right", 0.95, make_mock_landmarks(0.504, 0.403))]),
            timestamp=0.033,
        )["Right"]
        self.assertLess(k_jitter.step_distance, 0.005)

        # Rapid downward strike responds quickly without heavy lag
        detector.update(
            proc.process([TrackedHand(0, "Right", 0.95, make_mock_landmarks(0.504, 0.52))]),
            timestamp=0.066,
        )
        k_fast = detector.update(
            proc.process([TrackedHand(0, "Right", 0.95, make_mock_landmarks(0.504, 0.68))]),
            timestamp=0.099,
        )["Right"]
        self.assertGreater(k_fast.vy, 1.5)

        # Single-frame impossible >0.45 teleport jump resets velocity instead of phantom strike
        k_jump = detector.update(
            proc.process([TrackedHand(0, "Right", 0.95, make_mock_landmarks(0.05, 0.15))]),
            timestamp=0.132,
        )["Right"]
        self.assertEqual(k_jump.speed, 0.0)


if __name__ == "__main__":
    unittest.main()
