"""Unit tests for MIDI velocity estimation and clamping."""

import unittest

from src.velocity_estimator import VelocityEstimator


class TestVelocityEstimator(unittest.TestCase):
    """Tests slow/fast speed mapping, clamping, smoothing, and validation."""

    def test_slow_vs_fast_velocity_and_clamping(self) -> None:
        estimator = VelocityEstimator(
            velocity_min=1,
            velocity_max=127,
            min_speed=0.35,
            max_speed=2.40,
            smoothing_alpha=1.0,
        )

        very_slow = estimator.estimate(0.10)
        moderate = estimator.estimate(1.375)
        very_fast = estimator.estimate(10.0)

        self.assertEqual(very_slow, 1)
        self.assertEqual(very_fast, 127)
        self.assertGreater(moderate, very_slow)
        self.assertLess(moderate, very_fast)
        self.assertTrue(1 <= moderate <= 127)

    def test_smoothing_dampens_extreme_velocity_jump(self) -> None:
        estimator = VelocityEstimator(
            min_speed=0.35,
            max_speed=2.40,
            smoothing_alpha=0.25,
        )

        v1 = estimator.estimate(0.50, hand_id="Right")
        v2 = estimator.estimate(2.40, hand_id="Right")
        self.assertGreater(v2, v1)
        self.assertLess(v2, 127)  # Smoothed rather than jumping straight to 127

    def test_rejects_invalid_bounds(self) -> None:
        with self.assertRaises(ValueError):
            VelocityEstimator(velocity_min=0, velocity_max=127)
        with self.assertRaises(ValueError):
            VelocityEstimator(min_speed=2.0, max_speed=1.0)


if __name__ == "__main__":
    unittest.main()
