"""End-to-end Phase 3 integration tests combining ML classifier & GestureEvents."""

from pathlib import Path
import tempfile
import unittest

from config.settings import BASE_DIR, Settings
from main import GestureDrumPipeline
from src.hand_tracker import TrackedHand
from src.model_trainer import ModelTrainer
from tests.test_landmarks import make_mock_landmarks
from tests.test_training import _build_synthetic_prepared


class TestPhase3Integration(unittest.TestCase):
    """Tests full pipeline with trained ML model and Phase 2 fallback mode."""

    def test_pipeline_with_trained_model_and_fallback_mode(self) -> None:
        prepared = _build_synthetic_prepared()

        with tempfile.TemporaryDirectory() as tmp_dir:
            trainer = ModelTrainer(Path(tmp_dir))
            rf_art = trainer.train_random_forest(prepared, n_estimators=25)

            settings = Settings(
                drum_mapping_path=BASE_DIR / "config" / "drum_mapping.json",
                landmark_smoothing=1.0,
                strike_speed_threshold=0.45,
                strike_acceleration_threshold=0.50,
                strike_cooldown_s=0.20,
                ml_confidence_threshold=0.40,
                ml_smoothing_window=2,
            )

            ml_pipeline = GestureDrumPipeline(
                settings, model_dir=rf_art.model_dir, use_ml=True
            )
            self.assertIsNotNone(ml_pipeline.classifier)
            self.assertIn("random_forest", ml_pipeline.ml_status)

            # Simulate downward strike into Snare (0.50, 0.60)
            seq = [(0.00, 0.35), (0.04, 0.45), (0.08, 0.56), (0.12, 0.65)]
            ml_events = []
            for ts, y in seq:
                hand = TrackedHand(0, "Right", 0.96, make_mock_landmarks(0.50, y))
                _, _, _, _, emitted, _, _ = ml_pipeline.process_tracked_hands(
                    [hand], timestamp=ts
                )
                ml_events.extend(emitted)

            self.assertEqual(len(ml_events), 1)
            self.assertEqual(ml_events[0].model_name, "random_forest")
            self.assertEqual(ml_events[0].hand, "Right")
            self.assertTrue(1 <= ml_events[0].velocity <= 127)

            # Verify fallback mode works cleanly when no model exists
            fallback_settings = Settings(
                drum_mapping_path=BASE_DIR / "config" / "drum_mapping.json",
                production_model_manifest=Path(tmp_dir) / "missing_manifest.json",
                landmark_smoothing=1.0,
                strike_acceleration_threshold=0.50,
            )
            fb_pipeline = GestureDrumPipeline(fallback_settings, use_ml=True)
            self.assertIsNone(fb_pipeline.classifier)
            self.assertIn("Fallback", fb_pipeline.ml_status)

            fb_events = []
            for ts, y in seq:
                hand = TrackedHand(0, "Right", 0.96, make_mock_landmarks(0.50, y))
                _, _, _, _, emitted, _, _ = fb_pipeline.process_tracked_hands(
                    [hand], timestamp=ts
                )
                fb_events.extend(emitted)

            self.assertEqual(len(fb_events), 1)
            self.assertEqual(fb_events[0].model_name, "phase2_rule_based")


if __name__ == "__main__":
    unittest.main()
