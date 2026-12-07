"""Unit tests for GestureClassifier and PredictionManager."""

import json
from pathlib import Path
import tempfile
import unittest

from config.settings import BASE_DIR
from src.drum_zone_mapper import DrumZoneMapper
from src.gesture_classifier import (
    ClassificationResult,
    GestureClassifier,
    ModelCompatibilityError,
)
from src.gesture_detector import GestureDetector
from src.hand_tracker import TrackedHand
from src.landmark_processor import LandmarkProcessor, ProcessedHand
from src.model_trainer import ModelTrainer
from src.prediction_manager import PredictionManager
from src.strike_detector import StrikeDecision, StrikeState
from tests.test_landmarks import make_mock_landmarks
from tests.test_training import _build_synthetic_prepared


class TestPredictionAndClassifier(unittest.TestCase):
    """Tests live classifier loading, confidence filtering, smoothing, and safety."""

    def test_classifier_loads_model_and_rejects_incompatible_schema(self) -> None:
        prepared = _build_synthetic_prepared()
        with tempfile.TemporaryDirectory() as tmp_dir:
            trainer = ModelTrainer(Path(tmp_dir))
            rf_art = trainer.train_random_forest(prepared, n_estimators=20)

            clf = GestureClassifier(rf_art.model_dir, confidence_threshold=0.50)
            processor = LandmarkProcessor()
            gesture = GestureDetector(smoothing_alpha=1.0)

            res = None
            for i in range(6):
                hand = TrackedHand(0, "Right", 0.95, make_mock_landmarks(0.50, 0.40 + i * 0.04))
                proc = processor.process([hand])
                kin = gesture.update(proc, timestamp=i * 0.04)
                res = clf.predict(proc[0], kin["Right"])

            self.assertIsNotNone(res)
            self.assertIn(res.label, prepared.label_encoder.classes_)
            self.assertTrue(0.0 <= res.confidence <= 1.0)

            # Corrupt feature_config.json -> must raise ModelCompatibilityError
            cfg_path = rf_art.model_dir / "feature_config.json"
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            cfg["feature_names"] = ["wrong_feature"]
            cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

            with self.assertRaises(ModelCompatibilityError):
                GestureClassifier(rf_art.model_dir)

    def test_classifier_handles_invalid_or_missing_landmarks_gracefully(self) -> None:
        prepared = _build_synthetic_prepared()
        with tempfile.TemporaryDirectory() as tmp_dir:
            rf_art = ModelTrainer(Path(tmp_dir)).train_random_forest(prepared, n_estimators=15)
            clf = GestureClassifier(rf_art.model_dir)

            bad_hand = ProcessedHand(
                hand_id="Right",
                handedness="Right",
                confidence=0.9,
                landmarks=[(0.5, 0.5, 0.0)] * 4,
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
            self.assertIsNone(clf.predict(bad_hand, None))  # type: ignore[arg-type]

    def test_prediction_manager_filters_confidence_smooths_and_deduplicates(self) -> None:
        mapper = DrumZoneMapper.from_json(BASE_DIR / "config" / "drum_mapping.json")
        snare = mapper.get_zone_by_id("snare")
        pm = PredictionManager(
            zone_mapper=mapper,
            smoothing_window=3,
            confidence_threshold=0.60,
        )

        strike = StrikeDecision(
            hand_id="Right",
            handedness="Right",
            state=StrikeState.STRIKE_DETECTED,
            strike_detected=True,
            zone=snare,
            speed=1.3,
            acceleration=1.1,
            confidence=0.95,
            timestamp=10.0,
        )

        # Low confidence -> suppressed
        low_cls = ClassificationResult(
            hand_id="Right",
            label="snare",
            confidence=0.35,
            probabilities={"snare": 0.35, "no_strike": 0.65},
            model_name="random_forest",
            inference_time_ms=0.5,
            meets_threshold=False,
        )
        res_low = pm.resolve("Right", strike, low_cls, ml_model_loaded=True)
        self.assertFalse(res_low.emit_event)

        # High confidence snare after smoothing -> emits once
        pm.reset("Right")
        good_cls = ClassificationResult(
            hand_id="Right",
            label="snare",
            confidence=0.92,
            probabilities={"snare": 0.92, "no_strike": 0.08},
            model_name="random_forest",
            inference_time_ms=0.5,
            meets_threshold=True,
        )
        res_ok = pm.resolve("Right", strike, good_cls, ml_model_loaded=True)
        self.assertTrue(res_ok.emit_event)
        self.assertEqual(res_ok.target_zone.id, "snare")

        # Same timestamp repeated -> duplicate suppressed
        res_dup = pm.resolve("Right", strike, good_cls, ml_model_loaded=True)
        self.assertFalse(res_dup.emit_event)
        self.assertEqual(res_dup.suppression_reason, "duplicate_strike_suppressed")

    def test_prediction_manager_allows_kick_zone_when_absent_from_ml_classes(self) -> None:
        mapper = DrumZoneMapper.from_json(BASE_DIR / "config" / "drum_mapping.json")
        kick = mapper.get_zone_by_id("kick")
        pm = PredictionManager(zone_mapper=mapper, smoothing_window=2, confidence_threshold=0.60)
        strike = StrikeDecision(
            hand_id="Right",
            handedness="Right",
            state=StrikeState.STRIKE_DETECTED,
            strike_detected=True,
            zone=kick,
            speed=1.1,
            acceleration=0.9,
            confidence=0.90,
            timestamp=25.0,
        )
        cls_res = ClassificationResult(
            hand_id="Right",
            label="snare",
            confidence=0.70,
            probabilities={"snare": 0.70, "no_strike": 0.30},
            model_name="random_forest",
            inference_time_ms=2.0,
            meets_threshold=True,
        )
        res = pm.resolve("Right", strike, cls_res, ml_model_loaded=True)
        self.assertTrue(res.emit_event)
        self.assertEqual(res.target_zone.id, "kick")
        self.assertEqual(res.model_name, "random_forest+zone")

    def test_prediction_manager_honors_struck_pad_on_split_confidence(self) -> None:
        mapper = DrumZoneMapper.from_json(BASE_DIR / "config" / "drum_mapping.json")
        crash = mapper.get_zone_by_id("crash_cymbal")
        pm = PredictionManager(zone_mapper=mapper, smoothing_window=2, confidence_threshold=0.60)
        strike = StrikeDecision(
            hand_id="Left",
            handedness="Left",
            state=StrikeState.STRIKE_DETECTED,
            strike_detected=True,
            zone=crash,
            speed=0.65,
            acceleration=0.80,
            confidence=0.92,
            timestamp=30.0,
        )
        split_cls = ClassificationResult(
            hand_id="Left",
            label="crash",
            confidence=0.52,
            probabilities={"crash": 0.52, "high_tom": 0.45, "no_strike": 0.03},
            model_name="random_forest",
            inference_time_ms=2.0,
            meets_threshold=False,
        )
        res = pm.resolve("Left", strike, split_cls, ml_model_loaded=True)
        self.assertTrue(res.emit_event)
        self.assertEqual(res.target_zone.id, "crash_cymbal")

    def test_prediction_manager_does_not_drop_physical_strike_on_low_conf_no_strike_tie(self) -> None:
        mapper = DrumZoneMapper.from_json(BASE_DIR / "config" / "drum_mapping.json")
        snare = mapper.get_zone_by_id("snare")
        pm = PredictionManager(zone_mapper=mapper, smoothing_window=2, confidence_threshold=0.60)
        strike = StrikeDecision(
            hand_id="Right",
            handedness="Right",
            state=StrikeState.STRIKE_DETECTED,
            strike_detected=True,
            zone=snare,
            speed=0.75,
            acceleration=0.80,
            confidence=0.95,
            timestamp=35.0,
        )
        uncertain_tie = ClassificationResult(
            hand_id="Right",
            label="no_strike",
            confidence=0.28,
            probabilities={"no_strike": 0.28, "snare": 0.26, "high_tom": 0.24, "hihat": 0.22},
            model_name="random_forest",
            inference_time_ms=1.5,
            meets_threshold=False,
        )
        res = pm.resolve("Right", strike, uncertain_tie, ml_model_loaded=True)
        self.assertTrue(res.emit_event)
        self.assertEqual(res.target_zone.id, "snare")


if __name__ == "__main__":
    unittest.main()
