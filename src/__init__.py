"""Core modules for GestureDrum Vision (Phase 1, 2, 3 & 4).

Heavy ML packages (scikit-learn, pandas, seaborn, tensorflow) are loaded lazily
via __getattr__ so Phase 1, 2, and 4 modules remain fast and lightweight to import.
"""

from importlib import import_module

from src.camera import CameraDisconnectedError, CameraError, CameraManager
from src.drum_zone_mapper import DrumZone, DrumZoneMapper
from src.event_logger import EventLogger
from src.event_manager import EventManager, GestureEvent
from src.gesture_detector import GestureDetector, GestureKinematics
from src.hand_tracker import (
    HAND_CONNECTIONS,
    LANDMARK_NAMES,
    HandTracker,
    HandTrackerError,
    ModelAssetError,
    TrackedHand,
)
from src.landmark_processor import (
    LandmarkProcessor,
    ProcessedHand,
    normalized_to_pixel,
)
from src.movement_detector import MovementDetector, MovementMetrics
from src.osc_sender import OscEventSender, OscTransmissionStats, encode_osc_message
from src.strike_detector import StrikeDecision, StrikeDetector, StrikeState
from src.velocity_estimator import VelocityEstimator
from src.visualizer import Visualizer

_LAZY_EXPORTS = {
    "ClassificationResult": "src.gesture_classifier",
    "DataPreprocessor": "src.data_preprocessor",
    "DatasetCollector": "src.dataset_collector",
    "DatasetManager": "src.dataset_manager",
    "DatasetReport": "src.dataset_manager",
    "FEATURE_SCHEMA_VERSION": "src.feature_extractor",
    "FeatureExtractor": "src.feature_extractor",
    "GestureClassifier": "src.gesture_classifier",
    "ManagedPrediction": "src.prediction_manager",
    "ModelCompatibilityError": "src.gesture_classifier",
    "ModelEvaluationResult": "src.model_evaluator",
    "ModelEvaluator": "src.model_evaluator",
    "ModelTrainer": "src.model_trainer",
    "PredictionManager": "src.prediction_manager",
    "PreparedDataset": "src.data_preprocessor",
    "RecordingMetadata": "src.dataset_collector",
    "SEQUENCE_FEATURE_NAMES": "src.feature_extractor",
    "TABULAR_FEATURE_NAMES": "src.feature_extractor",
    "TrainedModelArtifact": "src.model_trainer",
}


def __getattr__(name: str):
    module_name = _LAZY_EXPORTS.get(name)
    if module_name is not None:
        module = import_module(module_name)
        return getattr(module, name)
    raise AttributeError(f"module 'src' has no attribute {name!r}")


__all__ = [
    "CameraDisconnectedError",
    "CameraError",
    "CameraManager",
    "DrumZone",
    "DrumZoneMapper",
    "EventLogger",
    "EventManager",
    "GestureDetector",
    "GestureEvent",
    "GestureKinematics",
    "HAND_CONNECTIONS",
    "HandTracker",
    "HandTrackerError",
    "LANDMARK_NAMES",
    "LandmarkProcessor",
    "ModelAssetError",
    "MovementDetector",
    "MovementMetrics",
    "OscEventSender",
    "OscTransmissionStats",
    "ProcessedHand",
    "StrikeDecision",
    "StrikeDetector",
    "StrikeState",
    "TrackedHand",
    "VelocityEstimator",
    "Visualizer",
    "encode_osc_message",
    "normalized_to_pixel",
    *_LAZY_EXPORTS.keys(),
]
