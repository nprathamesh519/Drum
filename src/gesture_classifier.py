"""Real-time preloaded gesture classifier for tabular and sequence ML models."""

from collections import deque
from dataclasses import dataclass
import json
import math
from pathlib import Path
import time
from typing import Any, Deque, Dict, Optional

import joblib
import numpy as np

from src.feature_extractor import (
    FEATURE_SCHEMA_VERSION,
    SEQUENCE_FEATURE_NAMES,
    TABULAR_FEATURE_NAMES,
    FeatureExtractor,
)
from src.gesture_detector import GestureKinematics
from src.landmark_processor import EXPECTED_LANDMARK_COUNT, ProcessedHand


class ModelCompatibilityError(RuntimeError):
    """Raised when a saved model bundle is missing artifacts or mismatches schema."""


@dataclass(frozen=True)
class ClassificationResult:
    """Single-hand ML prediction output for the current frame."""

    hand_id: str
    label: str
    confidence: float
    probabilities: Dict[str, float]
    model_name: str
    inference_time_ms: float
    meets_threshold: bool


class GestureClassifier:
    """Loads a trained model once and performs real-time gesture inference."""

    def __init__(
        self,
        model_dir: Path,
        confidence_threshold: float = 0.60,
    ) -> None:
        if not 0.0 <= confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be in [0.0, 1.0].")

        self.model_dir = Path(model_dir)
        self.confidence_threshold = confidence_threshold

        self._validate_and_load_bundle()
        self.feature_extractor = FeatureExtractor(
            sequence_window_size=self.sequence_window_size,
            sequence_stride=1,
        )
        self._frame_buffers: Dict[str, Deque[Dict[str, Any]]] = {}

    @classmethod
    def from_manifest(
        cls,
        manifest_path: Path,
        confidence_threshold: float = 0.60,
    ) -> "GestureClassifier":
        """Load the production model referenced by production_model.json."""
        manifest = Path(manifest_path)
        if not manifest.exists():
            raise FileNotFoundError(
                f"Production model manifest not found: '{manifest}'"
            )
        data = json.loads(manifest.read_text(encoding="utf-8"))
        model_dir = Path(data["model_dir"])
        if not model_dir.is_absolute():
            model_dir = manifest.parent / model_dir
        return cls(model_dir=model_dir, confidence_threshold=confidence_threshold)

    def _validate_and_load_bundle(self) -> None:
        if not self.model_dir.exists():
            raise ModelCompatibilityError(
                f"Model directory does not exist: '{self.model_dir}'"
            )

        required_files = (
            "metadata.json",
            "feature_config.json",
            "scaler.joblib",
            "label_encoder.joblib",
        )
        for fname in required_files:
            if not (self.model_dir / fname).exists():
                raise ModelCompatibilityError(
                    f"Missing required model artifact '{fname}' in '{self.model_dir}'."
                )

        feature_cfg = json.loads(
            (self.model_dir / "feature_config.json").read_text(encoding="utf-8")
        )
        schema_ver = feature_cfg.get("feature_schema_version")
        if schema_ver != FEATURE_SCHEMA_VERSION:
            raise ModelCompatibilityError(
                f"Incompatible feature schema version '{schema_ver}'; "
                f"expected '{FEATURE_SCHEMA_VERSION}'."
            )
        if tuple(feature_cfg.get("feature_names", [])) != TABULAR_FEATURE_NAMES:
            raise ModelCompatibilityError(
                "Saved tabular feature order does not match current FeatureExtractor."
            )
        if (
            tuple(feature_cfg.get("sequence_feature_names", []))
            != SEQUENCE_FEATURE_NAMES
        ):
            raise ModelCompatibilityError(
                "Saved sequence feature order does not match current FeatureExtractor."
            )

        metadata = json.loads(
            (self.model_dir / "metadata.json").read_text(encoding="utf-8")
        )
        self.model_name = str(metadata["model_name"])
        self.model_type = str(metadata["model_type"])
        self.model_version = str(metadata.get("model_version", "1.0.0"))
        self.sequence_window_size = int(feature_cfg["sequence_window_size"])

        self.scaler = joblib.load(self.model_dir / "scaler.joblib")
        self.label_encoder = joblib.load(self.model_dir / "label_encoder.joblib")
        self.classes = list(self.label_encoder.classes_)

        if self.model_type == "tabular":
            model_file = self.model_dir / "model.joblib"
            if not model_file.exists():
                raise ModelCompatibilityError(
                    f"Missing tabular model file '{model_file}'."
                )
            self._model = joblib.load(model_file)
            # Avoid per-frame joblib worker thread overhead on single-sample inference.
            if hasattr(self._model, "n_jobs"):
                self._model.n_jobs = 1
        elif self.model_type == "sequence":
            model_file = self.model_dir / "model.keras"
            if not model_file.exists():
                raise ModelCompatibilityError(
                    f"Missing Keras sequence model file '{model_file}'."
                )
            import tensorflow as tf
            self._model = tf.keras.models.load_model(model_file)
        else:
            raise ModelCompatibilityError(
                f"Unsupported model_type '{self.model_type}' in metadata."
            )

    @staticmethod
    def _hand_to_frame_record(
        hand: ProcessedHand,
        kin: GestureKinematics,
    ) -> Optional[Dict[str, Any]]:
        if hand is None or kin is None:
            return None
        if len(hand.landmarks) != EXPECTED_LANDMARK_COUNT:
            return None
        for pt in hand.landmarks:
            if len(pt) != 3 or not all(math.isfinite(float(v)) for v in pt):
                return None

        return {
            "timestamp": float(kin.timestamp),
            "hand": hand.handedness,
            "landmarks": [list(pt) for pt in hand.landmarks],
            "vx": float(kin.vx),
            "vy": float(kin.vy),
            "ax": float(kin.ax),
            "ay": float(kin.ay),
        }

    def _buffer_frame(
        self,
        hand: ProcessedHand,
        kin: GestureKinematics,
    ) -> Optional[Deque[Dict[str, Any]]]:
        """Validate and append one frame record to the per-hand sliding window."""
        record = self._hand_to_frame_record(hand, kin)
        if record is None:
            return None
        buf = self._frame_buffers.get(hand.hand_id)
        if buf is None:
            buf = deque(maxlen=self.sequence_window_size)
            self._frame_buffers[hand.hand_id] = buf
        buf.append(record)
        return buf

    def observe(
        self,
        hand: ProcessedHand,
        kin: GestureKinematics,
    ) -> bool:
        """Buffer a frame without running model inference (used when hand is idle)."""
        return self._buffer_frame(hand, kin) is not None

    def predict(
        self,
        hand: ProcessedHand,
        kin: GestureKinematics,
    ) -> Optional[ClassificationResult]:
        """Update per-hand window buffer and classify the current gesture."""
        buf = self._buffer_frame(hand, kin)
        if buf is None or len(buf) < 2:
            return None

        t0 = time.perf_counter()
        seq_matrix = self.feature_extractor.extract_sequence_matrix(list(buf))
        if seq_matrix.shape[0] < 2:
            return None

        if self.model_type == "tabular":
            tab_vec = self.feature_extractor.summarize_sequence_window(seq_matrix)
            tab_vec = np.nan_to_num(tab_vec, nan=0.0, posinf=0.0, neginf=0.0)
            scaled = self.scaler.transform(tab_vec.reshape(1, -1))
            if hasattr(self._model, "predict_proba"):
                probs = self._model.predict_proba(scaled)[0]
            else:
                pred_idx = int(self._model.predict(scaled)[0])
                probs = np.zeros((len(self.classes),), dtype=np.float32)
                probs[pred_idx] = 1.0
        else:
            padded = self.feature_extractor.pad_or_truncate(
                seq_matrix, self.sequence_window_size
            )
            padded = np.nan_to_num(padded, nan=0.0, posinf=0.0, neginf=0.0)
            scaled_flat = self.scaler.transform(padded)
            scaled_seq = scaled_flat.reshape(
                1, self.sequence_window_size, -1
            ).astype(np.float32)
            probs = self._model.predict(scaled_seq, verbose=0)[0]

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        best_idx = int(np.argmax(probs))
        best_label = str(self.classes[best_idx])
        best_conf = float(probs[best_idx])
        prob_map = {
            str(cls_name): round(float(probs[i]), 4)
            for i, cls_name in enumerate(self.classes)
        }

        return ClassificationResult(
            hand_id=hand.hand_id,
            label=best_label,
            confidence=best_conf,
            probabilities=prob_map,
            model_name=self.model_name,
            inference_time_ms=round(elapsed_ms, 4),
            meets_threshold=(best_conf >= self.confidence_threshold),
        )

    def reset(self, hand_id: Optional[str] = None) -> None:
        """Clear frame buffers for one or all hands."""
        if hand_id is None:
            self._frame_buffers.clear()
        else:
            self._frame_buffers.pop(hand_id, None)
