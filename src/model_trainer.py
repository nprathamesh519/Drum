"""Model training pipelines for Random Forest, SVM, LSTM, and GRU."""

from dataclasses import asdict, dataclass
from datetime import datetime
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from src.data_preprocessor import PreparedDataset
from src.feature_extractor import FEATURE_SCHEMA_VERSION

SUPPORTED_MODELS = ("random_forest", "svm", "lstm", "gru")
MODEL_VERSION = "1.0.0"


@dataclass(frozen=True)
class TrainedModelArtifact:
    """Metadata and paths describing a trained model saved in ml/models/."""

    model_name: str
    model_type: str
    model_dir: Path
    model_file: Path
    classes: List[str]
    val_accuracy: float
    feature_importances: Optional[Dict[str, float]] = None
    history: Optional[Dict[str, List[float]]] = None

    def to_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        payload["model_dir"] = str(self.model_dir)
        payload["model_file"] = str(self.model_file)
        return payload


class ModelTrainer:
    """Trains, validates, and packages gesture classification models."""

    def __init__(self, models_dir: Path) -> None:
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)

    def _save_shared_bundle(
        self,
        model_dir: Path,
        model_name: str,
        model_type: str,
        prepared: PreparedDataset,
        hyperparameters: Dict[str, Any],
        val_accuracy: float,
        feature_importances: Optional[Dict[str, float]] = None,
        history: Optional[Dict[str, List[float]]] = None,
    ) -> None:
        model_dir.mkdir(parents=True, exist_ok=True)
        scaler = (
            prepared.tabular_scaler
            if model_type == "tabular"
            else prepared.sequence_scaler
        )
        joblib.dump(scaler, model_dir / "scaler.joblib")
        joblib.dump(prepared.label_encoder, model_dir / "label_encoder.joblib")

        feature_config = {
            "feature_schema_version": FEATURE_SCHEMA_VERSION,
            "model_type": model_type,
            "feature_names": list(prepared.feature_names),
            "sequence_feature_names": list(prepared.sequence_feature_names),
            "sequence_window_size": prepared.sequence_window_size,
        }
        (model_dir / "feature_config.json").write_text(
            json.dumps(feature_config, indent=2),
            encoding="utf-8",
        )

        metadata = {
            "model_name": model_name,
            "model_type": model_type,
            "model_version": MODEL_VERSION,
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "classes": list(prepared.label_encoder.classes_),
            "num_train_samples": int(len(prepared.y_train)),
            "num_val_samples": int(len(prepared.y_val)),
            "num_test_samples": int(len(prepared.y_test)),
            "val_accuracy": round(float(val_accuracy), 6),
            "hyperparameters": hyperparameters,
            "split_sessions": prepared.split_sessions,
            "feature_importances": feature_importances,
        }
        (model_dir / "metadata.json").write_text(
            json.dumps(metadata, indent=2),
            encoding="utf-8",
        )

        if history is not None:
            serializable_history = {
                k: [float(v) for v in vals] for k, vals in history.items()
            }
            (model_dir / "training_history.json").write_text(
                json.dumps(serializable_history, indent=2),
                encoding="utf-8",
            )

    def train_random_forest(
        self,
        prepared: PreparedDataset,
        n_estimators: int = 80,
        max_depth: Optional[int] = None,
        random_state: int = 42,
    ) -> TrainedModelArtifact:
        """Train and save a Random Forest classifier on tabular features."""
        clf = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
        )
        clf.fit(prepared.X_train_tab, prepared.y_train)

        val_acc = (
            float(clf.score(prepared.X_val_tab, prepared.y_val))
            if len(prepared.y_val) > 0
            else 0.0
        )
        importances = {
            name: round(float(score), 6)
            for name, score in sorted(
                zip(prepared.feature_names, clf.feature_importances_),
                key=lambda pair: pair[1],
                reverse=True,
            )
        }

        model_dir = self.models_dir / "random_forest"
        model_dir.mkdir(parents=True, exist_ok=True)
        model_file = model_dir / "model.joblib"
        joblib.dump(clf, model_file)

        self._save_shared_bundle(
            model_dir=model_dir,
            model_name="random_forest",
            model_type="tabular",
            prepared=prepared,
            hyperparameters={
                "n_estimators": n_estimators,
                "max_depth": max_depth,
                "class_weight": "balanced",
                "random_state": random_state,
            },
            val_accuracy=val_acc,
            feature_importances=importances,
        )

        return TrainedModelArtifact(
            model_name="random_forest",
            model_type="tabular",
            model_dir=model_dir,
            model_file=model_file,
            classes=list(prepared.label_encoder.classes_),
            val_accuracy=val_acc,
            feature_importances=importances,
        )

    def train_svm(
        self,
        prepared: PreparedDataset,
        c_value: float = 2.0,
        kernel: str = "rbf",
        random_state: int = 42,
    ) -> TrainedModelArtifact:
        """Train and save a calibrated RBF/linear Support Vector Machine classifier."""
        base_svc = SVC(
            C=c_value,
            kernel=kernel,
            class_weight="balanced",
            random_state=random_state,
        )
        _, counts = np.unique(prepared.y_train, return_counts=True)
        min_count = int(counts.min()) if len(counts) > 0 else 0
        if min_count >= 2:
            clf = CalibratedClassifierCV(
                estimator=base_svc,
                cv=min(3, min_count),
                ensemble=False,
            )
        else:
            clf = base_svc
        clf.fit(prepared.X_train_tab, prepared.y_train)

        val_acc = (
            float(clf.score(prepared.X_val_tab, prepared.y_val))
            if len(prepared.y_val) > 0
            else 0.0
        )

        model_dir = self.models_dir / "svm"
        model_dir.mkdir(parents=True, exist_ok=True)
        model_file = model_dir / "model.joblib"
        joblib.dump(clf, model_file)

        self._save_shared_bundle(
            model_dir=model_dir,
            model_name="svm",
            model_type="tabular",
            prepared=prepared,
            hyperparameters={
                "C": c_value,
                "kernel": kernel,
                "probability": True,
                "class_weight": "balanced",
                "random_state": random_state,
            },
            val_accuracy=val_acc,
        )

        return TrainedModelArtifact(
            model_name="svm",
            model_type="tabular",
            model_dir=model_dir,
            model_file=model_file,
            classes=list(prepared.label_encoder.classes_),
            val_accuracy=val_acc,
        )

    def _train_sequence_rnn(
        self,
        model_name: str,
        prepared: PreparedDataset,
        epochs: int = 35,
        batch_size: int = 16,
        units: int = 64,
        dropout: float = 0.25,
        patience: int = 6,
    ) -> TrainedModelArtifact:
        """Train and save a TensorFlow/Keras LSTM or GRU sequence classifier."""
        try:
            import tensorflow as tf
        except ImportError as exc:
            raise ImportError(
                f"TensorFlow is required to train '{model_name}'. "
                "Install it with: pip install tensorflow"
            ) from exc

        tf.keras.utils.set_random_seed(42)
        num_classes = len(prepared.label_encoder.classes_)
        seq_shape = (
            prepared.X_train_seq.shape[1],
            prepared.X_train_seq.shape[2],
        )

        RecurrentLayer = (
            tf.keras.layers.LSTM if model_name == "lstm" else tf.keras.layers.GRU
        )

        model = tf.keras.Sequential(
            [
                tf.keras.layers.Input(shape=seq_shape),
                RecurrentLayer(units, return_sequences=True),
                tf.keras.layers.Dropout(dropout),
                RecurrentLayer(max(16, units // 2), return_sequences=False),
                tf.keras.layers.Dropout(dropout),
                tf.keras.layers.Dense(32, activation="relu"),
                tf.keras.layers.Dense(num_classes, activation="softmax"),
            ]
        )
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )

        model_dir = self.models_dir / model_name
        model_dir.mkdir(parents=True, exist_ok=True)
        model_file = model_dir / "model.keras"

        has_val = len(prepared.y_val) > 0
        monitor_metric = "val_loss" if has_val else "loss"
        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor=monitor_metric,
                patience=patience,
                restore_best_weights=True,
            ),
            tf.keras.callbacks.ModelCheckpoint(
                filepath=str(model_file),
                monitor=monitor_metric,
                save_best_only=True,
            ),
        ]

        fit_kwargs: Dict[str, Any] = {
            "x": prepared.X_train_seq,
            "y": prepared.y_train,
            "epochs": epochs,
            "batch_size": batch_size,
            "callbacks": callbacks,
            "verbose": 0,
        }
        if has_val:
            fit_kwargs["validation_data"] = (prepared.X_val_seq, prepared.y_val)

        history_obj = model.fit(**fit_kwargs)
        if not model_file.exists():
            model.save(model_file)

        val_acc = 0.0
        if has_val:
            _, val_acc = model.evaluate(
                prepared.X_val_seq, prepared.y_val, verbose=0
            )

        self._save_shared_bundle(
            model_dir=model_dir,
            model_name=model_name,
            model_type="sequence",
            prepared=prepared,
            hyperparameters={
                "epochs": epochs,
                "batch_size": batch_size,
                "units": units,
                "dropout": dropout,
                "patience": patience,
            },
            val_accuracy=float(val_acc),
            history=history_obj.history,
        )

        return TrainedModelArtifact(
            model_name=model_name,
            model_type="sequence",
            model_dir=model_dir,
            model_file=model_file,
            classes=list(prepared.label_encoder.classes_),
            val_accuracy=float(val_acc),
            history=history_obj.history,
        )

    def train_lstm(
        self,
        prepared: PreparedDataset,
        epochs: int = 35,
        batch_size: int = 16,
        units: int = 64,
    ) -> TrainedModelArtifact:
        """Train and save a TensorFlow/Keras LSTM sequence model."""
        return self._train_sequence_rnn(
            model_name="lstm",
            prepared=prepared,
            epochs=epochs,
            batch_size=batch_size,
            units=units,
        )

    def train_gru(
        self,
        prepared: PreparedDataset,
        epochs: int = 35,
        batch_size: int = 16,
        units: int = 64,
    ) -> TrainedModelArtifact:
        """Train and save a TensorFlow/Keras GRU sequence model."""
        return self._train_sequence_rnn(
            model_name="gru",
            prepared=prepared,
            epochs=epochs,
            batch_size=batch_size,
            units=units,
        )

    def train(
        self,
        model_name: str,
        prepared: PreparedDataset,
        **kwargs: Any,
    ) -> TrainedModelArtifact:
        """Dispatch training by model name."""
        name = model_name.strip().lower()
        if name == "random_forest":
            return self.train_random_forest(prepared, **kwargs)
        if name == "svm":
            return self.train_svm(prepared, **kwargs)
        if name == "lstm":
            return self.train_lstm(prepared, **kwargs)
        if name == "gru":
            return self.train_gru(prepared, **kwargs)
        raise ValueError(
            f"Unsupported model '{model_name}'. Choose from {SUPPORTED_MODELS}."
        )

    def write_production_manifest(
        self,
        model_name: str,
        selection_reason: str,
        evaluation_metrics: Optional[Dict[str, Any]] = None,
    ) -> Path:
        """Save the selected production model reference to production_model.json."""
        model_dir = self.models_dir / model_name
        if not model_dir.exists():
            raise FileNotFoundError(
                f"Cannot select '{model_name}': directory '{model_dir}' does not exist."
            )
        manifest = {
            "selected_model": model_name,
            "model_dir": str(model_dir),
            "selected_at": datetime.now().isoformat(timespec="seconds"),
            "selection_reason": selection_reason,
            "evaluation_metrics": evaluation_metrics or {},
        }
        manifest_path = self.models_dir / "production_model.json"
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return manifest_path
