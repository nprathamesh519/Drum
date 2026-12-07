"""Unit tests for ModelTrainer and ModelEvaluator on synthetic datasets."""

import json
from pathlib import Path
import tempfile
import unittest

from src.data_preprocessor import DataPreprocessor
from src.dataset_manager import DatasetManager
from src.model_evaluator import ModelEvaluator
from src.model_trainer import ModelTrainer
from tests.test_dataset import generate_synthetic_session_records


def _build_synthetic_prepared():
    records = []
    for idx in range(5):
        records.extend(
            generate_synthetic_session_records(
                f"synth_sess_{idx:02d}",
                participant_id=f"synth_user_{idx:02d}",
                sequences_per_class=2,
                frames_per_seq=8,
            )
        )
    sequences = DatasetManager().group_sequences(records)
    prep = DataPreprocessor(sequence_window_size=6, sequence_stride=2)
    return prep.prepare(sequences, val_ratio=0.2, test_ratio=0.2, random_state=42)


class TestModelTrainingAndEvaluation(unittest.TestCase):
    """Tests RF, SVM, and optionally LSTM/GRU training plus evaluation reports."""

    def test_train_and_evaluate_random_forest_and_svm(self) -> None:
        prepared = _build_synthetic_prepared()

        with tempfile.TemporaryDirectory() as tmp_dir:
            models_dir = Path(tmp_dir) / "models"
            reports_dir = Path(tmp_dir) / "reports"
            trainer = ModelTrainer(models_dir)
            evaluator = ModelEvaluator(reports_dir)

            rf_art = trainer.train_random_forest(prepared, n_estimators=25)
            svm_art = trainer.train_svm(prepared, c_value=1.0)

            self.assertTrue((rf_art.model_dir / "model.joblib").exists())
            self.assertTrue((svm_art.model_dir / "model.joblib").exists())
            self.assertIsNotNone(rf_art.feature_importances)

            rf_eval = evaluator.evaluate_model(rf_art.model_dir, prepared)
            svm_eval = evaluator.evaluate_model(svm_art.model_dir, prepared)

            self.assertGreaterEqual(rf_eval.accuracy, 0.80)
            self.assertGreaterEqual(svm_eval.accuracy, 0.80)
            self.assertTrue((reports_dir / "random_forest_confusion_matrix.png").exists())
            self.assertTrue((reports_dir / "svm_classification_report.txt").exists())

            comp = evaluator.generate_comparison_report([rf_eval, svm_eval])
            self.assertTrue(comp.exists())

            manifest = trainer.write_production_manifest(
                "random_forest", "Synthetic unit test selection", rf_eval.to_dict()
            )
            self.assertTrue(manifest.exists())

    def test_train_and_evaluate_lstm_or_gru_when_tensorflow_available(self) -> None:
        try:
            import tensorflow as _tf  # noqa: F401
        except ImportError:
            self.skipTest("TensorFlow not installed in environment.")

        prepared = _build_synthetic_prepared()
        with tempfile.TemporaryDirectory() as tmp_dir:
            models_dir = Path(tmp_dir) / "models"
            reports_dir = Path(tmp_dir) / "reports"
            trainer = ModelTrainer(models_dir)
            evaluator = ModelEvaluator(reports_dir)

            lstm_art = trainer.train_lstm(prepared, epochs=3, batch_size=8, units=16)
            gru_art = trainer.train_gru(prepared, epochs=3, batch_size=8, units=16)

            self.assertTrue((lstm_art.model_dir / "model.keras").exists())
            self.assertTrue((gru_art.model_dir / "model.keras").exists())

            lstm_eval = evaluator.evaluate_model(lstm_art.model_dir, prepared)
            self.assertEqual(lstm_eval.model_type, "sequence")
            self.assertTrue((reports_dir / "lstm_training_curves.png").exists())
            meta = json.loads((lstm_art.model_dir / "metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["model_name"], "lstm")


if __name__ == "__main__":
    unittest.main()
