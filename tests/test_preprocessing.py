"""Unit tests for DataPreprocessor session splitting, scaling, and encoding."""

from pathlib import Path
import tempfile
import unittest

import numpy as np

from config.settings import GESTURE_LABELS
from src.data_preprocessor import DataPreprocessor
from src.dataset_manager import DatasetManager
from tests.test_dataset import generate_synthetic_session_records


class TestDataPreprocessor(unittest.TestCase):
    """Tests leakage-free session splits, label encoding, and normalization."""

    def test_session_split_prevents_overlap_and_scales_properly(self) -> None:
        all_records = []
        for idx in range(5):
            all_records.extend(
                generate_synthetic_session_records(
                    f"session_{idx:02d}",
                    participant_id=f"user_{idx:02d}",
                    sequences_per_class=1,
                    frames_per_seq=8,
                )
            )

        manager = DatasetManager()
        sequences = manager.group_sequences(all_records)
        prep = DataPreprocessor(sequence_window_size=6, sequence_stride=2)
        prepared = prep.prepare(sequences, val_ratio=0.2, test_ratio=0.2, random_state=7)

        train_s = set(prepared.split_sessions["train"])
        val_s = set(prepared.split_sessions["val"])
        test_s = set(prepared.split_sessions["test"])

        # Zero session/participant overlap across splits
        self.assertTrue(train_s.isdisjoint(val_s))
        self.assertTrue(train_s.isdisjoint(test_s))
        self.assertTrue(val_s.isdisjoint(test_s))

        self.assertGreater(len(prepared.y_train), 0)
        self.assertGreater(len(prepared.y_val), 0)
        self.assertGreater(len(prepared.y_test), 0)
        self.assertEqual(len(prepared.label_encoder.classes_), len(GESTURE_LABELS))
        self.assertTrue(np.all(np.isfinite(prepared.X_train_tab)))
        self.assertTrue(np.all(np.isfinite(prepared.X_train_seq)))

        with tempfile.TemporaryDirectory() as tmp_dir:
            cfg_path = prep.save_artifacts(prepared, Path(tmp_dir))
            self.assertTrue(cfg_path.exists())
            self.assertTrue((Path(tmp_dir) / "tabular_scaler.joblib").exists())
            self.assertTrue((Path(tmp_dir) / "label_encoder.joblib").exists())

    def test_rejects_fewer_than_three_sessions(self) -> None:
        records = generate_synthetic_session_records("only_one_session", frames_per_seq=6)
        sequences = DatasetManager().group_sequences(records)
        prep = DataPreprocessor(sequence_window_size=6)
        with self.assertRaises(ValueError):
            prep.prepare(sequences)


if __name__ == "__main__":
    unittest.main()
