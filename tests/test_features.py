"""Unit tests for FeatureExtractor sequence and tabular features."""

import unittest

import numpy as np

from src.feature_extractor import (
    SEQUENCE_FEATURE_NAMES,
    TABULAR_FEATURE_NAMES,
    FeatureExtractor,
)
from tests.test_dataset import generate_synthetic_session_records


class TestFeatureExtractor(unittest.TestCase):
    """Tests sequence matrix dimensions, summary features, and normalization."""

    def test_extracts_expected_sequence_and_tabular_shapes(self) -> None:
        extractor = FeatureExtractor(sequence_window_size=6, sequence_stride=2)
        records = generate_synthetic_session_records(
            "sess_feat", sequences_per_class=1, frames_per_seq=10
        )
        snare_frames = [r for r in records if r["gesture_label"] == "snare"]

        seq_mat = extractor.extract_sequence_matrix(snare_frames)
        self.assertEqual(seq_mat.shape, (10, len(SEQUENCE_FEATURE_NAMES)))
        self.assertTrue(np.all(np.isfinite(seq_mat)))

        tab_vec = extractor.summarize_sequence_window(seq_mat)
        self.assertEqual(tab_vec.shape, (len(TABULAR_FEATURE_NAMES),))
        self.assertTrue(np.all(np.isfinite(tab_vec)))

        tab_wins, seq_wins, labels = extractor.extract_windows_from_sequence(
            {"gesture_label": "snare", "frames": snare_frames}
        )
        self.assertEqual(tab_wins.shape[1], len(TABULAR_FEATURE_NAMES))
        self.assertEqual(seq_wins.shape[1:], (6, len(SEQUENCE_FEATURE_NAMES)))
        self.assertEqual(len(labels), tab_wins.shape[0])
        self.assertTrue(all(lbl == "snare" for lbl in labels))

    def test_pads_short_sequences_and_handles_empty(self) -> None:
        extractor = FeatureExtractor(sequence_window_size=8, sequence_stride=1)
        records = generate_synthetic_session_records(
            "sess_short", sequences_per_class=1, frames_per_seq=3
        )
        snare_frames = [r for r in records if r["gesture_label"] == "snare"]

        tab_wins, seq_wins, labels = extractor.extract_windows_from_sequence(
            {"gesture_label": "snare", "frames": snare_frames}
        )
        self.assertEqual(seq_wins.shape, (1, 8, len(SEQUENCE_FEATURE_NAMES)))
        self.assertEqual(tab_wins.shape, (1, len(TABULAR_FEATURE_NAMES)))
        self.assertEqual(labels, ["snare"])

        empty_mat = extractor.extract_sequence_matrix([])
        self.assertEqual(empty_mat.shape, (0, len(SEQUENCE_FEATURE_NAMES)))


if __name__ == "__main__":
    unittest.main()
