"""Unit tests for DatasetCollector and DatasetManager."""

import json
from pathlib import Path
import tempfile
import unittest

from config.settings import GESTURE_LABELS
from src.dataset_collector import DatasetCollector
from src.dataset_manager import DatasetManager
from src.gesture_detector import GestureDetector
from src.hand_tracker import TrackedHand
from src.landmark_processor import LandmarkProcessor
from tests.test_landmarks import make_mock_landmarks


def generate_synthetic_session_records(
    session_id: str,
    participant_id: str = "p1",
    sequences_per_class: int = 2,
    frames_per_seq: int = 8,
):
    """Create deterministic synthetic labeled sequences for unit testing."""
    zone_centers = {
        "snare": (0.50, 0.60, "Right", True),
        "hihat": (0.22, 0.60, "Left", True),
        "high_tom": (0.39, 0.30, "Right", True),
        "low_tom": (0.61, 0.30, "Right", True),
        "crash": (0.16, 0.28, "Left", True),
        "ride": (0.84, 0.28, "Right", True),
        "no_strike": (0.50, 0.45, "Right", False),
        "kick": (0.78, 0.60, "Right", True),
    }

    records = []
    t = 0.0
    for seq_idx in range(sequences_per_class):
        for label in GESTURE_LABELS:
            cx, cy, hand, is_strike = zone_centers[label]
            seq_id = f"{session_id}_{label}_{seq_idx:02d}"
            for f_idx in range(frames_per_seq):
                frac = f_idx / max(1, frames_per_seq - 1)
                if is_strike:
                    y = (cy - 0.20) + 0.22 * frac
                    vy = 1.4
                else:
                    # Horizontal gentle drift or upward move (no strike)
                    y = cy - 0.04 * frac
                    vy = -0.15
                lms = make_mock_landmarks(base_x=cx + 0.01 * frac, base_y=y)
                records.append(
                    {
                        "session_id": session_id,
                        "participant_id": participant_id,
                        "sequence_id": seq_id,
                        "frame_index": f_idx,
                        "timestamp": round(t, 6),
                        "gesture_label": label,
                        "hand": hand,
                        "hand_id": hand,
                        "confidence": 0.95,
                        "landmarks": [list(pt) for pt in lms],
                        "vx": 0.05,
                        "vy": vy,
                        "ax": 0.0,
                        "ay": 0.8 if is_strike else 0.0,
                    }
                )
                t += 0.033
            t += 0.5
    return records


class TestDatasetCollectionAndQuality(unittest.TestCase):
    """Tests dataset recording, deduplication, validation, and balancing reports."""

    def test_dataset_collector_records_consecutive_frames_and_metadata(self) -> None:
        processor = LandmarkProcessor()
        gesture = GestureDetector(smoothing_alpha=1.0)

        with tempfile.TemporaryDirectory() as tmp_dir:
            out = Path(tmp_dir)
            with DatasetCollector(
                output_dir=out,
                session_id="test_sess_01",
                camera_config={"camera_index": 0, "frame_width": 640, "frame_height": 480},
            ) as collector:
                collector.start_recording("snare")
                for i in range(4):
                    ts = 1.0 + i * 0.05
                    hand = TrackedHand(0, "Right", 0.95, make_mock_landmarks(0.50, 0.35 + i * 0.07))
                    proc = processor.process([hand])
                    kin = gesture.update(proc, timestamp=ts)
                    written = collector.record_frame(proc, kin, timestamp=ts)
                    self.assertEqual(written, 1)

                # Duplicate timestamp should be rejected cleanly
                dup = collector.record_frame(proc, kin, timestamp=1.15)
                self.assertEqual(dup, 0)
                collector.stop_recording()

            self.assertTrue((out / "test_sess_01_meta.json").exists())
            manager = DatasetManager(min_sequences_per_class=100)
            records, report = manager.load_records(out)
            self.assertEqual(report.valid_records, 4)
            self.assertEqual(report.sequence_counts_by_class["snare"], 1)
            self.assertFalse(report.is_sufficient_for_reliable_model)

    def test_dataset_manager_flags_corrupted_duplicates_and_imbalance(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            ds_file = Path(tmp_dir) / "mixed.jsonl"
            valid = generate_synthetic_session_records("s1", sequences_per_class=1, frames_per_seq=4)
            bad_missing = {"session_id": "s1", "gesture_label": "snare"}
            bad_landmarks = dict(valid[0], timestamp=99.0, landmarks=[[0.5, 0.5, 0.0]] * 3)
            duplicate = dict(valid[0])

            lines = [json.dumps(r) for r in valid + [bad_missing, bad_landmarks, duplicate]]
            ds_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

            manager = DatasetManager(min_sequences_per_class=50)
            loaded, report = manager.load_records(ds_file)
            self.assertEqual(len(loaded), len(valid))
            self.assertEqual(report.missing_value_records, 1)
            self.assertEqual(report.invalid_landmark_records, 1)
            self.assertEqual(report.duplicate_records, 1)
            self.assertFalse(report.is_sufficient_for_reliable_model)
            self.assertTrue(len(report.warnings) > 0)

    def test_empty_collector_session_is_removed_on_close(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            out = Path(tmp_dir)
            collector = DatasetCollector(output_dir=out, session_id="empty_sess_01")
            collector.close()
            self.assertFalse((out / "empty_sess_01.jsonl").exists())
            self.assertFalse((out / "empty_sess_01_meta.json").exists())


if __name__ == "__main__":
    unittest.main()
