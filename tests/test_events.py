"""Unit tests for GestureEvent schema, EventLogger JSONL, and Phase 2 pipeline."""

from pathlib import Path
import tempfile
import unittest

from config.settings import BASE_DIR, Settings
from main import GestureDrumPipeline
from src.drum_zone_mapper import DrumZone
from src.event_logger import EventLogger
from src.event_manager import EventManager, GestureEvent
from src.hand_tracker import TrackedHand
from tests.test_landmarks import make_mock_landmarks


class TestEventsAndLogging(unittest.TestCase):
    """Tests GestureEvent validation, EventLogger JSONL roundtrip, and pipeline."""

    def test_event_manager_generates_sequential_validated_events(self) -> None:
        manager = EventManager()
        snare = DrumZone("snare", "Snare", 38, 0.50, 0.60, 0.24, 0.22)
        hi_hat = DrumZone("hi_hat", "Hi-Hat", 42, 0.22, 0.60, 0.22, 0.22)

        e1 = manager.create_event(
            timestamp=10.125,
            hand="Right",
            zone=snare,
            velocity=92,
            movement_speed=1.25,
            confidence=0.95,
        )
        e2 = manager.create_event(
            timestamp=10.450,
            hand="Left",
            zone=hi_hat,
            velocity=200,  # Should clamp safely to 127
            movement_speed=2.90,
            confidence=0.91,
        )

        self.assertEqual(e1.event_id, "event_001")
        self.assertEqual(e2.event_id, "event_002")
        self.assertEqual(e2.velocity, 127)
        self.assertEqual(manager.total_events, 2)
        self.assertEqual(manager.latest_event, e2)

    def test_event_schema_rejects_invalid_values(self) -> None:
        with self.assertRaises(ValueError):
            GestureEvent(
                event_id="event_001",
                timestamp=1.0,
                hand="Center",
                gesture_type="downward_strike",
                instrument="Snare",
                zone_id="snare",
                midi_note=38,
                velocity=90,
                movement_speed=1.0,
                confidence=0.9,
            )

        with self.assertRaises(ValueError):
            GestureEvent(
                event_id="event_001",
                timestamp=1.0,
                hand="Right",
                gesture_type="downward_strike",
                instrument="Snare",
                zone_id="snare",
                midi_note=38,
                velocity=0,  # Must be 1..127
                movement_speed=1.0,
                confidence=0.9,
            )

    def test_event_logger_writes_and_reads_jsonl(self) -> None:
        manager = EventManager()
        snare = DrumZone("snare", "Snare", 38, 0.50, 0.60, 0.24, 0.22)
        event = manager.create_event(
            timestamp=123.456,
            hand="Right",
            zone=snare,
            velocity=88,
            movement_speed=1.18,
            confidence=0.96,
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            with EventLogger(Path(tmp_dir), filename="test_events.jsonl") as logger:
                logger.log(event)
                self.assertEqual(logger.logged_count, 1)

            records = EventLogger.read_jsonl(Path(tmp_dir) / "test_events.jsonl")
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["event_id"], "event_001")
            self.assertEqual(records[0]["zone_id"], "snare")
            self.assertEqual(records[0]["midi_note"], 38)
            self.assertEqual(records[0]["velocity"], 88)

    def test_end_to_end_pipeline_emits_event_and_calibration_roundtrip(self) -> None:
        settings = Settings(
            drum_mapping_path=BASE_DIR / "config" / "drum_mapping.json",
            landmark_smoothing=1.0,
            strike_speed_threshold=0.45,
            strike_acceleration_threshold=0.50,
            strike_cooldown_s=0.20,
        )
        pipeline = GestureDrumPipeline(settings, use_ml=False)

        # Simulate downward strike into Snare (center x=0.50, y=0.60)
        sequence = [
            (0.00, 0.35),
            (0.05, 0.46),
            (0.10, 0.62),
            (0.15, 0.70),  # cooldown
        ]
        all_events = []
        for ts, y in sequence:
            hand = TrackedHand(0, "Right", 0.94, make_mock_landmarks(0.50, y))
            _, _, _, _, emitted, _, _ = pipeline.process_tracked_hands([hand], timestamp=ts)
            all_events.extend(emitted)

        self.assertEqual(len(all_events), 1)
        self.assertEqual(all_events[0].zone_id, "snare")
        self.assertEqual(all_events[0].hand, "Right")
        self.assertTrue(1 <= all_events[0].velocity <= 127)

        # Verify calibration save & load roundtrip
        with tempfile.TemporaryDirectory() as tmp_dir:
            cal_path = Path(tmp_dir) / "calibration.json"
            settings.strike_speed_threshold = 0.75
            settings.zone_scale = 1.15
            settings.save_calibration(cal_path)

            reloaded = Settings()
            self.assertTrue(reloaded.load_calibration(cal_path))
            self.assertAlmostEqual(reloaded.strike_speed_threshold, 0.75)
            self.assertAlmostEqual(reloaded.zone_scale, 1.15)


if __name__ == "__main__":
    unittest.main()
