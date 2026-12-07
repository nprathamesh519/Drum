"""Phase 5 integration tests for shared MIDI mapping, presets, and OSC bridge flow."""

import json
import unittest

from config.settings import BASE_DIR, Settings
from main import GestureDrumPipeline
from src.hand_tracker import TrackedHand
from src.osc_sender import OscEventSender
from tests.test_landmarks import make_mock_landmarks
from tests.test_osc_integration import _FakeUdpSocket


class TestPhase5SystemIntegration(unittest.TestCase):
    """Validates shared MIDI mapping, preset files, and Python-to-Bridge OSC output."""

    def test_shared_midi_mapping_defines_seven_core_instruments(self) -> None:
        mapping_path = BASE_DIR / "shared" / "midi_mapping.json"
        self.assertTrue(mapping_path.exists())
        data = json.loads(mapping_path.read_text(encoding="utf-8"))
        instruments = data["instruments"]
        self.assertEqual(len(instruments), 7)

        expected = {
            "kick": 36,
            "snare": 38,
            "hihat": 42,
            "crash": 49,
            "high_tom": 50,
            "ride": 51,
            "floor_tom": 43,
        }
        actual = {item["id"]: item["midi_note"] for item in instruments}
        self.assertEqual(actual, expected)

    def test_builtin_presets_contain_all_required_parameters(self) -> None:
        presets_dir = BASE_DIR / "shared" / "presets"
        expected_files = (
            "default_drum_kit.json",
            "rock_drum_kit.json",
            "electronic_drum_kit.json",
            "soft_drum_kit.json",
        )
        required_params = {
            "masterVolume",
            "kickVolume",
            "snareVolume",
            "hihatVolume",
            "tomVolume",
            "crashVolume",
            "rideVolume",
            "velocitySensitivity",
            "midiInputEnabled",
            "gestureInputEnabled",
            "audioOutputEnabled",
        }
        for fname in expected_files:
            path = presets_dir / fname
            self.assertTrue(path.exists(), f"Missing preset {fname}")
            payload = json.loads(path.read_text(encoding="utf-8"))
            self.assertTrue(payload["builtin"])
            self.assertTrue(required_params.issubset(set(payload["parameters"].keys())))

    def test_python_pipeline_emits_bridge_compatible_osc_strike(self) -> None:
        settings = Settings(
            drum_mapping_path=BASE_DIR / "config" / "drum_mapping.json",
            landmark_smoothing=1.0,
            strike_speed_threshold=0.45,
            strike_acceleration_threshold=0.50,
            strike_cooldown_s=0.20,
        )
        pipeline = GestureDrumPipeline(settings, use_ml=False)
        fake_sock = _FakeUdpSocket()

        with OscEventSender(
            host="127.0.0.1",
            port=9005,
            enabled=True,
            socket_factory=lambda: fake_sock,
        ) as sender:
            seq = [(0.00, 0.35), (0.05, 0.47), (0.10, 0.63)]
            sent_events = []
            for ts, y in seq:
                hand = TrackedHand(0, "Right", 0.95, make_mock_landmarks(0.50, y))
                _, _, _, _, emitted, _, _ = pipeline.process_tracked_hands([hand], timestamp=ts)
                for ev in emitted:
                    if sender.send_event(ev):
                        sent_events.append(ev)

            self.assertEqual(len(sent_events), 1)
            self.assertEqual(sent_events[0].midi_note, 38)
            self.assertEqual(len(fake_sock.sent_packets), 1)


if __name__ == "__main__":
    unittest.main()
