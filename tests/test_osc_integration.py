"""Unit and loopback UDP integration tests for Phase 4 Python OSC sender."""

import socket
import struct
import unittest

from config.settings import BASE_DIR, Settings
from src.drum_zone_mapper import DrumZone
from src.event_manager import EventManager
from src.osc_sender import OscEventSender, encode_osc_message
from tools.osc_audio_player import PolyphonicWavMixer, decode_osc_message, load_drum_bank


def _decode_osc_string(buf: bytes, offset: int):
    end = buf.index(b"\x00", offset)
    text = buf[offset:end].decode("utf-8")
    next_offset = (end + 4) & ~3
    return text, next_offset


class _FakeUdpSocket:
    """In-memory UDP socket stub for deterministic offline unit testing."""

    def __init__(self) -> None:
        self.sent_packets = []
        self.closed = False

    def sendto(self, data: bytes, addr) -> int:
        self.sent_packets.append((data, addr))
        return len(data)

    def close(self) -> None:
        self.closed = True


class TestOscSenderAndIntegration(unittest.TestCase):
    """Tests OSC 1.0 encoding, validation, deduplication, and UDP delivery."""

    def test_encode_osc_message_aligns_and_packs_types(self) -> None:
        packet = encode_osc_message("/gesturedrum/strike", ["event_001", 38, 92, 0.95])
        addr, offset = _decode_osc_string(packet, 0)
        tags, offset = _decode_osc_string(packet, offset)
        ev_id, offset = _decode_osc_string(packet, offset)
        midi_note = struct.unpack(">i", packet[offset : offset + 4])[0]
        velocity = struct.unpack(">i", packet[offset + 4 : offset + 8])[0]
        confidence = struct.unpack(">f", packet[offset + 8 : offset + 12])[0]

        self.assertEqual(addr, "/gesturedrum/strike")
        self.assertEqual(tags, ",siif")
        self.assertEqual(ev_id, "event_001")
        self.assertEqual(midi_note, 38)
        self.assertEqual(velocity, 92)
        self.assertAlmostEqual(confidence, 0.95, places=4)

    def test_osc_sender_transmission_and_duplicate_suppression(self) -> None:
        fake_sock = _FakeUdpSocket()
        manager = EventManager()
        snare = DrumZone("snare", "Snare", 38, 0.50, 0.60, 0.24, 0.22)
        event = manager.create_event(
            timestamp=123.456,
            hand="Right",
            zone=snare,
            velocity=92,
            movement_speed=1.35,
            confidence=0.95,
        )

        with OscEventSender(
            host="127.0.0.1",
            port=9005,
            enabled=True,
            socket_factory=lambda: fake_sock,
        ) as sender:
            self.assertTrue(sender.send_ping())
            self.assertTrue(sender.send_event(event))
            # Duplicate event_id must be suppressed
            self.assertFalse(sender.send_event(event))

            stats = sender.get_stats()
            self.assertEqual(stats.sent_count, 1)
            self.assertEqual(stats.duplicate_blocked_count, 1)
            self.assertTrue(stats.connected)

        self.assertTrue(fake_sock.closed)
        self.assertEqual(len(fake_sock.sent_packets), 2)

        ping_addr, _ = _decode_osc_string(fake_sock.sent_packets[0][0], 0)
        self.assertEqual(ping_addr, "/gesturedrum/ping")

        strike_addr, offset = _decode_osc_string(fake_sock.sent_packets[1][0], 0)
        tags, _ = _decode_osc_string(fake_sock.sent_packets[1][0], offset)
        self.assertEqual(strike_addr, "/gesturedrum/strike")
        self.assertEqual(tags, ",ssssssiif")
        self.assertEqual(fake_sock.sent_packets[1][1], ("127.0.0.1", 9005))

    def test_offline_receiver_never_crashes_sender(self) -> None:
        manager = EventManager()
        kick = DrumZone("kick", "Kick", 36, 0.50, 0.80, 0.20, 0.20)
        event = manager.create_event(
            timestamp=1.0,
            hand="Right",
            zone=kick,
            velocity=110,
            movement_speed=1.6,
            confidence=0.9,
        )
        with OscEventSender(host="127.0.0.1", port=59999, enabled=True) as sender:
            sender.send_event(event)
            stats = sender.get_stats()
            self.assertEqual(stats.host, "127.0.0.1")

    def test_settings_validate_osc_options(self) -> None:
        good = Settings(drum_mapping_path=BASE_DIR / "config" / "drum_mapping.json")
        good.validate()

        bad_port = Settings(osc_port=70000)
        with self.assertRaises(ValueError):
            bad_port.validate()

        bad_addr = Settings(osc_address="missing_slash")
        with self.assertRaises(ValueError):
            bad_addr.validate()

    def test_osc_audio_player_decodes_strike_and_renders_wav_audio(self) -> None:
        bank = load_drum_bank(BASE_DIR / "audio_engine" / "Resources" / "Samples")
        self.assertIn(38, bank)

        manager = EventManager()
        snare = DrumZone("snare", "Snare", 38, 0.50, 0.60, 0.24, 0.22)
        event = manager.create_event(
            timestamp=5.0,
            hand="Right",
            zone=snare,
            velocity=105,
            movement_speed=1.1,
            confidence=0.95,
        )
        packet = OscEventSender(enabled=False).build_strike_packet(event)
        addr, args = decode_osc_message(packet)
        self.assertEqual(addr, "/gesturedrum/strike")
        self.assertEqual(int(args[6]), 38)
        self.assertEqual(int(args[7]), 105)

        mixer = PolyphonicWavMixer(bank)
        self.assertTrue(mixer.trigger(int(args[6]), int(args[7])))
        import numpy as np
        out = np.zeros((256, 2), dtype=np.float32)
        mixer.callback(out, 256, None, None)
        self.assertGreater(float(np.abs(out).max()), 0.0)
        self.assertGreaterEqual(mixer.velocity_gain(20), 0.65)
        self.assertLessEqual(float(np.abs(out).max()), 1.0)

    def test_udp_port_probe_detects_bound_vs_free_port(self) -> None:
        from src.local_audio import is_udp_port_in_use

        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        self.assertTrue(is_udp_port_in_use("127.0.0.1", port))
        sock.close()
        self.assertFalse(is_udp_port_in_use("127.0.0.1", port))


if __name__ == "__main__":
    unittest.main()
