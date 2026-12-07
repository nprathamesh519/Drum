"""Unit tests for DrumZoneMapper configuration loading and trajectory detection."""

from pathlib import Path
import tempfile
import unittest

from config.settings import BASE_DIR
from src.drum_zone_mapper import (
    DEFAULT_RIGHT_HANDED_POSITIONS,
    DrumZone,
    DrumZoneMapper,
    LEFT_HANDED_POSITIONS,
)


class TestDrumZoneMapper(unittest.TestCase):
    """Tests virtual drum zone loading, containment, trajectory, and filtering."""

    def test_loads_default_drum_mapping_json_with_seven_zones(self) -> None:
        mapping_path = BASE_DIR / "config" / "drum_mapping.json"
        mapper = DrumZoneMapper.from_json(mapping_path)
        self.assertEqual(len(mapper.zones), 7)

        ids = {z.id for z in mapper.zones}
        self.assertEqual(
            ids,
            {
                "kick",
                "crash_cymbal",
                "hi_hat",
                "snare",
                "high_tom",
                "low_tom",
                "ride_cymbal",
            },
        )
        snare = mapper.get_zone_by_id("snare")
        self.assertIsNotNone(snare)
        self.assertEqual(snare.midi_note, 38)
        self.assertEqual(snare.instrument, "Snare")
        self.assertEqual(mapper.get_zone_by_id("kick").midi_note, 36)
        self.assertEqual(mapper.get_zone_by_id("high_tom").midi_note, 50)
        self.assertEqual(mapper.get_zone_by_id("low_tom").midi_note, 43)

    def test_detects_zone_via_position_and_trajectory_intersection(self) -> None:
        snare = DrumZone(
            id="snare",
            instrument="Snare",
            midi_note=38,
            x=0.50,
            y=0.60,
            width=0.20,
            height=0.20,
        )
        mapper = DrumZoneMapper([snare])

        # Direct point inside snare
        hit_direct = mapper.detect_zone((0.50, 0.60))
        self.assertIsNotNone(hit_direct)
        self.assertEqual(hit_direct.id, "snare")

        # Fast movement skipping across snare (from y=0.35 above to y=0.80 below)
        hit_crossed = mapper.detect_zone((0.50, 0.80), previous_pos=(0.50, 0.35))
        self.assertIsNotNone(hit_crossed)
        self.assertEqual(hit_crossed.id, "snare")

        # Approaching lookahead before entering
        target, inside = mapper.find_target_zone(
            current_pos=(0.50, 0.46),
            previous_pos=(0.50, 0.40),
            vx=0.0,
            vy=1.5,
            lookahead_s=0.05,
        )
        self.assertIsNotNone(target)
        self.assertEqual(target.id, "snare")
        self.assertFalse(inside)

    def test_landing_zone_prioritized_over_upper_entry_zone(self) -> None:
        mapper = DrumZoneMapper.from_json(BASE_DIR / "config" / "drum_mapping.json")
        mapper.apply_preset("right_handed")
        # Moving down from bottom edge of Crash Cymbal (0.16, 0.36) into Hi-Hat (0.20, 0.58)
        hit = mapper.detect_zone(current_pos=(0.20, 0.58), previous_pos=(0.16, 0.36))
        self.assertIsNotNone(hit)
        self.assertEqual(hit.id, "hi_hat")

    def test_respects_enabled_flag_and_assigned_hand(self) -> None:
        disabled_zone = DrumZone("snare", "Snare", 38, 0.50, 0.60, 0.20, 0.20, enabled=False)
        left_only = DrumZone("hi_hat", "Hi-Hat", 42, 0.25, 0.60, 0.20, 0.20, assigned_hand="Left")
        mapper = DrumZoneMapper([disabled_zone, left_only])

        self.assertIsNone(mapper.detect_zone((0.50, 0.60), hand="Right"))
        self.assertIsNone(mapper.detect_zone((0.25, 0.60), hand="Right"))
        found = mapper.detect_zone((0.25, 0.60), hand="Left")
        self.assertIsNotNone(found)
        self.assertEqual(found.id, "hi_hat")

    def test_rejects_missing_json_file(self) -> None:
        with self.assertRaises(FileNotFoundError):
            DrumZoneMapper.from_json(Path("config/does_not_exist.json"))

    def test_move_swap_flip_presets_and_save_json_roundtrip(self) -> None:
        mapper = DrumZoneMapper.from_json(BASE_DIR / "config" / "drum_mapping.json")

        # Move & clamp
        moved = mapper.move_zone("snare", 0.48, 0.62)
        self.assertAlmostEqual(moved.x, 0.48)
        self.assertAlmostEqual(moved.y, 0.62)
        clamped = mapper.move_zone("snare", 0.01, 0.99)
        self.assertAlmostEqual(clamped.x, 0.08)
        self.assertAlmostEqual(clamped.y, 0.88)

        # Presets: right-handed & left-handed
        mapper.apply_preset("right_handed")
        for zid, (rx, ry) in DEFAULT_RIGHT_HANDED_POSITIONS.items():
            z = mapper.get_zone_by_id(zid)
            self.assertIsNotNone(z)
            self.assertAlmostEqual(z.x, rx)
            self.assertAlmostEqual(z.y, ry)

        mapper.apply_preset("left_handed")
        for zid, (lx, ly) in LEFT_HANDED_POSITIONS.items():
            z = mapper.get_zone_by_id(zid)
            self.assertIsNotNone(z)
            self.assertAlmostEqual(z.x, lx)
            self.assertAlmostEqual(z.y, ly)

        # Swap Hi-Hat & Ride Cymbal
        hi_before = mapper.get_zone_by_id("hi_hat")
        ride_before = mapper.get_zone_by_id("ride_cymbal")
        new_hi, new_ride = mapper.swap_zones("hi_hat", "ride_cymbal")
        self.assertAlmostEqual(new_hi.x, ride_before.x)
        self.assertAlmostEqual(new_hi.y, ride_before.y)
        self.assertAlmostEqual(new_ride.x, hi_before.x)
        self.assertAlmostEqual(new_ride.y, hi_before.y)

        # Horizontal flip
        pre_snare = mapper.get_zone_by_id("crash_cymbal").x
        mapper.flip_horizontal()
        self.assertAlmostEqual(mapper.get_zone_by_id("crash_cymbal").x, round(1.0 - pre_snare, 4))

        # JSON save roundtrip (zones + layout presets inside drum_mapping.json)
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "drum_mapping.json"
            mapper.save_to_json(out_path)
            reloaded = DrumZoneMapper.from_json(out_path)
            self.assertEqual(len(reloaded.zones), 7)
            self.assertIn("right_handed", reloaded.saved_presets)
            self.assertIn("left_handed", reloaded.saved_presets)
            self.assertIn("custom", reloaded.saved_presets)
            self.assertAlmostEqual(
                reloaded.get_zone_by_id("hi_hat").x,
                mapper.get_zone_by_id("hi_hat").x,
            )
            self.assertAlmostEqual(
                reloaded.get_zone_by_id("ride_cymbal").x,
                mapper.get_zone_by_id("ride_cymbal").x,
            )


if __name__ == "__main__":
    unittest.main()
