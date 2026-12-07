"""Tests for the redesigned GestureDrum Vision Studio UI and audio controls."""

from pathlib import Path
import shutil
import tempfile
import tkinter as tk
from types import SimpleNamespace
import unittest

import numpy as np

from config.settings import BASE_DIR, Settings
from main import GestureDrumPipeline
from src.drum_zone_mapper import DrumZoneMapper
from src.hand_tracker import TrackedHand
from src.local_audio import LocalDrumAudioEngine
from src.studio_app import (
    GestureDrumStudioApp,
    KIT_PAD_ORDER,
    ONBOARDING_STEPS,
    format_event_feedback,
)
from src.visualizer import Visualizer
from tests.test_landmarks import make_mock_landmarks


class TestStudioUIAndControls(unittest.TestCase):
    """Verifies Studio UI dashboard, controls, feedback, pads, and audio."""

    def test_audio_engine_volume_mute_and_error_states(self) -> None:
        missing_engine = LocalDrumAudioEngine(samples_dir=Path(tempfile.gettempdir()) / "no_wavs_here_xyz")
        self.assertFalse(missing_engine.start())
        self.assertIn("No WAV drum samples found", missing_engine.last_error)

        engine = LocalDrumAudioEngine(
            samples_dir=BASE_DIR / "audio_engine" / "Resources" / "Samples",
            master_volume=1.35,
        )
        started = engine.start()
        try:
            self.assertTrue(started)
            info = engine.get_device_info()
            self.assertEqual(info["sample_count"], 7)
            self.assertEqual(info["volume"], 1.35)
            self.assertFalse(info["muted"])

            self.assertAlmostEqual(engine.set_volume(0.8), 0.8)
            self.assertTrue(engine.set_muted(True))
            # While muted, triggers are safely ignored without emitting sound
            self.assertFalse(engine.trigger(38, 110))
            self.assertFalse(engine.set_muted(False))
            self.assertTrue(engine.trigger(38, 110))
            self.assertEqual(engine.get_device_info()["triggered_count"], 1)
        finally:
            engine.close()

    def test_studio_visualizer_renders_cymbals_pads_and_both_hands(self) -> None:
        settings = Settings(drum_mapping_path=BASE_DIR / "config" / "drum_mapping.json")
        pipeline = GestureDrumPipeline(settings, use_ml=False)
        vis = Visualizer(display_fps=True, max_hands=2)

        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        seq_left = TrackedHand(0, "Left", 0.95, make_mock_landmarks(0.22, 0.58))
        seq_right = TrackedHand(1, "Right", 0.96, make_mock_landmarks(0.50, 0.58))
        proc, mm, kins, decs, _, _, preds = pipeline.process_tracked_hands(
            [seq_left, seq_right], timestamp=1.0
        )
        snare = pipeline.zone_mapper.get_zone_by_id("snare")
        ev = pipeline.event_manager.create_event(1.0, "Right", snare, 102, 0.85, 0.95, "random_forest")

        rendered = vis.render(
            frame_bgr=frame,
            processed_hands=proc,
            movement_metrics=mm,
            fps=28.0,
            zones=pipeline.zone_mapper.zones,
            kinematics=kins,
            strike_decisions=decs,
            active_strikes={"snare": (ev, 1.25)},
            latest_event=ev,
            ml_predictions=preds,
            studio_mode=True,
        )
        self.assertEqual(rendered.shape, frame.shape)
        self.assertGreater(int(rendered.sum()), 0)

    def test_format_event_feedback_for_all_kit_instruments(self) -> None:
        mapper = DrumZoneMapper.from_json(BASE_DIR / "config" / "drum_mapping.json")
        pipeline = GestureDrumPipeline(
            Settings(drum_mapping_path=BASE_DIR / "config" / "drum_mapping.json"),
            use_ml=False,
        )
        for zid, _, _, _, _ in KIT_PAD_ORDER:
            zone = mapper.get_zone_by_id(zid)
            self.assertIsNotNone(zone)
            hand = "Left" if zid in ("crash_cymbal", "hi_hat") else "Right"
            ev = pipeline.event_manager.create_event(
                timestamp=2.0,
                hand=hand,
                zone=zone,
                velocity=95,
                movement_speed=0.75,
                confidence=0.92,
                model_name="random_forest",
            )
            fb = format_event_feedback(ev, sound_ok=True, total_hits=1)
            self.assertEqual(fb.detected_hand_text, f"Gesture detected: {hand.upper()} HAND")
            self.assertEqual(fb.action_text, f"Action: {zone.instrument.upper()} HIT")
            self.assertEqual(fb.status_text, "Status: Sound triggered successfully.")
            self.assertEqual(fb.left_hand_active, hand == "Left")
            self.assertEqual(fb.right_hand_active, hand == "Right")

    def test_studio_app_ui_onboarding_mute_volume_and_sound_controls(self) -> None:
        settings = Settings(drum_mapping_path=BASE_DIR / "config" / "drum_mapping.json")
        try:
            app = GestureDrumStudioApp(
                settings=settings,
                use_ml=False,
                external_audio_only=False,
                show_onboarding=True,
            )
        except tk.TclError as exc:
            self.skipTest(f"Tk display unavailable: {exc}")

        try:
            app.root.update_idletasks()
            app.root.update()

            self.assertEqual(len(ONBOARDING_STEPS), 5)
            self.assertIsNotNone(app._onboarding_overlay)
            app._dismiss_onboarding_overlay()
            self.assertIsNone(app._onboarding_overlay)

            # Volume slider & Mute toggle update actual LocalDrumAudioEngine
            app._on_volume_change("90")
            self.assertEqual(app._vol_pct_lbl.cget("text"), "90%")
            if app._local_audio is not None:
                self.assertAlmostEqual(app._local_audio.master_volume, 0.90)

            app._on_toggle_mute()
            self.assertTrue(bool(app._muted_var.get()))
            self.assertEqual(app._audio_state_lbl.cget("text"), "Audio Muted")
            app._on_toggle_mute()
            self.assertFalse(bool(app._muted_var.get()))

            # Clicking / triggering pads updates UI feedback & flash state
            self.assertTrue(app._trigger_sound(38, 108, "snare", "Snare"))
            app._draw_kit_strip()
            self.assertEqual(app._feedback.last_instrument, "Snare")
            self.assertEqual(len(app._kit_pad_regions), 7)
        finally:
            app._on_close()

    def test_drag_to_move_swap_presets_and_save_drum_mapping(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            temp_mapping = Path(tmpdir) / "drum_mapping.json"
            shutil.copy2(BASE_DIR / "config" / "drum_mapping.json", temp_mapping)
            settings = Settings(drum_mapping_path=temp_mapping)
            try:
                app = GestureDrumStudioApp(
                    settings=settings,
                    use_ml=False,
                    external_audio_only=False,
                    show_onboarding=False,
                )
            except tk.TclError as exc:
                self.skipTest(f"Tk display unavailable: {exc}")

            try:
                app.root.update_idletasks()
                app.root.update()

                # Enter Edit Pads mode and reset to clean Right-Handed preset
                app._toggle_edit_layout_mode()
                app.root.update_idletasks()
                app.root.update()
                self.assertTrue(app._edit_layout_mode)
                self.assertTrue(bool(app._layout_toolbar.winfo_ismapped()))
                app._apply_layout_preset("right_handed")

                # 1) Drag Snare from (0.50, 0.60) to empty spot (0.50, 0.72)
                sx0, sy0 = app._normalized_to_canvas(0.50, 0.60)
                sx1, sy1 = app._normalized_to_canvas(0.50, 0.72)
                app._on_stage_press(SimpleNamespace(x=sx0, y=sy0))
                self.assertEqual(app._drag_zone_id, "snare")
                app._on_stage_drag(SimpleNamespace(x=sx1, y=sy1))
                app._on_stage_release(SimpleNamespace(x=sx1, y=sy1))
                snare = app._stage_mapper.get_zone_by_id("snare")
                self.assertAlmostEqual(snare.y, 0.72, delta=0.02)

                # 2) Drag Hi-Hat (0.22, 0.60) onto Ride Cymbal (0.84, 0.28) to swap cleanly
                hx0, hy0 = app._normalized_to_canvas(0.22, 0.60)
                rx0, ry0 = app._normalized_to_canvas(0.84, 0.28)
                app._on_stage_press(SimpleNamespace(x=hx0, y=hy0))
                self.assertEqual(app._drag_zone_id, "hi_hat")
                app._on_stage_drag(SimpleNamespace(x=rx0, y=ry0))
                self.assertEqual(app._swap_target_zone_id, "ride_cymbal")
                app._on_stage_release(SimpleNamespace(x=rx0, y=ry0))

                hi_hat = app._stage_mapper.get_zone_by_id("hi_hat")
                ride = app._stage_mapper.get_zone_by_id("ride_cymbal")
                self.assertAlmostEqual(hi_hat.x, 0.84, delta=0.01)
                self.assertAlmostEqual(hi_hat.y, 0.28, delta=0.01)
                self.assertAlmostEqual(ride.x, 0.22, delta=0.01)
                self.assertAlmostEqual(ride.y, 0.60, delta=0.01)

                # 3) Apply Left-Handed preset & Save Layout to temp drum_mapping.json
                app._apply_layout_preset("left_handed")
                saved_path = app._save_layout_to_file()
                self.assertEqual(saved_path, temp_mapping)
                reloaded = DrumZoneMapper.from_json(temp_mapping)
                self.assertAlmostEqual(reloaded.get_zone_by_id("hi_hat").x, 0.78)
                self.assertAlmostEqual(reloaded.get_zone_by_id("ride_cymbal").x, 0.16)

                app._set_edit_layout_mode(False)
                self.assertFalse(app._edit_layout_mode)
            finally:
                app._on_close()


if __name__ == "__main__":
    unittest.main()
