"""Unit tests for landmark extraction, normalization, and error handling."""

from pathlib import Path
import unittest

import numpy as np

from config.settings import Settings
from src.camera import CameraDisconnectedError, CameraError, CameraManager
from src.hand_tracker import HandTracker, ModelAssetError, TrackedHand
from src.landmark_processor import (
    EXPECTED_LANDMARK_COUNT,
    LandmarkProcessor,
    normalized_to_pixel,
)
from src.movement_detector import MovementDetector
from src.visualizer import Visualizer


def make_mock_landmarks(base_x: float = 0.5, base_y: float = 0.5, z: float = 0.0):
    """Build a synthetic 21-point hand landmark list centered near (base_x, base_y)."""
    offsets = [
        (0.00, 0.12),   # 0: WRIST
        (-0.04, 0.09),  # 1: THUMB_CMC
        (-0.07, 0.05),  # 2: THUMB_MCP
        (-0.09, 0.01),  # 3: THUMB_IP
        (-0.11, -0.03), # 4: THUMB_TIP
        (-0.04, 0.00),  # 5: INDEX_FINGER_MCP
        (-0.04, -0.06), # 6: INDEX_FINGER_PIP
        (-0.04, -0.10), # 7: INDEX_FINGER_DIP
        (-0.04, -0.14), # 8: INDEX_FINGER_TIP
        (0.00, -0.01),  # 9: MIDDLE_FINGER_MCP
        (0.00, -0.07),  # 10: MIDDLE_FINGER_PIP
        (0.00, -0.11),  # 11: MIDDLE_FINGER_DIP
        (0.00, -0.16),  # 12: MIDDLE_FINGER_TIP
        (0.04, 0.00),   # 13: RING_FINGER_MCP
        (0.04, -0.06),  # 14: RING_FINGER_PIP
        (0.04, -0.10),  # 15: RING_FINGER_DIP
        (0.04, -0.14),  # 16: RING_FINGER_TIP
        (0.08, 0.02),   # 17: PINKY_MCP
        (0.08, -0.03),  # 18: PINKY_PIP
        (0.08, -0.06),  # 19: PINKY_DIP
        (0.08, -0.10),  # 20: PINKY_TIP
    ]
    return [(base_x + dx, base_y + dy, z) for dx, dy in offsets]


class TestLandmarkProcessor(unittest.TestCase):
    """Tests for LandmarkProcessor using mock 21-point hand data."""

    def test_extracts_all_21_landmarks_and_key_points(self) -> None:
        processor = LandmarkProcessor()
        landmarks = make_mock_landmarks(base_x=0.5, base_y=0.5)
        tracked = TrackedHand(
            hand_index=0,
            handedness="Right",
            confidence=0.95,
            landmarks=landmarks,
        )

        processed = processor.process([tracked])
        self.assertEqual(len(processed), 1)
        hand = processed[0]

        self.assertEqual(len(hand.landmarks), EXPECTED_LANDMARK_COUNT)
        self.assertEqual(hand.handedness, "Right")
        self.assertAlmostEqual(hand.confidence, 0.95)
        self.assertEqual(hand.wrist, hand.landmarks[0])
        self.assertEqual(hand.thumb_tip, hand.landmarks[4])
        self.assertEqual(hand.index_tip, hand.landmarks[8])
        self.assertEqual(hand.middle_tip, hand.landmarks[12])
        self.assertEqual(hand.ring_tip, hand.landmarks[16])
        self.assertEqual(hand.pinky_tip, hand.landmarks[20])

    def test_tracks_two_hands_simultaneously(self) -> None:
        processor = LandmarkProcessor()
        left = TrackedHand(
            hand_index=0,
            handedness="Left",
            confidence=0.91,
            landmarks=make_mock_landmarks(0.25, 0.5),
        )
        right = TrackedHand(
            hand_index=1,
            handedness="Right",
            confidence=0.93,
            landmarks=make_mock_landmarks(0.75, 0.5),
        )

        processed = processor.process([left, right])
        self.assertEqual(len(processed), 2)
        self.assertEqual([h.handedness for h in processed], ["Left", "Right"])
        self.assertLess(processed[0].hand_center[0], processed[1].hand_center[0])

    def test_computes_consecutive_distance_and_direction(self) -> None:
        processor = LandmarkProcessor(deadzone=0.005)
        frame1 = TrackedHand(0, "Right", 0.9, make_mock_landmarks(0.50, 0.60))
        frame2 = TrackedHand(0, "Right", 0.9, make_mock_landmarks(0.55, 0.50))

        first = processor.process([frame1])[0]
        self.assertEqual(first.step_distance, 0.0)
        self.assertEqual(first.direction, "Stationary")

        second = processor.process([frame2])[0]
        self.assertAlmostEqual(second.delta_position[0], 0.05, places=5)
        self.assertAlmostEqual(second.delta_position[1], -0.10, places=5)
        self.assertAlmostEqual(second.step_distance, (0.05**2 + 0.10**2) ** 0.5, places=5)
        self.assertEqual(second.direction, "Up-Right")

    def test_handles_no_hands_gracefully(self) -> None:
        processor = LandmarkProcessor()
        self.assertEqual(processor.process([]), [])

    def test_rejects_invalid_landmark_count(self) -> None:
        processor = LandmarkProcessor()
        bad_hand = TrackedHand(0, "Left", 0.8, [(0.5, 0.5, 0.0)] * 10)
        with self.assertRaises(ValueError):
            processor.process([bad_hand])

    def test_normalized_to_pixel_is_resolution_independent(self) -> None:
        point = (0.5, 0.25, 0.0)
        self.assertEqual(normalized_to_pixel(point, 1280, 720), (640, 180))
        self.assertEqual(normalized_to_pixel(point, 640, 480), (320, 120))
        # Clamps out-of-range coordinates safely
        self.assertEqual(normalized_to_pixel((-0.2, 1.5, 0.0), 640, 480), (0, 479))


class _FakeCapture:
    """In-memory VideoCapture stub for testing CameraManager without hardware."""

    def __init__(self, opened: bool = True, frames=None) -> None:
        self._opened = opened
        self._frames = list(frames or [])
        self.released = False
        self.props = {}

    def isOpened(self) -> bool:
        return self._opened

    def set(self, prop_id: int, value: float) -> bool:
        self.props[prop_id] = value
        return True

    def get(self, prop_id: int) -> float:
        return self.props.get(prop_id, 0.0)

    def read(self):
        if not self._frames:
            return False, None
        return True, self._frames.pop(0)

    def release(self) -> None:
        self.released = True
        self._opened = False


class TestErrorHandlingAndPipeline(unittest.TestCase):
    """Tests for configuration validation, camera lifecycle, and visualizer."""

    def test_settings_validation_rejects_invalid_values(self) -> None:
        bad = Settings(camera_index=-1)
        with self.assertRaises(ValueError):
            bad.validate()

        bad_conf = Settings(min_detection_confidence=1.5)
        with self.assertRaises(ValueError):
            bad_conf.validate()

    def test_camera_rejects_invalid_index_and_unavailable_device(self) -> None:
        with self.assertRaises(CameraError):
            CameraManager(camera_index=-1)

        cam = CameraManager(
            camera_index=99,
            capture_factory=lambda _idx: _FakeCapture(opened=False),
        )
        with self.assertRaises(CameraError):
            cam.open()

    def test_camera_mirrors_frame_and_detects_disconnect(self) -> None:
        frame = np.zeros((10, 20, 3), dtype=np.uint8)
        frame[:, :10] = (255, 0, 0)  # Left half blue before flip

        fake = _FakeCapture(opened=True, frames=[frame])
        cam = CameraManager(
            camera_index=0,
            width=20,
            height=10,
            mirror_mode=True,
            max_consecutive_failures=2,
            capture_factory=lambda _idx: fake,
        )
        with cam:
            ok, captured = cam.read_frame()
            self.assertTrue(ok)
            # After horizontal flip, blue half should now be on the right
            self.assertEqual(tuple(captured[0, 15]), (255, 0, 0))

            # Consecutive failed reads trigger CameraDisconnectedError
            ok2, _ = cam.read_frame()
            self.assertFalse(ok2)
            with self.assertRaises(CameraDisconnectedError):
                cam.read_frame()

        self.assertTrue(fake.released)

    def test_hand_tracker_raises_clear_error_when_model_missing(self) -> None:
        missing = Path("models/nonexistent_hand_landmarker.task")
        with self.assertRaises(ModelAssetError):
            HandTracker(model_path=missing)

    def test_visualizer_renders_overlay_for_zero_and_two_hands(self) -> None:
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        processor = LandmarkProcessor()
        detector = MovementDetector()
        visualizer = Visualizer(display_fps=True, max_hands=2)

        # Zero hands
        out_empty = visualizer.render(frame, [], {}, fps=30.0)
        self.assertEqual(out_empty.shape, frame.shape)

        # Two hands
        hands = [
            TrackedHand(0, "Left", 0.92, make_mock_landmarks(0.3, 0.5)),
            TrackedHand(1, "Right", 0.94, make_mock_landmarks(0.7, 0.5)),
        ]
        processed = processor.process(hands)
        metrics = detector.update(processed, timestamp=1.0)
        out_two = visualizer.render(frame, processed, metrics, fps=30.0)
        self.assertEqual(out_two.shape, frame.shape)
        self.assertGreater(int(out_two.sum()), 0)


if __name__ == "__main__":
    unittest.main()
