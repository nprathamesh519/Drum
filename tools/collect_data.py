"""Interactive webcam dataset collection tool for GestureDrum Vision (Phase 3)."""

import argparse
from pathlib import Path
import sys
import time
from typing import Optional

import cv2

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import GESTURE_LABELS, GESTURE_TO_ZONE_ID, Settings
from src.camera import CameraDisconnectedError, CameraError, CameraManager
from src.dataset_collector import DatasetCollector
from src.dataset_manager import DatasetManager
from src.drum_zone_mapper import DrumZoneMapper
from src.gesture_detector import GestureDetector
from src.hand_tracker import HandTracker, HandTrackerError, ModelAssetError
from src.landmark_processor import LandmarkProcessor
from src.visualizer import Visualizer


def parse_args(argv: Optional[list] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="GestureDrum Vision - Phase 3 Dataset Collector"
    )
    parser.add_argument("--camera", type=int, default=None, help="Webcam index.")
    parser.add_argument("--participant", type=str, default="user_01", help="Participant ID.")
    parser.add_argument("--session", type=str, default=None, help="Custom session ID.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory to write dataset JSONL files.",
    )
    return parser.parse_args(argv)


_PILL_DISPLAY_NAMES = {
    "snare": "Snare",
    "hihat": "Hi-Hat",
    "high_tom": "Hi Tom",
    "low_tom": "Fl Tom",
    "crash": "Crash",
    "ride": "Ride",
    "no_strike": "No Hit",
    "kick": "Kick",
}


def _draw_collector_banner(
    frame,
    collector: DatasetCollector,
    fps: float,
) -> None:
    height, width = frame.shape[:2]
    rec_active = collector.is_recording
    border_col = (60, 75, 245) if rec_active else (70, 145, 210)
    pill_col = (40, 45, 195) if rec_active else (48, 54, 70)
    rec_text = "RECORDING" if rec_active else "PAUSED (Press SPACE)"

    # Sleek full-width studio collector header cleanly above top-row pads (y <= 104px)
    x1, y1, x2, y2 = 12, 8, width - 12, 102
    Visualizer._draw_panel(frame, (x1, y1), (x2, y2), color=(16, 19, 28), alpha=0.84)
    cv2.rectangle(frame, (x1, y1), (x2, y2), border_col, 2, cv2.LINE_AA)

    # Status pill on top-left
    cv2.rectangle(frame, (22, 16), (225, 42), pill_col, -1)
    if rec_active:
        cv2.circle(frame, (36, 29), 6, (255, 255, 255), -1, cv2.LINE_AA)
    cv2.putText(
        frame,
        rec_text,
        (48 if rec_active else 32, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.47,
        (255, 255, 255),
        2 if rec_active else 1,
        cv2.LINE_AA,
    )

    cv2.putText(
        frame,
        f"Selected: {collector.current_label.upper()}   |   Frames: {collector.recorded_frames}   |   FPS: {fps:.1f}",
        (240, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (0, 230, 255),
        1,
        cv2.LINE_AA,
    )

    cv2.putText(
        frame,
        "1) Click video window   2) Pick key 1-8   3) SPACE to Start/Stop   4) Q to Save & Quit",
        (width - 540 if width > 1100 else 24, 34 if width > 1100 else 95),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.39,
        (175, 190, 212),
        1,
        cv2.LINE_AA,
    )

    # Row of key pills showing each label + recorded sequence count
    px = 22
    py1, py2 = 52, 88
    available_w = max(400, (width - 44))
    n_keys = min(9, len(GESTURE_LABELS))
    pill_gap = 8
    pill_w = min(145, max(82, (available_w - pill_gap * (n_keys - 1)) // max(1, n_keys)))
    for i, lbl in enumerate(GESTURE_LABELS[:9]):
        bx1 = px + i * (pill_w + pill_gap)
        bx2 = min(width - 20, bx1 + pill_w)
        if bx2 <= bx1 + 20:
            break
        is_sel = lbl == collector.current_label
        bg = (25, 110, 150) if is_sel else (34, 38, 50)
        fg = (0, 235, 255) if is_sel else (95, 108, 128)
        cv2.rectangle(frame, (bx1, py1), (bx2, py2), bg, -1)
        cv2.rectangle(frame, (bx1, py1), (bx2, py2), fg, 2 if is_sel else 1, cv2.LINE_AA)
        cnt = collector.class_sequence_counts.get(lbl, 0)
        short = _PILL_DISPLAY_NAMES.get(lbl, lbl[:8])
        cv2.putText(
            frame,
            f"[{i + 1}] {short} ({cnt})",
            (bx1 + 6, py1 + 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.39,
            (255, 255, 255) if is_sel else (200, 210, 224),
            2 if is_sel else 1,
            cv2.LINE_AA,
        )


def main(argv: Optional[list] = None) -> int:
    args = parse_args(argv)
    settings = Settings()
    if args.camera is not None:
        settings.camera_index = args.camera
    output_dir = args.output_dir or settings.ml_datasets_dir

    camera: Optional[CameraManager] = None
    tracker: Optional[HandTracker] = None
    collector: Optional[DatasetCollector] = None

    try:
        camera = CameraManager(
            camera_index=settings.camera_index,
            width=settings.frame_width,
            height=settings.frame_height,
            mirror_mode=settings.mirror_mode,
        )
        camera.open()

        tracker = HandTracker(
            model_path=settings.model_path,
            max_num_hands=settings.max_num_hands,
            min_detection_confidence=settings.min_detection_confidence,
            min_presence_confidence=settings.min_presence_confidence,
            min_tracking_confidence=settings.min_tracking_confidence,
            mirror_mode=settings.mirror_mode,
            model_url=settings.model_url,
        )

        processor = LandmarkProcessor(deadzone=settings.movement_deadzone)
        gesture_detector = GestureDetector(
            smoothing_alpha=settings.landmark_smoothing,
            deadzone=settings.movement_deadzone,
            moving_speed_threshold=settings.moving_speed_threshold,
        )
        zone_mapper = DrumZoneMapper.from_json(settings.drum_mapping_path)
        visualizer = Visualizer(display_fps=False, max_hands=settings.max_num_hands)

        collector = DatasetCollector(
            output_dir=output_dir,
            session_id=args.session,
            participant_id=args.participant,
            camera_config={
                "camera_index": settings.camera_index,
                "frame_width": camera.actual_width,
                "frame_height": camera.actual_height,
                "mirror_mode": settings.mirror_mode,
            },
        )
        print(f"[DatasetCollector] Writing session to: {collector.dataset_path}")
        print(
            f"[DatasetCollector] Press 1-{min(9, len(GESTURE_LABELS))} to choose class, "
            "SPACE to start/stop, Q/ESC to exit."
        )

        win_name = "GestureDrum Vision - Dataset Collector"
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)

        prev_t = time.perf_counter()
        fps = 0.0

        while True:
            now = time.perf_counter()
            ok, frame = camera.read_frame()
            if not ok or frame is None:
                continue

            tracked = tracker.detect(frame)
            processed = processor.process(tracked)
            kinematics = gesture_detector.update(processed, timestamp=now)
            collector.record_frame(processed, kinematics, timestamp=now)

            dt = max(1e-6, now - prev_t)
            prev_t = now
            fps = (1.0 / dt) if fps == 0.0 else (0.2 * (1.0 / dt) + 0.8 * fps)

            canvas = frame.copy()
            visualizer._draw_drum_zones(
                canvas,
                zones=zone_mapper.zones,
                active_strikes={},
                candidate_zone_ids=set(),
                zone_scale=settings.zone_scale,
                highlighted_zone_id=GESTURE_TO_ZONE_ID.get(collector.current_label),
            )
            for hand in processed:
                visualizer._draw_hand_skeleton(
                    canvas,
                    hand,
                    color=(80, 230, 80) if hand.handedness == "Right" else (255, 200, 0),
                    kin=kinematics.get(hand.hand_id),
                )
            _draw_collector_banner(canvas, collector, fps)
            cv2.imshow(win_name, canvas)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            elif key == ord(" "):
                if collector.is_recording:
                    collector.stop_recording()
                else:
                    collector.start_recording()
            elif ord("1") <= key <= ord("0") + min(9, len(GESTURE_LABELS)):
                idx = key - ord("1")
                if idx < len(GESTURE_LABELS):
                    collector.set_label(GESTURE_LABELS[idx])

            if cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE) < 1:
                break

        collector.close()
        if not collector.dataset_path.exists():
            print("[DatasetCollector] Saved 0 valid frames across 0 sequence(s) (skipped empty session).")
            return 0
        manager = DatasetManager(min_sequences_per_class=settings.min_sequences_per_class_recommended)
        _, report = manager.load_records(collector.dataset_path)
        print(f"[DatasetCollector] Saved {report.valid_records} valid frames across {report.num_sequences} sequence(s).")
        return 0

    except (CameraDisconnectedError, CameraError) as exc:
        print(f"[Camera Error] {exc}", file=sys.stderr)
        return 2
    except (ModelAssetError, HandTrackerError) as exc:
        print(f"[Tracker Error] {exc}", file=sys.stderr)
        return 3
    except KeyboardInterrupt:
        return 0
    finally:
        if collector is not None:
            collector.close()
        if tracker is not None:
            tracker.close()
        if camera is not None:
            camera.release()
        try:
            cv2.destroyAllWindows()
        except cv2.error:
            pass


if __name__ == "__main__":
    sys.exit(main())
