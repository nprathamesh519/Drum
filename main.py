"""Entry point for GestureDrum Vision - Phase 1, Phase 2 & Phase 3."""

import argparse
from pathlib import Path
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import cv2

from config.settings import Settings
from src.camera import CameraDisconnectedError, CameraError, CameraManager
from src.drum_zone_mapper import DrumZoneMapper
from src.event_logger import EventLogger
from src.event_manager import EventManager, GestureEvent
from src.gesture_classifier import (
    ClassificationResult,
    GestureClassifier,
    ModelCompatibilityError,
)
from src.gesture_detector import GestureDetector, GestureKinematics
from src.hand_tracker import HandTracker, HandTrackerError, ModelAssetError, TrackedHand
from src.landmark_processor import LandmarkProcessor, ProcessedHand
from src.local_audio import LocalDrumAudioEngine, is_udp_port_in_use
from src.movement_detector import MovementDetector, MovementMetrics
from src.osc_sender import OscEventSender
from src.prediction_manager import ManagedPrediction, PredictionManager
from src.strike_detector import StrikeDecision, StrikeDetector, StrikeState
from src.velocity_estimator import VelocityEstimator
from src.visualizer import Visualizer


class GestureDrumPipeline:
    """Coordinates Phase 1, 2, and 3 modules from tracked hands to GestureEvents."""

    def __init__(
        self,
        settings: Settings,
        model_dir: Optional[Path] = None,
        use_ml: bool = True,
    ) -> None:
        self.settings = settings
        self.landmark_processor = LandmarkProcessor(
            deadzone=settings.movement_deadzone
        )
        self.movement_detector = MovementDetector(
            smoothing_alpha=settings.landmark_smoothing,
            deadzone=settings.movement_deadzone,
            stale_timeout_s=settings.stale_hand_timeout_s,
        )
        self.gesture_detector = GestureDetector(
            smoothing_alpha=settings.landmark_smoothing,
            deadzone=settings.movement_deadzone,
            moving_speed_threshold=settings.moving_speed_threshold,
            stale_timeout_s=settings.stale_hand_timeout_s,
        )
        self.zone_mapper = DrumZoneMapper.from_json(
            settings.drum_mapping_path,
            zone_scale=settings.zone_scale,
        )
        self.strike_detector = StrikeDetector(
            zone_mapper=self.zone_mapper,
            min_hand_confidence=settings.min_hand_confidence,
            moving_speed_threshold=settings.moving_speed_threshold,
            strike_speed_threshold=settings.strike_speed_threshold,
            acceleration_threshold=settings.strike_acceleration_threshold,
            downward_dominance_ratio=settings.downward_dominance_ratio,
            cooldown_s=settings.strike_cooldown_s,
            rearm_speed_threshold=settings.rearm_speed_threshold,
            rearm_min_lift=settings.rearm_min_lift,
            approach_lookahead_s=settings.approach_lookahead_s,
            stale_timeout_s=settings.stale_hand_timeout_s,
        )
        self.velocity_estimator = VelocityEstimator(
            velocity_min=settings.velocity_min,
            velocity_max=settings.velocity_max,
            min_speed=settings.velocity_min_speed,
            max_speed=settings.velocity_max_speed,
            smoothing_alpha=settings.velocity_smoothing,
            curve_gamma=settings.velocity_curve_gamma,
        )
        self.event_manager = EventManager()

        self.classifier: Optional[GestureClassifier] = None
        self.ml_status = "Phase 2 Fallback (ML disabled)"

        if use_ml:
            self._load_ml_classifier(model_dir=model_dir)

        self.prediction_manager = PredictionManager(
            zone_mapper=self.zone_mapper,
            smoothing_window=settings.ml_smoothing_window,
            confidence_threshold=settings.ml_confidence_threshold,
            fallback_to_zone_when_no_model=settings.ml_fallback_to_zone,
        )

    def _load_ml_classifier(self, model_dir: Optional[Path]) -> None:
        try:
            if model_dir is not None:
                self.classifier = GestureClassifier(
                    model_dir=Path(model_dir),
                    confidence_threshold=self.settings.ml_confidence_threshold,
                )
            elif self.settings.production_model_manifest.exists():
                self.classifier = GestureClassifier.from_manifest(
                    manifest_path=self.settings.production_model_manifest,
                    confidence_threshold=self.settings.ml_confidence_threshold,
                )
            else:
                self.classifier = None
                self.ml_status = "No Trained Model - Phase 2 Rule Fallback"
                return

            self.ml_status = (
                f"{self.classifier.model_name} v{self.classifier.model_version} (Active)"
            )
        except (FileNotFoundError, ModelCompatibilityError, Exception) as exc:
            self.classifier = None
            self.ml_status = f"ML Unavailable ({exc}) - Phase 2 Rule Fallback"
            print(f"[GestureDrum Vision] WARNING: {self.ml_status}", file=sys.stderr)

    def apply_calibration(self) -> None:
        """Propagate live calibration changes to strike detector and zone mapper."""
        self.strike_detector.strike_speed_threshold = (
            self.settings.strike_speed_threshold
        )
        self.zone_mapper.zone_scale = self.settings.zone_scale

    def process_tracked_hands(
        self,
        tracked_hands: Sequence[TrackedHand],
        timestamp: Optional[float] = None,
    ) -> Tuple[
        List[ProcessedHand],
        Dict[str, MovementMetrics],
        Dict[str, GestureKinematics],
        Dict[str, StrikeDecision],
        List[GestureEvent],
        Dict[str, ClassificationResult],
        Dict[str, ManagedPrediction],
    ]:
        """Run landmarks, kinematics, strike validation, ML prediction, and events."""
        now = time.perf_counter() if timestamp is None else float(timestamp)
        processed = self.landmark_processor.process(tracked_hands)
        movement_metrics = self.movement_detector.update(processed, timestamp=now)
        kinematics = self.gesture_detector.update(processed, timestamp=now)
        decisions = self.strike_detector.update(kinematics, timestamp=now)

        classifications: Dict[str, ClassificationResult] = {}
        predictions: Dict[str, ManagedPrediction] = {}
        emitted_events: List[GestureEvent] = []
        ml_active = self.classifier is not None

        for hand in processed:
            hand_id = hand.hand_id
            kin = kinematics.get(hand_id)
            decision = decisions.get(hand_id)
            if kin is None or decision is None:
                continue

            cls_result: Optional[ClassificationResult] = None
            if self.classifier is not None:
                if decision.state in (StrikeState.IDLE, StrikeState.COOLDOWN):
                    self.classifier.observe(hand, kin)
                else:
                    cls_result = self.classifier.predict(hand, kin)
                    if cls_result is not None:
                        classifications[hand_id] = cls_result

            managed = self.prediction_manager.resolve(
                hand_id=hand_id,
                strike_decision=decision,
                classification=cls_result,
                ml_model_loaded=ml_active,
            )
            predictions[hand_id] = managed

            if managed.emit_event and managed.target_zone is not None:
                velocity = self.velocity_estimator.estimate(
                    speed=decision.speed,
                    hand_id=hand_id,
                )
                event_conf = (
                    managed.confidence if ml_active else decision.confidence
                )
                event = self.event_manager.create_event(
                    timestamp=decision.timestamp,
                    hand=decision.handedness,
                    zone=managed.target_zone,
                    velocity=velocity,
                    movement_speed=decision.speed,
                    confidence=event_conf,
                    model_name=managed.model_name,
                )
                emitted_events.append(event)

        return (
            processed,
            movement_metrics,
            kinematics,
            decisions,
            emitted_events,
            classifications,
            predictions,
        )


def parse_args(argv: Optional[list] = None) -> argparse.Namespace:
    """Parse optional CLI overrides for camera, calibration, ML, and logging."""
    parser = argparse.ArgumentParser(
        description="GestureDrum Vision - Phase 3: ML Gesture Recognition & Drum Events"
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=None,
        help="Webcam device index (overrides config/settings.py).",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=None,
        help="Requested webcam frame width in pixels.",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=None,
        help="Requested webcam frame height in pixels.",
    )
    parser.add_argument(
        "--no-mirror",
        action="store_true",
        help="Disable horizontal frame flipping.",
    )
    parser.add_argument(
        "--calibrate",
        action="store_true",
        help="Start directly in interactive calibration mode.",
    )
    parser.add_argument(
        "--no-log",
        action="store_true",
        help="Disable writing JSONL gesture events to data/recordings/.",
    )
    parser.add_argument(
        "--mapping",
        type=Path,
        default=None,
        help="Path to a custom drum_mapping.json file.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Trained ML model name (e.g. random_forest, svm, lstm, gru) or directory path.",
    )
    parser.add_argument(
        "--ml-threshold",
        type=float,
        default=None,
        help="Minimum ML prediction confidence [0.0..1.0].",
    )
    parser.add_argument(
        "--no-ml",
        action="store_true",
        help="Disable ML inference and use Phase 2 rule-based zone detection.",
    )
    parser.add_argument(
        "--osc-host",
        type=str,
        default=None,
        help="OSC UDP target host for the C++ JUCE audio engine.",
    )
    parser.add_argument(
        "--osc-port",
        type=int,
        default=None,
        help="OSC UDP target port for the C++ JUCE audio engine.",
    )
    parser.add_argument(
        "--no-audio",
        action="store_true",
        help="Disable sending OSC strike events and built-in speaker audio.",
    )
    parser.add_argument(
        "--external-audio-only",
        action="store_true",
        help="Only send UDP OSC events; do not start built-in speaker playback.",
    )
    parser.add_argument(
        "--classic",
        action="store_true",
        help="Run the minimal OpenCV-only window instead of the Studio GUI.",
    )
    return parser.parse_args(argv)


def build_settings(args: argparse.Namespace) -> Settings:
    """Create Settings, load saved calibration if present, and apply CLI flags."""
    settings = Settings()
    settings.load_calibration()

    if args.camera is not None:
        settings.camera_index = args.camera
    if args.width is not None:
        settings.frame_width = args.width
    if args.height is not None:
        settings.frame_height = args.height
    if args.no_mirror:
        settings.mirror_mode = False
    if args.no_log:
        settings.enable_event_logging = False
    if args.mapping is not None:
        settings.drum_mapping_path = Path(args.mapping)
    if args.ml_threshold is not None:
        settings.ml_confidence_threshold = args.ml_threshold
    if args.osc_host is not None:
        settings.osc_host = args.osc_host
    if args.osc_port is not None:
        settings.osc_port = args.osc_port
    if args.no_audio:
        settings.enable_audio_output = False

    settings.validate()
    return settings


def _resolve_model_dir(settings: Settings, model_arg: Optional[str]) -> Optional[Path]:
    if model_arg is None:
        return None
    candidate = Path(model_arg)
    if candidate.exists():
        return candidate
    return settings.ml_models_dir / model_arg


def run_application(
    settings: Settings,
    start_calibration: bool = False,
    model_arg: Optional[str] = None,
    use_ml: bool = True,
    external_audio_only: bool = False,
) -> int:
    """Execute the real-time GestureDrum Vision tracking, ML, and OSC loop."""
    camera: Optional[CameraManager] = None
    tracker: Optional[HandTracker] = None
    event_logger: Optional[EventLogger] = None
    osc_sender: Optional[OscEventSender] = None
    local_audio: Optional[LocalDrumAudioEngine] = None

    try:
        print("[GestureDrum Vision] Initializing webcam...")
        camera = CameraManager(
            camera_index=settings.camera_index,
            width=settings.frame_width,
            height=settings.frame_height,
            mirror_mode=settings.mirror_mode,
        )
        camera.open()
        print(
            f"[GestureDrum Vision] Webcam opened (index={settings.camera_index}, "
            f"resolution={camera.actual_width}x{camera.actual_height})."
        )

        print("[GestureDrum Vision] Loading MediaPipe Hand Landmarker...")
        tracker = HandTracker(
            model_path=settings.model_path,
            max_num_hands=settings.max_num_hands,
            min_detection_confidence=settings.min_detection_confidence,
            min_presence_confidence=settings.min_presence_confidence,
            min_tracking_confidence=settings.min_tracking_confidence,
            mirror_mode=settings.mirror_mode,
            model_url=settings.model_url,
        )

        model_dir = _resolve_model_dir(settings, model_arg)
        pipeline = GestureDrumPipeline(
            settings,
            model_dir=model_dir,
            use_ml=use_ml,
        )
        print(f"[GestureDrum Vision] ML Status: {pipeline.ml_status}")

        osc_sender = OscEventSender(
            host=settings.osc_host,
            port=settings.osc_port,
            enabled=settings.enable_audio_output,
            address=settings.osc_address,
        )
        if settings.enable_audio_output:
            osc_sender.send_ping()
            print(
                f"[GestureDrum Vision] OSC audio output enabled -> "
                f"{settings.osc_host}:{settings.osc_port}{settings.osc_address}"
            )
            if not external_audio_only and not is_udp_port_in_use(
                settings.osc_host, settings.osc_port
            ):
                try:
                    local_audio = LocalDrumAudioEngine(master_volume=1.35)
                    if local_audio.start():
                        print(
                            "[GestureDrum Vision] Built-in speaker audio active "
                            "(no external OSC player detected on UDP port "
                            f"{settings.osc_port})."
                        )
                    else:
                        local_audio = None
                except Exception as exc:
                    print(
                        f"[GestureDrum Vision] Built-in audio warning: {exc}",
                        file=sys.stderr,
                    )
                    local_audio = None
        else:
            print("[GestureDrum Vision] Audio output disabled (--no-audio).")

        visualizer = Visualizer(
            display_fps=settings.display_fps,
            max_hands=settings.max_num_hands,
            zone_scale=settings.zone_scale,
        )

        if settings.enable_event_logging:
            event_logger = EventLogger(output_dir=settings.recordings_dir)
            print(f"[GestureDrum Vision] Logging events to: {event_logger.log_path}")

        print(
            "[GestureDrum Vision] Tracking started. "
            "Press 'C' to calibrate, 'Q' or 'ESC' to quit."
        )
        cv2.namedWindow(settings.window_name, cv2.WINDOW_NORMAL)

        prev_frame_time = time.perf_counter()
        smoothed_fps = 0.0
        smoothed_latency_ms = 0.0
        active_strikes: Dict[str, Tuple[GestureEvent, float]] = {}

        calibration_mode = start_calibration
        peak_observed_speed = 0.0

        while True:
            loop_start = time.perf_counter()
            ok, frame = camera.read_frame()
            if not ok or frame is None:
                continue

            tracked_hands = tracker.detect(frame)
            (
                processed_hands,
                movement_metrics,
                kinematics,
                decisions,
                emitted_events,
                classifications,
                predictions,
            ) = pipeline.process_tracked_hands(tracked_hands, timestamp=loop_start)

            for kin in kinematics.values():
                if kin.speed > peak_observed_speed:
                    peak_observed_speed = kin.speed

            for event in emitted_events:
                active_strikes[event.zone_id] = (
                    event,
                    loop_start + settings.strike_flash_duration_s,
                )
                if local_audio is not None:
                    local_audio.trigger(event.midi_note, event.velocity)
                if osc_sender is not None:
                    osc_sender.send_event(event)
                if event_logger is not None:
                    event_logger.log(event)

            expired = [
                zone_id
                for zone_id, (_, expires_at) in active_strikes.items()
                if loop_start >= expires_at
            ]
            for zone_id in expired:
                del active_strikes[zone_id]

            now = time.perf_counter()
            latency_ms = (now - loop_start) * 1000.0
            smoothed_latency_ms = (
                latency_ms
                if smoothed_latency_ms == 0.0
                else 0.2 * latency_ms + 0.8 * smoothed_latency_ms
            )

            dt = max(1e-6, loop_start - prev_frame_time)
            prev_frame_time = loop_start
            instant_fps = 1.0 / dt
            if smoothed_fps == 0.0:
                smoothed_fps = instant_fps
            else:
                alpha = settings.fps_smoothing
                smoothed_fps = alpha * instant_fps + (1.0 - alpha) * smoothed_fps

            calibration_info = (
                {
                    "strike_speed_threshold": settings.strike_speed_threshold,
                    "zone_scale": settings.zone_scale,
                    "peak_speed": peak_observed_speed,
                }
                if calibration_mode
                else None
            )

            osc_stats = osc_sender.get_stats() if osc_sender is not None else None
            if osc_stats is None or not osc_stats.enabled:
                osc_status_text = "Disabled"
            elif local_audio is not None and local_audio.active:
                osc_status_text = (
                    f"Built-in Speakers (Hits: {local_audio.triggered_count})"
                )
            elif osc_stats.last_error:
                osc_status_text = f"Standby ({osc_stats.host}:{osc_stats.port}) Err"
            else:
                osc_status_text = (
                    f"UDP {osc_stats.host}:{osc_stats.port} (Sent: {osc_stats.sent_count})"
                )

            output_frame = visualizer.render(
                frame_bgr=frame,
                processed_hands=processed_hands,
                movement_metrics=movement_metrics,
                fps=smoothed_fps,
                camera_status="Connected",
                zones=pipeline.zone_mapper.zones,
                kinematics=kinematics,
                strike_decisions=decisions,
                active_strikes=active_strikes,
                latest_event=pipeline.event_manager.latest_event,
                event_count=pipeline.event_manager.total_events,
                calibration_info=calibration_info,
                latency_ms=smoothed_latency_ms,
                zone_scale=settings.zone_scale,
                ml_status=pipeline.ml_status,
                ml_predictions=predictions,
                classifications=classifications,
                osc_status=osc_status_text,
            )
            cv2.imshow(settings.window_name, output_frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                print("[GestureDrum Vision] Exit key pressed. Closing...")
                break
            if key in (ord("c"), ord("C")):
                calibration_mode = not calibration_mode
                state_str = "ON" if calibration_mode else "OFF"
                print(f"[GestureDrum Vision] Calibration mode: {state_str}")
            elif calibration_mode:
                if key in (ord("+"), ord("=")):
                    settings.strike_speed_threshold = round(
                        min(3.0, settings.strike_speed_threshold + 0.05), 2
                    )
                    pipeline.apply_calibration()
                elif key in (ord("-"), ord("_")):
                    settings.strike_speed_threshold = round(
                        max(0.10, settings.strike_speed_threshold - 0.05), 2
                    )
                    pipeline.apply_calibration()
                elif key == ord("]"):
                    settings.zone_scale = round(
                        min(1.50, settings.zone_scale + 0.05), 2
                    )
                    pipeline.apply_calibration()
                elif key == ord("["):
                    settings.zone_scale = round(
                        max(0.50, settings.zone_scale - 0.05), 2
                    )
                    pipeline.apply_calibration()
                elif key in (ord("r"), ord("R")):
                    peak_observed_speed = 0.0
                elif key in (ord("s"), ord("S")):
                    saved = settings.save_calibration()
                    print(f"[GestureDrum Vision] Saved calibration to {saved}")

            if (
                cv2.getWindowProperty(settings.window_name, cv2.WND_PROP_VISIBLE)
                < 1
            ):
                print("[GestureDrum Vision] Window closed. Exiting...")
                break

        return 0

    except CameraDisconnectedError as exc:
        print(f"[Camera Disconnected] {exc}", file=sys.stderr)
        return 2
    except CameraError as exc:
        print(f"[Camera Error] {exc}", file=sys.stderr)
        return 2
    except ModelAssetError as exc:
        print(f"[Model Missing] {exc}", file=sys.stderr)
        return 3
    except HandTrackerError as exc:
        print(f"[Hand Tracker Error] {exc}", file=sys.stderr)
        return 4
    except (FileNotFoundError, ValueError) as exc:
        print(f"[Configuration Error] {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\n[GestureDrum Vision] Interrupted by user. Exiting...")
        return 0
    finally:
        if local_audio is not None:
            local_audio.close()
        if osc_sender is not None:
            osc_sender.close()
        if event_logger is not None:
            event_logger.close()
        if tracker is not None:
            tracker.close()
        if camera is not None:
            camera.release()
        try:
            cv2.destroyAllWindows()
        except cv2.error:
            pass


def main(argv: Optional[list] = None) -> int:
    """Application bootstrapper."""
    try:
        args = parse_args(argv)
        settings = build_settings(args)
    except ValueError as exc:
        print(f"[Configuration Error] {exc}", file=sys.stderr)
        return 1
    if args.classic or args.calibrate:
        return run_application(
            settings,
            start_calibration=args.calibrate,
            model_arg=args.model,
            use_ml=(not args.no_ml),
            external_audio_only=args.external_audio_only,
        )

    from src.studio_app import GestureDrumStudioApp

    app = GestureDrumStudioApp(
        settings=settings,
        model_arg=args.model,
        use_ml=(not args.no_ml),
        external_audio_only=args.external_audio_only,
        pipeline_cls=GestureDrumPipeline,
    )
    return app.run()


if __name__ == "__main__":
    sys.exit(main())
