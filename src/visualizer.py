"""Studio-grade OpenCV electronic drum-kit and hand tracking renderer."""

import time
from typing import Dict, Optional, Sequence, Tuple

import cv2
import numpy as np

from src.drum_zone_mapper import DrumZone
from src.event_manager import GestureEvent
from src.gesture_classifier import ClassificationResult
from src.gesture_detector import GestureKinematics
from src.hand_tracker import HAND_CONNECTIONS
from src.landmark_processor import ProcessedHand, normalized_to_pixel
from src.movement_detector import MovementMetrics
from src.prediction_manager import ManagedPrediction
from src.strike_detector import StrikeDecision, StrikeState

HAND_COLORS: Dict[str, Tuple[int, int, int]] = {
    "Left": (255, 215, 70),     # Electric Cyan-Blue (BGR)
    "Right": (145, 245, 130),   # Neon Mint Emerald (BGR)
    "Unknown": (210, 215, 225),
}

# BGR accent palette aligned with the dark navy / purple / cyan studio theme
ZONE_ACCENTS: Dict[str, Tuple[int, int, int]] = {
    "crash_cymbal": (70, 200, 255),   # Metallic Bronze-Gold
    "ride_cymbal": (85, 215, 255),    # Warm Gold
    "hi_hat": (95, 225, 255),         # Crisp Hi-Hat Brass
    "high_tom": (255, 195, 75),       # Electric Cyan
    "low_tom": (245, 155, 95),        # Studio Azure
    "snare": (165, 240, 120),         # Emerald Mint
    "kick": (240, 125, 205),          # Neon Purple-Magenta
}

CYMBAL_ZONE_IDS = {"crash_cymbal", "ride_cymbal", "hi_hat"}
DEFAULT_ACCENT = (225, 185, 100)
ZONE_CANDIDATE_COLOR = (255, 225, 85)
ZONE_STRIKE_COLOR = (130, 250, 255)


class Visualizer:
    """Renders realistic electronic drum pads, cymbals, ripples, and hand tracking."""

    def __init__(
        self,
        display_fps: bool = True,
        max_hands: int = 2,
        zone_scale: float = 1.0,
    ) -> None:
        self.display_fps = display_fps
        self.max_hands = max_hands
        self.zone_scale = zone_scale

    @staticmethod
    def _draw_panel(
        frame: np.ndarray,
        top_left: Tuple[int, int],
        bottom_right: Tuple[int, int],
        color: Tuple[int, int, int] = (18, 20, 32),
        alpha: float = 0.68,
    ) -> None:
        """Draw a translucent tinted panel behind HUD text or overlays."""
        x1, y1 = max(0, top_left[0]), max(0, top_left[1])
        x2 = min(frame.shape[1], bottom_right[0])
        y2 = min(frame.shape[0], bottom_right[1])
        if x2 <= x1 or y2 <= y1:
            return

        overlay = frame[y1:y2, x1:x2].copy()
        overlay[:] = color
        cv2.addWeighted(
            overlay,
            alpha,
            frame[y1:y2, x1:x2],
            1.0 - alpha,
            0.0,
            dst=frame[y1:y2, x1:x2],
        )

    @staticmethod
    def _zone_accent(zone_id: str) -> Tuple[int, int, int]:
        return ZONE_ACCENTS.get(zone_id, DEFAULT_ACCENT)

    def _draw_drum_zones(
        self,
        frame: np.ndarray,
        zones: Sequence[DrumZone],
        active_strikes: Dict[str, Tuple[GestureEvent, float]],
        candidate_zone_ids: set,
        zone_scale: float,
        hovered_zone_ids: Optional[set] = None,
        highlighted_zone_id: Optional[str] = None,
        swap_target_zone_id: Optional[str] = None,
        edit_layout_mode: bool = False,
    ) -> None:
        """Render realistic metallic cymbals and luminous electronic drum pads."""
        height, width = frame.shape[:2]
        hovered_zone_ids = hovered_zone_ids or set()
        now = time.perf_counter()

        overlay = frame.copy()

        for zone in zones:
            if not zone.enabled:
                continue

            x_min, y_min, x_max, y_max = zone.bounds(zone_scale=zone_scale)
            cx = int(round(((x_min + x_max) * 0.5) * width))
            cy = int(round(((y_min + y_max) * 0.5) * height))
            rx = max(24, int(round(((x_max - x_min) * 0.44) * width)))
            ry = max(22, int(round(((y_max - y_min) * 0.44) * height)))
            accent = self._zone_accent(zone.id)
            is_cymbal = zone.id in CYMBAL_ZONE_IDS

            strike_info = active_strikes.get(zone.id)
            is_candidate = zone.id in candidate_zone_ids
            is_hovered = zone.id in hovered_zone_ids
            is_selected = zone.id == highlighted_zone_id

            if is_cymbal:
                ell_axes = (rx, max(16, int(ry * 0.72)))
                base_fill = (34, 42, 54) if not strike_info else (55, 92, 128)
                cv2.ellipse(overlay, (cx, cy), ell_axes, 0, 0, 360, base_fill, -1, cv2.LINE_AA)
            else:
                rad = min(rx, ry)
                base_fill = (24, 26, 44) if not strike_info else (62, 54, 120)
                cv2.circle(overlay, (cx, cy), rad, base_fill, -1, cv2.LINE_AA)

        cv2.addWeighted(overlay, 0.42, frame, 0.58, 0.0, dst=frame)

        for zone in zones:
            if not zone.enabled:
                continue

            x_min, y_min, x_max, y_max = zone.bounds(zone_scale=zone_scale)
            cx = int(round(((x_min + x_max) * 0.5) * width))
            cy = int(round(((y_min + y_max) * 0.5) * height))
            rx = max(24, int(round(((x_max - x_min) * 0.44) * width)))
            ry = max(22, int(round(((y_max - y_min) * 0.44) * height)))
            accent = self._zone_accent(zone.id)
            is_cymbal = zone.id in CYMBAL_ZONE_IDS

            strike_info = active_strikes.get(zone.id)
            is_candidate = zone.id in candidate_zone_ids
            is_hovered = zone.id in hovered_zone_ids
            is_selected = zone.id == highlighted_zone_id
            is_swap_target = zone.id == swap_target_zone_id

            ring_color = accent
            ring_thickness = 2
            if strike_info is not None:
                ring_color = (255, 255, 255)
                ring_thickness = 3
            elif is_swap_target:
                ring_color = (157, 229, 46)  # Mint highlight (BGR) for swap target
                ring_thickness = 3
            elif is_selected:
                ring_color = (255, 225, 95)
                ring_thickness = 3
            elif is_candidate or is_hovered:
                ring_color = tuple(min(255, int(c * 1.15) + 25) for c in accent)
                ring_thickness = 3

            if is_cymbal:
                ax_outer = (rx, max(16, int(ry * 0.72)))
                ax_mid = (max(12, int(rx * 0.72)), max(10, int(ax_outer[1] * 0.72)))
                ax_bell = (max(8, int(rx * 0.24)), max(6, int(ax_outer[1] * 0.26)))
                cv2.ellipse(frame, (cx, cy), ax_outer, 0, 0, 360, ring_color, ring_thickness, cv2.LINE_AA)
                cv2.ellipse(frame, (cx, cy), ax_mid, 0, 0, 360, accent, 1, cv2.LINE_AA)
                cv2.ellipse(frame, (cx, cy), ax_bell, 0, 0, 360, accent, -1, cv2.LINE_AA)
                cv2.circle(frame, (cx, cy), 4, (30, 34, 44), -1, cv2.LINE_AA)
            else:
                rad = min(rx, ry)
                # Outer hardware rim + mesh drumhead ring
                cv2.circle(frame, (cx, cy), rad, ring_color, ring_thickness, cv2.LINE_AA)
                cv2.circle(frame, (cx, cy), max(10, int(rad * 0.82)), accent, 1, cv2.LINE_AA)
                if zone.id == "kick":
                    cv2.circle(frame, (cx, cy), max(8, int(rad * 0.36)), accent, 2, cv2.LINE_AA)
                    cv2.circle(frame, (cx, cy), max(4, int(rad * 0.14)), ring_color, -1, cv2.LINE_AA)
                else:
                    cv2.circle(frame, (cx, cy), max(6, int(rad * 0.22)), (65, 75, 102), 1, cv2.LINE_AA)

            # Expanding shockwave ripple animation synced to actual trigger time
            if strike_info is not None:
                event, expires_at = strike_info
                progress = max(0.0, min(1.0, 1.0 - (expires_at - now) / 0.25))
                ripple_r_grow = int(round(progress * 22))
                if is_cymbal:
                    r_axes = (ax_outer[0] + ripple_r_grow, ax_outer[1] + int(ripple_r_grow * 0.72))
                    cv2.ellipse(frame, (cx, cy), r_axes, 0, 0, 360, accent, 2, cv2.LINE_AA)
                else:
                    cv2.circle(frame, (cx, cy), rad + ripple_r_grow, accent, 2, cv2.LINE_AA)

            # Clear legible instrument badge centered at the lower rim of each pad
            lbl = zone.instrument.upper() if strike_info else zone.instrument
            (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 2 if strike_info else 1)
            lx = cx - tw // 2
            pad_bottom_y = (cy + max(16, int(ry * 0.72))) if is_cymbal else (cy + min(rx, ry))
            ly = min(height - 14, pad_bottom_y + th + 6)
            self._draw_panel(
                frame,
                (lx - 8, ly - th - 5),
                (lx + tw + 8, ly + 5),
                color=(16, 18, 30) if strike_info is None else (45, 36, 95),
                alpha=0.80,
            )
            cv2.putText(
                frame,
                lbl,
                (lx, ly),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                (255, 255, 255) if strike_info or is_hovered or is_selected else (225, 232, 245),
                2 if (strike_info or is_hovered or is_selected) else 1,
                cv2.LINE_AA,
            )

            if edit_layout_mode:
                cv2.line(frame, (cx - 8, cy), (cx + 8, cy), ring_color, 1, cv2.LINE_AA)
                cv2.line(frame, (cx, cy - 8), (cx, cy + 8), ring_color, 1, cv2.LINE_AA)
                cv2.circle(frame, (cx, cy), 12, ring_color, 1, cv2.LINE_AA)

            if strike_info is not None:
                event, _ = strike_info
                hit_tag = f"HIT {event.velocity}"
                (htw, hth), _ = cv2.getTextSize(hit_tag, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 2)
                cv2.putText(
                    frame,
                    hit_tag,
                    (cx - htw // 2, cy + hth // 2),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )

    def _draw_hand_skeleton(
        self,
        frame: np.ndarray,
        hand: ProcessedHand,
        color: Tuple[int, int, int],
        kin: Optional[GestureKinematics] = None,
    ) -> None:
        """Draw smooth luminous hand skeleton, cursor ring, and clean L/R wrist badge."""
        height, width = frame.shape[:2]
        pixel_points = [
            normalized_to_pixel(lm, width, height) for lm in hand.landmarks
        ]

        # Subtle outer glow behind bone segments for crisp studio look
        glow_color = tuple(max(40, c // 2) for c in color)
        for start_idx, end_idx in HAND_CONNECTIONS:
            cv2.line(
                frame,
                pixel_points[start_idx],
                pixel_points[end_idx],
                glow_color,
                4,
                cv2.LINE_AA,
            )
            cv2.line(
                frame,
                pixel_points[start_idx],
                pixel_points[end_idx],
                color,
                2,
                cv2.LINE_AA,
            )

        key_indices = {0, 4, 8, 12, 16, 20}
        for idx, point in enumerate(pixel_points):
            radius = 5 if idx in key_indices else 3
            cv2.circle(frame, point, radius, color, -1, cv2.LINE_AA)
            if idx in key_indices:
                cv2.circle(frame, point, radius + 2, (255, 255, 255), 1, cv2.LINE_AA)

        anchor = kin.strike_point if kin is not None else (
            hand.hand_center[0],
            hand.hand_center[1],
        )
        cx, cy = normalized_to_pixel((anchor[0], anchor[1], 0.0), width, height)
        cv2.circle(frame, (cx, cy), 14, color, 2, cv2.LINE_AA)
        cv2.circle(frame, (cx, cy), 4, (255, 255, 255), -1, cv2.LINE_AA)

        # Wrist badge kept low near wrist so it stays clear of face and pad label
        wx, wy = pixel_points[0]
        full_tag = f"{hand.handedness.upper()}"
        (tw, th), _ = cv2.getTextSize(full_tag, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 2)
        tx = max(8, min(width - tw - 16, wx - tw // 2))
        ty = min(height - 10, max(24, wy + 36))
        self._draw_panel(frame, (tx - 6, ty - th - 4), (tx + tw + 6, ty + 4), color=(18, 20, 32), alpha=0.78)
        cv2.putText(
            frame,
            full_tag,
            (tx, ty),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            color,
            2,
            cv2.LINE_AA,
        )

        # Clean motion trail arrow when actively striking
        if kin is not None and kin.speed > 0.08:
            scale = 0.085
            end_x = max(0, min(width - 1, int(round(cx + kin.vx * scale * width))))
            end_y = max(0, min(height - 1, int(round(cy + kin.vy * scale * height))))
            cv2.arrowedLine(
                frame,
                (cx, cy),
                (end_x, end_y),
                (255, 225, 95),
                2,
                cv2.LINE_AA,
                tipLength=0.32,
            )

    def _draw_hand_label_and_metrics(
        self,
        frame: np.ndarray,
        hand: ProcessedHand,
        metrics: Optional[MovementMetrics],
        kin: Optional[GestureKinematics],
        strike: Optional[StrikeDecision],
        prediction: Optional[ManagedPrediction],
        color: Tuple[int, int, int],
        card_index: int,
    ) -> None:
        """Render bottom status pills in classic OpenCV-only mode."""
        height, width = frame.shape[:2]
        margin = 14
        gap = 12
        panel_w = min(310, max(210, (width - 2 * margin - gap) // max(1, self.max_hands)))
        panel_h = 54
        x1 = margin + card_index * (panel_w + gap)
        if x1 + panel_w > width - margin:
            x1 = max(margin, width - panel_w - margin)
        y1 = max(110, height - panel_h - 10)
        y2 = y1 + panel_h

        self._draw_panel(frame, (x1, y1), (x1 + panel_w, y2), color=(18, 21, 32), alpha=0.80)
        cv2.rectangle(frame, (x1, y1), (x1 + panel_w, y2), color, 1, cv2.LINE_AA)

        speed = kin.speed if kin is not None else (metrics.speed if metrics is not None else 0.0)
        zone_name = (
            strike.zone.instrument
            if strike is not None and strike.zone is not None
            else "Ready"
        )
        cv2.putText(
            frame,
            f"{hand.handedness} Hand -> {zone_name}",
            (x1 + 10, y1 + 21),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
            cv2.LINE_AA,
        )
        if prediction is not None and prediction.predicted_label not in ("no_model", "no_strike"):
            sub = f"Confidence: {prediction.confidence:.0%}"
        else:
            sub = f"Speed: {speed:.2f}/s"
        cv2.putText(
            frame,
            sub,
            (x1 + 10, y1 + 42),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            (220, 228, 240),
            1,
            cv2.LINE_AA,
        )

    def render(
        self,
        frame_bgr: np.ndarray,
        processed_hands: Sequence[ProcessedHand],
        movement_metrics: Dict[str, MovementMetrics],
        fps: float,
        camera_status: str = "Connected",
        zones: Optional[Sequence[DrumZone]] = None,
        kinematics: Optional[Dict[str, GestureKinematics]] = None,
        strike_decisions: Optional[Dict[str, StrikeDecision]] = None,
        active_strikes: Optional[Dict[str, Tuple[GestureEvent, float]]] = None,
        latest_event: Optional[GestureEvent] = None,
        event_count: int = 0,
        calibration_info: Optional[dict] = None,
        latency_ms: Optional[float] = None,
        zone_scale: Optional[float] = None,
        ml_status: Optional[str] = None,
        ml_predictions: Optional[Dict[str, ManagedPrediction]] = None,
        classifications: Optional[Dict[str, ClassificationResult]] = None,
        osc_status: Optional[str] = None,
        studio_mode: bool = False,
        highlighted_zone_id: Optional[str] = None,
        swap_target_zone_id: Optional[str] = None,
        edit_layout_mode: bool = False,
    ) -> np.ndarray:
        """Render drum kit pads, hit ripples, and hand tracking onto frame_bgr."""
        canvas = frame_bgr.copy()
        height, width = canvas.shape[:2]

        active_strikes = active_strikes or {}
        strike_decisions = strike_decisions or {}
        kinematics = kinematics or {}
        ml_predictions = ml_predictions or {}
        classifications = classifications or {}

        candidate_zone_ids = {
            decision.zone.id
            for decision in strike_decisions.values()
            if decision.zone is not None
            and decision.state in (StrikeState.STRIKE_CANDIDATE, StrikeState.STRIKE_DETECTED)
        }
        hovered_zone_ids = {
            decision.zone.id
            for decision in strike_decisions.values()
            if decision.zone is not None
        }
        if zones:
            scale = self.zone_scale if zone_scale is None else zone_scale
            for kin in kinematics.values():
                for z in zones:
                    if z.contains(kin.strike_point[0], kin.strike_point[1], zone_scale=scale):
                        hovered_zone_ids.add(z.id)

            self._draw_drum_zones(
                canvas,
                zones=zones,
                active_strikes=active_strikes,
                candidate_zone_ids=candidate_zone_ids,
                zone_scale=scale,
                hovered_zone_ids=hovered_zone_ids,
                highlighted_zone_id=highlighted_zone_id,
                swap_target_zone_id=swap_target_zone_id,
                edit_layout_mode=edit_layout_mode,
            )

        if not studio_mode:
            fps_text = f"{fps:.1f} FPS" if self.display_fps else "FPS Off"
            hud_text = (
                f"GestureDrum Studio | {fps_text} | Hits: {event_count}"
                if latest_event is None
                else f"Hit: {latest_event.instrument} (Vel {latest_event.velocity}) | {fps_text}"
            )
            self._draw_panel(canvas, (12, 8), (min(width - 12, 560), 42), color=(16, 19, 32), alpha=0.80)
            cv2.putText(
                canvas,
                hud_text,
                (22, 31),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (245, 248, 255),
                1,
                cv2.LINE_AA,
            )

        if not processed_hands:
            if not studio_mode:
                msg = "Show 1 or 2 hands in front of your camera to start playing"
                pill_w = min(width - 24, 500)
                px1 = (width - pill_w) // 2
                py1 = max(60, height - 44)
                self._draw_panel(canvas, (px1, py1), (px1 + pill_w, py1 + 32), color=(18, 22, 34), alpha=0.82)
                cv2.putText(
                    canvas,
                    msg,
                    (px1 + 16, py1 + 21),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45 if width >= 720 else 0.39,
                    (220, 232, 255),
                    1,
                    cv2.LINE_AA,
                )
            return canvas

        for idx, hand in enumerate(processed_hands):
            color = HAND_COLORS.get(hand.handedness, HAND_COLORS["Unknown"])
            kin = kinematics.get(hand.hand_id)
            self._draw_hand_skeleton(canvas, hand, color, kin=kin)
            if not studio_mode:
                self._draw_hand_label_and_metrics(
                    canvas,
                    hand,
                    movement_metrics.get(hand.hand_id),
                    kin,
                    strike_decisions.get(hand.hand_id),
                    ml_predictions.get(hand.hand_id),
                    color,
                    card_index=idx,
                )

        return canvas
