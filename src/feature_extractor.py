"""Feature extraction for tabular (RF/SVM) and sequential (LSTM/GRU) gesture models."""

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.landmark_processor import EXPECTED_LANDMARK_COUNT, PALM_CENTER_INDICES

FEATURE_SCHEMA_VERSION = "1.0.0"

SEQUENCE_FEATURE_NAMES: Tuple[str, ...] = (
    # A. Position features (normalized & palm-relative)
    "wrist_x",
    "wrist_y",
    "palm_center_x",
    "palm_center_y",
    "index_tip_x",
    "index_tip_y",
    "hand_center_x",
    "hand_center_y",
    "rel_thumb_x",
    "rel_thumb_y",
    "rel_index_x",
    "rel_index_y",
    "rel_middle_x",
    "rel_middle_y",
    "rel_ring_x",
    "rel_ring_y",
    "rel_pinky_x",
    "rel_pinky_y",
    # B. Movement features
    "dx",
    "dy",
    "step_distance",
    "vx",
    "vy",
    "speed",
    "ax",
    "ay",
    "acceleration",
    "dir_sin",
    "dir_cos",
    "movement_duration_s",
    # D. Hand identity & geometry features (scale-normalized)
    "hand_is_right",
    "wrist_to_thumb_dist",
    "wrist_to_index_dist",
    "wrist_to_middle_dist",
    "wrist_to_ring_dist",
    "wrist_to_pinky_dist",
    "palm_width",
    "palm_aspect",
)

TABULAR_FEATURE_NAMES: Tuple[str, ...] = (
    # Start, end, mean position (C + A)
    "start_x",
    "start_y",
    "end_x",
    "end_y",
    "mean_x",
    "mean_y",
    "mean_wrist_x",
    "mean_wrist_y",
    "mean_index_x",
    "mean_index_y",
    # C. Gesture trajectory & summary movement features
    "net_dx",
    "net_dy",
    "net_distance",
    "total_distance_travelled",
    "trajectory_straightness",
    "strike_dir_sin",
    "strike_dir_cos",
    "downward_ratio",
    "max_speed",
    "mean_speed",
    "final_speed",
    "max_vy",
    "min_vy",
    "max_acceleration",
    "mean_acceleration",
    "max_downward_accel",
    "duration_s",
    # D. Hand identity & normalized geometry summaries
    "hand_is_right",
    "mean_wrist_to_thumb_dist",
    "mean_wrist_to_index_dist",
    "mean_wrist_to_middle_dist",
    "mean_wrist_to_ring_dist",
    "mean_wrist_to_pinky_dist",
    "mean_palm_aspect",
    "mean_rel_index_x",
    "mean_rel_index_y",
    "mean_rel_middle_x",
    "mean_rel_middle_y",
)


def _dist2d(a: Sequence[float], b: Sequence[float]) -> float:
    return math.hypot(float(a[0]) - float(b[0]), float(a[1]) - float(b[1]))


def _compute_palm_center(landmarks: Sequence[Sequence[float]]) -> Tuple[float, float]:
    xs = [float(landmarks[idx][0]) for idx in PALM_CENTER_INDICES]
    ys = [float(landmarks[idx][1]) for idx in PALM_CENTER_INDICES]
    return sum(xs) / len(xs), sum(ys) / len(ys)


class FeatureExtractor:
    """Extracts resolution-independent sequence and tabular gesture features."""

    def __init__(
        self,
        sequence_window_size: int = 12,
        sequence_stride: int = 2,
        moving_speed_threshold: float = 0.08,
    ) -> None:
        if sequence_window_size < 2:
            raise ValueError("sequence_window_size must be >= 2.")
        if sequence_stride < 1:
            raise ValueError("sequence_stride must be >= 1.")
        self.sequence_window_size = sequence_window_size
        self.sequence_stride = sequence_stride
        self.moving_speed_threshold = moving_speed_threshold

    def extract_sequence_matrix(
        self,
        frames: Sequence[Dict[str, Any]],
    ) -> np.ndarray:
        """Convert chronological frame dicts into shape (T, len(SEQUENCE_FEATURE_NAMES))."""
        if not frames:
            return np.zeros((0, len(SEQUENCE_FEATURE_NAMES)), dtype=np.float32)

        rows: List[List[float]] = []
        prev_anchor: Optional[Tuple[float, float]] = None
        prev_vx = 0.0
        prev_vy = 0.0
        prev_ts: Optional[float] = None
        duration_s = 0.0

        for frame in frames:
            landmarks = frame.get("landmarks")
            if not landmarks or len(landmarks) != EXPECTED_LANDMARK_COUNT:
                continue

            wrist = landmarks[0]
            thumb_tip = landmarks[4]
            index_mcp = landmarks[5]
            index_tip = landmarks[8]
            middle_mcp = landmarks[9]
            middle_tip = landmarks[12]
            ring_tip = landmarks[16]
            pinky_mcp = landmarks[17]
            pinky_tip = landmarks[20]

            palm_x, palm_y = _compute_palm_center(landmarks)
            anchor = (
                0.50 * palm_x + 0.25 * float(index_tip[0]) + 0.25 * float(middle_tip[0]),
                0.50 * palm_y + 0.25 * float(index_tip[1]) + 0.25 * float(middle_tip[1]),
            )

            # Scale reference: wrist to middle MCP (avoids camera-distance bias)
            palm_scale = max(1e-4, _dist2d(wrist, middle_mcp))
            palm_width = _dist2d(index_mcp, pinky_mcp) / palm_scale
            palm_aspect = palm_width

            rel_thumb_x = (float(thumb_tip[0]) - float(wrist[0])) / palm_scale
            rel_thumb_y = (float(thumb_tip[1]) - float(wrist[1])) / palm_scale
            rel_index_x = (float(index_tip[0]) - float(wrist[0])) / palm_scale
            rel_index_y = (float(index_tip[1]) - float(wrist[1])) / palm_scale
            rel_middle_x = (float(middle_tip[0]) - float(wrist[0])) / palm_scale
            rel_middle_y = (float(middle_tip[1]) - float(wrist[1])) / palm_scale
            rel_ring_x = (float(ring_tip[0]) - float(wrist[0])) / palm_scale
            rel_ring_y = (float(ring_tip[1]) - float(wrist[1])) / palm_scale
            rel_pinky_x = (float(pinky_tip[0]) - float(wrist[0])) / palm_scale
            rel_pinky_y = (float(pinky_tip[1]) - float(wrist[1])) / palm_scale

            w_thumb = _dist2d(wrist, thumb_tip) / palm_scale
            w_index = _dist2d(wrist, index_tip) / palm_scale
            w_middle = _dist2d(wrist, middle_tip) / palm_scale
            w_ring = _dist2d(wrist, ring_tip) / palm_scale
            w_pinky = _dist2d(wrist, pinky_tip) / palm_scale

            ts = float(frame.get("timestamp", 0.0))
            if prev_anchor is None or prev_ts is None:
                dx, dy, step_dist = 0.0, 0.0, 0.0
                vx, vy, speed = 0.0, 0.0, 0.0
                ax, ay, accel = 0.0, 0.0, 0.0
                dir_sin, dir_cos = 0.0, 0.0
            else:
                dt = max(1e-4, ts - prev_ts)
                dx = anchor[0] - prev_anchor[0]
                dy = anchor[1] - prev_anchor[1]
                step_dist = math.hypot(dx, dy)

                # Prefer recorded kinematics if present, otherwise derive from timestamps.
                vx = float(frame["vx"]) if "vx" in frame and frame["vx"] is not None else (dx / dt)
                vy = float(frame["vy"]) if "vy" in frame and frame["vy"] is not None else (dy / dt)
                speed = math.hypot(vx, vy)

                ax = float(frame["ax"]) if "ax" in frame and frame["ax"] is not None else ((vx - prev_vx) / dt)
                ay = float(frame["ay"]) if "ay" in frame and frame["ay"] is not None else ((vy - prev_vy) / dt)
                accel = math.hypot(ax, ay)

                if step_dist > 1e-6:
                    dir_sin = dy / step_dist
                    dir_cos = dx / step_dist
                else:
                    dir_sin, dir_cos = 0.0, 0.0

                if speed > self.moving_speed_threshold:
                    duration_s += dt
                else:
                    duration_s = 0.0

            hand_str = str(frame.get("hand", "Right")).strip().lower()
            hand_is_right = 1.0 if hand_str == "right" else 0.0

            rows.append(
                [
                    float(wrist[0]),
                    float(wrist[1]),
                    palm_x,
                    palm_y,
                    float(index_tip[0]),
                    float(index_tip[1]),
                    anchor[0],
                    anchor[1],
                    rel_thumb_x,
                    rel_thumb_y,
                    rel_index_x,
                    rel_index_y,
                    rel_middle_x,
                    rel_middle_y,
                    rel_ring_x,
                    rel_ring_y,
                    rel_pinky_x,
                    rel_pinky_y,
                    dx,
                    dy,
                    step_dist,
                    vx,
                    vy,
                    speed,
                    ax,
                    ay,
                    accel,
                    dir_sin,
                    dir_cos,
                    duration_s,
                    hand_is_right,
                    w_thumb,
                    w_index,
                    w_middle,
                    w_ring,
                    w_pinky,
                    palm_width,
                    palm_aspect,
                ]
            )

            prev_anchor = anchor
            prev_vx = vx
            prev_vy = vy
            prev_ts = ts

        if not rows:
            return np.zeros((0, len(SEQUENCE_FEATURE_NAMES)), dtype=np.float32)

        return np.asarray(rows, dtype=np.float32)

    def summarize_sequence_window(self, seq_matrix: np.ndarray) -> np.ndarray:
        """Aggregate a (T, F_seq) sequence window into a fixed tabular feature vector."""
        if seq_matrix.ndim != 2 or seq_matrix.shape[0] == 0:
            return np.zeros((len(TABULAR_FEATURE_NAMES),), dtype=np.float32)

        idx = {name: i for i, name in enumerate(SEQUENCE_FEATURE_NAMES)}

        hx = seq_matrix[:, idx["hand_center_x"]]
        hy = seq_matrix[:, idx["hand_center_y"]]
        wx = seq_matrix[:, idx["wrist_x"]]
        wy = seq_matrix[:, idx["wrist_y"]]
        ix = seq_matrix[:, idx["index_tip_x"]]
        iy = seq_matrix[:, idx["index_tip_y"]]

        start_x, start_y = float(hx[0]), float(hy[0])
        end_x, end_y = float(hx[-1]), float(hy[-1])
        net_dx = end_x - start_x
        net_dy = end_y - start_y
        net_dist = math.hypot(net_dx, net_dy)

        step_dists = seq_matrix[:, idx["step_distance"]]
        total_dist = float(np.sum(step_dists))
        straightness = (net_dist / total_dist) if total_dist > 1e-6 else 0.0

        if net_dist > 1e-6:
            strike_sin = net_dy / net_dist
            strike_cos = net_dx / net_dist
        else:
            strike_sin, strike_cos = 0.0, 0.0

        vy = seq_matrix[:, idx["vy"]]
        vx = seq_matrix[:, idx["vx"]]
        downward_frames = float(np.mean(vy > 0.0))

        speed = seq_matrix[:, idx["speed"]]
        accel = seq_matrix[:, idx["acceleration"]]
        ay = seq_matrix[:, idx["ay"]]
        dur = float(np.max(seq_matrix[:, idx["movement_duration_s"]]))

        return np.asarray(
            [
                start_x,
                start_y,
                end_x,
                end_y,
                float(np.mean(hx)),
                float(np.mean(hy)),
                float(np.mean(wx)),
                float(np.mean(wy)),
                float(np.mean(ix)),
                float(np.mean(iy)),
                net_dx,
                net_dy,
                net_dist,
                total_dist,
                straightness,
                strike_sin,
                strike_cos,
                downward_frames,
                float(np.max(speed)),
                float(np.mean(speed)),
                float(speed[-1]),
                float(np.max(vy)),
                float(np.min(vy)),
                float(np.max(accel)),
                float(np.mean(accel)),
                float(np.max(np.maximum(0.0, ay))),
                dur,
                float(seq_matrix[-1, idx["hand_is_right"]]),
                float(np.mean(seq_matrix[:, idx["wrist_to_thumb_dist"]])),
                float(np.mean(seq_matrix[:, idx["wrist_to_index_dist"]])),
                float(np.mean(seq_matrix[:, idx["wrist_to_middle_dist"]])),
                float(np.mean(seq_matrix[:, idx["wrist_to_ring_dist"]])),
                float(np.mean(seq_matrix[:, idx["wrist_to_pinky_dist"]])),
                float(np.mean(seq_matrix[:, idx["palm_aspect"]])),
                float(np.mean(seq_matrix[:, idx["rel_index_x"]])),
                float(np.mean(seq_matrix[:, idx["rel_index_y"]])),
                float(np.mean(seq_matrix[:, idx["rel_middle_x"]])),
                float(np.mean(seq_matrix[:, idx["rel_middle_y"]])),
            ],
            dtype=np.float32,
        )

    def extract_windows_from_sequence(
        self,
        sequence: Dict[str, Any],
    ) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """Slice a sequence dict into padded/windowed tabular & sequence samples."""
        seq_matrix = self.extract_sequence_matrix(sequence["frames"])
        if seq_matrix.shape[0] < 2:
            return (
                np.zeros((0, len(TABULAR_FEATURE_NAMES)), dtype=np.float32),
                np.zeros(
                    (0, self.sequence_window_size, len(SEQUENCE_FEATURE_NAMES)),
                    dtype=np.float32,
                ),
                [],
            )

        label = str(sequence["gesture_label"])
        win_len = self.sequence_window_size
        stride = self.sequence_stride

        tabular_windows: List[np.ndarray] = []
        seq_windows: List[np.ndarray] = []
        labels: List[str] = []

        n_frames = seq_matrix.shape[0]
        if n_frames <= win_len:
            padded = self.pad_or_truncate(seq_matrix, win_len)
            seq_windows.append(padded)
            tabular_windows.append(self.summarize_sequence_window(seq_matrix))
            labels.append(label)
        else:
            for start in range(0, n_frames - win_len + 1, stride):
                chunk = seq_matrix[start : start + win_len]
                seq_windows.append(chunk)
                tabular_windows.append(self.summarize_sequence_window(chunk))
                labels.append(label)
            # Ensure tail frames of the strike are included.
            if (n_frames - win_len) % stride != 0:
                chunk = seq_matrix[-win_len:]
                seq_windows.append(chunk)
                tabular_windows.append(self.summarize_sequence_window(chunk))
                labels.append(label)

        return (
            np.asarray(tabular_windows, dtype=np.float32),
            np.asarray(seq_windows, dtype=np.float32),
            labels,
        )

    @staticmethod
    def pad_or_truncate(
        seq_matrix: np.ndarray,
        target_length: int,
    ) -> np.ndarray:
        """Left-pad shorter sequences with initial pose or keep most recent frames."""
        n_frames, n_features = seq_matrix.shape
        if n_frames == target_length:
            return seq_matrix.astype(np.float32)
        if n_frames > target_length:
            return seq_matrix[-target_length:].astype(np.float32)
        pad_count = target_length - n_frames
        pad_block = np.repeat(seq_matrix[:1], pad_count, axis=0)
        return np.vstack([pad_block, seq_matrix]).astype(np.float32)
