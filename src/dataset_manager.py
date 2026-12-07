"""Dataset loading, quality validation, balancing diagnostics, and reporting."""

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from config.settings import GESTURE_LABELS
from src.landmark_processor import EXPECTED_LANDMARK_COUNT

REQUIRED_RECORD_FIELDS = (
    "session_id",
    "sequence_id",
    "timestamp",
    "gesture_label",
    "hand",
    "landmarks",
)


@dataclass(frozen=True)
class DatasetReport:
    """Quality and class-distribution summary for a loaded gesture dataset."""

    total_records: int
    valid_records: int
    invalid_records: int
    duplicate_records: int
    missing_value_records: int
    invalid_landmark_records: int
    num_sessions: int
    num_sequences: int
    frame_counts_by_class: Dict[str, int]
    sequence_counts_by_class: Dict[str, int]
    imbalanced_classes: List[str]
    insufficient_classes: List[str]
    is_balanced: bool
    is_sufficient_for_reliable_model: bool
    warnings: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class DatasetManager:
    """Loads, validates, inspects, and summarizes recorded gesture datasets."""

    def __init__(
        self,
        expected_labels: Sequence[str] = GESTURE_LABELS,
        min_sequences_per_class: int = 100,
        imbalance_ratio_threshold: float = 2.0,
    ) -> None:
        self.expected_labels = tuple(expected_labels)
        self.min_sequences_per_class = min_sequences_per_class
        self.imbalance_ratio_threshold = imbalance_ratio_threshold

    @staticmethod
    def _has_valid_landmarks(landmarks: Any) -> bool:
        if not isinstance(landmarks, list) or len(landmarks) != EXPECTED_LANDMARK_COUNT:
            return False
        for pt in landmarks:
            if not isinstance(pt, (list, tuple)) or len(pt) != 3:
                return False
            if not all(
                isinstance(v, (int, float)) and math.isfinite(float(v))
                for v in pt
            ):
                return False
            if not (-0.25 <= float(pt[0]) <= 1.25 and -0.25 <= float(pt[1]) <= 1.25):
                return False
        return True

    def load_records(
        self,
        dataset_path_or_dir: Path,
    ) -> Tuple[List[Dict[str, Any]], DatasetReport]:
        """Load JSONL dataset files, validate quality, and deduplicate records."""
        target = Path(dataset_path_or_dir)
        if not target.exists():
            raise FileNotFoundError(f"Dataset path not found: '{target}'")

        files = (
            [target]
            if target.is_file()
            else sorted(target.glob("*.jsonl"))
        )

        total_records = 0
        missing_value_records = 0
        invalid_landmark_records = 0
        duplicate_records = 0
        valid_records: List[Dict[str, Any]] = []
        seen_keys = set()

        for file_path in files:
            with file_path.open("r", encoding="utf-8") as handle:
                for raw_line in handle:
                    stripped = raw_line.strip()
                    if not stripped:
                        continue
                    total_records += 1
                    try:
                        rec = json.loads(stripped)
                    except json.JSONDecodeError:
                        missing_value_records += 1
                        continue

                    if not isinstance(rec, dict) or any(
                        rec.get(field) is None for field in REQUIRED_RECORD_FIELDS
                    ):
                        missing_value_records += 1
                        continue

                    label = str(rec["gesture_label"]).strip().lower()
                    if label not in self.expected_labels:
                        missing_value_records += 1
                        continue
                    rec["gesture_label"] = label

                    if not self._has_valid_landmarks(rec["landmarks"]):
                        invalid_landmark_records += 1
                        continue

                    try:
                        ts = float(rec["timestamp"])
                    except (TypeError, ValueError):
                        missing_value_records += 1
                        continue
                    if not math.isfinite(ts):
                        missing_value_records += 1
                        continue

                    dedup_key = (
                        str(rec["session_id"]),
                        str(rec["sequence_id"]),
                        str(rec["hand"]),
                        round(ts, 6),
                    )
                    if dedup_key in seen_keys:
                        duplicate_records += 1
                        continue
                    seen_keys.add(dedup_key)

                    valid_records.append(rec)

        report = self.analyze_records(
            valid_records=valid_records,
            total_records=total_records,
            missing_value_records=missing_value_records,
            invalid_landmark_records=invalid_landmark_records,
            duplicate_records=duplicate_records,
        )
        return valid_records, report

    def analyze_records(
        self,
        valid_records: Sequence[Dict[str, Any]],
        total_records: Optional[int] = None,
        missing_value_records: int = 0,
        invalid_landmark_records: int = 0,
        duplicate_records: int = 0,
    ) -> DatasetReport:
        """Compute class distributions, balance checks, and sufficiency warnings."""
        frame_counts = Counter({lbl: 0 for lbl in self.expected_labels})
        seq_ids_by_class: Dict[str, set] = defaultdict(set)
        sessions = set()
        sequences = set()

        for rec in valid_records:
            lbl = rec["gesture_label"]
            frame_counts[lbl] += 1
            seq_key = (str(rec["session_id"]), str(rec["sequence_id"]), str(rec["hand"]))
            seq_ids_by_class[lbl].add(seq_key)
            sessions.add(str(rec["session_id"]))
            sequences.add(seq_key)

        seq_counts = {
            lbl: len(seq_ids_by_class[lbl]) for lbl in self.expected_labels
        }
        non_zero_seq = [c for c in seq_counts.values() if c > 0]
        max_seq = max(non_zero_seq) if non_zero_seq else 0

        insufficient_classes = [
            lbl
            for lbl, cnt in seq_counts.items()
            if cnt < self.min_sequences_per_class
        ]
        imbalanced_classes = [
            lbl
            for lbl, cnt in seq_counts.items()
            if cnt == 0 or (max_seq > 0 and (max_seq / max(1, cnt)) > self.imbalance_ratio_threshold)
        ]

        warnings: List[str] = []
        if not valid_records:
            warnings.append("Dataset contains zero valid records.")
        if len(sessions) < 2:
            warnings.append(
                f"Only {len(sessions)} recording session(s) found; at least 2-3 independent "
                "sessions are required for leakage-free train/val/test evaluation."
            )
        if insufficient_classes:
            warnings.append(
                f"Insufficient gesture sequences (< {self.min_sequences_per_class}) for classes: "
                f"{insufficient_classes}. Do not treat resulting metrics as production accuracy."
            )
        if imbalanced_classes:
            warnings.append(
                f"Class imbalance detected (ratio > {self.imbalance_ratio_threshold:.1f}x) for: "
                f"{imbalanced_classes}."
            )
        if duplicate_records > 0:
            warnings.append(f"Removed {duplicate_records} duplicate record(s).")
        if invalid_landmark_records > 0:
            warnings.append(
                f"Rejected {invalid_landmark_records} record(s) with invalid landmarks."
            )

        total = len(valid_records) if total_records is None else total_records
        invalid_total = missing_value_records + invalid_landmark_records

        return DatasetReport(
            total_records=total,
            valid_records=len(valid_records),
            invalid_records=invalid_total,
            duplicate_records=duplicate_records,
            missing_value_records=missing_value_records,
            invalid_landmark_records=invalid_landmark_records,
            num_sessions=len(sessions),
            num_sequences=len(sequences),
            frame_counts_by_class=dict(frame_counts),
            sequence_counts_by_class=seq_counts,
            imbalanced_classes=imbalanced_classes,
            insufficient_classes=insufficient_classes,
            is_balanced=(len(imbalanced_classes) == 0 and len(valid_records) > 0),
            is_sufficient_for_reliable_model=(
                len(insufficient_classes) == 0 and len(sessions) >= 3
            ),
            warnings=warnings,
        )

    def group_sequences(
        self,
        records: Sequence[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """Group flat frame records into chronologically sorted gesture sequences."""
        grouped: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = defaultdict(list)
        for rec in records:
            key = (str(rec["session_id"]), str(rec["sequence_id"]), str(rec["hand"]))
            grouped[key].append(rec)

        sequences: List[Dict[str, Any]] = []
        for (session_id, sequence_id, hand), frames in grouped.items():
            frames_sorted = sorted(frames, key=lambda r: float(r["timestamp"]))
            sequences.append(
                {
                    "session_id": session_id,
                    "participant_id": str(frames_sorted[0].get("participant_id", "default")),
                    "sequence_id": sequence_id,
                    "hand": hand,
                    "gesture_label": frames_sorted[0]["gesture_label"],
                    "frames": frames_sorted,
                }
            )
        return sequences

    def save_report(
        self,
        report: DatasetReport,
        output_dir: Path,
        prefix: str = "dataset_summary",
    ) -> Tuple[Path, Path]:
        """Write JSON and human-readable Markdown dataset summary reports."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        json_path = out / f"{prefix}.json"
        md_path = out / f"{prefix}.md"

        json_path.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")

        lines = [
            "# GestureDrum Vision — Dataset Quality Report",
            "",
            f"- **Total Records:** {report.total_records}",
            f"- **Valid Records:** {report.valid_records}",
            f"- **Rejected Invalid:** {report.invalid_records}",
            f"- **Duplicates Removed:** {report.duplicate_records}",
            f"- **Recording Sessions:** {report.num_sessions}",
            f"- **Gesture Sequences:** {report.num_sequences}",
            f"- **Balanced:** {report.is_balanced}",
            f"- **Sufficient for Reliable Evaluation:** {report.is_sufficient_for_reliable_model}",
            "",
            "## Class Distribution",
            "",
            "| Gesture Label | Sequences | Frames |",
            "| --- | ---: | ---: |",
        ]
        for lbl in self.expected_labels:
            lines.append(
                f"| `{lbl}` | {report.sequence_counts_by_class.get(lbl, 0)} | "
                f"{report.frame_counts_by_class.get(lbl, 0)} |"
            )
        if report.warnings:
            lines.extend(["", "## Warnings", ""])
            for w in report.warnings:
                lines.append(f"- {w}")

        md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return json_path, md_path
