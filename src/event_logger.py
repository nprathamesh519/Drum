"""JSON Lines (JSONL) event logger for downstream audio/JUCE consumption."""

from datetime import datetime
import json
from pathlib import Path
from typing import List, Optional

from src.event_manager import GestureEvent


class EventLogger:
    """Appends GestureEvent records as JSON Lines in data/recordings/."""

    def __init__(
        self,
        output_dir: Path,
        filename: Optional[str] = None,
        flush_every_event: bool = True,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        if filename is None:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"gesture_events_{stamp}.jsonl"

        self.log_path = self.output_dir / filename
        self.flush_every_event = flush_every_event
        self._file = self.log_path.open("a", encoding="utf-8")
        self.logged_count = 0

    def log(self, event: GestureEvent) -> None:
        """Write a single GestureEvent as one JSON Line."""
        if self._file.closed:
            raise RuntimeError("Cannot write to a closed EventLogger.")
        line = json.dumps(event.to_dict(), separators=(",", ": "))
        self._file.write(line + "\n")
        if self.flush_every_event:
            self._file.flush()
        self.logged_count += 1

    @staticmethod
    def read_jsonl(log_path: Path) -> List[dict]:
        """Read all JSON Lines records from a log file."""
        path = Path(log_path)
        if not path.exists():
            return []
        records: List[dict] = []
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                stripped = line.strip()
                if stripped:
                    records.append(json.loads(stripped))
        return records

    def close(self) -> None:
        """Flush and close the underlying log file safely."""
        if hasattr(self, "_file") and self._file is not None and not self._file.closed:
            self._file.flush()
            self._file.close()

    def __enter__(self) -> "EventLogger":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
