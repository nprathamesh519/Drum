"""Virtual drum zone configuration and trajectory-aware zone mapping."""

from dataclasses import dataclass, replace
import json
import math
from pathlib import Path
import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple


DEFAULT_RIGHT_HANDED_POSITIONS: Dict[str, Tuple[float, float]] = {
    "crash_cymbal": (0.16, 0.28),
    "high_tom": (0.39, 0.30),
    "low_tom": (0.61, 0.30),
    "ride_cymbal": (0.84, 0.28),
    "hi_hat": (0.22, 0.60),
    "snare": (0.50, 0.60),
    "kick": (0.78, 0.60),
}

LEFT_HANDED_POSITIONS: Dict[str, Tuple[float, float]] = {
    zid: (round(1.0 - x, 4), y)
    for zid, (x, y) in DEFAULT_RIGHT_HANDED_POSITIONS.items()
}


@dataclass(frozen=True)
class DrumZone:
    """Normalized rectangular virtual drum pad mapped to a MIDI note."""

    id: str
    instrument: str
    midi_note: int
    x: float
    y: float
    width: float
    height: float
    assigned_hand: Optional[str] = None
    enabled: bool = True

    def __post_init__(self) -> None:
        if not self.id or not self.instrument:
            raise ValueError("DrumZone id and instrument must be non-empty.")
        if not 0 <= self.midi_note <= 127:
            raise ValueError(
                f"DrumZone '{self.id}' midi_note must be in [0, 127], got {self.midi_note}"
            )
        if self.width <= 0.0 or self.height <= 0.0:
            raise ValueError(
                f"DrumZone '{self.id}' width and height must be positive."
            )

    def bounds(
        self,
        zone_scale: float = 1.0,
    ) -> Tuple[float, float, float, float]:
        """Return clamped (x_min, y_min, x_max, y_max) normalized bounds."""
        half_w = (self.width * zone_scale) / 2.0
        half_h = (self.height * zone_scale) / 2.0
        return (
            max(0.0, self.x - half_w),
            max(0.0, self.y - half_h),
            min(1.0, self.x + half_w),
            min(1.0, self.y + half_h),
        )

    def contains(
        self,
        px: float,
        py: float,
        zone_scale: float = 1.0,
    ) -> bool:
        """Return True if normalized point (px, py) lies inside this zone."""
        x_min, y_min, x_max, y_max = self.bounds(zone_scale=zone_scale)
        return x_min <= px <= x_max and y_min <= py <= y_max

    def intersects_segment(
        self,
        p1: Tuple[float, float],
        p2: Tuple[float, float],
        zone_scale: float = 1.0,
    ) -> Optional[float]:
        """Return entry parameter t in [0, 1] if segment p1->p2 hits this zone."""
        x_min, y_min, x_max, y_max = self.bounds(zone_scale=zone_scale)
        dx = p2[0] - p1[0]
        dy = p2[1] - p1[1]

        t0 = 0.0
        t1 = 1.0

        for p, q in (
            (-dx, p1[0] - x_min),
            (dx, x_max - p1[0]),
            (-dy, p1[1] - y_min),
            (dy, y_max - p1[1]),
        ):
            if abs(p) < 1e-12:
                if q < 0.0:
                    return None
            else:
                r = q / p
                if p < 0.0:
                    if r > t1:
                        return None
                    if r > t0:
                        t0 = r
                else:
                    if r < t0:
                        return None
                    if r < t1:
                        t1 = r

        return t0

    def matches_hand(self, hand: Optional[str]) -> bool:
        """Check whether this zone allows the given hand label."""
        if not self.enabled:
            return False
        if self.assigned_hand is None or hand is None:
            return True
        return self.assigned_hand.strip().lower() == hand.strip().lower()


class DrumZoneMapper:
    """Maps normalized hand positions and trajectories to virtual drum zones."""

    def __init__(
        self,
        zones: Sequence[DrumZone],
        zone_scale: float = 1.0,
        active_preset: str = "custom",
        saved_presets: Optional[Dict[str, Dict[str, Tuple[float, float]]]] = None,
    ) -> None:
        if zone_scale <= 0.0:
            raise ValueError(f"zone_scale must be > 0, got {zone_scale}")

        seen_ids = set()
        for zone in zones:
            if zone.id in seen_ids:
                raise ValueError(f"Duplicate drum zone id: '{zone.id}'")
            seen_ids.add(zone.id)

        self._lock = threading.RLock()
        self.zones: List[DrumZone] = list(zones)
        self.zone_scale = zone_scale
        self.active_preset: str = str(active_preset or "custom")
        self.saved_presets: Dict[str, Dict[str, Tuple[float, float]]] = {
            "right_handed": dict(DEFAULT_RIGHT_HANDED_POSITIONS),
            "left_handed": dict(LEFT_HANDED_POSITIONS),
        }
        if saved_presets:
            for preset_key, pos_map in saved_presets.items():
                self.saved_presets[str(preset_key)] = {
                    str(zid): (float(xy[0]), float(xy[1]))
                    for zid, xy in pos_map.items()
                }

    @classmethod
    def from_json(
        cls,
        json_path: Path,
        zone_scale: float = 1.0,
    ) -> "DrumZoneMapper":
        """Load drum zone definitions from a JSON configuration file."""
        path = Path(json_path)
        if not path.exists():
            raise FileNotFoundError(
                f"Drum mapping configuration file not found: '{path}'"
            )

        data = json.loads(path.read_text(encoding="utf-8"))
        raw_zones = data.get("zones", [])
        if not isinstance(raw_zones, list) or not raw_zones:
            raise ValueError(
                f"Drum mapping JSON '{path}' must contain a non-empty 'zones' list."
            )

        zones = [
            DrumZone(
                id=str(item["id"]),
                instrument=str(item["instrument"]),
                midi_note=int(item["midi_note"]),
                x=float(item["x"]),
                y=float(item["y"]),
                width=float(item["width"]),
                height=float(item["height"]),
                assigned_hand=item.get("assigned_hand"),
                enabled=bool(item.get("enabled", True)),
            )
            for item in raw_zones
        ]
        raw_presets = data.get("presets")
        parsed_presets: Dict[str, Dict[str, Tuple[float, float]]] = {}
        if isinstance(raw_presets, dict):
            for key, mapping in raw_presets.items():
                if isinstance(mapping, dict):
                    parsed_presets[str(key)] = {
                        str(zid): (float(pos["x"]), float(pos["y"]))
                        if isinstance(pos, dict)
                        else (float(pos[0]), float(pos[1]))
                        for zid, pos in mapping.items()
                    }
        active_preset = str(data.get("active_preset", "custom"))
        return cls(
            zones=zones,
            zone_scale=zone_scale,
            active_preset=active_preset,
            saved_presets=parsed_presets,
        )

    def get_zone_by_id(self, zone_id: str) -> Optional[DrumZone]:
        """Look up a drum zone by its unique identifier."""
        with self._lock:
            zones = self.zones
        for zone in zones:
            if zone.id == zone_id:
                return zone
        return None

    def get_zones_snapshot(self) -> List[DrumZone]:
        """Return a thread-safe shallow copy of current drum zones."""
        with self._lock:
            return list(self.zones)

    def replace_zones(self, zones: Sequence[DrumZone]) -> List[DrumZone]:
        """Validate and atomically replace active drum zones."""
        seen_ids = set()
        new_list: List[DrumZone] = []
        for zone in zones:
            if zone.id in seen_ids:
                raise ValueError(f"Duplicate drum zone id: '{zone.id}'")
            seen_ids.add(zone.id)
            new_list.append(zone)
        with self._lock:
            self.zones = new_list
            return list(self.zones)

    def find_swap_candidate(
        self,
        exclude_zone_id: str,
        px: float,
        py: float,
    ) -> Optional[DrumZone]:
        """Return closest enabled zone other than exclude_zone_id containing (px, py)."""
        with self._lock:
            zones = self.zones
        matches = [
            z
            for z in zones
            if z.enabled
            and z.id != exclude_zone_id
            and z.contains(px, py, zone_scale=self.zone_scale)
        ]
        if not matches:
            return None
        matches.sort(key=lambda z: math.hypot(px - z.x, py - z.y))
        return matches[0]

    def move_zone(
        self,
        zone_id: str,
        x: float,
        y: float,
        min_x: float = 0.08,
        max_x: float = 0.92,
        min_y: float = 0.14,
        max_y: float = 0.88,
    ) -> DrumZone:
        """Move a drum zone to clamped normalized coordinates and return the updated zone."""
        clamped_x = round(max(min_x, min(max_x, float(x))), 4)
        clamped_y = round(max(min_y, min(max_y, float(y))), 4)
        with self._lock:
            updated_zone: Optional[DrumZone] = None
            new_zones: List[DrumZone] = []
            for zone in self.zones:
                if zone.id == zone_id:
                    updated_zone = replace(zone, x=clamped_x, y=clamped_y)
                    new_zones.append(updated_zone)
                else:
                    new_zones.append(zone)
            if updated_zone is None:
                raise KeyError(f"Unknown drum zone id: '{zone_id}'")
            self.zones = new_zones
            self.active_preset = "custom"
            self.saved_presets["custom"] = {z.id: (z.x, z.y) for z in new_zones}
            return updated_zone

    def swap_zones(
        self,
        zone_id_a: str,
        zone_id_b: str,
        override_pos_a: Optional[Tuple[float, float]] = None,
        override_pos_b: Optional[Tuple[float, float]] = None,
    ) -> Tuple[DrumZone, DrumZone]:
        """Swap center positions of two drum zones atomically."""
        if zone_id_a == zone_id_b:
            zone = self.get_zone_by_id(zone_id_a)
            if zone is None:
                raise KeyError(f"Unknown drum zone id: '{zone_id_a}'")
            return zone, zone

        with self._lock:
            zone_a = self.get_zone_by_id(zone_id_a)
            zone_b = self.get_zone_by_id(zone_id_b)
            if zone_a is None:
                raise KeyError(f"Unknown drum zone id: '{zone_id_a}'")
            if zone_b is None:
                raise KeyError(f"Unknown drum zone id: '{zone_id_b}'")

            pos_a = override_pos_a if override_pos_a is not None else (zone_a.x, zone_a.y)
            pos_b = override_pos_b if override_pos_b is not None else (zone_b.x, zone_b.y)

            new_a = replace(zone_a, x=round(float(pos_b[0]), 4), y=round(float(pos_b[1]), 4))
            new_b = replace(zone_b, x=round(float(pos_a[0]), 4), y=round(float(pos_a[1]), 4))
            new_zones: List[DrumZone] = []
            for zone in self.zones:
                if zone.id == zone_id_a:
                    new_zones.append(new_a)
                elif zone.id == zone_id_b:
                    new_zones.append(new_b)
                else:
                    new_zones.append(zone)
            self.zones = new_zones
            self.active_preset = "custom"
            self.saved_presets["custom"] = {z.id: (z.x, z.y) for z in new_zones}
            return new_a, new_b

    def flip_horizontal(self) -> List[DrumZone]:
        """Mirror all drum zones horizontally across the stage center axis."""
        with self._lock:
            new_zones = [
                replace(z, x=round(max(0.08, min(0.92, 1.0 - z.x)), 4))
                for z in self.zones
            ]
            self.zones = new_zones
            self.active_preset = "custom"
            self.saved_presets["custom"] = {z.id: (z.x, z.y) for z in new_zones}
            return list(self.zones)

    def apply_preset(self, preset_name: str) -> List[DrumZone]:
        """Apply a named kit layout preset ('right_handed', 'left_handed', or 'custom')."""
        key = preset_name.strip().lower().replace("-", "_").replace(" ", "_")
        if key in ("right_handed", "right", "default"):
            canonical = "right_handed"
            positions = self.saved_presets.get("right_handed", DEFAULT_RIGHT_HANDED_POSITIONS)
            mirror_unknown = False
        elif key in ("left_handed", "left"):
            canonical = "left_handed"
            positions = self.saved_presets.get("left_handed", LEFT_HANDED_POSITIONS)
            mirror_unknown = True
        elif key in self.saved_presets:
            canonical = key
            positions = self.saved_presets[key]
            mirror_unknown = False
        else:
            raise ValueError(
                f"Unknown layout preset '{preset_name}'. Expected 'right_handed', 'left_handed', or saved preset."
            )

        with self._lock:
            new_zones: List[DrumZone] = []
            for zone in self.zones:
                if zone.id in positions:
                    nx, ny = positions[zone.id]
                    new_zones.append(replace(zone, x=round(nx, 4), y=round(ny, 4)))
                elif mirror_unknown:
                    new_zones.append(
                        replace(zone, x=round(max(0.08, min(0.92, 1.0 - zone.x)), 4))
                    )
                else:
                    new_zones.append(zone)
            self.zones = new_zones
            self.active_preset = canonical
            return list(self.zones)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize current drum zones and layout presets into a JSON-ready dict."""
        with self._lock:
            zones = list(self.zones)
            presets_out = {
                preset_key: {
                    zid: {"x": round(float(xy[0]), 4), "y": round(float(xy[1]), 4)}
                    for zid, xy in pos_map.items()
                }
                for preset_key, pos_map in self.saved_presets.items()
            }
            active = self.active_preset
        return {
            "active_preset": active,
            "zones": [
                {
                    "id": z.id,
                    "instrument": z.instrument,
                    "midi_note": int(z.midi_note),
                    "x": round(float(z.x), 4),
                    "y": round(float(z.y), 4),
                    "width": round(float(z.width), 4),
                    "height": round(float(z.height), 4),
                    "assigned_hand": z.assigned_hand,
                    "enabled": bool(z.enabled),
                }
                for z in zones
            ],
            "presets": presets_out,
        }

    def save_to_json(self, json_path: Path) -> Path:
        """Persist current drum zones to drum_mapping.json atomically."""
        path = Path(json_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(self.to_dict(), indent=2) + "\n"
        path.write_text(payload, encoding="utf-8")
        return path

    def detect_zone(
        self,
        current_pos: Tuple[float, float],
        previous_pos: Optional[Tuple[float, float]] = None,
        hand: Optional[str] = None,
    ) -> Optional[DrumZone]:
        """Detect which zone the hand landed in, or crossed along a fast trajectory."""
        eligible = [z for z in self.zones if z.matches_hand(hand)]
        if not eligible:
            return None

        # Prefer the zone the hand actually landed inside (closest to proportional center)
        # so starting a downward swing near an upper pad doesn't steal strikes below it.
        containing = [
            z
            for z in eligible
            if z.contains(current_pos[0], current_pos[1], zone_scale=self.zone_scale)
        ]
        if containing:
            scale = max(1e-6, self.zone_scale)
            containing.sort(
                key=lambda z: math.hypot(
                    (current_pos[0] - z.x) / (z.width * scale),
                    (current_pos[1] - z.y) / (z.height * scale),
                )
            )
            return containing[0]

        # Fallback: check trajectory segment so fast strokes cannot tunnel past pads.
        if previous_pos is not None:
            hits = []
            for zone in eligible:
                t = zone.intersects_segment(
                    previous_pos, current_pos, zone_scale=self.zone_scale
                )
                if t is not None:
                    dist_center = math.hypot(
                        current_pos[0] - zone.x, current_pos[1] - zone.y
                    )
                    hits.append((t, dist_center, zone))
            if hits:
                hits.sort(key=lambda item: (item[0], item[1]))
                return hits[0][2]

        return None

    def find_target_zone(
        self,
        current_pos: Tuple[float, float],
        previous_pos: Optional[Tuple[float, float]] = None,
        vx: float = 0.0,
        vy: float = 0.0,
        lookahead_s: float = 0.04,
        hand: Optional[str] = None,
    ) -> Tuple[Optional[DrumZone], bool]:
        """Determine target zone and whether the hand is already entering/inside it.

        Returns:
            (zone, entered_or_inside): `entered_or_inside` is True when the
            current position or recent segment intersects the zone, and False
            when the hand is only approaching along its velocity vector.
        """
        direct = self.detect_zone(
            current_pos=current_pos,
            previous_pos=previous_pos,
            hand=hand,
        )
        if direct is not None:
            return direct, True

        if lookahead_s > 0.0 and (abs(vx) > 1e-6 or abs(vy) > 1e-6):
            projected = (
                current_pos[0] + vx * lookahead_s,
                current_pos[1] + vy * lookahead_s,
            )
            approaching = self.detect_zone(
                current_pos=projected,
                previous_pos=current_pos,
                hand=hand,
            )
            if approaching is not None:
                return approaching, False

        return None, False
