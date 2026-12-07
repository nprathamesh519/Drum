"""Non-blocking OSC over UDP sender for streaming GestureEvents to C++ JUCE."""

from dataclasses import dataclass
import math
import socket
import struct
from typing import Any, List, Optional, Sequence, Set, Tuple, Union

from src.event_manager import GestureEvent

OscArg = Union[int, float, str, bytes]


def _pad_osc_bytes(raw: bytes) -> bytes:
    """Null-terminate and pad bytes to a 4-byte OSC boundary."""
    padded_len = (len(raw) + 4) & ~3
    return raw + b"\x00" * (padded_len - len(raw))


def encode_osc_message(address: str, args: Sequence[OscArg]) -> bytes:
    """Encode an OSC 1.0 message packet (big-endian, 4-byte aligned)."""
    if not address.startswith("/"):
        raise ValueError(f"OSC address must start with '/', got '{address}'")

    chunks: List[bytes] = [_pad_osc_bytes(address.encode("utf-8"))]
    type_tags = [","]
    payloads: List[bytes] = []

    for arg in args:
        if isinstance(arg, bool):
            type_tags.append("i")
            payloads.append(struct.pack(">i", int(arg)))
        elif isinstance(arg, int):
            type_tags.append("i")
            payloads.append(struct.pack(">i", arg))
        elif isinstance(arg, float):
            type_tags.append("f")
            payloads.append(struct.pack(">f", arg))
        elif isinstance(arg, str):
            type_tags.append("s")
            payloads.append(_pad_osc_bytes(arg.encode("utf-8")))
        elif isinstance(arg, (bytes, bytearray)):
            type_tags.append("b")
            raw = bytes(arg)
            pad_len = (4 - (len(raw) % 4)) % 4
            payloads.append(struct.pack(">i", len(raw)) + raw + b"\x00" * pad_len)
        else:
            raise TypeError(f"Unsupported OSC argument type: {type(arg).__name__}")

    chunks.append(_pad_osc_bytes("".join(type_tags).encode("ascii")))
    chunks.extend(payloads)
    return b"".join(chunks)


@dataclass(frozen=True)
class OscTransmissionStats:
    """Live telemetry for Python-to-C++ OSC transmission."""

    enabled: bool
    host: str
    port: int
    connected: bool
    sent_count: int
    dropped_count: int
    duplicate_blocked_count: int
    last_error: Optional[str]


class OscEventSender:
    """Validates GestureEvents and sends non-blocking OSC/UDP packets to JUCE."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 9005,
        enabled: bool = True,
        address: str = "/gesturedrum/strike",
        socket_factory=None,
    ) -> None:
        if not host:
            raise ValueError("OSC host must be non-empty.")
        if not 1 <= int(port) <= 65535:
            raise ValueError(f"OSC port must be in [1, 65535], got {port}")

        self.host = host
        self.port = int(port)
        self.enabled = enabled
        self.address = address
        self._socket_factory = socket_factory

        self._sock: Optional[socket.socket] = None
        self._sent_event_ids: Set[str] = set()
        self._sent_count = 0
        self._dropped_count = 0
        self._duplicate_blocked_count = 0
        self._last_error: Optional[str] = None
        self._last_send_ok = False

        if self.enabled:
            self._open_socket()

    def _open_socket(self) -> None:
        if self._sock is not None:
            return
        if self._socket_factory is not None:
            sock = self._socket_factory()
        else:
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            sock.setblocking(False)
        self._sock = sock

    @staticmethod
    def validate_event(event: GestureEvent) -> None:
        """Validate all required GestureEvent fields before OSC transmission."""
        if not event.event_id:
            raise ValueError("event_id is required.")
        if event.hand not in ("Left", "Right"):
            raise ValueError(f"Invalid hand '{event.hand}'")
        if not event.instrument or not event.zone_id:
            raise ValueError("instrument and zone_id are required.")
        if not 0 <= int(event.midi_note) <= 127:
            raise ValueError(f"midi_note out of range [0, 127]: {event.midi_note}")
        if not 1 <= int(event.velocity) <= 127:
            raise ValueError(f"velocity out of range [1, 127]: {event.velocity}")
        if not math.isfinite(float(event.timestamp)):
            raise ValueError("timestamp must be finite.")
        if not 0.0 <= float(event.confidence) <= 1.0:
            raise ValueError(f"confidence out of range [0, 1]: {event.confidence}")

    def build_strike_packet(self, event: GestureEvent) -> bytes:
        """Serialize a validated GestureEvent into an OSC 1.0 UDP datagram."""
        self.validate_event(event)
        args: List[OscArg] = [
            str(event.event_id),
            f"{float(event.timestamp):.6f}",
            str(event.hand),
            str(event.gesture_type),
            str(event.instrument),
            str(event.zone_id),
            int(event.midi_note),
            int(event.velocity),
            float(event.confidence),
        ]
        return encode_osc_message(self.address, args)

    def send_ping(self) -> bool:
        """Send a lightweight OSC ping so the JUCE UI reflects Python connection."""
        if not self.enabled:
            return False
        if self._sock is None:
            self._open_socket()
        packet = encode_osc_message("/gesturedrum/ping", ["GestureDrumVision"])
        return self._send_packet(packet, count_as_event=False)

    def send_event(self, event: GestureEvent) -> bool:
        """Validate, deduplicate, encode, and transmit a GestureEvent over UDP."""
        if not self.enabled:
            return False

        try:
            self.validate_event(event)
        except ValueError as exc:
            self._dropped_count += 1
            self._last_error = str(exc)
            return False

        if event.event_id in self._sent_event_ids:
            self._duplicate_blocked_count += 1
            return False

        if self._sock is None:
            self._open_socket()

        packet = self.build_strike_packet(event)
        ok = self._send_packet(packet, count_as_event=True)
        if ok:
            self._sent_event_ids.add(event.event_id)
            if len(self._sent_event_ids) > 5000:
                self._sent_event_ids.clear()
        return ok

    def _send_packet(self, packet: bytes, count_as_event: bool) -> bool:
        if self._sock is None:
            return False
        try:
            self._sock.sendto(packet, (self.host, self.port))
            self._last_send_ok = True
            self._last_error = None
            if count_as_event:
                self._sent_count += 1
            return True
        except OSError as exc:
            # Never crash or block the vision pipeline if C++ receiver is offline.
            self._last_send_ok = False
            self._last_error = str(exc)
            if count_as_event:
                self._dropped_count += 1
            return False

    def get_stats(self) -> OscTransmissionStats:
        """Return current transmission and connection diagnostics."""
        return OscTransmissionStats(
            enabled=self.enabled,
            host=self.host,
            port=self.port,
            connected=self._last_send_ok,
            sent_count=self._sent_count,
            dropped_count=self._dropped_count,
            duplicate_blocked_count=self._duplicate_blocked_count,
            last_error=self._last_error,
        )

    def close(self) -> None:
        """Close the UDP socket safely."""
        if self._sock is not None:
            try:
                self._sock.close()
            finally:
                self._sock = None

    def __enter__(self) -> "OscEventSender":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
