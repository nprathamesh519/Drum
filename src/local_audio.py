"""Embedded low-latency speaker playback engine with live studio controls."""

from pathlib import Path
import socket
import threading
import time
from typing import Any, Callable, Dict, Optional

from config.settings import BASE_DIR
from tools.osc_audio_player import PolyphonicWavMixer, load_drum_bank


def is_udp_port_in_use(host: str, port: int) -> bool:
    """Return True if an external audio engine appears bound to (host, port)."""
    probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        probe.bind((host, port))
        return False
    except OSError:
        return True
    finally:
        probe.close()


class LocalDrumAudioEngine:
    """In-process polyphonic WAV drum player with live volume, mute, and diagnostics."""

    def __init__(
        self,
        samples_dir: Optional[Path] = None,
        master_volume: float = 1.35,
        blocksize: int = 512,
    ) -> None:
        self.samples_dir = Path(
            samples_dir or (BASE_DIR / "audio_engine" / "Resources" / "Samples")
        )
        self.master_volume = max(0.0, min(1.8, float(master_volume)))
        self.muted = False
        self.blocksize = blocksize
        self._stream = None
        self._mixer: Optional[PolyphonicWavMixer] = None
        self._bank: Dict[int, tuple] = {}
        self.triggered_count = 0
        self.last_error: str = ""
        self.device_name: str = "Not initialized"
        self.sample_rate: int = 44100

    @property
    def active(self) -> bool:
        return (
            self._stream is not None
            and self._mixer is not None
            and bool(getattr(self._stream, "active", True))
        )

    @property
    def sample_count(self) -> int:
        return len({id(arr) for _, arr in self._bank.values()})

    def start(self) -> bool:
        """Load mastered drum WAVs and open the speaker output stream."""
        self.close()
        self.last_error = ""
        try:
            import sounddevice as sd

            self._bank = load_drum_bank(self.samples_dir)
            if not self._bank:
                self.last_error = f"No WAV drum samples found in {self.samples_dir}"
                return False

            self._mixer = PolyphonicWavMixer(
                self._bank, master_volume=self.master_volume
            )
            self._mixer.muted = self.muted

            try:
                dev_info = sd.query_devices(kind="output")
                self.device_name = str(dev_info.get("name", "Default Output"))
                sr = int(round(float(dev_info.get("default_samplerate", 44100))))
                self.sample_rate = 44100 if sr <= 0 else 44100
            except Exception:
                self.device_name = "System Default Output"

            self._stream = sd.OutputStream(
                samplerate=self.sample_rate,
                channels=2,
                dtype="float32",
                blocksize=self.blocksize,
                callback=self._mixer.callback,
            )
            self._stream.start()
            return True
        except Exception as exc:
            self.last_error = str(exc)
            self.close()
            return False

    def set_volume(self, volume: float) -> float:
        """Update master gain in real time without restarting audio."""
        clamped = max(0.0, min(1.8, float(volume)))
        self.master_volume = clamped
        if self._mixer is not None:
            self._mixer.master_volume = clamped
        return clamped

    def set_muted(self, muted: bool) -> bool:
        """Mute or unmute speaker output atomically."""
        self.muted = bool(muted)
        if self._mixer is not None:
            self._mixer.muted = self.muted
        return self.muted

    def trigger(self, midi_note: int, velocity: int = 105) -> bool:
        """Queue a drum hit for immediate speaker playback."""
        if self._mixer is None or self.muted:
            return False
        if self._mixer.trigger(midi_note, velocity):
            self.triggered_count += 1
            return True
        return False

    def play_test_sequence(
        self,
        on_note: Optional[Callable[[int, int], None]] = None,
    ) -> bool:
        """Play Kick -> Snare -> Hi-Hat -> Crash asynchronously without blocking UI."""
        if self._mixer is None:
            return False

        def _worker() -> None:
            for note, vel in ((36, 112), (38, 108), (42, 98), (49, 118)):
                if self._mixer is None:
                    return
                self.trigger(note, vel)
                if on_note is not None:
                    on_note(note, vel)
                time.sleep(0.24)

        threading.Thread(target=_worker, daemon=True).start()
        return True

    def get_device_info(self) -> Dict[str, Any]:
        """Return current output device, sample status, and health diagnostics."""
        return {
            "active": self.active,
            "muted": self.muted,
            "volume": round(self.master_volume, 2),
            "device_name": self.device_name,
            "sample_rate": self.sample_rate,
            "blocksize": self.blocksize,
            "sample_count": self.sample_count,
            "midi_note_count": len(self._bank),
            "triggered_count": self.triggered_count,
            "last_error": self.last_error,
        }

    def close(self) -> None:
        """Stop and release the audio output stream safely."""
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None
        self._mixer = None
