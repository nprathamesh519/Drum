"""Temporary Python OSC/UDP drum WAV player for testing until C++ JUCE is built.

Listens on UDP 127.0.0.1:9001 for /gesturedrum/strike and /gesturedrum/ping
packets from main.py and plays the preloaded WAV files from
audio_engine/Resources/Samples/ through your default audio device.

Note: This is a standalone diagnostic/preview receiver; the permanent Phase 4
audio engine is the C++/JUCE project in audio_engine/.
"""

import argparse
from pathlib import Path
import queue
import socket
import struct
import sys
import threading
import time
from typing import Dict, List, Optional, Tuple
import wave

import numpy as np
import sounddevice as sd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLES_DIR = PROJECT_ROOT / "audio_engine" / "Resources" / "Samples"

MIDI_TO_SAMPLE_FILE: Dict[int, Tuple[str, str]] = {
    36: ("Kick", "kick.wav"),
    38: ("Snare", "snare.wav"),
    42: ("Closed Hi-Hat", "hihat.wav"),
    49: ("Crash", "crash.wav"),
    50: ("High Tom", "high_tom.wav"),
    48: ("High Tom", "high_tom.wav"),
    51: ("Ride", "ride.wav"),
    43: ("Floor Tom", "floor_tom.wav"),
    45: ("Floor Tom", "floor_tom.wav"),
}


def decode_osc_message(packet: bytes) -> Tuple[str, List[object]]:
    """Decode a standard OSC 1.0 packet into (address, args)."""
    addr_end = packet.index(b"\x00")
    address = packet[:addr_end].decode("utf-8")
    offset = (addr_end + 4) & ~3

    tags_end = packet.index(b"\x00", offset)
    type_tags = packet[offset:tags_end].decode("ascii")
    offset = (tags_end + 4) & ~3

    if not type_tags.startswith(","):
        raise ValueError("Invalid OSC type tag string")

    args: List[object] = []
    for tag in type_tags[1:]:
        if tag == "i":
            args.append(struct.unpack(">i", packet[offset : offset + 4])[0])
            offset += 4
        elif tag == "f":
            args.append(struct.unpack(">f", packet[offset : offset + 4])[0])
            offset += 4
        elif tag == "s":
            s_end = packet.index(b"\x00", offset)
            args.append(packet[offset:s_end].decode("utf-8"))
            offset = (s_end + 4) & ~3
        elif tag == "b":
            length = struct.unpack(">i", packet[offset : offset + 4])[0]
            offset += 4
            args.append(packet[offset : offset + length])
            offset = (offset + length + 3) & ~3
    return address, args


def load_wav_mono_float32(path: Path) -> Tuple[np.ndarray, int]:
    """Load a PCM WAV file as mono/stereo float32 normalized to [-1, 1]."""
    with wave.open(str(path), "rb") as w:
        channels = w.getnchannels()
        sampwidth = w.getsampwidth()
        framerate = w.getframerate()
        n_frames = w.getnframes()
        raw = w.readframes(n_frames)

    if sampwidth == 2:
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sampwidth == 4:
        data = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth * 8}-bit")

    data = data.reshape(-1, channels)
    if channels == 1:
        data = np.repeat(data, 2, axis=1)
    elif channels > 2:
        data = data[:, :2]
    return data.astype(np.float32), framerate


def _enhance_sample_loudness(samples: np.ndarray, target_rms: float = 0.28) -> np.ndarray:
    """Apply clean soft-saturation drum mastering so hits sound punchy and clear."""
    arr = np.nan_to_num(samples, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    peak = float(np.max(np.abs(arr))) if arr.size else 0.0
    if peak < 1e-6:
        return arr
    # Remove tiny DC offset and peak-normalize before gentle loudness shaping
    arr = arr - np.mean(arr, axis=0, keepdims=True)
    arr = arr / max(peak, 1e-6)
    rms = float(np.sqrt(np.mean(arr ** 2)))
    if 1e-5 < rms < target_rms:
        drive = min(3.2, max(1.2, target_rms / rms))
        arr = np.tanh(arr * drive) / float(np.tanh(drive))
    new_peak = float(np.max(np.abs(arr))) if arr.size else 1.0
    return (arr * (0.98 / max(new_peak, 1e-6))).astype(np.float32)


def load_drum_bank(samples_dir: Path) -> Dict[int, Tuple[str, np.ndarray]]:
    """Preload and loudness-master all available WAV samples into memory keyed by MIDI note."""
    bank: Dict[int, Tuple[str, np.ndarray]] = {}
    cache: Dict[str, np.ndarray] = {}

    for midi_note, (name, filename) in MIDI_TO_SAMPLE_FILE.items():
        if filename in cache:
            bank[midi_note] = (name, cache[filename])
            continue
        wav_path = samples_dir / filename
        if not wav_path.exists():
            print(f"[Audio] Missing sample: {wav_path}")
            continue
        samples, sr = load_wav_mono_float32(wav_path)
        if sr != 44100:
            # Simple linear resample to 44100 Hz for unified playback
            ratio = 44100.0 / float(sr)
            new_len = max(1, int(round(len(samples) * ratio)))
            old_x = np.linspace(0.0, 1.0, len(samples), endpoint=False)
            new_x = np.linspace(0.0, 1.0, new_len, endpoint=False)
            samples = np.column_stack(
                [np.interp(new_x, old_x, samples[:, ch]) for ch in range(2)]
            ).astype(np.float32)
        samples = _enhance_sample_loudness(samples)
        cache[filename] = samples
        bank[midi_note] = (name, samples)
        print(f"[Audio] Loaded {name} (MIDI {midi_note}) <- {filename}")
    return bank


class PolyphonicWavMixer:
    """Thread-safe polyphonic audio callback mixer backed by a lock-free SimpleQueue."""

    def __init__(self, bank: Dict[int, Tuple[str, np.ndarray]], master_volume: float = 1.35) -> None:
        self.bank = bank
        self.master_volume = master_volume
        self.muted = False
        self.trigger_queue: "queue.SimpleQueue[Tuple[int, int]]" = queue.SimpleQueue()
        self.voices: List[List[object]] = []  # [array, pos, gain]

    def trigger(self, midi_note: int, velocity: int) -> bool:
        if midi_note not in self.bank:
            return False
        self.trigger_queue.put((midi_note, velocity))
        return True

    @staticmethod
    def velocity_gain(velocity: int) -> float:
        vel = max(1, min(127, int(velocity)))
        norm = (vel - 1) / 126.0
        return 0.62 + 0.68 * (norm ** 0.65)

    def callback(self, outdata: np.ndarray, frames: int, _time_info, _status) -> None:
        outdata.fill(0.0)

        while not self.trigger_queue.empty():
            try:
                midi_note, velocity = self.trigger_queue.get_nowait()
            except queue.Empty:
                break
            entry = self.bank.get(midi_note)
            if entry is not None:
                _, arr = entry
                if len(self.voices) >= 32:
                    self.voices.pop(0)
                self.voices.append([arr, 0, self.velocity_gain(velocity)])

        if self.muted:
            self.voices.clear()
            return

        gain_scale = max(0.0, float(self.master_volume))
        remaining: List[List[object]] = []
        for voice in self.voices:
            arr: np.ndarray = voice[0]  # type: ignore[assignment]
            pos: int = voice[1]         # type: ignore[assignment]
            vgain: float = voice[2] * gain_scale  # type: ignore[operator]
            avail = min(frames, len(arr) - pos)
            if avail > 0:
                outdata[:avail] += arr[pos : pos + avail] * vgain
                pos += avail
            if pos < len(arr):
                voice[1] = pos
                remaining.append(voice)
        self.voices = remaining

        outdata *= 1.15
        np.tanh(outdata, out=outdata)


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Temporary Python OSC/UDP Drum WAV Player (port 9005)"
    )
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=9005)
    parser.add_argument("--volume", type=float, default=1.35)
    parser.add_argument(
        "--test",
        action="store_true",
        help="Play Kick, Snare, Hi-Hat, Crash once and exit (speaker verification).",
    )
    args = parser.parse_args(argv)

    bank = load_drum_bank(SAMPLES_DIR)
    if not bank:
        print(f"[Audio Error] No WAV files found in {SAMPLES_DIR}", file=sys.stderr)
        return 1

    mixer = PolyphonicWavMixer(bank, master_volume=args.volume)

    with sd.OutputStream(
        samplerate=44100,
        channels=2,
        dtype="float32",
        blocksize=512,
        callback=mixer.callback,
    ):
        if args.test:
            print("[Audio Test] Playing Kick -> Snare -> Hi-Hat -> Crash...")
            for note, vel in ((36, 110), (38, 105), (42, 95), (49, 115)):
                mixer.trigger(note, vel)
                time.sleep(0.35)
            time.sleep(0.9)
            print("[Audio Test] Done.")
            return 0

        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            sock.bind((args.host, args.port))
        except OSError as exc:
            print(
                f"[OSC Audio Error] Could not bind UDP {args.host}:{args.port}: {exc}. "
                "Close any other audio engine using this port and retry.",
                file=sys.stderr,
            )
            sock.close()
            return 1
        sock.settimeout(0.5)
        seen_ids = set()

        print(f"[OSC Audio Preview] Listening on UDP {args.host}:{args.port}")
        print("[OSC Audio Preview] Now run `python main.py` in another terminal! Press Ctrl+C to stop.")

        try:
            while True:
                try:
                    data, _ = sock.recvfrom(4096)
                except socket.timeout:
                    continue

                try:
                    addr, osc_args = decode_osc_message(data)
                except Exception as exc:
                    print(f"[OSC] Ignored malformed packet: {exc}")
                    continue

                if addr == "/gesturedrum/ping":
                    seen_ids.clear()
                    print("[OSC] Connected to Python GestureDrum Vision!")
                    continue

                if addr == "/gesturedrum/strike" and len(osc_args) >= 9:
                    event_id = str(osc_args[0])
                    hand = str(osc_args[2])
                    instrument = str(osc_args[4])
                    midi_note = int(osc_args[6])
                    velocity = int(osc_args[7])

                    if event_id in seen_ids:
                        continue
                    seen_ids.add(event_id)
                    if len(seen_ids) > 5000:
                        seen_ids.clear()

                    if mixer.trigger(midi_note, velocity):
                        print(
                            f"[HIT] {instrument} | Hand={hand} | "
                            f"MIDI={midi_note} | Vel={velocity}"
                        )
                    else:
                        print(f"[MISS] No sample loaded for MIDI {midi_note} ({instrument})")
        except KeyboardInterrupt:
            print("\n[OSC Audio Preview] Stopped.")
        finally:
            sock.close()

    return 0


if __name__ == "__main__":
    sys.exit(main())
