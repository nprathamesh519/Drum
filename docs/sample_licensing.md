# Drum Sample Placement & Licensing Policy

GestureDrum Vision does **not** redistribute copyrighted or unlicensed third-party drum samples.

## Required Sample Filenames

Place original or properly licensed PCM `.wav` files (e.g., CC0 / public domain or royalty-free samples you own rights to) in:

```text
audio_engine/Resources/Samples/
```

| Instrument | Filename | MIDI Note |
| --- | --- | ---: |
| Kick | `kick.wav` | `36` |
| Snare | `snare.wav` | `38` |
| Closed Hi-Hat | `hihat.wav` | `42` |
| Crash | `crash.wav` | `49` |
| High Tom | `high_tom.wav` | `50` *(alias `48`)* |
| Ride | `ride.wav` | `51` |
| Floor Tom | `floor_tom.wav` | `43` *(alias `45`)* |

## Built-in Presets (`shared/presets/`)

All four built-in kit presets (`Default Drum Kit`, `Rock Drum Kit`, `Electronic Drum Kit`, `Soft Drum Kit`) store parameter mix/sensitivity settings and MIDI note mappings only, referencing the WAV files in your local `Samples` folder.
