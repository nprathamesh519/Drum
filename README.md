# GestureDrum Vision — Complete System (Phases 1–5)

GestureDrum Vision is a camera-based virtual drum instrument spanning five integrated phases:

1. **Phase 1 — Foundation & Hand Tracking:** Webcam capture, MediaPipe `HandLandmarker` (2 hands, 21 landmarks each), movement tracking, and OpenCV HUD.
2. **Phase 2 — Gesture Detection & Drum Zones:** Downward strike state machine, configurable virtual drum zone mapping, MIDI velocity estimation (`1..127`), calibration, and JSONL `GestureEvent` logging.
3. **Phase 3 — Machine Learning Gesture Recognition:** Webcam dataset collector, dataset quality/balance reporting, normalized feature extraction, session-split preprocessing, model training & comparison (`Random Forest`, `SVM`, `LSTM`, `GRU`), and real-time inference with Phase 2 fallback.
4. **Phase 4 — Standalone C++/JUCE Audio Engine:** Non-blocking Python OSC/UDP sender, dedicated C++ OSC receiver, wait-free SPSC lock-free ring buffers, preloaded WAV sample bank, and 32-voice polyphonic sampler (`audio_engine/`).
5. **Phase 5 — VST3 Plugin & Bridge Integration:** Automatable VST3 instrument plugin (`vst3_plugin/`), local OSC-to-MIDI/OSC bridge (`bridge/`), shared MIDI mapping & 4 drum kit presets (`shared/`), and complete DAW workflow (`FL Studio`, `Ableton Live`, `REAPER`).

---

## Architecture Overview

See [docs/architecture.md](docs/architecture.md) for the full diagram and bridge rationale:

```text
Webcam -> OpenCV -> MediaPipe -> Gesture/ML Pipeline -> GestureEvent
                                                            |
                                              OSC/UDP (127.0.0.1:9005)
                                                            v
          +-------------------------------------------------+-------------------------------------------------+
          | (Standalone - Phase 4)                                                            (DAW/VST3 - Phase 5) |
          v                                                                                                   v
audio_engine/ (GestureDrumAudioEngine)                                                       bridge/ (GestureDrumBridge)
  -> SPSC LockFreeQueue -> Audio Callback                                                      -> Virtual MIDI Out (loopMIDI)
  -> DrumSampler (WAV playback)                                                                -> Optional OSC Relay (:9002)
                                                                                                              |
                                                                                                              v
                                                                                             vst3_plugin/ (GestureDrum Vision.vst3)
                                                                                               -> MidiEventHandler + GestureEventProcessor
                                                                                               -> APVTS (11 Params) + Presets -> DrumSampler
```

---

## Repository Structure

```text
Drum Project/
├── CMakeLists.txt                  # Unified CMake workspace (audio_engine + bridge + vst3_plugin)
├── main.py                         # Python Phase 1-5 vision, ML & OSC application
├── requirements.txt                # Python dependencies
├── README.md                       # Complete system documentation
├── config/
│   ├── settings.py                 # Camera, zones, ML & OSC configuration
│   └── drum_mapping.json           # Virtual drum zones & MIDI notes
├── src/                            # Python vision, ML & OSC sender modules
├── tools/                          # collect_data.py, train_model.py, evaluate_model.py
├── ml/                             # Datasets, processed artifacts, saved models & reports
├── data/recordings/                # GestureEvent JSONL logs
├── shared/
│   ├── midi_mapping.json           # Shared 7-instrument MIDI note mapping
│   └── presets/                    # Built-in Default, Rock, Electronic, and Soft Drum Kits
├── audio_engine/                   # Phase 4 standalone JUCE audio engine & C++ tests
├── bridge/                         # Phase 5 standalone OSC-to-MIDI / OSC relay bridge
├── vst3_plugin/                    # Phase 5 VST3 / Standalone JUCE instrument & C++ tests
├── docs/                           # architecture.md, daw_setup.md, sample_licensing.md
└── tests/                          # Python unit & integration tests
```

---

## Build & Installation (Windows)

### 1. Python Environment

```powershell
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

If `models\hand_landmarker.task` is missing:

```powershell
Invoke-WebRequest -Uri "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task" -OutFile "models\hand_landmarker.task"
```

### 2. Add Drum WAV Samples

Place original or properly licensed PCM `.wav` files in `audio_engine\Resources\Samples\` (see [docs/sample_licensing.md](docs/sample_licensing.md)):

| Instrument | Filename | MIDI Note |
| --- | --- | ---: |
| Kick | `kick.wav` | `36` |
| Snare | `snare.wav` | `38` |
| Closed Hi-Hat | `hihat.wav` | `42` |
| Crash | `crash.wav` | `49` |
| High Tom | `high_tom.wav` | `50` *(also maps `48`)* |
| Ride | `ride.wav` | `51` |
| Floor Tom | `floor_tom.wav` | `43` *(also maps `45`)* |

### 3. Build Standalone Audio Engine, Bridge, and VST3 Plugin (C++17 / CMake / Visual Studio)

Install **Visual Studio 2022** (*Desktop development with C++* workload), **CMake 3.22+**, and **Git**, then run from the project root:

```powershell
cmake -B build -G "Visual Studio 17 2022" -A x64
cmake --build build --config Release
```

*(If you have a local JUCE clone, pass `-DJUCE_DIR=C:\path\to\JUCE` to skip `FetchContent`.)*

Build outputs:
- **Standalone Audio Engine:** `build\audio_engine\GestureDrumAudioEngine_artefacts\Release\GestureDrum Vision.exe`
- **Local OSC/MIDI Bridge:** `build\bridge\GestureDrumBridge_artefacts\Release\GestureDrumBridge.exe`
- **VST3 Plugin Bundle:** `build\vst3_plugin\GestureDrumVST3_artefacts\Release\VST3\GestureDrum Vision.vst3` *(also copied to `C:\Program Files\Common Files\VST3\` when built with `COPY_PLUGIN_AFTER_BUILD TRUE`)*

---

## How to Run

### Mode A: Quick Live Audio Preview (Python Listener)
Double-click `run_drum_kit.bat` or run in two terminals:
```powershell
# Terminal 1
venv\Scripts\activate
python tools\osc_audio_player.py

# Terminal 2
venv\Scripts\activate
python main.py
```

### Mode B: Standalone C++ Audio Engine (Phase 4)
1. Launch `GestureDrum Vision.exe` (`audio_engine`).
2. Verify WAV samples loaded and test buttons play sound.
3. Run Python vision app:
   ```powershell
   venv\Scripts\activate
   python main.py
   ```

### Mode C: VST3 Plugin inside a DAW (Phase 5)
See [docs/daw_setup.md](docs/daw_setup.md) for detailed **REAPER**, **Ableton Live**, and **FL Studio** setup:
1. Create a Windows virtual MIDI port named `loopMIDI Port` using **loopMIDI**.
2. Start the bridge:
   ```powershell
   .\build\bridge\GestureDrumBridge_artefacts\Release\GestureDrumBridge.exe --listen-port 9005 --plugin-osc-port 9002 --midi-out loopMIDI
   ```
3. Load **GestureDrum Vision** (VST3) on an instrument track in your DAW and route `loopMIDI Port` as MIDI input (or enable **Gesture Input** inside the plugin UI for direct `:9002` OSC relay).
4. Start Python vision tracking:
   ```powershell
   venv\Scripts\activate
   python main.py
   ```
5. To use the VST3 with MIDI only (no camera/gestures), toggle off **Enable Gesture Input** in the plugin UI or omit launching `main.py`.

---

## VST3 Plugin Parameters & Presets

### Automatable Parameters (`PluginParameters`)
- `Master Volume`, `Kick Volume`, `Snare Volume`, `Hi-Hat Volume`, `Tom Volume`, `Crash Volume`, `Ride Volume` (`0.0–1.5`)
- `Velocity Sensitivity` (`0.1–2.0`)
- `MIDI Input Enable`, `Gesture Input Enable`, `Audio Output Enable` (boolean)

### Built-in Presets (`shared/presets/`)
- **Default Drum Kit**
- **Rock Drum Kit**
- **Electronic Drum Kit**
- **Soft Drum Kit**
- Save custom presets via **Save Preset** (stored in `%APPDATA%\GestureDrumVision\Presets` or `Documents\GestureDrumVision\Presets` without overwriting built-ins).

---

## Testing

### Python Tests

```powershell
venv\Scripts\python.exe -m unittest discover -s tests -v
```

### C++ Audio Engine & VST3 Tests (Requires CMake + Visual Studio Build)

```powershell
ctest --test-dir build -C Release --output-on-failure
```

---

## Known Limitations & Environment Notes

- **C++ Toolchain Required for Building Binaries:** Building `audio_engine/`, `bridge/`, and `vst3_plugin/` requires Visual Studio 2022 + CMake 3.22+ installed on Windows.
- **No Pre-Bundled Copyrighted Samples:** Users must supply original or properly licensed `.wav` drum samples in `audio_engine/Resources/Samples/`.
- **DAW Testing:** Multi-DAW compatibility (`FL Studio`, `Ableton Live`, `REAPER`) depends on installing the built `.vst3` and `loopMIDI` on your local machine and testing each host directly.
- **Audio Hardware & Webcam:** Automated tests use synthetic landmark sequences, mock sockets, and headless audio buffers; real-time webcam tracking and audio output latency should be measured on your target hardware.
