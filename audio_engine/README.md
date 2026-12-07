# GestureDrum Vision — C++ & JUCE Audio Engine (`audio_engine/`)

Standalone real-time drum sampler built with **C++17**, **CMake**, and **JUCE 8** that receives validated `GestureEvent` messages over **OSC/UDP** from the Python GestureDrum Vision application.

## Requirements (Windows)

- **Visual Studio 2022** (Desktop development with C++ workload)
- **CMake 3.22+**
- **Git** (used by CMake `FetchContent` to pull JUCE `8.0.4`, or pass `-DJUCE_DIR=C:\path\to\JUCE`)
- Optional: **Steinberg ASIO SDK** for low-latency ASIO (`-DGESTUREDRUM_ENABLE_ASIO=ON -DASIO_SDK_DIR=C:\path\to\asiosdk`)

## Add Drum WAV Samples

Place real `.wav` samples inside `audio_engine/Resources/Samples/`:

- `kick.wav` (MIDI 36)
- `snare.wav` (MIDI 38)
- `hihat.wav` (MIDI 42)
- `crash.wav` (MIDI 49)
- `high_tom.wav` (MIDI 50 / alias 48)
- `ride.wav` (MIDI 51)
- `floor_tom.wav` (MIDI 43 / alias 45)

## Build & Run (Windows PowerShell)

```powershell
cd audio_engine
cmake -B build -G "Visual Studio 17 2022" -A x64
cmake --build build --config Release
```

Run C++ automated tests (requires no audio hardware):

```powershell
ctest --test-dir build -C Release --output-on-failure
```

Launch the desktop audio engine:

```powershell
.\build\GestureDrumAudioEngine_artefacts\Release\GestureDrum Vision.exe
```
