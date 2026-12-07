# DAW Setup & Integration Guide (Windows)

## 1. Install a Virtual MIDI Loopback Driver (Recommended for DAWs)

On Windows, install **loopMIDI** (by Tobias Erichsen) and create one virtual MIDI port named:

```text
loopMIDI Port
```

## 2. Start the Local Bridge

```powershell
.\build\bridge\GestureDrumBridge_artefacts\Release\GestureDrumBridge.exe --listen-port 9005 --plugin-osc-port 9002 --midi-out loopMIDI
```

List detected MIDI output ports at any time:

```powershell
.\build\bridge\GestureDrumBridge_artefacts\Release\GestureDrumBridge.exe --list-midi
```

## 3. Install the VST3 Plugin

When CMake builds `GestureDrumVST3` with `COPY_PLUGIN_AFTER_BUILD TRUE`, the `.vst3` bundle is copied to:

```text
C:\Program Files\Common Files\VST3\GestureDrum Vision.vst3
```

You can also copy `build\vst3_plugin\GestureDrumVST3_artefacts\Release\VST3\GestureDrum Vision.vst3` manually to your DAW's VST3 search folder.

## 4. Configure Your DAW

### REAPER
1. **Options -> Preferences -> Audio -> MIDI Devices**: Enable `loopMIDI Port` for Input.
2. **Track -> Insert virtual instrument on new track** -> select **GestureDrum Vision**.
3. Arm the track for recording, enable input monitoring, and set track MIDI input to `loopMIDI Port` (All Channels / Channel 10).

### Ableton Live
1. **Settings -> Link / Tempo / MIDI**: Enable **Track** input for `loopMIDI Port`.
2. Drag **GestureDrum Vision** (VST3) onto a MIDI Track.
3. Set **MIDI From** to `loopMIDI Port` and **Monitor** to `In` (or arm the track).

### FL Studio
1. **Options -> MIDI Settings**: Select `loopMIDI Port` under Input and click **Enable**.
2. Add **GestureDrum Vision** in the Channel Rack (**Plugin database -> Installed -> Generators -> VST3**).
3. Ensure WAV samples are loaded inside the plugin UI (click **Test** buttons on each drum strip to confirm audio).

> **Note:** Until a physical Windows DAW test is performed on your machine, each DAW integration should be verified manually using the **Test** buttons first and then via `loopMIDI Port` + `main.py`.
