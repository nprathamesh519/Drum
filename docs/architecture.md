# GestureDrum Vision — System Architecture (Phases 1–5)

```text
+-------------------------------------------------------------------------+
|                       PYTHON VISION & ML PIPELINE                       |
|                                                                         |
|  Webcam (OpenCV) -> MediaPipe HandLandmarker (21 pts x 2 hands)         |
|    -> LandmarkProcessor -> GestureDetector (speed, accel, duration)     |
|    -> Phase 2 StrikeDetector (6-state FSM) + Phase 3 ML Classifier      |
|    -> EventManager (GestureEvent) -> EventLogger (JSONL)                |
|                                   -> OscEventSender (UDP 127.0.0.1:9005)|
+------------------------------------+------------------------------------+
                                     |
                        OSC/UDP (/gesturedrum/strike)
                                     v
       +-----------------------------+-----------------------------+
       |                                                           |
       v (Standalone Mode - Phase 4)                               v (DAW / VST3 Mode - Phase 5)
+-----------------------------+                         +-----------------------------------+
| audio_engine/               |                         | bridge/ (GestureDrumBridge)       |
|  GestureReceiver (OSC)      |                         |  Validates & deduplicates OSC     |
|   -> SPSC LockFreeQueue     |                         |  -> Virtual MIDI Out (loopMIDI)   |
|   -> AudioCallback          |                         |     (NoteOn + auto NoteOff)       |
|   -> DrumSampler + WAVs     |                         |  -> Optional OSC Relay (:9002)    |
+-----------------------------+                         +-----------------+-----------------+
                                                                          |
                                                  +-----------------------+-----------------------+
                                                  v                                               v
                                      [DAW MIDI Track Input]                         [Plugin Direct OSC (:9002)]
                                                  |                                               |
                                                  +-----------------------+-----------------------+
                                                                          v
                                                        +-----------------------------------+
                                                        | vst3_plugin/ (GestureDrum Vision) |
                                                        |  MidiEventHandler                 |
                                                        |  GestureEventProcessor (SPSC Q)   |
                                                        |  APVTS (11 Params) + Presets      |
                                                        |  DrumSampler + SampleManager      |
                                                        +-----------------------------------+
```

## Why Use a Local Bridge for DAWs?

A VST3 plugin runs inside the host DAW process (`FL Studio`, `Ableton Live`, `REAPER`).
- Multiple plugin instances or DAW plugin scanners cannot safely share a single bound UDP socket.
- Network code must never run inside `processBlock()`.
- Using `GestureDrumBridge` converts Python OSC/UDP events into standard MIDI NoteOn/NoteOff messages (e.g., via `loopMIDI`), allowing DAWs to record, route, quantize, and play the GestureDrum Vision VST3 instrument reliably while also supporting an optional local OSC relay (`:9002`) when `Gesture Input Enable` is active.
