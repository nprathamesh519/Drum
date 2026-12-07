GestureDrum Vision - WAV Drum Samples Folder
=============================================

All 7 default drum samples below are sourced from the Public Domain
LinnDrum LM-2 collection (oramics/sampled):
https://github.com/oramics/sampled/tree/master/DM/LM-2

  kick.wav       <- LM-2/samples/kick.wav          -> Kick (MIDI 36)
  snare.wav      <- LM-2/samples/snare-m.wav       -> Snare (MIDI 38)
  hihat.wav      <- LM-2/samples/hihat-closed.wav  -> Closed Hi-Hat (MIDI 42)
  crash.wav      <- LM-2/samples/crash.wav         -> Crash (MIDI 49)
  high_tom.wav   <- LM-2/samples/tom-h.wav         -> High Tom (MIDI 50, alias 48)
  ride.wav       <- LM-2/samples/ride.wav          -> Ride (MIDI 51)
  floor_tom.wav  <- LM-2/samples/tom-l.wav         -> Floor Tom (MIDI 43, alias 45)

Notes:
- You can replace any WAV file with your own uncompressed PCM .wav file
  without modifying or recompiling the C++ source.
- If a file is missing or unreadable, GestureDrum Vision reports its status
  in the UI and continues running safely for all remaining loaded drums.
