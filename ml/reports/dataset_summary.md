# GestureDrum Vision — Dataset Quality Report

- **Total Records:** 10684
- **Valid Records:** 10627
- **Rejected Invalid:** 0
- **Duplicates Removed:** 57
- **Recording Sessions:** 12
- **Gesture Sequences:** 80
- **Balanced:** False
- **Sufficient for Reliable Evaluation:** False

## Class Distribution

| Gesture Label | Sequences | Frames |
| --- | ---: | ---: |
| `snare` | 12 | 984 |
| `hihat` | 15 | 1057 |
| `high_tom` | 10 | 1201 |
| `low_tom` | 10 | 863 |
| `crash` | 9 | 2253 |
| `ride` | 10 | 1147 |
| `no_strike` | 14 | 3122 |
| `kick` | 0 | 0 |

## Warnings

- Insufficient gesture sequences (< 100) for classes: ['snare', 'hihat', 'high_tom', 'low_tom', 'crash', 'ride', 'no_strike', 'kick']. Do not treat resulting metrics as production accuracy.
- Class imbalance detected (ratio > 2.0x) for: ['kick'].
- Removed 57 duplicate record(s).
