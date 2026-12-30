# Checks

`cai check edit.py` does not render the full video. It compiles the plan, draws a few frames to judge text and effects, and draws every frame at 72 pixels wide to look for flashing. Parts that have not changed since the last check are not drawn again. Warnings alone leave the exit code at 0.

| Code | Level | Meaning |
| --- | --- | --- |
| `E001` | Error | Missing or unreadable asset |
| `E002` | Error | Clip runs past the end of its source |
| `E003` | Error | Not enough spare footage for a transition |
| `E004` | Error | Font not found, or missing glyphs |
| `E005` | Error | Unknown name or parameter, with the closest match |
| `E006` | Error | One of the project's own effects or drawings is not deterministic, found by rendering frames twice in different orders |
| `E007` | Error | Invalid value, such as `until` before `at` |
| `E008` | Error | `edit.py` cannot be loaded, or does not return a `Project` |
| `E009` | Error | Rendering stopped: a worker died, or a cached segment was damaged |
| `E010` | Error | An effect or transition failed while drawing |
| `E011` | Error | A finished video stops decoding, or has frames missing |
| `E012` | Error | The frames of a finished video are not evenly spaced |
| `E013` | Error | An optional extra is not installed, or its model could not be fetched |
| `E014` | Error | The user pressed Stop in the preview window |
| `E015` | Error | The preview window could not start |
| `E016` | Error | A command was typed wrongly |
| `W101` | Warning | Gap showing only the background |
| `W102` | Warning | Text outside the safe area |
| `W103` | Warning | Text on screen for too short a time to read |
| `W104` | Warning | Low contrast between text and what is behind it |
| `W105` | Warning | Cut close to a beat but not on it |
| `W106` | Warning | Source enlarged more than 1.5 times |
| `W107` | Warning | Sound that starts or stops in the middle of a spoken word, when the edit has transcribed the file |
| `W108` | Warning | More than three flashes in one second, which can be unsafe for people with photosensitive epilepsy |
| `W109` | Warning | Text over a detected face |
| `W110` | Warning | Black frames in a finished video, other than at its end |
| `W111` | Warning | The picture of a finished video stands still for half a second or more |
| `W112` | Warning | Sound and picture differ in length |
| `W113` | Warning | Loudness outside -16 to -12 LUFS, or silence |
| `W114` | Warning | Sound peaks above 0 dB |
| `W115` | Warning | The file is not marked as BT.709 |

`W107` looks at the sound alone, because a cut in the picture while a voice goes on is good editing. `W109` compares frames with and without the text, so text behind a `cutout()` is not blamed. Captions share one place and look, so a problem with them is reported once, and `W103` leaves them alone.

An error that stops the edit from compiling is reported alone, because the other checks need the plan. `W105` measures against the beats the edit asked for with `song.beats()`, or if it asked for none, against beats that were found with confidence. `W108` follows WCAG 2.3.1, with a quarter of the whole frame as its area. It is a guide, not a certified test.

Each result names the layer, the time, the line in `edit.py` and a fix:

```text
W105 edit.py:14 layer "city" at 1.933s
  The cut is 2 frames before beat 4 (2.000s).
  Fix: at=beats()[4], which is 2.000, and end "street" there too
```

`cai check out/final.mp4` inspects a finished file: frame count, timestamps, black or frozen frames, audio and video length, loudness, peak level, colour tags and whether every frame decodes.

For upright video, the safe area defaults to 14 percent at the top, 20 percent at the bottom and 6 percent at each side. This is an estimate of where phone app controls sit, not an official figure. For square and wide video it is 5 percent all round. Set it with `Project(safe_area=(top, bottom, sides))`, as shares from 0 to 1.
