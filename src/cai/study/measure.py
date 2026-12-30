"""Turn a scan, and the sound, into the measurements of study.json."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from cai.study import color, motion
from cai.study.scan import Scan
from cai.study.shots import Cut, black, find_cuts, flash_frames, freezes
from cai.study.writing import Line, alike

_ON_BEAT = 0.06  # seconds
_SHAPES = {"9:16": 9 / 16, "4:5": 4 / 5, "1:1": 1.0, "4:3": 4 / 3, "16:9": 16 / 9, "21:9": 21 / 9}


@dataclass(frozen=True)
class Seen:
    """What the images are made from."""

    scan: Scan
    cuts: list[Cut]
    texts: list[tuple[int, str]]  # frames where text appears, changes or leaves
    beats: list[float]
    levels: list[float]  # loudness
    level_step: float
    marks: list[motion.Mark]


def measure(scan: Scan, path: Path) -> tuple[dict[str, Any], Seen]:
    cuts = find_cuts(scan)
    length = float(scan.times[-1]) + 1 / scan.fps
    times = [float(scan.times[cut.frame]) for cut in cuts]
    marks = motion.marks(scan, cuts)
    flashes = flash_frames(scan, cuts)
    sound = _sound(path)
    beats = sound["beats"] if sound else []
    levels = (sound.pop("levels"), sound.pop("level_step")) if sound else ([], 1.0)
    text, texts = _text(scan)
    pace = motion.speeds(scan, cuts)
    strength = float(np.nanmean(pace)) if not np.isnan(pace).all() else 0.0

    def when(runs: list[tuple[int, int]]) -> list[list[float]]:
        ends = np.append(scan.times, length)
        return [[_r(scan.times[a]), _r(ends[b])] for a, b in runs]

    found: dict[str, Any] = {
        "duration": _r(length),
        "frames": len(scan.times),
        "size": list(scan.size),
        "aspect": _shape(scan.size),
        "fps": round(scan.fps, 3),
        "hdr": scan.hdr,
        "pacing": _pacing(times, length),
        "cuts": [
            {"time": _r(time), "kind": cut.kind} for time, cut in zip(times, cuts, strict=True)
        ],
        "beats": None,
        "motion": {
            "strength": _r(strength),
            "direction": motion.direction(scan, cuts),
            "marks": [{"kind": kind, "time": _r(at), "amount": how} for kind, at, how in marks],
        },
        "color": {
            "palette": color.palette(scan.thumbs),
            **{name: _r(value) for name, value in color.signature(scan.thumbs).items()},
            "grain": round(scan.grain, 2),
            "closest_look": color.closest_look(color.signature(scan.thumbs)),
        },
        "flashes": [_r(scan.times[i]) for i in flashes],
        "black": when(black(scan)),
        "freezes": when(freezes(scan)),
        "text": text,
    }
    if sound:
        hits = [
            min((abs(beat - time) for beat in beats), default=9.0) <= _ON_BEAT for time in times
        ]
        share = _r(np.mean(hits)) if hits and beats else None
        found["beats"] = {**sound, "cuts_on_beat": share}
    return found, Seen(scan, cuts, texts, beats, *levels, marks)


def _r(value: float) -> float:
    return round(float(value), 3)


def _shape(size: tuple[int, int]) -> str:
    ratio = size[0] / size[1]
    name = min(_SHAPES, key=lambda one: abs(_SHAPES[one] / ratio - 1))
    return name if abs(_SHAPES[name] / ratio - 1) < 0.02 else f"{ratio:.2f}:1"


def _pacing(cuts: list[float], length: float) -> dict[str, Any]:
    edges = [0.0, *cuts, length]
    shots = [b - a for a, b in zip(edges, edges[1:], strict=False)]
    thirds = [sum(length * i / 3 <= cut < length * (i + 1) / 3 for cut in cuts) for i in range(3)]
    rates = [_r(count / (length / 3)) for count in thirds]
    change = "steady"
    if max(rates) > 1.5 * max(min(rates), 0.1):
        names = {(0, 1): "faster", (1, 0): "slower"}
        rises, falls = rates[2] > 1.3 * rates[0], rates[0] > 1.3 * rates[2]
        change = names.get((falls, rises), "fastest in the middle")
        if rates[1] < min(rates[0], rates[2]):
            change = "slowest in the middle"
    return {
        "shots": len(shots),
        "average_shot": _r(np.mean(shots)),
        "median_shot": _r(np.median(shots)),
        "shortest_shot": _r(min(shots)),
        "longest_shot": _r(max(shots)),
        "cuts_per_second": _r(len(cuts) / length),
        "cuts_per_second_by_third": rates,
        "change": change,
    }


def _sound(path: Path) -> dict[str, Any] | None:
    import av

    from cai.audio.beats import analyse

    with av.open(str(path)) as container:
        if not container.streams.audio:
            return None
    found = analyse(path)
    return {
        "bpm": found.bpm,
        "confidence": found.confidence,
        "beats": [round(time, 3) for time in found.beats],
        "downbeats": [round(time, 3) for time in found.downbeats],
        "levels": found.levels["all"],
        "level_step": found.level_step,
    }


def _text(scan: Scan) -> tuple[dict[str, Any], list[tuple[int, str]]]:
    """Where text usually is, for how long, and when it changes."""
    kept: list[tuple[int, list[Line]]] = []
    for i, (frame, lines) in enumerate(scan.text):
        # One look alone is more likely to be something that only resembles text.
        around = [line for _, other in (*scan.text[max(0, i - 1) : i], *scan.text[i + 1 : i + 2])
                  for line in other]  # fmt: skip
        kept.append((frame, [line for line in lines if any(alike(line, one) for one in around)]))
    events: list[tuple[int, str]] = []
    before: list[Line] = []
    for frame, lines in kept:
        new = [line for line in lines if not any(alike(line, one) for one in before)]
        gone = [line for line in before if not any(alike(line, one) for one in lines)]
        if new or gone:
            what = "changes" if before and lines else ("appears" if lines else "leaves")
            events.append((frame, what))
        before = lines
    shown = [line for _, lines in kept for line in lines]
    if not shown:
        return {"share": 0.0, "area": None, "middle": None, "height": None, "changes": []}, []
    area = [
        float(np.percentile([getattr(line, side) for line in shown], at))
        for side, at in (("left", 10), ("top", 10), ("right", 90), ("bottom", 90))
    ]
    found = {
        "share": _r(np.mean([bool(lines) for _, lines in kept])),
        "area": [_r(side) for side in area],
        "middle": _r(np.median([(line.top + line.bottom) / 2 for line in shown])),
        "height": _r(np.median([line.bottom - line.top for line in shown])),
        "changes": [{"time": _r(scan.times[i]), "what": what} for i, what in events],
    }
    return found, events
