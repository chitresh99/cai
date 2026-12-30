"""Seconds to frames, and speed changes. Each time is rounded once, here."""

import math
from bisect import bisect_right
from dataclasses import dataclass
from fractions import Fraction

from cai.ease import Curve

FRAME_RATES = (24, 25, 30, 50, 60)


def exact(seconds: float | Fraction) -> Fraction:
    """The simple fraction a float was meant to be: 0.1 becomes 1/10."""
    return Fraction(seconds).limit_denominator(1_000_000)


def to_frame(seconds: float | Fraction, fps: Fraction) -> int:
    """The nearest output frame index. Halves round up."""
    return math.floor(exact(seconds) * fps + Fraction(1, 2))


def to_seconds(frame: int, fps: Fraction) -> float:
    return float(frame / fps)


@dataclass(frozen=True, slots=True)
class Freeze:
    at: float  # on the output timeline, like every other `at`
    hold: float


@dataclass(frozen=True, slots=True)
class Stutter:
    at: float
    frames: int
    repeats: int


class Travel:
    """How much source has been used after a time, for a speed that follows a curve."""

    _STEP = 1 / 120
    # Five-point Gauss-Legendre: exact for polynomials up to degree nine.
    _NODES = (
        (0.0, 0.5688888888888889),
        (0.5384693101056831, 0.47862867049936647),
        (-0.5384693101056831, 0.47862867049936647),
        (0.906179845938664, 0.23692688505618908),
        (-0.906179845938664, 0.23692688505618908),
    )

    def __init__(self, speed: Curve) -> None:
        self._speed = speed
        # Known totals. Every key is one, so no step crosses a corner of the curve.
        self._times = [0.0]
        self._totals = [0.0]
        for key in speed.times:
            first = self._times[-1]
            steps = math.ceil((key - first) / self._STEP)
            for i in range(1, steps + 1):
                time = key if i == steps else first + (key - first) * i / steps
                self._totals.append(self._totals[-1] + self._area(self._times[-1], time))
                self._times.append(time)

    def at(self, time: float) -> float:
        known = max(0, bisect_right(self._times, time) - 1)
        return self._totals[known] + self._area(self._times[known], time)

    def _area(self, first: float, last: float) -> float:
        half, middle = (last - first) / 2, (last + first) / 2
        return half * sum(w * self._speed.at(middle + half * x) for x, w in self._NODES)


def source_offsets(
    count: int,
    first: int,
    fps: Fraction,
    speed: Curve | None,
    breaks: list[Freeze | Stutter],
    lead: int = 0,
) -> list[Fraction]:
    """Seconds into the source, for `count` output frames and for the moment after the last.

    `lead` more frames come before the layer begins. Their times are negative.
    """
    times = [i / fps for i in range(-lead, count + 1)]
    # Later breaks are undone first, because each is placed on the finished timeline.
    for item in sorted(breaks, key=lambda item: item.at, reverse=True):
        at = (to_frame(item.at, fps) - first) / fps
        times = [_undo(item, at, time, fps) for time in times]
    if speed is None:
        return times
    travel = Travel(speed)
    return [Fraction(travel.at(float(time))) for time in times]


def _undo(item: Freeze | Stutter, at: Fraction, time: Fraction, fps: Fraction) -> Fraction:
    if time < at:
        return time
    if isinstance(item, Freeze):
        return max(at, time - to_frame(item.hold, fps) / fps)
    once = item.frames / fps
    if time < at + once * item.repeats:
        return at + (time - at) % once
    return time - once * (item.repeats - 1)
