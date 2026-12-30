"""Easings, springs and keyframes. An easing maps progress 0 to 1 onto a value from 0 to 1."""

import math
from bisect import bisect_right
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from cai.errors import CaiError, caller_location, unknown_name

Ease = Callable[[float], float]
Key = tuple[float, float] | tuple[float, float, Ease]
Value = float | Sequence[Key]


def linear(u: float) -> float:
    return u


def hold(u: float) -> float:
    """Stay at the previous value, then jump when the key is reached."""
    return 1.0 if u >= 1 else 0.0


def _bounce(u: float) -> float:
    """The landing, which is the out form."""
    if u < 1 / 2.75:
        return 7.5625 * u**2
    if u < 2 / 2.75:
        return 7.5625 * (u - 1.5 / 2.75) ** 2 + 0.75
    if u < 2.5 / 2.75:
        return 7.5625 * (u - 2.25 / 2.75) ** 2 + 0.9375
    return 7.5625 * (u - 2.625 / 2.75) ** 2 + 0.984375


# Each family is written once, as its in form.
_FAMILIES: dict[str, Ease] = {
    "sine": lambda u: 1 - math.cos(u * math.pi / 2),
    "quad": lambda u: u**2,
    "cubic": lambda u: u**3,
    "quart": lambda u: u**4,
    "expo": lambda u: (2 ** (10 * u) - 1) / 1023,
    "circ": lambda u: 1 - math.sqrt(max(0.0, 1 - u * u)),
    "back": lambda u: u * u * (2.70158 * u - 1.70158),
    "elastic": lambda u: (
        u if u in (0, 1) else -(2 ** (10 * u - 10)) * math.sin((10 * u - 10.75) * math.tau / 3)
    ),
    "bounce": lambda u: 1 - _bounce(1 - u),
}


def _out(ease: Ease) -> Ease:
    return lambda u: 1 - ease(1 - u)


def _in_out(ease: Ease) -> Ease:
    return lambda u: ease(2 * u) / 2 if u < 0.5 else 1 - ease(2 - 2 * u) / 2


in_sine, out_sine, in_out_sine = (f(_FAMILIES["sine"]) for f in (lambda e: e, _out, _in_out))
in_quad, out_quad, in_out_quad = (f(_FAMILIES["quad"]) for f in (lambda e: e, _out, _in_out))
in_cubic, out_cubic, in_out_cubic = (f(_FAMILIES["cubic"]) for f in (lambda e: e, _out, _in_out))
in_quart, out_quart, in_out_quart = (f(_FAMILIES["quart"]) for f in (lambda e: e, _out, _in_out))
in_expo, out_expo, in_out_expo = (f(_FAMILIES["expo"]) for f in (lambda e: e, _out, _in_out))
in_circ, out_circ, in_out_circ = (f(_FAMILIES["circ"]) for f in (lambda e: e, _out, _in_out))
in_back, out_back, in_out_back = (f(_FAMILIES["back"]) for f in (lambda e: e, _out, _in_out))
in_elastic, out_elastic, in_out_elastic = (
    f(_FAMILIES["elastic"]) for f in (lambda e: e, _out, _in_out)
)
in_bounce, out_bounce, in_out_bounce = (
    f(_FAMILIES["bounce"]) for f in (lambda e: e, _out, _in_out)
)

NAMES = (
    "linear",
    "hold",
    *(f"{form}_{family}" for family in _FAMILIES for form in ("in", "out", "in_out")),
)


def bezier(x1: float, y1: float, x2: float, y2: float) -> Ease:
    """The CSS cubic-bezier curve."""
    if not (0 <= x1 <= 1 and 0 <= x2 <= 1):
        raise _invalid("bezier() needs x1 and x2 between 0 and 1.", "bezier(0.2, 0, 0, 1)")

    def along(a: float, b: float, s: float) -> float:
        return 3 * a * s * (1 - s) ** 2 + 3 * b * s * s * (1 - s) + s**3

    def ease(u: float) -> float:
        if u <= 0 or u >= 1:
            return min(1.0, max(0.0, u))
        low, high = 0.0, 1.0
        for _ in range(40):  # x only ever rises, so halving always finds it
            middle = (low + high) / 2
            low, high = (middle, high) if along(x1, x2, middle) < u else (low, middle)
        return along(y1, y2, low)

    return ease


def spring(stiffness: float = 170, damping: float = 12) -> Ease:
    """A spring released from rest, fitted into the time between two keys."""
    if stiffness <= 0 or damping <= 0:
        raise _invalid("spring() needs positive numbers.", "spring(170, 12)")
    natural = math.sqrt(stiffness)
    ratio = damping / (2 * natural)

    def position(t: float) -> float:
        if abs(ratio - 1) < 1e-6:
            return 1 - math.exp(-natural * t) * (1 + natural * t)
        if ratio < 1:
            wave = natural * math.sqrt(1 - ratio**2)
            swing = math.cos(wave * t) + ratio * natural / wave * math.sin(wave * t)
            return 1 - math.exp(-ratio * natural * t) * swing
        root = natural * math.sqrt(ratio**2 - 1)
        slow, fast = ratio * natural - root, ratio * natural + root
        return 1 - (fast * math.exp(-slow * t) - slow * math.exp(-fast * t)) / (fast - slow)

    rate = natural * (ratio if ratio <= 1 else ratio - math.sqrt(ratio**2 - 1))
    settled = math.log(1000) / rate
    end = position(settled)
    return lambda u: position(u * settled) / end


def _invalid(message: str, fix: str) -> CaiError:
    return CaiError("E007", message, fix=fix, location=caller_location())


def __getattr__(name: str) -> Ease:
    if name.startswith("_"):
        raise AttributeError(name)
    raise unknown_name("easing", name, NAMES)


@dataclass(frozen=True, slots=True)
class Curve:
    """A number that may change over time. Before the first key and after the last it holds."""

    times: tuple[float, ...]
    values: tuple[float, ...]
    eases: tuple[Ease, ...]  # eases[i] is the move into key i

    def at(self, time: float) -> float:
        after = bisect_right(self.times, time)
        if after == 0:
            return self.values[0]
        if after == len(self.times):
            return self.values[-1]
        first, last = self.times[after - 1], self.times[after]
        start, end = self.values[after - 1], self.values[after]
        return start + (end - start) * self.eases[after]((time - first) / (last - first))


class Signal:
    """A level read from sound, on the output timeline. It can drive any numeric parameter."""

    def __init__(
        self,
        begins: float,
        step: float,
        values: Sequence[float],
        first: float,
        last: float,
        low: float = 0,
        high: float = 1,
    ) -> None:
        self._begins, self._step, self._values = begins, step, values
        self._first, self._last = first, last  # where the sound is heard
        self._low, self._high = low, high

    def map(self, low: float, high: float) -> "Signal":
        """The same movement between two other values."""
        return Signal(self._begins, self._step, self._values, self._first, self._last, low, high)

    def at(self, time: float) -> float:
        i = round((time - self._begins) / self._step)
        heard = self._first <= time < self._last and 0 <= i < len(self._values)
        return self._low + (self._high - self._low) * (self._values[i] if heard else 0.0)

    def between(self, start: float, end: float) -> Curve:
        """As a curve whose time zero is `start`."""
        end = max(start, min(end, self._last + self._step))  # it stays the same after that
        times = tuple(i * self._step for i in range(math.ceil((end - start) / self._step) + 1))
        return Curve(times, tuple(self.at(start + t) for t in times), (linear,) * len(times))


def curve(label: str, value: Value, ease: Ease = linear) -> Curve:
    """Check a number or a list of keyframes, and make it a Curve."""
    keys = [(0.0, value)] if isinstance(value, (int, float)) else value
    example = f"{label} takes a number, or keyframes such as [(0, 1.0), (0.4, 1.2)]"
    try:
        times = tuple(float(key[0]) for key in keys)
        values = tuple(float(key[1]) for key in keys)
        eases = tuple(key[2] if len(key) > 2 else ease for key in keys)
    except (TypeError, ValueError, IndexError) as error:
        raise _invalid(f"{label} cannot use {value!r}.", example) from error
    if not times or not all(map(math.isfinite, times + values)) or not all(map(callable, eases)):
        raise _invalid(f"{label} cannot use {value!r}.", example)
    if times[0] < 0 or any(b <= a for a, b in zip(times, times[1:], strict=False)):
        raise _invalid(
            f"{label} has keyframes out of order: {list(times)}.",
            "start at 0 or later and make each time greater than the one before",
        )
    return Curve(times, values, eases)
