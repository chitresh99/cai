"""Effects, looks and blend modes as an edit asks for them. Only records."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self

from cai.checks import invalid, number
from cai.ease import Curve, Signal, Value
from cai.errors import caller_location, unknown_name
from cai.looks.names import GRADE, LOOKS
from cai.registry import Entry, Param, find, numeric, settle

BLENDS = (
    "normal", "add", "screen", "multiply", "overlay", "difference", "darken", "lighten",
    "contrast",
)  # fmt: skip
_STRENGTH = Param("strength", 1.0, 0.0, 1.0)


@dataclass(frozen=True)
class FxCall:
    """One effect or colour change on a layer."""

    name: str
    entry: Entry | None  # None for colour
    at: float
    until: float
    begins: bool  # whether it starts with the layer
    ends: bool
    values: dict[str, Curve | str | bool]
    location: str | None


@dataclass(frozen=True)
class CutCall:
    """A transition asked for with p.cut()."""

    at: float
    duration: float
    entry: Entry | None  # None for a hard cut
    values: dict[str, Curve | str | bool]
    location: str | None


class Filtered:
    """Something on the timeline that effects can be put on."""

    def __init__(self, at: float, until: float, z: float, name: str) -> None:
        self.at = number("at", at, low=0)
        self.until = number("until", until, low=0)
        if self.until <= self.at:
            raise invalid(
                f'Layer "{name}" ends at {self.until:.3f}s, but starts at {self.at:.3f}s.',
                f"until must be later than {self.at:.3f}",
            )
        self.z = z
        self.name = name
        self.location = caller_location()
        self.effects: list[FxCall] = []

    def fx(self, name: str, at: float | None = None, until: float | None = None, **p: Any) -> Self:
        """Add an effect, on top of those before it.

        It lasts as long as the layer unless `at` or `until`, on the output timeline, say less.
        Keyframes are timed from where the effect starts.
        """
        entry = find("effect", name)
        first, last = self._span(at, until)
        self._add(name, entry, at, until, settle(entry, p, first, last))
        return self

    def look(self, name: str, strength: Value | Signal = 1.0) -> Self:
        """A named look, or the path of a .cube table."""
        if str(name).lower().endswith(".cube"):
            name = f"lut:{name}"
        elif name not in LOOKS:
            raise unknown_name("look", name, LOOKS)
        made = numeric(_STRENGTH, strength, self.at, self.until)
        self._add(name, None, None, None, {"strength": made})
        return self

    def grade(
        self,
        exposure: Value | Signal = 0,
        contrast: Value | Signal = 1,
        saturation: Value | Signal = 1,
        temperature: Value | Signal = 0,
        tint: Value | Signal = 0,
        lift: Value | Signal = 0,
        gamma: Value | Signal = 1,
        gain: Value | Signal = 1,
    ) -> Self:
        """Correct colour by hand. Exposure is in stops, temperature and tint run from -1 to 1."""
        given = locals()
        values: dict[str, Curve | str | bool] = {
            name: numeric(Param(name, *limits), given[name], self.at, self.until)
            for name, limits in GRADE.items()
        }
        self._add("grade", None, None, None, values)
        return self

    def _add(
        self,
        name: str,
        entry: Entry | None,
        at: float | None,
        until: float | None,
        values: dict[str, Curve | str | bool],
    ) -> None:
        first, last = self._span(at, until)
        call = FxCall(
            name, entry, first, last, at is None, until is None, values, caller_location()
        )
        self.effects.append(call)

    def _span(self, at: float | None, until: float | None) -> tuple[float, float]:
        first = self._inside(at)
        last = self.until if until is None else min(number("until", until, low=0), self.until)
        if last <= first:
            raise invalid(f"The effect ends at {last:.3f}s, before it starts.", "use a later until")
        return first, last

    def _inside(self, at: float | None) -> float:
        if at is None:
            return self.at
        time = number("at", at, low=0)
        if not self.at - 1e-6 <= time < self.until:
            raise invalid(
                f'at={time:.3f} is outside layer "{self.name}".',
                f"use a time on the output timeline, from {self.at:.3f} to {self.until:.3f}",
            )
        return time


class Adjustment(Filtered):
    """Effects on everything beneath."""


def lut_path(name: str, root: Path) -> Path:
    return (root / name.removeprefix("lut:")).resolve()
