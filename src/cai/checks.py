"""Checks on the values an edit passes in."""

import math
import re
from fractions import Fraction

from cai.errors import CaiError, caller_location


def invalid(message: str, fix: str) -> CaiError:
    return CaiError("E007", message, fix=fix, location=caller_location())


def number(label: str, value: float, *, low: float = -math.inf, above: bool = False) -> float:
    """A finite number, at least `low`, or greater than it when `above` is set."""
    if isinstance(value, bool) or not isinstance(value, (int, float, Fraction)):
        raise invalid(f"{label} must be a number, got {value!r}.", f"{label}=1.5")
    if not math.isfinite(value) or value < low or (above and value == low):
        limit = f"more than {low:g}" if above else f"{low:g} or more"
        raise invalid(f"{label} is {value}.", f"use a {label} of {limit}")
    return float(value)


def color(label: str, value: str) -> tuple[int, int, int, int]:
    """#RRGGBB or #RRGGBBAA as blue, green, red and alpha."""
    if not isinstance(value, str) or not re.fullmatch(r"#([0-9a-fA-F]{2}){3,4}", value):
        raise invalid(f"{label} {value!r} is not a colour.", 'use "#RRGGBB" or "#RRGGBBAA"')
    red, green, blue, alpha = (int((value + "FF")[i : i + 2], 16) for i in (1, 3, 5, 7))
    return blue, green, red, alpha


def length(label: str, value: float) -> float:
    return number(label, value, low=0, above=True)
