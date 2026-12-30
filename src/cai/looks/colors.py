"""What each look does, on red, green and blue as floats where 0 is black and 1 is white."""

from collections.abc import Callable, Sequence
from functools import lru_cache
from pathlib import Path

import numpy as np

from cai.looks.names import LOOKS

Colors = np.ndarray
Step = tuple[str, tuple[tuple[str, float], ...]]  # a name and its parameters

_LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)


def run(steps: Sequence[Step], colors: Colors) -> Colors:
    for name, settings in steps:
        values = dict(settings)
        if name == "grade":
            colors = grade(colors, **values)
            continue
        if name == "level":
            colors = level(colors, **values)
            continue
        made = lut(colors, name[4:]) if name.startswith("lut:") else _LOOKS[name](colors)
        strength = values["strength"]
        colors = colors + (np.clip(made, 0, 1) - colors) * strength
    return colors


def separable(steps: Sequence[Step]) -> bool:
    """Whether red, green and blue never affect one another, so that three curves are enough."""
    return all(name == "grade" and dict(values)["saturation"] == 1 for name, values in steps)


def luma(colors: Colors) -> Colors:
    return (colors @ _LUMA)[..., None]


def saturate(colors: Colors, amount: float) -> Colors:
    grey = luma(colors)
    return grey + (colors - grey) * amount


def contrast(colors: Colors, amount: float, middle: float = 0.45) -> Colors:
    """An S curve that keeps black and white where they are. 0 changes nothing."""
    colors = np.clip(colors, 0, 1)
    power = 1 + amount
    low = middle * (colors / middle) ** power
    high = 1 - (1 - middle) * ((1 - colors) / (1 - middle)) ** power
    return np.where(colors < middle, low, high)


def tone(colors: Colors, shadows: Sequence[float], highlights: Sequence[float]) -> Colors:
    """Add one colour where it is dark, and another where it is bright."""
    light = np.clip(luma(colors), 0, 1)
    dark = np.array(shadows, np.float32) * (1 - light) ** 2
    return colors + dark + np.array(highlights, np.float32) * light**2


def levels(colors: Colors, black: float, white: float) -> Colors:
    return black + np.clip(colors, 0, 1) * (white - black)


def grade(
    colors: Colors,
    exposure: float,
    contrast: float,
    saturation: float,
    temperature: float,
    tint: float,
    lift: float,
    gamma: float,
    gain: float,
) -> Colors:
    balance = [1 + 0.25 * temperature, 1 - 0.2 * tint, 1 - 0.25 * temperature]
    # Exposure is light, so it is applied to light and not to the encoded numbers.
    colors = np.clip(colors, 0, 1) * 2 ** (exposure / 2.2) * np.array(balance, np.float32)
    colors = colors * gain + lift * (1 - colors)
    colors = (colors - 0.45) * contrast + 0.45
    colors = np.clip(colors, 0, None) ** (1 / gamma)
    return np.clip(saturate(colors, saturation) if saturation != 1 else colors, 0, 1)


def level(colors: Colors, black: float, white: float, power: float, strength: float) -> Colors:
    """Stretch to black and white, bring the middle to its place, and add a little of both."""
    made = np.clip((colors - black) / (white - black), 0, 1) ** power
    made = np.clip(saturate(made, 1.18), 0, 1)
    made = made * 0.4 + made * made * (3 - 2 * made) * 0.6
    return colors + (made - colors) * strength


def lut(colors: Colors, path: str) -> Colors:
    table, low, high = _table(path, Path(path).stat().st_mtime_ns)
    place = np.clip((colors - low) / (high - low), 0, 1) * (table.shape[0] - 1)
    cell = np.minimum(place.astype(np.int32), table.shape[0] - 2)
    part = place - cell
    if table.ndim == 2:
        channel = np.arange(3)
        return table[cell, channel] * (1 - part) + table[cell + 1, channel] * part
    total = np.zeros_like(colors)
    for corner in range(8):
        step = np.array([corner & 1, corner >> 1 & 1, corner >> 2 & 1])
        weight = np.where(step, part, 1 - part).prod(axis=-1)
        red, green, blue = np.moveaxis(cell + step, -1, 0)
        total += weight[..., None] * table[blue, green, red]
    return total


@lru_cache(maxsize=4)
def _table(path: str, modified: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    from cai.looks.apply import read_cube

    return read_cube(path)


def _cross_process(colors: Colors) -> Colors:
    red, green, blue = np.moveaxis(np.clip(colors, 0, 1), -1, 0)
    red = red + 0.22 * np.sin((red - 0.5) * np.pi) * red
    green = green + 0.12 * np.sin((green - 0.35) * np.pi)
    return saturate(np.stack([red, green, 0.16 + blue * 0.66], axis=-1), 1.2)


def _sepia(colors: Colors) -> Colors:
    grey = contrast(luma(colors), 0.15)
    return levels(grey, 0.05, 0.97) ** np.array([0.78, 1.0, 1.38], np.float32)


_LOOKS: dict[str, Callable[[Colors], Colors]] = {
    "clean": lambda c: saturate(contrast(c, 0.18), 1.12),
    "bleach": lambda c: contrast(saturate(c, 0.35), 0.75) * 1.04,
    "teal_orange": lambda c: saturate(
        tone(contrast(c, 0.3), (-0.09, 0.03, 0.09), (0.11, 0.02, -0.12)), 1.15
    ),
    "warm_film": lambda c: levels(
        tone(contrast(saturate(c, 0.92), 0.15), (0.03, 0.01, -0.01), (0.05, 0.01, -0.09)),
        0.045,
        0.97,
    ),
    "cold_night": lambda c: tone(
        contrast(saturate(c, 0.6), 0.25) * np.array([0.68, 0.82, 1.02], np.float32),
        (-0.01, 0.0, 0.04),
        (-0.02, 0.0, 0.02),
    ),
    "faded": lambda c: levels(
        tone(saturate(c, 0.68), (0.0, 0.01, 0.03), (0.02, 0.01, -0.02)), 0.12, 0.93
    ),
    "high_contrast_bw": lambda c: np.repeat(contrast(luma(c), 1.3), 3, axis=-1),
    "soft_bw": lambda c: np.repeat(levels(luma(c), 0.06, 0.94), 3, axis=-1),
    "cross_process": _cross_process,
    "neon": lambda c: saturate(
        tone(contrast(c, 0.45), (0.05, -0.04, 0.13), (0.03, -0.03, 0.06)), 1.55
    ),
    "sepia": _sepia,
    "y2k": lambda c: tone(
        saturate(np.clip(c, 0, 1) ** 0.8 * 1.08, 1.12), (0.0, 0.01, 0.06), (0.0, 0.02, 0.05)
    ),
}
assert _LOOKS.keys() == LOOKS.keys()
