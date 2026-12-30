"""Flashing that can be unsafe for people with photosensitive epilepsy.

It follows the web accessibility guidelines (WCAG 2.3.1): a flash is a pair of opposite changes in
brightness of a tenth or more, or into and out of strong red, over a quarter of the picture. More
than three in one second is a failure. The guidelines measure by viewing angle, which nobody can
know for a video, so the area here is a quarter of the whole frame.
"""

from dataclasses import dataclass

import cv2
import numpy as np

SAFE = 3  # flashes in a second
_AREA = 0.25
_CELLS = 18  # along the shorter side
_SHARE = np.arange(256) / 255
_LINEAR = np.where(_SHARE <= 0.04045, _SHARE / 12.92, ((_SHARE + 0.055) / 1.055) ** 2.4).astype(
    np.float32
)


@dataclass(frozen=True)
class Flashing:
    """A stretch with too many flashes in some second."""

    first: int
    end: int
    flashes: int  # in the worst second


def cells(image: np.ndarray) -> np.ndarray:
    """A picture shrunk to the few cells flashes are counted in."""
    height, width = image.shape[:2]
    scale = _CELLS / min(width, height)
    size = max(1, round(width * scale)), max(1, round(height * scale))
    return cv2.resize(image[:, :, :3], size, interpolation=cv2.INTER_AREA)


def find(frames: np.ndarray, fps: float) -> list[Flashing]:
    """Unsafe stretches in frames that cells() has shrunk, given in order."""
    light = _LINEAR[frames]
    blue, green, red = light[..., 0], light[..., 1], light[..., 2]
    luminance = 0.0722 * blue + 0.7152 * green + 0.2126 * red
    # Red counts as strong when it is at least four fifths of the light.
    strong = np.clip((red / np.maximum(blue + green + red, 1e-6) - 0.7) * 10, 0, 1)
    redness = strong * np.maximum(0, red - green - blue) * 320
    changes = [_changes(luminance, 0.1, 0.8), _changes(redness, 20, np.inf)]
    return [stretch for times in changes for stretch in _unsafe(times, fps)]


def _changes(values: np.ndarray, step: float, dark: float) -> list[int]:
    """Frames where enough of the picture turns brighter or darker, taking turns."""
    count = len(values)
    values = values.reshape(count, -1)
    # The furthest each cell has gone since it last turned, and which way it is going.
    high, low = values[0].copy(), values[0].copy()
    way = np.zeros(values.shape[1], np.int8)
    before = np.zeros((2, values.shape[1]), bool)
    times: list[int] = []
    last = 0
    for i in range(1, count):
        now = values[i]
        np.maximum(high, now, out=high)
        np.minimum(low, now, out=low)
        fell = (way >= 0) & (high - now >= step) & (now < dark)
        rose = (way <= 0) & (now - low >= step) & (low < dark) & ~fell
        way[fell], way[rose] = -1, 1
        turned = fell | rose
        high[turned], low[turned] = now[turned], now[turned]
        # Parts of the picture may turn a frame apart. That is still one change.
        for kind, cells_now in ((1, rose | before[1]), (-1, fell | before[0])):
            if kind != last and turned.any() and np.mean(cells_now) >= _AREA:
                times.append(i)
                last = kind
                rose, fell = np.zeros_like(rose), np.zeros_like(fell)
                break
        before[1], before[0] = rose, fell
    return times


def _unsafe(times: list[int], fps: float) -> list[Flashing]:
    found: list[Flashing] = []
    for i, first in enumerate(times):
        inside = [time for time in times[i:] if time - first < fps]
        flashes = len(inside) // 2
        if flashes <= SAFE:
            continue
        end = inside[-1] + 1
        if found and first < found[-1].end:
            worst = max(flashes, found[-1].flashes)
            found[-1] = Flashing(found[-1].first, max(end, found[-1].end), worst)
        else:
            found.append(Flashing(first, end, flashes))
    return found
