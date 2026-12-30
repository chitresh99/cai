"""Facts as pictures: places on a map, and a year as a line."""

import math
import re
from pathlib import Path

import cv2
import numpy as np
import skia

from cai import ease
from cai.checks import invalid
from cai.engine.drawing import Frame
from cai.generate.tools import colors as listed
from cai.generate.tools import faded, ink, write
from cai.registry import FontName, Positive, generator

_LAND = Path(__file__).with_name("land.png")  # Natural Earth, public domain, a pixel a degree
_PLACE = re.compile(r"\s*(-?\d+(?:\.\d+)?)[\s,]+(-?\d+(?:\.\d+)?)\s*(.*?)\s*")


@generator("world_map")
def world_map(
    canvas: skia.Canvas,
    frame: Frame,
    places: str = "",
    x: float = 0,
    y: float = 25,
    zoom: Positive = 1.0,
    every: Positive = 0.25,
    land: str = "#B2BCEB99",
    color: str = "#FF4D2E",
    text: str = "#FFFFFF",
    font: FontName = "Inter",
    size: Positive = 34,
) -> None:
    """The world in dots. `places` appear one after another, joined by arcs.

    They are written as "-80.6 28.6 Florida; 9.1 45.5 Milan": longitude, latitude, name.
    `x` and `y` are what the middle looks at, also in degrees.
    """
    spots: list[tuple[float, float, str]] = []
    for part in filter(str.strip, places.split(";")):
        found = _PLACE.fullmatch(part)
        if not found:
            raise invalid(f"{part.strip()!r} is not a place.", 'places="-80.6 28.6 Florida"')
        spots.append((float(found[1]), float(found[2]), found[3]))
    width, height = frame.size
    scale = max(width / 360, height / 170) * zoom

    def at(lon: float, lat: float) -> tuple[float, float]:
        return width / 2 + (lon - x) * scale, height / 2 - (lat - y) * scale * 1.15

    dots = frame.ctx.keep("land", _dots)
    across = width / 2 + (dots[:, 0] - x) * scale
    down = height / 2 - (dots[:, 1] - y) * scale * 1.15
    seen = (across > -20) & (across < width + 20) & (down > -20) & (down < height + 20)
    points = [skia.Point(float(a), float(b)) for a, b in zip(across[seen], down[seen], strict=True)]
    paint = ink(listed(land)[0], 1.5 * scale)
    canvas.drawPoints(skia.Canvas.PointMode.kPoints_PointMode, points, paint)
    shade, letters = listed(color)[0], listed(text)[0]
    for n, (lon, lat, name) in enumerate(spots):
        age = frame.time - n * every
        if age < 0:
            break
        here = at(lon, lat)
        if n:
            before = at(*spots[n - 1][:2])
            arc = skia.Path()
            arc.moveTo(*before)
            lift = 0.32 * math.dist(before, here)
            arc.quadTo((before[0] + here[0]) / 2, min(before[1], here[1]) - lift, *here)
            whole, part = skia.PathMeasure(arc, False), skia.Path()
            reach = whole.getLength() * ease.out_cubic(min(1.0, (age + 0.03) / 0.25))
            whole.getSegment(0, reach, part, True)
            canvas.drawPath(part, ink(shade, 5))
        for ring in range(2):
            grown = (age - ring * 0.18) / 0.8
            if 0 < grown < 1:
                canvas.drawCircle(*here, 16 + 120 * grown, ink(faded(shade, 1 - grown), 4))
        canvas.drawCircle(*here, 12, ink(shade))
        if name:
            write(canvas, name, here[0], here[1] + 14 + size * 0.75, size, font, ink(letters))


def _dots() -> np.ndarray:
    """Longitude and latitude of points on land, a little further apart than they are large."""
    image = cv2.imread(str(_LAND), cv2.IMREAD_GRAYSCALE)
    assert image is not None
    step = 2.2
    lon, lat = np.meshgrid(np.arange(-179, 180, step), np.arange(-56, 84, step))
    lon, lat = lon.ravel(), lat.ravel()
    solid = image[(90 - lat).astype(int).clip(0, 179), (lon + 180).astype(int).clip(0, 359)] > 127
    return np.stack([lon[solid], lat[solid]], axis=1)


@generator("line_graph")
def line_graph(
    canvas: skia.Canvas,
    frame: Frame,
    values: str = "2 3 2.5 6 3 4 3 8 5 10 7 9",
    labels: str = "",
    over: Positive = 1.0,
    width: Positive = 860,
    height: Positive = 420,
    line: Positive = 8,
    color: str = "#FF4D2E",
    axis: str = "#FFFFFF66",
    font: FontName = "Inter",
    size: Positive = 28,
) -> None:
    """A line drawn from left to right in `over` seconds, with a point at its head.

    `values` are numbers with spaces between, and `labels` are words to put under it.
    """
    try:
        numbers = [float(value) for value in values.replace(",", " ").split()]
    except ValueError:
        numbers = []
    if len(numbers) < 2:
        raise invalid(f"line_graph cannot draw {values!r}.", 'values="2 5 3 9"')
    left, top = (frame.size[0] - width) / 2, (frame.size[1] - height) / 2
    low, high = min(0.0, *numbers), max(numbers)
    down = top + height - (np.array(numbers) - low) / ((high - low) or 1) * height
    share = ease.out_cubic(min(1.0, frame.time / over)) if over else 1.0
    head = share * (len(numbers) - 1)
    steps = np.append(np.arange(0, head, 1 / 16), head)
    whole = np.minimum(steps.astype(int), len(numbers) - 2)
    part = steps - whole
    bend = part * part * (3 - 2 * part)  # flat at every value, so that it never overshoots
    ys = down[whole] + (down[whole + 1] - down[whole]) * bend
    xs = left + steps / (len(numbers) - 1) * width
    shade, base = listed(color)[0], top + height + line * 2
    canvas.drawLine(left, base, left + width, base, ink(listed(axis)[0], 3))
    names = labels.split()
    for i, name in enumerate(names):
        middle = left + (i + 0.5) * width / len(names)
        write(canvas, name, middle, base + size * 1.1, size, font, ink(listed(axis)[0]))
    path = skia.Path()
    points = [skia.Point(float(a), float(b)) for a, b in zip(xs, ys, strict=True)]
    path.addPoly(points, False)
    canvas.drawPath(path, ink(shade, line))
    canvas.drawCircle(points[-1], line * 4.5, ink(faded(shade, 0.25)))
    canvas.drawCircle(points[-1], line * 2, ink(shade))
