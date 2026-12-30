"""Things with a picture on them: a wall of lamps, and many screens at once."""

import math
from functools import lru_cache
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import skia

from cai.engine.drawing import Frame
from cai.generate.tools import colors as listed
from cai.generate.tools import ink, write
from cai.media.sheet import CELL, FRAMES
from cai.registry import FontName, Pictures, Positive, Unit, generator

_SMOOTH = skia.SamplingOptions(skia.FilterMode.kLinear, skia.MipmapMode.kNone)
_SHAPES = {"phone": (0.5, 1.0), "card": (1.0, 0.5625), "disc": (1.0, 1.0)}


@lru_cache(8)
def _letters(text: str, across: int, down: int, font: str) -> np.ndarray:
    """Which lamps are part of the text."""
    from cai.text.fonts import measure, resolve

    size = down * 8.0
    wide = measure(text, resolve(font, 100, None, None, Path()), 100) / 100
    size = min(size, across * 8 * 0.9 / wide)
    surface = skia.Surface(across * 8, down * 8)
    with surface as canvas:
        write(canvas, text, across * 4, down * 4, size, font, ink(skia.ColorWHITE))
    alpha = surface.makeImageSnapshot().toarray()[:, :, 3]
    return np.asarray(cv2.resize(alpha, (across, down), interpolation=cv2.INTER_AREA)) > 110


@generator("light_wall")
def light_wall(
    canvas: skia.Canvas,
    frame: Frame,
    text: str = "2026",
    settle: Unit = 1.0,
    lamp: Positive = 27,
    colors: str = "#FFFFFF #96A5FF",
    off: str = "#14183699",
    background: str = "#020308",
    font: FontName = "Anton",
) -> None:
    """A wall of flickering lamps. Run `settle` from 0 to 1 and they become the text."""
    width, height = frame.size
    lamp = max(6.0, lamp)
    across, down = math.ceil(width / lamp), math.ceil(height / lamp)
    canvas.clear(listed(background)[0])
    order = frame.fixed("order").random((down, across), np.float32)
    shades = listed(colors)
    kind = frame.fixed("kind").integers(0, len(shades), (down, across))
    flicker = frame.ctx.steady(15).random((down, across), np.float32)
    x = (np.arange(across) - across / 2) / across
    y = (np.arange(down)[:, None] - down / 2) / across
    done = order * 0.5 + np.hypot(x, y) * 0.7 < settle * 1.2
    noise = np.where(flicker > 0.55, 0.25 + 0.75 * flicker, 0)
    level = np.where(done, _letters(text, across, down, font) * (0.8 + 0.2 * flicker), noise)
    paint = np.array(
        [[skia.ColorGetB(c), skia.ColorGetG(c), skia.ColorGetR(c), 255] for c in shades]
    )
    dark = listed(off)[0]
    share = skia.ColorGetA(dark) / 255
    rest = np.array([skia.ColorGetB(dark), skia.ColorGetG(dark), skia.ColorGetR(dark), 255])
    lit = paint[kind] * level[:, :, None] + rest * (share * (1 - level[:, :, None]))
    image = skia.Image.fromarray(
        np.ascontiguousarray(lit.clip(0, 255).astype(np.uint8)),
        colorType=skia.kBGRA_8888_ColorType,
        copy=True,
    )
    left, top = (width - across * lamp) / 2, (height - down * lamp) / 2
    canvas.drawImageRect(image, skia.Rect.MakeXYWH(left, top, across * lamp, down * lamp))
    gap = ink(listed(background)[0], lamp * 0.24)
    for i in range(across + 1):
        canvas.drawLine(left + i * lamp, 0, left + i * lamp, height, gap)
    for i in range(down + 1):
        canvas.drawLine(0, top + i * lamp, width, top + i * lamp, gap)


@generator("screen_wall")
def screen_wall(
    canvas: skia.Canvas,
    frame: Frame,
    files: Pictures = "",
    shape: Literal["phone", "card", "disc"] = "phone",
    size: Positive = 560,
    gap: Positive = 34,
    zoom: Positive = 1.0,
    turn: float = 0,
    x: float = 0,
    y: float = 0,
    first: Positive = 0,
    edge: str = "#04050C",
    background: str = "#04050C",
) -> None:
    """Rows of phones, cards or discs that play your files. Shrink `zoom` to show more of them.

    `files` are pictures and clips with commas between. The one in the middle is number `first`.
    """
    sheet = frame.ctx.keep(("sheet", files), lambda: skia.Image.open(files))
    rows = sheet.height() // CELL
    width, height = frame.size
    canvas.clear(listed(background)[0])
    canvas.translate(width / 2, height / 2)
    canvas.rotate(turn)
    zoom = max(0.03, zoom)
    canvas.scale(zoom, zoom)
    canvas.translate(x, y)
    part = _SHAPES[shape]
    high = size * (part[1] if shape == "card" else 1)
    wide = size * part[0]
    step_x, step_y = wide + gap, high + gap
    if shape == "disc":
        step_y *= math.sqrt(3) / 2  # packed as closely as they go
    reach = math.hypot(width, height) / 2 / zoom
    moment = int(frame.time * 15 + 1e-6)
    cut_x, cut_y = CELL * (1 - part[0]) / 2, CELL * (1 - part[1]) / 2
    corner = {"phone": 0.07 * size, "card": 0.035 * size, "disc": size / 2}[shape]
    frame_paint = ink(listed(edge)[0], max(4.0, size * 0.02))
    for row in range(math.floor((-reach - y) / step_y), math.ceil((reach - y) / step_y) + 1):
        shift = step_x / 2 if row % 2 else 0
        for column in range(
            math.floor((-reach - x) / step_x) - 1, math.ceil((reach - x) / step_x) + 1
        ):
            middle_x, middle_y = column * step_x + shift, row * step_y
            which = (round(first) + column * 5 + row * 3) % rows
            cell = (moment + column * 3 + row * 7) % FRAMES
            source = skia.Rect.MakeXYWH(
                cell * CELL + cut_x, which * CELL + cut_y, CELL * part[0], CELL * part[1]
            )
            box = skia.Rect.MakeXYWH(middle_x - wide / 2, middle_y - high / 2, wide, high)
            if zoom < 0.15:  # too small for its corners to be seen
                canvas.drawImageRect(sheet, source, box, _SMOOTH)
                continue
            shaped = skia.RRect.MakeRectXY(box, corner, corner)
            canvas.save()
            canvas.clipRRect(shaped, True)
            canvas.drawImageRect(sheet, source, box, _SMOOTH)
            canvas.restore()
            canvas.drawRRect(shaped, frame_paint)
