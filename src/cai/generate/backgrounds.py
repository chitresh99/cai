"""Things to put behind the rest: gradients, noise, paper, lines and rays."""

import math
from typing import Literal

import cv2
import numpy as np
import skia

from cai.engine.drawing import Frame
from cai.generate.tools import colors as listed
from cai.generate.tools import ink
from cai.registry import AtLeastOne, Positive, Unit, generator


@generator("gradient", opaque=True)
def gradient(
    canvas: skia.Canvas,
    frame: Frame,
    colors: str = "#12002F #7B2FF7 #F107A3",
    kind: Literal["linear", "radial"] = "linear",
    angle: float = 90,
    spin: float = 0,
) -> None:
    """Colours running into each other. One colour alone is a flat background."""
    width, height = frame.size
    shades = listed(colors)
    if len(shades) == 1:
        canvas.clear(shades[0])
        return
    if spin:
        angle += spin * frame.time
    cos, sin = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    half = (abs(cos) * width + abs(sin) * height) / 2
    x, y = width / 2, height / 2
    if kind == "linear":
        ends = (
            skia.Point(x - cos * half, y - sin * half),
            skia.Point(x + cos * half, y + sin * half),
        )
        shader = skia.GradientShader.MakeLinear(ends, shades)
    else:
        shader = skia.GradientShader.MakeRadial(skia.Point(x, y), math.hypot(x, y), shades)
    canvas.drawPaint(skia.Paint(Shader=shader, Dither=True))


@generator("mesh_gradient", opaque=True)
def mesh_gradient(
    canvas: skia.Canvas,
    frame: Frame,
    colors: str = "#FF5F6D #FFC371 #6A3093 #24C6DC #1D2B64",
    speed: Positive = 0.15,
    softness: Unit = 0.5,
) -> None:
    """Soft pools of colour that drift through each other."""
    shades = np.array(
        [[skia.ColorGetB(c), skia.ColorGetG(c), skia.ColorGetR(c)] for c in listed(colors)],
        np.float32,
    )
    height, width = frame.pixels.shape[:2]
    rows, columns = 48, max(4, round(48 * width / height))
    across = (np.arange(columns, dtype=np.float32) + 0.5) / columns
    down = ((np.arange(rows, dtype=np.float32) + 0.5) / rows)[:, None]
    chance = frame.fixed("pools").random((len(shades), 4))
    turn = frame.time * speed if speed else 0.0
    total, weights = np.zeros((rows, columns, 3), np.float32), np.zeros((rows, columns), np.float32)
    for i, shade in enumerate(shades):
        home = (i + chance[i, 0]) / len(shades) * math.tau
        x = 0.5 + 0.5 * math.sin(home + math.tau * turn * (0.6 + chance[i, 1]))
        y = 0.5 + 0.5 * math.cos(home * 1.7 + math.tau * turn * (0.6 + chance[i, 2]))
        far = (across - x) ** 2 + (down - y) ** 2
        weight = 1 / (far + 0.01 + 0.09 * softness) ** (3 - 1.5 * softness)
        total += weight[:, :, None] * shade
        weights += weight
    small = frame.ctx.scratch(3, 8, np.float32)
    cv2.resize(
        total / weights[:, :, None], small.shape[1::-1], dst=small, interpolation=cv2.INTER_CUBIC
    )
    # Kept as fractions until the end, because rounding first would show as bands.
    whole = frame.ctx.scratch(3, kind=np.float32)
    cv2.resize(small, (width, height), dst=whole, interpolation=cv2.INTER_LINEAR)
    rounded = frame.ctx.scratch(3)
    cv2.convertScaleAbs(whole, dst=rounded)
    cv2.cvtColor(rounded, cv2.COLOR_BGR2BGRA, dst=frame.pixels)


def _clouds(frame: Frame, label: str, cell: float, moment: float) -> np.ndarray:
    """Smooth noise from 0 to 1 at an eighth of the frame, the same in a draft as in the final."""
    cell = max(16.0, cell)
    across, down = (math.ceil(side / cell) + 2 for side in frame.size)
    step = math.floor(moment)
    before = frame.fixed(f"{label}/{step}").random((down, across), np.float32)
    after = frame.fixed(f"{label}/{step + 1}").random((down, across), np.float32)
    share = moment - step
    grid = before + (after - before) * (share * share * (3 - 2 * share))
    width, height = (max(1, side // 8) for side in frame.ctx.size)
    x, y = frame.size[0] / width / cell, frame.size[1] / height / cell  # cells for each pixel
    matrix = np.array([[x, 0, 0.5 + x / 2], [0, y, 0.5 + y / 2]])
    way = cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP
    made = cv2.warpAffine(grid, matrix, (width, height), flags=way, borderMode=cv2.BORDER_REPLICATE)
    return np.clip(made, 0, 1)


@generator("noise")
def noise(
    canvas: skia.Canvas,
    frame: Frame,
    color: str = "#FFFFFF",
    size: Positive = 320,
    speed: Positive = 0.5,
    amount: Unit = 0.6,
) -> None:
    """Drifting smoke or cloud in one colour, clear where it is thin."""
    moment = frame.time * speed if speed else 0.0
    ctx = frame.ctx
    mask = _clouds(frame, "large", size, moment) * 0.6
    mask += _clouds(frame, "middle", size / 2.3, moment * 1.7) * 0.28
    mask += _clouds(frame, "small", size / 5, moment * 2.6) * 0.12
    mask = np.clip((mask - 0.75 + amount * 0.6) / 0.45, 0, 1)
    paint = listed(color)[0]
    solid = skia.ColorGetA(paint) / 255
    parts = skia.ColorGetB(paint), skia.ColorGetG(paint), skia.ColorGetR(paint), 255
    small = ctx.scratch(divide=8)
    small[:] = np.rint(mask[:, :, None] * np.array(parts, np.float32) * solid)
    cv2.resize(small, ctx.size, dst=frame.pixels, interpolation=cv2.INTER_CUBIC)
    # The curve can pass a colour above its alpha, which premultiplied pixels must not do.
    alpha, four = ctx.scratch(1), ctx.scratch()
    cv2.extractChannel(frame.pixels, 3, alpha)
    cv2.merge([alpha] * 4, four)
    cv2.min(frame.pixels, four, dst=frame.pixels)


@generator("paper", opaque=True)
def paper(canvas: skia.Canvas, frame: Frame, color: str = "#EFE8DA", texture: Unit = 0.5) -> None:
    """A sheet of paper with fibres and uneven tone. It stands still."""
    height, width = frame.pixels.shape[:2]
    chance = frame.fixed("paper")
    scale = frame.ctx.scale
    shade = np.zeros((height, width), np.float32)
    for cell, strength in ((420, 5), (60, 3), (5, 5), (1.5, 6)):
        shape = [max(2, math.ceil(side / max(1.0, cell * scale))) for side in (height, width)]
        rough = chance.standard_normal(shape, np.float32)
        shade += cv2.resize(rough, (width, height), interpolation=cv2.INTER_CUBIC) * strength
    canvas.clear(listed(color)[0])
    for _ in range(round(500 * texture)):
        x, y = chance.random() * frame.size[0], chance.random() * frame.size[1]
        turn, long = chance.random() * math.tau, 10 + 30 * chance.random()
        dark = chance.random() < 0.6
        fibre = ink(skia.Color(60, 45, 30, 34) if dark else skia.Color(255, 255, 255, 60), 1.4)
        path = skia.Path()
        path.moveTo(x, y)
        bend = turn + chance.uniform(-0.9, 0.9)
        path.quadTo(
            x + math.cos(turn) * long / 2,
            y + math.sin(turn) * long / 2,
            x + math.cos(bend) * long,
            y + math.sin(bend) * long,
        )
        canvas.drawPath(path, fibre)
    made = frame.pixels[:, :, :3] + shade[:, :, None] * texture
    frame.pixels[:, :, :3] = np.clip(np.rint(made), 0, 255)


@generator("grid_lines")
def grid_lines(
    canvas: skia.Canvas,
    frame: Frame,
    color: str = "#FFFFFF55",
    size: AtLeastOne = 120,
    width: Positive = 2,
    dx: float = 0,
    dy: float = 0,
) -> None:
    """Straight lines across and down. `dx` and `dy` move them, in pixels a second."""
    across, down = frame.size
    paint = ink(listed(color)[0], width)
    left = (across / 2 + (dx * frame.time if dx else 0)) % size
    top = (down / 2 + (dy * frame.time if dy else 0)) % size
    path = skia.Path()  # one path, so that lines that cross are not brighter there
    for i in range(-1, math.ceil(across / size) + 1):
        path.moveTo(left + i * size, -width)
        path.lineTo(left + i * size, down + width)
    for i in range(-1, math.ceil(down / size) + 1):
        path.moveTo(-width, top + i * size)
        path.lineTo(across + width, top + i * size)
    canvas.drawPath(path, paint)


@generator("rays")
def rays(
    canvas: skia.Canvas,
    frame: Frame,
    colors: str = "#FFD400",
    count: AtLeastOne = 16,
    speed: float = 12,
    x: float = 0.5,
    y: float = 0.5,
) -> None:
    """A sunburst turning about a point. With one colour, every other ray is clear."""
    width, height = frame.size
    shades = listed(colors)
    count = max(1, round(count))
    middle = width * x, height * y
    reach = 2 * (math.hypot(width, height) + math.hypot(middle[0], middle[1]))
    turn = math.radians(speed * frame.time) if speed else 0.0
    slots = 2 * count if len(shades) == 1 else count * len(shades)
    step = math.tau / slots
    for k, shade in enumerate(shades):
        path = skia.Path()
        for i in range(k, slots, max(2, len(shades))):
            path.moveTo(*middle)
            for side in (0.0, 0.5, 1.0):  # a wide ray needs a corner beyond the frame
                angle = turn + (i + side) * step
                path.lineTo(
                    middle[0] + math.cos(angle) * reach, middle[1] + math.sin(angle) * reach
                )
            path.close()
        canvas.drawPath(path, ink(shade))
