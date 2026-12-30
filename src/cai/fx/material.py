"""What letters and cut-out things are made of: metal, wet paint, worn ink, and depth."""

import math

import cv2
import numpy as np

from cai.checks import invalid
from cai.engine.context import Context
from cai.fx.tools import Image, bgr
from cai.registry import Positive, Unit, effect
from cai.style import STEEL


def _box(alpha: Image, room: int = 0) -> tuple[slice, slice] | None:
    """The part of a layer that holds anything, with some room around it."""
    x, y, wide, high = cv2.boundingRect(alpha)
    if not wide:
        return None
    rows = slice(max(0, y - room), min(alpha.shape[0], y + high + room))
    return rows, slice(max(0, x - room), min(alpha.shape[1], x + wide + room))


def _ramp(colors: str) -> np.ndarray:
    names = colors.split()
    if len(names) < 2 or any(len(name) != 7 or name[0] != "#" for name in names):
        raise invalid(f"{colors!r} is not a run of colours.", 'colors="#FFFFFF #707070 #101010"')
    stops = np.array([bgr(name) for name in names], np.float32)
    at, asked = np.linspace(0, 1, len(names)), np.linspace(0, 1, 256)
    return np.stack([np.interp(asked, at, stops[:, i]) for i in range(3)], axis=1)


@effect("steel")
def steel(
    frame: Image,
    ctx: Context,
    bevel: Positive = 16.0,
    colors: str = STEEL,
    brushed: Unit = 0.35,
    sweep: float = 0.35,
) -> Image:
    """Letters or shapes cast in metal, with cut edges and a light that passes over them.

    `colors` is what the metal reflects from top to bottom. `sweep` is how many times a second
    the light passes, and 0 holds it still.
    """
    out, alpha = ctx.out(), ctx.scratch(1)
    out[:] = 0
    cv2.extractChannel(frame, 3, alpha)
    box = _box(alpha)
    if box is None:
        return out
    height, down, across, spare = (ctx.scratch(1, kind=np.float32)[box] for _ in range(4))
    solid, plus, minus = (ctx.scratch(1)[box] for _ in range(3))
    reach = max(1.0, bevel * ctx.scale)
    cv2.threshold(alpha[box], 127, 255, cv2.THRESH_BINARY, dst=solid)
    solid[[0, -1]], solid[:, [0, -1]] = 0, 0  # an edge of the frame is an edge of the metal
    cv2.distanceTransform(solid, cv2.DIST_L2, 5, dst=spare)
    np.minimum(np.divide(spare, reach, out=spare), 1, out=spare)
    cv2.GaussianBlur(spare, (0, 0), max(0.4, reach / 9), dst=height)
    cv2.Sobel(height, cv2.CV_32F, 1, 0, dst=across, scale=reach / 8)
    cv2.Sobel(height, cv2.CV_32F, 0, 1, dst=down, scale=reach / 8)
    rows, columns = solid.shape
    y = np.linspace(0, 1, rows, dtype=np.float32)[:, None]
    x = np.linspace(0, 1, columns, dtype=np.float32)[None]
    # The flat faces bend the room a little, and the cut edges throw it far up or down.
    at = np.add(9 * x, 5 * y, out=height)
    np.multiply(np.sin(at, out=at), 0.035, out=at)
    np.add(at, 0.16 + 0.62 * y, out=at)
    cv2.addWeighted(at, 1, down, -0.42, 0, dst=at)
    cv2.addWeighted(at, 1, across, -0.16, 0, dst=at)
    lines = ctx.keep(("steel", "lines", ctx.scale), lambda: _lines(ctx))
    cv2.addWeighted(at, 255, lines[box], 86.7 * brushed, -43.35 * brushed, dst=at)
    np.clip(at, 0, 255, out=at)
    cv2.convertScaleAbs(at, dst=plus)
    four = ctx.scratch()[box]
    cv2.merge([plus] * 4, four)
    table = np.full((1, 256, 4), 255, np.uint8)
    table[0, :, :3] = _ramp(colors)
    made = out[box]
    cv2.LUT(four, table, dst=made)
    # What the light adds, with a glint that passes, and what the shade takes away.
    side = cv2.addWeighted(down, 0.75, across, 0.55, 0, dst=down)
    np.clip(side, -1, 1, out=side)
    passing = (ctx.time * sweep) % 1 * 1.7 - 0.35 if sweep else 0.3
    glint = np.divide(np.add(x, 0.22 * y - passing, out=across), 0.05, out=across)
    np.multiply(np.multiply(glint, glint, out=glint), -1, out=glint)
    np.multiply(np.exp(glint, out=glint), 110, out=glint)
    np.multiply(np.maximum(side, 0, out=spare), 95, out=spare)
    cv2.convertScaleAbs(spare, dst=minus)
    np.multiply(np.minimum(side, 0, out=spare), -90, out=spare)
    cv2.convertScaleAbs(cv2.add(spare, glint, dst=spare), dst=plus)
    cv2.merge([plus] * 4, four)
    cv2.add(made, four, dst=made)
    cv2.merge([minus] * 4, four)
    cv2.subtract(made, four, dst=made)
    made[:, :, 3] = 255
    cv2.merge([alpha[box]] * 4, four)
    cv2.multiply(made, four, dst=made, scale=1 / 255)
    return out


def _grid(rng: np.random.Generator, ctx: Context, across: float, down: float) -> np.ndarray:
    """Smooth noise in cells of so many project pixels, the same at any size of render."""
    width, height = (round(side / ctx.scale) for side in ctx.size)
    cells = rng.random(
        (math.ceil(height / down) + 1, math.ceil(width / across) + 1), dtype=np.float32
    )
    small = min(across, down) * ctx.scale < 1
    how = cv2.INTER_AREA if small else cv2.INTER_CUBIC
    return cv2.resize(cells, ctx.size, interpolation=how)


def _lines(ctx: Context) -> np.ndarray:
    """Fine scratches along the metal, from 0 to 1."""
    rng = np.random.default_rng(11)
    return (_grid(rng, ctx, 60, 2) + _grid(rng, ctx, 90, 6)) / 2


@effect("drip")
def drip(
    frame: Image,
    ctx: Context,
    amount: Unit = 1.0,
    length: Positive = 190.0,
    count: Positive = 30.0,
    width: Positive = 16.0,
    color: str = "",
) -> Image:
    """Wet paint running down from the lower edges of letters or anything cut out.

    Run `amount` from 0 to 1 to let it run. It takes the colour of what it leaves, unless `color`
    is given. From a picture that fills the frame it runs from the top.
    """
    out, alpha = ctx.out(), ctx.scratch(1)
    out[:] = frame
    cv2.extractChannel(frame, 3, alpha)
    box = _box(alpha)
    if box is None or amount <= 0:
        return out
    rng, across = ctx.fixed("drip"), box[1]
    if not color and ctx.opaque:
        color = "#000000"
    wet, tone = ctx.scratch(1), ctx.scratch()
    for number in range(max(0, round(count))):
        share, long, wide, late, which = rng.random(5)
        column = round(across.start + (0.02 + 0.96 * share) * (across.stop - 1 - across.start))
        if ctx.opaque:
            top = 0
        else:
            found = np.flatnonzero(np.diff((alpha[:, column] > 127).astype(np.int8)) < 0)
            if not len(found):
                continue
            near = round(max(2.0, width * ctx.scale * 0.8))
            level = [int(row) for row in found if _flat(alpha, int(row), column, near)]
            if not level:
                continue
            top = level[-1] if which < 0.75 else level[int(which * 97) % len(level)]
        run = min(1.0, max(0.0, (amount - late * 0.35) / 0.65))
        run = 1 - (1 - run) ** 2
        half = max(0.8, width * ctx.scale * (0.35 + 0.65 * wide * wide) / 2)
        reach = length * ctx.scale * (0.18 + 0.82 * long**1.6) * run
        if reach < 1:
            continue
        shape = _drop(column, top, reach, half, number)
        wet[:] = 0
        cv2.fillPoly(wet, [np.rint(shape * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
        area = _box(wet)
        if area is None:
            continue
        if color:
            paint: tuple[int, ...] = bgr(color)
        else:
            above = frame[max(0, top - 3), column]
            paint = tuple(int(value) for value in above[:3])
        cv2.merge([wet[area]] * 4, tone[area])
        run_down = tone[area].astype(np.float32) * (np.array([*paint, 255], np.float32) / 255)
        # A line of light down one side makes it look wet.
        middle = np.arange(area[1].start, area[1].stop, dtype=np.float32) - (column - half * 0.35)
        gleam = np.exp(-((middle / max(0.8, half * 0.22)) ** 2)) * 46
        run_down[:, :, :3] += gleam[None, :, None] * (tone[area][:, :, 3:] / 255)
        under = out[area].astype(np.float32)
        keep = 1 - under[:, :, 3:] / 255 if not ctx.opaque else 1 - tone[area][:, :, 3:] / 255
        mixed = run_down * keep + under if not ctx.opaque else run_down + under * keep
        out[area] = np.clip(mixed, 0, 255)
    if ctx.opaque:
        out[:, :, 3] = 255
    return out


def _flat(alpha: Image, row: int, column: int, near: int) -> bool:
    """Whether an edge runs about level there, since paint gathers there and not on a slope."""
    sides = max(0, column - near), min(alpha.shape[1] - 1, column + near)
    above, below = max(0, row - near), min(alpha.shape[0] - 1, row + near)
    return all(alpha[above, side] > 127 and alpha[below, side] < 128 for side in sides)


def _drop(x: float, top: float, reach: float, half: float, number: int) -> np.ndarray:
    """The outline of one run of paint: wide where it leaves, thin, and round at its foot."""
    steps = np.linspace(0, 1, 26)
    foot = half * 1.25
    side = half * (0.62 + 1.5 * np.exp(-steps * reach / (half * 1.6)))
    near = np.clip((steps * reach - (reach - 3.4 * foot)) / (2.2 * foot), 0, 1)
    side = side * (1 - near) + foot * near
    lean = np.sin(steps * 2.2 + number) * half * 0.18
    y = top - 2 + steps * max(0.0, reach - foot)
    turn = np.linspace(0, math.pi, 12)
    round_x, round_y = x + lean[-1] + foot * np.cos(turn), y[-1] + foot * np.sin(turn)
    right = np.stack([x + lean + side, y], 1)
    left = np.stack([x + lean - side, y], 1)[::-1]
    return np.concatenate([right, np.stack([round_x, round_y], 1), left]).astype(np.float32)


@effect("worn")
def worn(frame: Image, ctx: Context, amount: Unit = 0.4, size: Positive = 2.0) -> Image:
    """Ink that has been rubbed and scratched away, as on an old stencil or a wall."""

    def make() -> np.ndarray:
        width, height = ctx.size
        rng = np.random.default_rng(12)
        total = np.zeros((height, width), np.float32)
        for cell, weight in ((size, 0.16), (size * 3, 0.17), (size * 12, 0.25), (size * 60, 0.42)):
            total += weight * _grid(rng, ctx, max(1.0, cell), max(1.0, cell))
        for _ in range(70):
            x, y = rng.random(2) * (width, height)
            turn, long = rng.normal(0.25, 0.3), rng.exponential(0.09) * width
            end = int(x + math.cos(turn) * long), int(y + math.sin(turn) * long)
            low = 0.05 + 0.2 * rng.random() + max(0.0, 0.3 * (0.6 - ctx.scale))
            cv2.line(total, (int(x), int(y)), end, low, 1, cv2.LINE_AA)
        levels = np.sort(total.ravel()[:: max(1, total.size // 65536)])
        rank = np.interp(total, levels, np.linspace(0, 255, len(levels)))
        return np.rint(rank).astype(np.uint8)

    if amount <= 0:
        return frame
    rank = ctx.keep(("worn", size, ctx.scale), make)
    left = (np.arange(256, dtype=np.float32) / 255 - amount) * 22 + 0.5
    table = np.rint(np.clip(left, 0, 1) * 255 * (amount < 1)).astype(np.uint8)
    mask, four = ctx.scratch(1), ctx.scratch()
    cv2.LUT(rank, table, dst=mask)
    cv2.merge([mask] * 4, four)
    return cv2.multiply(frame, four, dst=ctx.out(), scale=1 / 255)


@effect("extrude")
def extrude(
    frame: Image, ctx: Context, depth: Positive = 34.0, angle: float = 65.0, color: str = "#2A0304"
) -> Image:
    """Depth behind letters or anything cut out, going away at an angle and getting darker."""
    out = ctx.out()
    out[:] = 0
    alpha, moved, four = ctx.scratch(1), ctx.scratch(1), ctx.scratch()
    cv2.extractChannel(frame, 3, alpha)
    steps = max(1, min(40, round(depth * ctx.scale / 1.5)))
    way = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    tone = np.array(bgr(color), np.float32)
    layer = ctx.scratch()
    for step in range(steps, 0, -1):
        far = depth * ctx.scale * step / steps
        matrix = np.array([[1, 0, way[0] * far], [0, 1, way[1] * far]])
        cv2.warpAffine(alpha, matrix, ctx.size, dst=moved)
        shade = tone * (1 - 0.65 * step / steps)
        cv2.merge([moved] * 4, four)
        cv2.multiply(four, (*(float(v) for v in shade), 255.0), dst=layer, scale=1 / 255)
        _over(out, layer, moved, four)
    cv2.extractChannel(frame, 3, moved)
    _over(out, frame, moved, four)
    return out


@effect("cast_shadow")
def cast_shadow(
    frame: Image,
    ctx: Context,
    dx: float = 26.0,
    dy: float = 34.0,
    blur: Positive = 46.0,
    dark: Unit = 0.7,
    color: str = "#000000",
) -> Image:
    """The shadow of something cut out on what is behind it, so that it stands in the place."""
    out, alpha = ctx.out(), ctx.scratch(1)
    cv2.extractChannel(frame, 3, alpha)
    small, soft = ctx.scratch(1, divide=4), ctx.scratch(1)
    cv2.resize(alpha, small.shape[::-1], dst=small, interpolation=cv2.INTER_AREA)
    sigma = max(0.3, blur * ctx.scale / 8)
    cv2.GaussianBlur(small, (0, 0), sigma, dst=small, borderType=cv2.BORDER_CONSTANT)
    matrix = np.array([[1, 0, dx * ctx.scale / 4], [0, 1, dy * ctx.scale / 4]])
    moved = cv2.warpAffine(small, matrix, small.shape[::-1])
    cv2.resize(moved, ctx.size, dst=soft, interpolation=cv2.INTER_LINEAR)
    four = ctx.scratch()
    cv2.merge([soft] * 4, four)
    cv2.multiply(four, (*(v * dark for v in bgr(color)), 255.0 * dark), dst=out, scale=1 / 255)
    _over(out, frame, alpha, four)
    return out


def _over(out: Image, layer: Image, alpha: Image, four: Image) -> None:
    """Put a layer on top of what is there."""
    cv2.merge([alpha] * 4, four)
    cv2.bitwise_not(four, dst=four)
    cv2.multiply(out, four, dst=out, scale=1 / 255)
    cv2.add(out, layer, dst=out)
