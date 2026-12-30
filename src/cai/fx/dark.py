"""Pictures gone wrong: burnt, cut in wood, melted, dragged, doubled and broken to pieces."""

import math

import cv2
import numpy as np

from cai.engine.context import Context
from cai.fx.tools import Image, bgr, edge, grain_sheet, noise, places, soft, warp, within
from cai.registry import AtLeastOne, Positive, Unit, effect


def _grey(frame: Image, ctx: Context) -> Image:
    return cv2.cvtColor(frame, cv2.COLOR_BGRA2GRAY, dst=ctx.scratch(1))


def _colored(grey: Image, frame: Image, ctx: Context, shares: np.ndarray, colors: str) -> Image:
    """Brightness turned into a run of colours. `shares` says how far along it each level is."""
    stops = np.array([bgr(one) for one in colors.replace(",", " ").split()], np.float32)
    at = np.linspace(0, 1, len(stops))
    table = np.full((1, 256, 4), 255, np.uint8)
    for channel in range(3):
        table[0, :, channel] = np.interp(shares, at, stops[:, channel])
    four, out = ctx.scratch(), ctx.out()
    cv2.merge([grey] * 4, four)
    cv2.LUT(four, table, dst=out)
    if ctx.opaque:
        return out
    alpha = ctx.scratch(1)
    cv2.extractChannel(frame, 3, alpha)
    cv2.merge([alpha] * 4, four)
    return cv2.multiply(out, four, dst=out, scale=1 / 255)


@effect("solarize")
def solarize(
    frame: Image, ctx: Context, folds: Positive = 1.5, colors: str = "#060405 #E9E4DC"
) -> Image:
    """The darkroom accident: tones that turn back on themselves, `folds` times over."""
    level = np.linspace(0, 1, 256)
    shares = (0.5 - 0.5 * np.cos(math.tau * folds * level)) ** 1.4
    return _colored(_grey(frame, ctx), frame, ctx, shares, colors)


@effect("woodcut")
def woodcut(
    frame: Image,
    ctx: Context,
    colors: str = "#0A0304 #F02020",
    level: Unit = 0.4,
    spacing: Positive = 11.0,
    rough: Unit = 0.5,
    angle: float = 78.0,
) -> Image:
    """Cut in wood and printed: solid ink, and gouged lines where light turns to dark.

    `colors` is the ink and the paper. `level` is how bright a place has to be to stay paper.
    """

    def make() -> Image:
        """Uneven strokes, long one way and thin the other."""
        x, y = places(ctx)
        turn, step = math.radians(angle), max(2.0, spacing * ctx.scale)
        across = x * math.cos(turn - math.pi / 2) + y * math.sin(turn - math.pi / 2)
        rng = np.random.default_rng(5)
        rows, columns = (max(4, round(side / ctx.scale / 60)) for side in reversed(ctx.size))
        bend = cv2.resize(rng.random((rows, columns), np.float32), ctx.size, interpolation=2)
        lines = 0.5 + 0.5 * np.sin((across / step + bend * 1.6) * math.tau)
        rows, columns = (max(4, round(side / ctx.scale / 14)) for side in reversed(ctx.size))
        chips = cv2.resize(rng.random((rows, columns // 3), np.float32), ctx.size, interpolation=2)
        return np.clip((lines * 0.62 + chips * 0.38) * 255, 0, 255).astype(np.uint8)

    grey, held = _grey(frame, ctx), ctx.scratch(1)
    cv2.GaussianBlur(grey, (0, 0), max(0.3, 1.1 * ctx.scale), dst=held)
    strokes = ctx.keep(("strokes", spacing, angle, ctx.scale), make)
    cv2.addWeighted(held, 1, strokes, 0.75 * rough, 127.5 * (1 - 0.75 * rough) - 255 * level + 0.5,
                    dst=held)  # fmt: skip
    shares = np.clip((np.arange(256) - 127.5) / 26 + 0.5, 0, 1)
    return _colored(held, frame, ctx, shares, colors)


@effect("xerox")
def xerox(
    frame: Image,
    ctx: Context,
    colors: str = "#080607 #ECE7DF",
    contrast: Positive = 3.2,
    level: Unit = 0.38,
    dirt: Unit = 0.5,
    rate: Positive = 10.0,
) -> Image:
    """A photocopy of a photocopy: burnt out light, solid black, dry toner and dirty rollers."""
    grey, dry = _grey(frame, ctx), ctx.scratch(1)
    sheet = ctx.keep(("toner", ctx.scale), lambda: grain_sheet(ctx, "toner", 1.7)[:, :, 0].copy())
    rng = ctx.steady(rate)
    top, left = rng.integers(0, 256, 2)
    width, height = ctx.size
    cv2.addWeighted(grey, 1, sheet[top : top + height, left : left + width], 0.75 * dirt,
                    -96 * dirt, dst=dry)  # fmt: skip
    for place, wide, dark, way in rng.random((round(7 * dirt), 4)):  # the rollers
        first = int(place * width)
        part = dry[:, first : first + max(1, int((1 + 9 * wide**3) * 2 * ctx.scale))]
        cv2.addWeighted(part, 1, part, 0, (1 if way > 0.5 else -1) * 70 * dark, dst=part)
    shares = np.clip((np.arange(256) / 255 - level) * contrast + 0.5, 0, 1)
    return _colored(dry, frame, ctx, shares, colors)


@effect("hellfire")
def hellfire(
    frame: Image,
    ctx: Context,
    color: str = "#F02020",
    dim: Unit = 0.3,
    strength: Positive = 1.6,
    radius: Positive = 34.0,
) -> Image:
    """The picture sinks into black, and every edge in it burns."""
    grey, small = _grey(frame, ctx), ctx.scratch(1)
    cv2.GaussianBlur(grey, (0, 0), max(0.4, 2.2 * ctx.scale), dst=small)
    across, down = (ctx.scratch(1, kind=np.int16) for _ in range(2))
    cv2.Sobel(small, cv2.CV_16S, 1, 0, dst=across)
    cv2.Sobel(small, cv2.CV_16S, 0, 1, dst=down)
    cv2.convertScaleAbs(across, dst=grey, alpha=strength * ctx.scale)
    cv2.convertScaleAbs(down, dst=small, alpha=strength * ctx.scale)
    cv2.max(grey, small, dst=grey)
    # Below a little, an edge is only the grain of the picture.
    cv2.addWeighted(grey, 1, grey, 0, -26, dst=grey)
    share = np.arange(256, dtype=np.float32) / 255
    hot = np.zeros((1, 256, 4), np.uint8)
    for channel, value in enumerate(bgr(color)):  # white in the middle of the brightest
        hot[0, :, channel] = np.clip(share * value * 1.5 + np.maximum(0, share - 0.7) * 500, 0, 255)
    four, out = ctx.scratch(), ctx.out()
    cv2.merge([grey] * 4, four)
    fire = cv2.LUT(four, hot, dst=ctx.scratch())
    glow = soft(fire, radius, ctx)
    cv2.convertScaleAbs(frame, dst=out, alpha=dim)
    cv2.add(out, fire, dst=out)
    cv2.addWeighted(out, 1, glow, 1.5, 0, dst=out)
    alpha = ctx.scratch(1)
    cv2.extractChannel(frame, 3, alpha)
    cv2.insertChannel(alpha, out, 3)
    return within(ctx, out, frame)


@effect("melt")
def melt(
    frame: Image, ctx: Context, amount: Unit = 0.7, width: Positive = 26.0, start: Unit = 0.35
) -> Image:
    """The picture runs down in columns, each from its own height. `start` is the highest.

    Run `amount` from 0 to 1 to let it go.
    """
    if amount <= 0:
        return frame
    wide, high = ctx.size
    top, tall = 0.0, float(high)
    if not ctx.opaque:
        alpha = ctx.scratch(1)
        cv2.extractChannel(frame, 3, alpha)
        _, first, _, reach = cv2.boundingRect(alpha)
        if not reach:
            return frame
        top, tall = float(first), float(reach)
    rng = ctx.fixed("melt")
    count = max(4, math.ceil(wide / ctx.scale / max(4.0, width)))
    fine, slow = rng.random(count, np.float32), rng.random(max(3, count // 7), np.float32)
    x = np.linspace(0, 1, wide, dtype=np.float32)
    column = 0.5 * np.interp(x, np.linspace(0, 1, count), fine)
    column += 0.5 * np.interp(x, np.linspace(0, 1, slow.size), slow)
    begin = (top + tall * (start + (1 - start) * column)).astype(np.float32)
    pull = (1 - 0.94 * amount * np.clip(1.5 - column * 1.2, 0.25, 1)).astype(np.float32)
    middle_x, middle_y = places(ctx)
    map_x, map_y = ctx.scratch(1, kind=np.float32), ctx.scratch(1, kind=np.float32)
    np.add(middle_x, (wide - 1) / 2, out=map_x)
    np.add(middle_y, (high - 1) / 2 - begin[None], out=map_y, dtype=np.float32)
    np.multiply(map_y, pull[None], out=map_y, where=map_y > 0)
    np.add(map_y, begin[None], out=map_y)
    return cv2.remap(frame, map_x, map_y, 1, dst=ctx.out(), borderMode=edge(ctx))


@effect("scan_drag")
def scan_drag(
    frame: Image,
    ctx: Context,
    amount: Positive = 170.0,
    hold: Unit = 0.35,
    rate: Positive = 9.0,
) -> Image:
    """Dragged across the glass while it was being scanned. `hold` is how much of it is smeared."""
    width, height = ctx.size
    rng = ctx.steady(rate)
    y = np.arange(height, dtype=np.float32)
    knots = np.sort(rng.random(7)) * height
    far = rng.uniform(-1, 1, 9) * amount * ctx.scale
    aside = np.interp(y, [0, *knots, height], far).astype(np.float32)
    aside += np.sin(y / height * math.tau * rng.uniform(2, 6)) * 0.16 * amount * ctx.scale
    rows = y.copy()
    for _ in range(4):  # the lamp stops, and one row goes on and on
        first = int(rng.random() * height)
        long = int(hold * height * 0.3 * rng.random())
        rows[first : first + long] = first
    middle_x, _ = places(ctx)
    map_x, map_y = ctx.scratch(1, kind=np.float32), ctx.scratch(1, kind=np.float32)
    np.add(middle_x, (width - 1) / 2 + aside[:, None], out=map_x, dtype=np.float32)
    map_y[:] = rows[:, None]
    return cv2.remap(frame, map_x, map_y, 1, dst=ctx.out(), borderMode=edge(ctx))


@effect("possess")
def possess(
    frame: Image, ctx: Context, amount: Positive = 70.0, copies: Positive = 3.0, rate: Positive = 12
) -> Image:
    """A long exposure of something that will not keep still: heads on heads on heads."""
    rng, out, moved = ctx.steady(rate), ctx.out(), ctx.scratch()
    np.copyto(out, frame)
    x, y = (side / 2 for side in ctx.size)
    for number in range(max(0, round(copies))):
        aside, down, turn, large = rng.uniform(-1, 1, 4)
        reach = amount * ctx.scale * (0.5 + number / 2)
        matrix = cv2.getRotationMatrix2D((x, y), turn * amount * 0.07, 1.03 + 0.05 * large)
        matrix[:, 2] += aside * reach, down * reach * 0.35
        warp(frame, matrix, moved, edge(ctx))
        cv2.addWeighted(moved, 0.82, moved, 0, 0, dst=moved)
        if number % 2:
            cv2.addWeighted(out, 0.6, moved, 0.55, 0, dst=out)
        else:
            cv2.max(out, moved, dst=out)
    if ctx.opaque:
        out[:, :, 3] = 255
    return out


@effect("shatter")
def shatter(
    frame: Image,
    ctx: Context,
    amount: Positive = 1.0,
    pieces: AtLeastOne = 46.0,
    shine: Unit = 0.5,
    x: Unit = 0.5,
    y: Unit = 0.45,
) -> Image:
    """Broken like glass from a point, with nothing behind the pieces.

    Run `amount` from 0: at 0.1 it is cracked, at 1 the pieces are apart, and at 3 they are gone.
    """
    if amount <= 0:
        return frame
    width, height = ctx.size
    count = min(250, round(pieces))

    def make() -> list[tuple[np.ndarray, np.ndarray]]:
        """The pieces as outlines, small ones near the blow, and their middles."""
        rng = np.random.default_rng(count)
        away = rng.random(count) ** 1.6 * math.hypot(width, height) * 0.62
        turn = rng.random(count) * math.tau
        px = np.clip(x * width + np.cos(turn) * away, 1, width - 2)
        py = np.clip(y * height + np.sin(turn) * away, 1, height - 2)
        plane = cv2.Subdiv2D((0, 0, width, height))
        for one in zip(px.tolist(), py.tolist(), strict=True):
            plane.insert(one)
        shapes, middles = plane.getVoronoiFacetList([])
        return [(np.asarray(s), np.asarray(m)) for s, m in zip(shapes, middles, strict=True)]

    found = ctx.keep(("glass", count, round(x, 3), round(y, 3)), make)
    rng = np.random.default_rng(count + 1)
    which = ctx.scratch(1)
    which[:] = 255
    rows = np.full((6, 256), -9e4, np.float32)
    rows[[0, 1, 3, 4]] = 0
    outlines = []
    blow = np.array([x * width, y * height])
    for number, (shape, middle) in enumerate(found):
        wild = rng.uniform(-1, 1, 4)
        way = (middle - blow) / math.hypot(width, height)
        shift = (way * 1.5 + wild[:2] * 0.10) * amount * height * 0.75
        shift[1] += 0.10 * height * amount**2
        turn = wild[2] * 0.42 * amount
        large = 1 - 0.05 * min(1.0, amount) + 0.12 * wild[3] * min(1.0, amount)
        cos, sin = math.cos(turn) * large, math.sin(turn) * large
        there = np.array([[cos, -sin], [sin, cos]])
        placed = (shape - middle) @ there.T + middle + shift
        points = np.rint(np.clip(placed, -9000, 9000) * 16).astype(np.int32)
        cv2.fillConvexPoly(which, points, number, shift=4)
        outlines.append((points, abs(wild[0])))
        back = np.linalg.inv(there)
        rows[:2, number], rows[3:5, number] = back[0], back[1]
        rows[[2, 5], number] = middle - back @ (middle + shift)
    middle_x, middle_y = places(ctx)
    maps: list[np.ndarray] = []
    part = ctx.scratch(1, kind=np.float32)
    for a, b, c in (rows[:3], rows[3:]):
        made = ctx.scratch(1, kind=np.float32)
        c = c + a * (width - 1) / 2 + b * (height - 1) / 2
        cv2.LUT(which, a.astype(np.float32), dst=made)
        np.multiply(made, middle_x, out=made)
        cv2.LUT(which, b.astype(np.float32), dst=part)
        np.multiply(part, middle_y, out=part)
        np.add(made, part, out=made)
        cv2.LUT(which, c.astype(np.float32), dst=part)
        maps.append(np.add(made, part, out=made))
    behind = (0, 0, 0, 255 if ctx.opaque else 0)
    out = cv2.remap(frame, maps[0], maps[1], 1, dst=ctx.out(), borderMode=0, borderValue=behind)
    if ctx.opaque:
        out[:, :, 3] = 255
    if shine:
        light = ctx.scratch()
        light[:] = 0
        for points, share in outlines:
            tone = int(255 * shine * share)
            cv2.polylines(light, [points], True, [tone] * 4, max(1, round(2 * ctx.scale)), 16, 4)
        cv2.add(out, within(ctx, light, out), dst=out)
    return out


@effect("smoulder", opaque=True)
def smoulder(
    frame: Image,
    ctx: Context,
    amount: Unit = 0.5,
    color: str = "#F02020",
    size: Positive = 260.0,
    speed: float = 1.2,
) -> Image:
    """Burnt through like film in a hot gate. Run `amount` from 0, whole, to 1, gone."""
    if amount <= 0:
        return frame
    field = noise(ctx, "ash", size / 4, ctx.time * speed, part=4) * 0.28
    field += noise(ctx, "burn", size, ctx.time * speed, part=4) * 0.72
    # How far inside the hole each place is, with its rim at 128.
    small = np.clip(128 + (field - (0.12 + 0.76 * amount)) * 900, 0, 255).astype(np.uint8)
    depth = cv2.resize(small, ctx.size, dst=ctx.scratch(1), interpolation=cv2.INTER_CUBIC)
    level = np.arange(256, dtype=np.float32)
    keep = np.clip((level - 128) / 60, 0, 1) * 255
    rim = np.exp(-(((level - 136) / 26) ** 2))
    white = np.exp(-(((level - 130) / 9) ** 2))
    burn, left = np.zeros((1, 256, 4), np.uint8), np.empty((1, 256, 4), np.uint8)
    left[:] = keep[None, :, None].astype(np.uint8)
    left[:, :, 3] = 255
    for channel, value in enumerate(bgr(color)):
        burn[0, :, channel] = np.clip(rim * value + white * 130, 0, 255)
    four, table, out = ctx.scratch(), ctx.scratch(), ctx.out()
    cv2.merge([depth] * 4, four)
    cv2.LUT(four, left, dst=table)
    cv2.multiply(frame, table, dst=out, scale=1 / 255)
    cv2.LUT(four, burn, dst=table)
    cv2.add(out, table, dst=out)
    return within(ctx, out, frame)
