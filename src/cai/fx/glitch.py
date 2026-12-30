"""Broken signals."""

import math

import cv2
import numpy as np

from cai.engine.context import Context
from cai.fx.tools import (
    HOLD,
    Image,
    add_noise,
    cover_light,
    edge,
    grain_sheet,
    look_up,
    noise,
    places,
    within,
)  # fmt: skip
from cai.registry import Positive, Unit, effect


@effect("rgb_split", opaque=True)
def rgb_split(frame: Image, ctx: Context, amount: float = 14.0, angle: float = 0.0) -> Image:
    """Red and blue pulled apart, `amount` pixels each way."""
    dx = amount * ctx.scale * math.cos(math.radians(angle))
    dy = amount * ctx.scale * math.sin(math.radians(angle))
    if math.hypot(dx, dy) < 0.05:
        return frame
    out, plane, moved = ctx.out(), ctx.scratch(1), ctx.scratch(1)
    np.copyto(out, frame)
    border = HOLD if ctx.opaque else cv2.BORDER_CONSTANT
    for channel, way in ((2, 1), (0, -1)):
        cv2.extractChannel(frame, channel, plane)
        matrix = np.array([[1, 0, way * dx], [0, 1, way * dy]])
        cv2.warpAffine(plane, matrix, ctx.size, dst=moved, borderMode=border)
        cv2.insertChannel(moved, out, channel)
    if not ctx.opaque:  # it now reaches further than the layer did
        most, alpha = ctx.scratch(1), ctx.scratch(1)
        cv2.extractChannel(frame, 3, alpha)
        cv2.extractChannel(cover_light(out, ctx), 3, most)
        cv2.insertChannel(cv2.max(most, alpha, dst=most), out, 3)
    return out


@effect("slice_shift", opaque=True)
def slice_shift(
    frame: Image,
    ctx: Context,
    amount: Positive = 90.0,
    slices: Positive = 14.0,
    rate: Positive = 12.0,
) -> Image:
    """Horizontal strips knocked sideways, `rate` times a second."""
    rng, out = ctx.steady(rate), ctx.out()
    width, height = ctx.size
    cuts = np.sort(rng.random(max(0, round(slices) - 1)))
    edges = [0, *(int(cut * height) for cut in cuts), height]
    for top, bottom in zip(edges, edges[1:], strict=False):
        moves = rng.random() < 0.6
        shift = int(rng.uniform(-1, 1) * amount * ctx.scale) % width if moves else 0
        out[top:bottom, shift:] = frame[top:bottom, : width - shift]
        out[top:bottom, :shift] = frame[top:bottom, width - shift :]
    return out


@effect("block_glitch", opaque=True)
def block_glitch(
    frame: Image,
    ctx: Context,
    amount: Unit = 0.3,
    size: Positive = 90.0,
    rate: Positive = 12.0,
) -> Image:
    """Blocks showing the wrong part of the picture, some in the wrong colours."""
    rng, out = ctx.steady(rate), ctx.out()
    np.copyto(out, frame)
    width, height = ctx.size
    side = max(4, round(size * ctx.scale))
    for _ in range(round(amount * width * height / side**2 / 2)):
        w = min(width, int(side * rng.uniform(0.5, 4)))
        h = min(height, int(side * rng.uniform(0.2, 1)))
        # Every number is drawn each time, so that one block never changes the next.
        x, y, dx, dy, wrong = rng.random(5)
        left, top = int(x * (width - w)), int(y * (height - h))
        from_x = int(np.clip(left + (dx - 0.5) * 4 * side, 0, width - w))
        from_y = int(np.clip(top + (dy - 0.5) * 2 * side, 0, height - h))
        source = frame[from_y : from_y + h, from_x : from_x + w]
        target = out[top : top + h, left : left + w]
        if wrong < 0.35:
            cv2.mixChannels([source], [target], [0, 2, 1, 1, 2, 0, 3, 3])
        else:
            target[:] = source
    return out


def _lines(ctx: Context, strength: float, spacing: float) -> Image:
    def make() -> Image:
        step = max(2.0, spacing * ctx.scale)
        rows = 0.5 + 0.5 * np.cos(np.arange(ctx.size[1]) / step * math.tau)
        lines = np.empty((ctx.size[1], ctx.size[0], 4), np.uint8)
        lines[:] = np.rint(255 * (1 - strength * rows))[:, None, None]
        lines[:, :, 3] = 255
        return lines

    return ctx.keep(("lines", round(strength, 3), spacing), make)


@effect("scanlines", opaque=True)
def scanlines(frame: Image, ctx: Context, strength: Unit = 0.35, spacing: Positive = 6.0) -> Image:
    """The dark lines of an old screen."""
    return cv2.multiply(frame, _lines(ctx, strength, spacing), dst=ctx.out(), scale=1 / 255)


@effect("vhs", opaque=True)
def vhs(frame: Image, ctx: Context, strength: Unit = 0.8) -> Image:
    """Worn tape: smeared colour, wobbling lines, noise and a tracking band."""
    width, height = ctx.size
    rng = ctx.rng
    rows = np.arange(height, dtype=np.float32) / height
    wobble = np.sin(rows * 23 + ctx.time * 9) + 0.6 * np.sin(rows * 71 - ctx.time * 21)
    band = (ctx.time * 0.23 + 0.3) % 1.3
    torn = np.exp(-(((rows - band) / 0.02) ** 2))
    jitter = rng.standard_normal(height, np.float32) * torn * 30
    shift = (wobble * 1.6 + jitter + torn * 25) * strength * ctx.scale
    x, y = places(ctx)
    map_x, map_y = ctx.scratch(1, kind=np.float32), ctx.scratch(1, kind=np.float32)
    np.add(x, shift[:, None], out=map_x)
    np.copyto(map_y, y)
    moved = look_up(frame, map_x, map_y, ctx, HOLD)

    # Tape keeps brightness sharp and smears colour. YCrCb separates the two.
    three, chroma = ctx.scratch(3), ctx.scratch(3)
    cv2.cvtColor(moved, cv2.COLOR_BGRA2BGR, dst=three)
    cv2.cvtColor(three, cv2.COLOR_BGR2YCrCb, dst=three)
    reach = max(1, round(34 * strength * ctx.scale))
    cv2.blur(three, (reach, max(1, reach // 8)), chroma, anchor=(0, -1))
    cv2.mixChannels([three], [chroma], [0, 0])
    cv2.cvtColor(chroma, cv2.COLOR_YCrCb2BGR, dst=three)
    out = ctx.out()
    cv2.mixChannels([three, moved], [out], [0, 0, 1, 1, 2, 2, 6, 3])
    sheet = grain_sheet(ctx, "tape", 2.4)
    add_noise(out, ctx, sheet, 0.35 * strength, out)
    rows_light = np.nonzero(torn > 0.3)[0]
    if len(rows_light):
        first, last = rows_light[0], rows_light[-1] + 1
        streak = (rng.random((last - first, 1, 1), np.float32) * 90 * strength).astype(np.uint8)
        part = out[first:last]
        part[:, :, :3] = np.minimum(255 - streak, part[:, :, :3]) + streak
    return within(ctx, out, moved)


@effect("crt")
def crt(frame: Image, ctx: Context, curve: Unit = 0.12, strength: Unit = 0.5) -> Image:
    """A curved television: bent picture, scan lines, coloured stripes and dark corners."""

    def make() -> tuple[np.ndarray, np.ndarray]:
        x, y = places(ctx)
        across, down = x / (ctx.size[0] / 2), y / (ctx.size[1] / 2)
        bend = 1 + curve * (across**2 + down**2) / 2
        fixed = cv2.convertMaps(
            np.asarray(x * bend + (ctx.size[0] - 1) / 2, np.float32),
            np.asarray(y * bend + (ctx.size[1] - 1) / 2, np.float32),
            cv2.CV_16SC2,
        )
        return np.asarray(fixed[0]), np.asarray(fixed[1])

    def shade() -> Image:
        x, y = places(ctx)
        edge_distance = 1 - (np.abs(x) / (ctx.size[0] / 2)) ** 6 * 0.6
        edge_distance = edge_distance * (1 - (np.abs(y) / (ctx.size[1] / 2)) ** 6 * 0.6)
        stripes = np.full((*x.shape, 4), 1.0, np.float32)
        which = (np.arange(ctx.size[0]) / max(1.0, 3 * ctx.scale)).astype(int) % 3
        for channel in range(3):
            stripes[:, :, channel] = np.where(which == channel, 1.0, 1 - 0.4 * strength)
        rows = 0.5 + 0.5 * np.cos(np.arange(ctx.size[1]) / max(2, 6 * ctx.scale) * math.tau)
        stripes *= (edge_distance * (1 - 0.5 * strength * rows[:, None]))[:, :, None]
        stripes[:, :, 3] = 1
        return np.rint(stripes * 255).astype(np.uint8)

    first, second = ctx.keep(("crt", round(curve, 3)), make)
    out = ctx.out()
    border = cv2.BORDER_CONSTANT
    cv2.remap(frame, first, second, cv2.INTER_LINEAR, dst=out, borderMode=border)
    dark = ctx.keep(("crt-shade", round(strength, 3), ctx.scale), shade)
    cv2.multiply(out, dark, dst=out, scale=(1 + 0.45 * strength) / 255)
    return within(ctx, out, out) if not ctx.opaque else _solid(out, frame)


def _solid(out: Image, frame: Image) -> Image:
    cv2.mixChannels([frame], [out], [3, 3])  # beyond the glass it is black, not see-through
    return out


@effect("pixel_sort", opaque=True)
def pixel_sort(
    frame: Image, ctx: Context, threshold: Unit = 0.35, longest: Positive = 400.0
) -> Image:
    """Runs of bright pixels sorted along each row, so that they melt into streaks."""
    small = ctx.scratch(divide=2)
    cv2.resize(frame, small.shape[1::-1], dst=small, interpolation=cv2.INTER_AREA)
    grey = ctx.scratch(1, divide=2)
    cv2.cvtColor(small, cv2.COLOR_BGRA2GRAY, dst=grey)
    height, width = grey.shape
    # A run number, then brightness, then the pixel itself, so that sorting moves whole pixels
    # and never carries one out of its run.
    dim = grey < threshold * 255
    starts = ctx.scratch(1, divide=2, kind=np.bool_)
    np.copyto(starts, dim)
    starts[:, 1:] |= dim[:, :-1]
    starts[:, :: max(8, round(longest * ctx.scale / 2))] = True
    keys = ctx.scratch(1, divide=2, kind=np.uint64)
    np.cumsum(starts, axis=1, out=keys)
    keys <<= np.uint64(8)
    keys |= grey
    keys <<= np.uint64(32)
    keys |= small.view(np.uint32).reshape(height, width)
    keys.sort(axis=1)
    np.copyto(small.view(np.uint32).reshape(height, width), keys, casting="unsafe")
    big = cv2.resize(small, ctx.size, dst=ctx.out(), interpolation=cv2.INTER_LINEAR)
    sharp = ctx.scratch(1)  # the rest of the picture keeps its full detail
    cv2.cvtColor(frame, cv2.COLOR_BGRA2GRAY, dst=sharp)
    cv2.threshold(sharp, threshold * 255, 255, cv2.THRESH_BINARY_INV, dst=sharp)
    cv2.copyTo(frame, sharp, big)
    return big


@effect("noise_displace", opaque=True)
def noise_displace(
    frame: Image,
    ctx: Context,
    amount: Positive = 40.0,
    size: Positive = 220.0,
    speed: float = 2.0,
) -> Image:
    """The picture pushed about by moving noise, like heat or water."""
    x, y = places(ctx)
    map_x, map_y = ctx.scratch(1, kind=np.float32), ctx.scratch(1, kind=np.float32)
    for label, base, target in (("x", x, map_x), ("y", y, map_y)):
        field = noise(ctx, label, size, ctx.time * speed)
        cv2.resize(field, ctx.size, dst=target, interpolation=cv2.INTER_LINEAR)
        target -= 0.5
        target *= 2 * amount * ctx.scale
        target += base
    return look_up(frame, map_x, map_y, ctx, edge(ctx))
