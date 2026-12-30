"""Copies, frames and cut-out edges."""

import math

import cv2
import numpy as np

from cai.engine.context import Context
from cai.fx.tools import Image, bgr, noise
from cai.registry import Positive, Unit, effect


def _shrunk(frame: Image, width: int, height: int) -> Image:
    """The middle of the picture, filling a cell of another shape."""
    rows, columns = frame.shape[:2]
    keep_x = min(columns, max(1, round(rows * width / height)))
    keep_y = min(rows, max(1, round(columns * height / width)))
    left, top = (columns - keep_x) // 2, (rows - keep_y) // 2
    part = frame[top : top + keep_y, left : left + keep_x]
    return np.asarray(cv2.resize(part, (width, height), interpolation=cv2.INTER_AREA))


@effect("grid", opaque=True)
def grid(
    frame: Image,
    ctx: Context,
    columns: Positive = 2.0,
    rows: Positive = 2.0,
    gap: Positive = 0.0,
    color: str = "#000000",
) -> Image:
    """Small copies of the picture in rows and columns."""
    across, down = max(1, round(columns)), max(1, round(rows))
    space = round(gap * ctx.scale)
    width, height = ctx.size
    wide = max(1, math.ceil((width - space * (across - 1)) / across))
    high = max(1, math.ceil((height - space * (down - 1)) / down))
    small, out = _shrunk(frame, wide, high), ctx.out()
    out[:] = (*bgr(color), 255) if ctx.opaque else 0
    for row in range(down):
        for column in range(across):
            top, left = row * (high + space), column * (wide + space)
            cell = out[top : top + high, left : left + wide]
            cell[:] = small[: cell.shape[0], : cell.shape[1]]
    return out


@effect("tile", opaque=True)
def tile(frame: Image, ctx: Context, count: Positive = 3.0, scroll: float = 0.0) -> Image:
    """Mirrored copies without seams. `scroll` moves them, in frames each second."""

    width, height = ctx.size
    wide, high = (max(1, round(side / max(1.0, count))) for side in ctx.size)
    small = cv2.resize(frame, (wide, high), interpolation=cv2.INTER_AREA)
    # Reflected copies repeat every two, so that is how far it can move before it is back.
    down = (height - high) / 2 - scroll * ctx.time * height % (2 * high)
    matrix = np.array([[1, 0, (width - wide) / 2], [0, 1, down]])
    return cv2.warpAffine(small, matrix, ctx.size, dst=ctx.out(), borderMode=cv2.BORDER_REFLECT)


@effect("split_screen", opaque=True)
def split_screen(
    frame: Image,
    ctx: Context,
    parts: Positive = 3.0,
    offset: Positive = 60.0,
    gap: Positive = 0.0,
    color: str = "#000000",
) -> Image:
    """Upright strips, each showing the picture a little higher or lower."""
    count = max(1, round(parts))
    width, height = ctx.size
    out, space = ctx.out(), round(gap * ctx.scale)
    out[:] = (*bgr(color), 255) if ctx.opaque else 0
    for part in range(count):
        left, right = part * width // count, (part + 1) * width // count
        if part:
            left = min(right, left + space)
        shift = round(offset * ctx.scale) * (1 if part % 2 else -1)
        rows = np.abs(np.arange(height) - shift)
        rows = np.where(rows > height - 1, 2 * (height - 1) - rows, rows)
        out[:, left:right] = frame[np.clip(rows, 0, height - 1), left:right]
    return out


@effect("picture_frame", opaque=True)
def picture_frame(
    frame: Image,
    ctx: Context,
    width: Positive = 48.0,
    bottom: Positive = 48.0,
    color: str = "#F7F5EF",
) -> Image:
    """A plain border over the edges. A larger `bottom` makes it an instant photo."""
    out = ctx.out()
    np.copyto(out, frame)
    side, foot = round(width * ctx.scale), round(max(width, bottom) * ctx.scale)
    paint = (*bgr(color), 255)
    if side:
        out[:side] = out[:, :side] = out[:, -side:] = paint
    if foot:
        out[-foot:] = paint
    return out


@effect("torn_paper")
def torn_paper(
    frame: Image,
    ctx: Context,
    margin: Positive = 50.0,
    rough: Positive = 26.0,
    color: str = "#F4F0E6",
) -> Image:
    """The picture torn out, with a pale ragged edge and nothing around it."""

    def make() -> tuple[Image, Image]:
        width, height = ctx.size
        big = noise(ctx, "tear", 90, 0.0, 2) - 0.5
        small = noise(ctx, "tear-fine", 16, 0.0, 2) - 0.5
        ragged = np.asarray(cv2.resize(big * 1.5 + small * 0.6, (width, height)))
        x = np.minimum(np.arange(width), np.arange(width)[::-1])
        y = np.minimum(np.arange(height), np.arange(height)[::-1])[:, None]
        far = np.minimum(x, y) / ctx.scale - margin + ragged * rough
        second = np.asarray(cv2.resize(small, (width, height))) * rough * 0.8
        inner = far - 13 + second
        return tuple(  # type: ignore[return-value]
            np.rint(np.clip(edge * ctx.scale + 0.5, 0, 1) * 255).astype(np.uint8)
            for edge in (far, inner)
        )

    outer, inner = ctx.keep(("torn", margin, rough, ctx.fixed("t").integers(1 << 30)), make)
    out, part, four = ctx.out(), ctx.scratch(), ctx.scratch()
    out[:] = (*bgr(color), 255)
    cv2.merge([inner] * 4, four)
    cv2.multiply(frame, four, dst=part, scale=1 / 255)
    cv2.bitwise_not(four, dst=four)
    cv2.multiply(out, four, dst=out, scale=1 / 255)
    cv2.add(out, part, dst=out)
    cv2.merge([outer] * 4, four)
    return cv2.multiply(out, four, dst=out, scale=1 / 255)


@effect("sticker_outline")
def sticker_outline(
    frame: Image,
    ctx: Context,
    width: Positive = 14.0,
    color: str = "#FFFFFF",
    shadow: Unit = 0.35,
) -> Image:
    """A thick outline and a soft shadow around text or anything else that is cut out."""
    reach = width * ctx.scale
    alpha, wide = ctx.scratch(1), ctx.scratch(1)
    cv2.extractChannel(frame, 3, alpha)
    half, grown = ctx.scratch(1, divide=2), ctx.scratch(1, divide=2)
    cv2.resize(alpha, half.shape[::-1], dst=half, interpolation=cv2.INTER_AREA)
    size = max(1, round(reach / 2))
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * size + 1, 2 * size + 1))
    cv2.dilate(half, disc, dst=grown)
    cv2.resize(grown, ctx.size, dst=wide, interpolation=cv2.INTER_LINEAR)
    out, four = ctx.out(), ctx.scratch()
    # From the bottom up: shadow, outline, picture.
    dark = ctx.scratch(1)
    drop = np.array([[1, 0, 0.3 * reach], [0, 1, 0.6 * reach]])
    cv2.warpAffine(wide, drop, ctx.size, dst=dark)
    spread = max(1, round(0.7 * reach)) * 2 + 1
    cv2.blur(dark, (spread, spread), dst=dark)
    cv2.blur(dark, (spread, spread), dst=dark)
    out[:, :, :3] = 0
    cv2.convertScaleAbs(dark, dst=dark, alpha=shadow)
    cv2.insertChannel(dark, out, 3)
    cv2.merge([wide] * 4, four)
    for layer in (_flat(ctx, four, color), frame):
        _on_top(out, layer, ctx)
    return out


def _flat(ctx: Context, four: Image, color: str) -> Image:
    flat = ctx.scratch()
    return cv2.multiply(four, (*bgr(color), 255), dst=flat, scale=1 / 255)


def _on_top(below: Image, top: Image, ctx: Context) -> None:
    one, four = ctx.scratch(1), ctx.scratch()
    cv2.extractChannel(top, 3, one)
    cv2.merge([cv2.bitwise_not(one, dst=one)] * 4, four)
    cv2.multiply(below, four, dst=below, scale=1 / 255)
    cv2.add(below, top, dst=below)
