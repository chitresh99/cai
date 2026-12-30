"""Shared pieces of effects and transitions. Everything is written into borrowed memory."""

import math
from collections.abc import Callable, Sequence

import cv2
import numpy as np

from cai.engine.context import Context

Image = np.ndarray
HOLD, REFLECT, WRAP = cv2.BORDER_REPLICATE, cv2.BORDER_REFLECT_101, cv2.BORDER_WRAP


def bgr(color: str) -> tuple[int, int, int]:
    return int(color[5:7], 16), int(color[3:5], 16), int(color[1:3], 16)


def edge(ctx: Context) -> int:
    """What lies outside a picture: more of it, or nothing around a see-through one."""
    return REFLECT if ctx.opaque else cv2.BORDER_CONSTANT


def to_four(ctx: Context, mask: Image) -> Image:
    """One channel copied to four."""
    out = ctx.scratch(divide=_divide(ctx, mask))
    cv2.merge([mask] * 4, out)
    return out


def _divide(ctx: Context, image: Image) -> int:
    for divide in (1, 2, 4, 8):
        if image.shape[:2] == (max(1, ctx.size[1] // divide), max(1, ctx.size[0] // divide)):
            return divide
    raise ValueError(f"an image of {image.shape} is not a whole part of the frame")


def within(ctx: Context, image: Image, frame: Image) -> Image:
    """Keep a see-through layer see-through: no colour where the layer was not."""
    if not ctx.opaque:
        alpha = ctx.scratch(1)
        cv2.extractChannel(frame, 3, alpha)
        cv2.min(image, to_four(ctx, alpha), dst=image)
    return image


def cover_light(image: Image, ctx: Context) -> Image:
    """Give light its own alpha, so that a glow is seen around a see-through layer."""
    if not ctx.opaque:
        most = ctx.scratch(1, _divide(ctx, image))
        other = ctx.scratch(1, _divide(ctx, image))
        cv2.extractChannel(image, 0, most)
        for channel in (1, 2):
            cv2.extractChannel(image, channel, other)
            cv2.max(most, other, dst=most)
        cv2.insertChannel(most, image, 3)
    return image


def mix(a: Image, b: Image, amount: float, out: Image) -> Image:
    return cv2.addWeighted(a, 1 - amount, b, amount, 0, dst=out)


def mix_by(a: Image, b: Image, mask: Image, ctx: Context) -> Image:
    """`b` where the mask is white and `a` where it is black."""
    four = to_four(ctx, mask)
    out, part = ctx.out(), ctx.scratch()
    cv2.multiply(b, four, dst=part, scale=1 / 255)
    cv2.bitwise_not(four, dst=four)
    cv2.multiply(a, four, dst=out, scale=1 / 255)
    return cv2.add(out, part, dst=out)


def affine(
    ctx: Context, zoom: float = 1, angle: float = 0, dx: float = 0, dy: float = 0, part: int = 1
) -> np.ndarray:
    """Scale and turn about the middle, then shift by frame pixels."""
    width, height = (max(1, side // part) for side in ctx.size)
    cos, sin = zoom * math.cos(math.radians(angle)), zoom * math.sin(math.radians(angle))
    x, y = (width - 1) / 2, (height - 1) / 2
    return np.array(
        [
            [cos, -sin, x - cos * x + sin * y + dx / part],
            [sin, cos, y - sin * x - cos * y + dy / part],
        ]
    )


def warp(image: Image, matrix: np.ndarray, out: Image, border: int) -> Image:
    return cv2.warpAffine(image, matrix, out.shape[1::-1], dst=out, borderMode=border)


def smaller(image: Image, ctx: Context, divide: int) -> Image:
    out = ctx.scratch(divide=divide)
    return cv2.resize(image, out.shape[1::-1], dst=out, interpolation=cv2.INTER_AREA)


def larger(image: Image, ctx: Context) -> Image:
    out = ctx.scratch(1 if image.ndim == 2 else 4)
    return cv2.resize(image, ctx.size, dst=out, interpolation=cv2.INTER_LINEAR)


def soft(image: Image, radius: float, ctx: Context, *, shrink: bool = True) -> Image:
    """A blur of `radius` project pixels. A large one is done at quarter size."""
    sigma = radius * ctx.scale / 2
    if sigma < 0.2:
        return image
    if sigma <= 4 or not shrink:
        out = ctx.scratch()
        return cv2.GaussianBlur(image, (0, 0), sigma, dst=out, borderType=edge_blur(ctx))
    small = smaller(image, ctx, 4)
    cv2.GaussianBlur(small, (0, 0), sigma / 4, dst=small, borderType=edge_blur(ctx))
    return larger(small, ctx)


def edge_blur(ctx: Context) -> int:
    return cv2.BORDER_REPLICATE if ctx.opaque else cv2.BORDER_CONSTANT


def smear(image: Image, ctx: Context, reach: float, step: Callable[[float], np.ndarray]) -> Image:
    """An even blur along a path, `reach` pixels long at its longest.

    `step` gives the matrix for a part of the path, from -0.5 to 0.5. Averaging two copies half
    a path apart, then a quarter and so on, gives as many samples as are needed cheaply.
    """
    if reach < 1:
        return image
    part = 2 if reach > 16 else 1
    now = smaller(image, ctx, 2) if part == 2 else image
    ahead, behind, turn = (ctx.scratch(divide=part) for _ in range(3))
    share = 0.25
    while share * reach * 4 / part >= 1:
        warp(now, step(share), ahead, edge(ctx))
        warp(now, step(-share), behind, edge(ctx))
        now = mix(ahead, behind, 0.5, turn)
        share /= 2
    return larger(now, ctx) if part == 2 else now


def noise(ctx: Context, label: object, cell: float, moment: float, part: int = 8) -> Image:
    """Smooth noise from 0 to 1 that changes with `moment`, at a fraction of the frame size."""
    height, width = (max(1, side // part) for side in reversed(ctx.size))
    cell = max(2.0, cell * ctx.scale / part)
    rows, columns = math.ceil(height / cell) + 3, math.ceil(width / cell) + 3
    step = math.floor(moment)
    before = ctx.fixed(f"{label}/{step}").random((rows, columns), np.float32)
    after = ctx.fixed(f"{label}/{step + 1}").random((rows, columns), np.float32)
    share = moment - step
    grid = before + (after - before) * (share * share * (3 - 2 * share))
    whole = cv2.resize(grid, None, fx=cell, fy=cell, interpolation=cv2.INTER_CUBIC)
    top, left = (whole.shape[0] - height) // 2, (whole.shape[1] - width) // 2
    return np.clip(whole[top : top + height, left : left + width], 0, 1)


def places(ctx: Context) -> tuple[np.ndarray, np.ndarray]:
    """Where every pixel is, from the middle, as x and y in frame pixels."""

    def make() -> tuple[np.ndarray, np.ndarray]:
        width, height = ctx.size
        x = np.arange(width, dtype=np.float32) - (width - 1) / 2
        y = np.arange(height, dtype=np.float32) - (height - 1) / 2
        return np.broadcast_to(x, (height, width)), np.broadcast_to(y[:, None], (height, width))

    return ctx.keep("places", make)


def look_up(image: Image, x: np.ndarray, y: np.ndarray, ctx: Context, border: int) -> Image:
    """Each pixel of the result comes from (x, y), measured from the middle."""
    x += (ctx.size[0] - 1) / 2
    y += (ctx.size[1] - 1) / 2
    return cv2.remap(image, x, y, cv2.INTER_LINEAR, dst=ctx.out(), borderMode=border)


def grain_sheet(ctx: Context, label: str, size: float = 1.0) -> Image:
    """Grey noise around 128, larger than the frame so that it can be moved about."""

    def make() -> Image:
        height, width = ctx.size[1] + 256, ctx.size[0] + 256
        rng = np.random.default_rng(len(label) * 7919 + 1)
        cell = max(1.0, size * ctx.scale)
        shape = math.ceil(height / cell), math.ceil(width / cell)
        plane = (rng.standard_normal(shape, np.float32) * 42 + 128).clip(0, 255).astype(np.uint8)
        plane = cv2.resize(plane, (width, height), interpolation=cv2.INTER_LINEAR)
        sheet = cv2.merge([plane] * 4)
        sheet[:, :, 3] = 128
        return np.asarray(sheet)

    return ctx.keep(("grain", label, size, ctx.scale), make)


def add_noise(frame: Image, ctx: Context, sheet: Image, amount: float, out: Image) -> Image:
    top, left = ctx.rng.integers(0, 256, 2)
    height, width = frame.shape[:2]
    part = sheet[top : top + height, left : left + width]
    cv2.addWeighted(frame, 1, part, amount, -128 * amount, dst=out)
    return within(ctx, out, frame)


def light(frame: Image, glow: Image, ctx: Context) -> Image:
    """Add light to a frame, and keep it inside the layer."""
    out = ctx.out()
    cv2.add(frame, glow, dst=out)
    if ctx.opaque:
        return out
    return within(ctx, out, frame)


def tinted(mask: Image, colors: Sequence[float], ctx: Context) -> Image:
    """A small float mask, 0 to 1, as coloured light at full size. Its alpha is zero."""
    small = ctx.scratch(divide=ctx.size[0] // max(1, mask.shape[1]) or 1)
    small[:] = 0
    small[:, :, :3] = np.clip(mask[:, :, None] * np.array(colors, np.float32), 0, 255)
    return larger(small, ctx)
