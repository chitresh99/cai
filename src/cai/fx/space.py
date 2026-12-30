"""The picture as an object in space: tilted, seen through an opening, inside itself, or bent."""

import math

import cv2
import numpy as np

from cai.engine.context import Context
from cai.fx.tools import REFLECT, Image, affine, bgr, edge, mix_by, to_four, warp
from cai.registry import Positive, Unit, effect

_FINE = 4  # bits after the point in OpenCV's drawing


@effect("tilt")
def tilt(
    frame: Image, ctx: Context, turn: float = 35.0, lean: float = 0.0, zoom: Positive = 1.0
) -> Image:
    """A board in space, turned to the side and leaned back, in degrees."""
    width, height = ctx.size
    corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * (width / 2, height / 2)
    far = max(ctx.size) * 1.4
    side, back = math.radians(turn), math.radians(lean)
    x, away = corners[:, 0] * math.cos(side), corners[:, 0] * math.sin(side)
    y = corners[:, 1] * math.cos(back) - away * math.sin(back)
    away = corners[:, 1] * math.sin(back) + away * math.cos(back)
    near = zoom * far / np.maximum(far * 0.1, far + away)
    middle = width / 2, height / 2
    seen = np.stack([x * near, y * near], axis=1) + middle
    matrix = cv2.getPerspectiveTransform(
        (corners + middle).astype(np.float32), seen.astype(np.float32)
    )
    return cv2.warpPerspective(frame, matrix, ctx.size, dst=ctx.out())


@effect("eyelids")
def eyelids(frame: Image, ctx: Context, open: Unit = 0.6, softness: Unit = 0.4) -> Image:
    """The picture between two soft lids. Run `open` from 0 to 1 to wake up."""
    small = ctx.scratch(1, 4)
    height, width = small.shape
    x = np.linspace(-1, 1, width, dtype=np.float32)
    y = np.linspace(-1, 1, height, dtype=np.float32)[:, None]
    edge_at = open * 2.3 * (1 - 0.55 * x * x)
    small[:] = np.clip((edge_at - np.abs(y)) / (0.04 + softness * open), 0, 1) * 255
    mask = ctx.scratch(1)
    cv2.resize(small, ctx.size, dst=mask, interpolation=cv2.INTER_LINEAR)
    return cv2.multiply(frame, to_four(ctx, mask), dst=ctx.out(), scale=1 / 255)


def _disc(ctx: Context, x: float, y: float, radius: float, line: float = 0) -> Image:
    """A white circle on black, placed in frame pixels."""
    mask = ctx.scratch(1)
    mask[:] = 0
    one = 1 << _FINE
    radius = min(radius, 4.0 * max(ctx.size))
    middle = round(x * one), round(y * one)
    wide = max(1, round(line)) if line else -1
    cv2.circle(mask, middle, round(max(0.0, radius) * one), 255, wide, cv2.LINE_AA, _FINE)
    return mask


@effect("iris")
def iris(
    frame: Image,
    ctx: Context,
    x: float = 0.5,
    y: float = 0.5,
    radius: Positive = 400.0,
    ring: Positive = 0.0,
    color: str = "#FFFFFF",
) -> Image:
    """Only what is inside a circle, with a coloured `ring` around it. `x` and `y` are shares."""
    across, down, reach = x * ctx.size[0], y * ctx.size[1], radius * ctx.scale
    out = ctx.out()
    cv2.multiply(frame, to_four(ctx, _disc(ctx, across, down, reach)), dst=out, scale=1 / 255)
    if ring and radius:
        line = ring * ctx.scale
        mask = to_four(ctx, _disc(ctx, across, down, reach + line / 2, line))
        paint = ctx.scratch()
        cv2.multiply(mask, (*(part / 255 for part in bgr(color)), 1), dst=paint)
        cv2.bitwise_not(mask, dst=mask)
        cv2.multiply(out, mask, dst=out, scale=1 / 255)
        cv2.add(out, paint, dst=out)
    return out


@effect("droste", opaque=True)
def droste(
    frame: Image,
    ctx: Context,
    speed: float = 1.0,
    size: Unit = 0.4,
    turn: float = 0.0,
    round: bool = False,
) -> Image:
    """The picture inside itself, and again inside that, falling in `speed` times a second.

    `size` is how large each copy is in the one around it, and `turn` how far it is turned.
    """
    size = min(0.9, max(0.1, size))
    done = ctx.time * speed % 1.0
    out = warp(frame, affine(ctx, size**-done, -turn * done), ctx.out(), edge(ctx))
    width, height = ctx.size
    step = 1
    while (zoom := size ** (step - done)) * min(ctx.size) > 4 and step < 12:
        matrix = affine(ctx, zoom, turn * (step - done))
        if round:
            copy = warp(frame, matrix, ctx.scratch(), cv2.BORDER_CONSTANT)
            mask = _disc(ctx, width / 2, height / 2, zoom * min(ctx.size) / 2)
            out[:] = mix_by(out, copy, mask, ctx)
        else:
            cv2.warpAffine(frame, matrix, ctx.size, dst=out, borderMode=cv2.BORDER_TRANSPARENT)
        step += 1
    return out


@effect("planet", opaque=True)
def planet(frame: Image, ctx: Context, zoom: Positive = 1.0, spin: float = 0.0) -> Image:
    """The picture bent round into a small planet, with its top as the sky. `spin` is degrees."""

    def make() -> tuple[Image, Image]:
        width, height = ctx.size
        x = np.arange(width, dtype=np.float32) - (width - 1) / 2
        y = (np.arange(height, dtype=np.float32) - (height - 1) / 2)[:, None]
        far = np.sqrt(x * x + y * y) / (min(width, height) * 0.62)
        # Half a turn each way, so that the two ends meet without a seam.
        around = np.abs(np.arctan2(x, -y)) / np.float32(math.pi)
        return cv2.convertMaps(
            (around * (width - 1)).astype(np.float32),
            (np.clip(1 - far, 0, 1) * (height - 1)).astype(np.float32),
            cv2.CV_16SC2,
        )

    first, second = ctx.keep("planet", make)
    bent = cv2.remap(frame, first, second, cv2.INTER_LINEAR, dst=ctx.scratch(), borderMode=REFLECT)
    return warp(bent, affine(ctx, max(0.05, zoom), spin), ctx.out(), edge(ctx))
