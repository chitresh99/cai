"""Bent and mirrored pictures."""

import math
from typing import Literal

import cv2
import numpy as np

from cai.engine.context import Context
from cai.fx.tools import REFLECT, Image, affine, edge, look_up, mix_by, places, soft, warp
from cai.registry import Positive, Unit, effect


@effect("fisheye", opaque=True)
def fisheye(frame: Image, ctx: Context, amount: float = 0.5) -> Image:
    """Bulge from the middle. A negative amount pinches."""
    x, y = places(ctx)
    half = math.hypot(*ctx.size) / 2
    bend, map_x, map_y = (ctx.scratch(1, kind=np.float32) for _ in range(3))
    np.multiply(x, x, out=bend)
    np.multiply(y, y, out=map_y)
    bend += map_y
    bend *= amount / half**2
    bend += 1
    if amount > 0:  # the corners stay where they are
        bend /= 1 + amount
    np.multiply(x, bend, out=map_x)
    np.multiply(y, bend, out=map_y)
    return look_up(frame, map_x, map_y, ctx, edge(ctx))


@effect("chromatic_edges", opaque=True)
def chromatic_edges(frame: Image, ctx: Context, amount: Positive = 12.0) -> Image:
    """Colour fringes that grow towards the corners, as in a cheap lens."""
    out, plane, moved = ctx.out(), ctx.scratch(1), ctx.scratch(1)
    np.copyto(out, frame)
    grow = 2 * amount * ctx.scale / math.hypot(*ctx.size)
    for channel, zoom in ((2, 1 + 2 * grow), (1, 1 + grow)):
        cv2.extractChannel(frame, channel, plane)
        warp(plane, affine(ctx, zoom=zoom), moved, edge(ctx))
        cv2.insertChannel(moved, out, channel)
    if not ctx.opaque:
        cv2.min(out, _alpha(frame, ctx), dst=out)
    return out


def _alpha(frame: Image, ctx: Context) -> Image:
    one, four = ctx.scratch(1), ctx.scratch()
    cv2.merge([cv2.extractChannel(frame, 3, one)] * 4, four)
    return four


@effect("ripple", opaque=True)
def ripple(
    frame: Image,
    ctx: Context,
    amount: Positive = 14.0,
    wavelength: Positive = 160.0,
    speed: float = 2.0,
) -> Image:
    """Rings spreading from the middle, like a drop in water."""
    x, y = places(ctx)

    def make() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        far = np.sqrt(x * x + y * y) + 1e-3
        return far, x / far, y / far

    far, out_x, out_y = ctx.keep("rings", make)
    push, map_x, map_y = (ctx.scratch(1, kind=np.float32) for _ in range(3))
    np.multiply(far, math.tau / max(4.0, wavelength * ctx.scale), out=push)
    push -= ctx.time * speed * math.tau
    np.sin(push, out=push)
    push *= amount * ctx.scale
    np.multiply(push, out_x, out=map_x)
    np.multiply(push, out_y, out=map_y)
    map_x += x
    map_y += y
    return look_up(frame, map_x, map_y, ctx, edge(ctx))


@effect("wave", opaque=True)
def wave(
    frame: Image,
    ctx: Context,
    amount: Positive = 24.0,
    wavelength: Positive = 420.0,
    speed: float = 1.0,
) -> Image:
    """Slow side-to-side and up-and-down bending."""
    x, y = places(ctx)
    turn, size = ctx.time * speed * math.tau, max(4.0, wavelength * ctx.scale)
    map_x, map_y = ctx.scratch(1, kind=np.float32), ctx.scratch(1, kind=np.float32)
    reach = amount * ctx.scale
    np.add(x, reach * np.sin(y[:, :1] / size * math.tau + turn), out=map_x)
    np.add(y, 0.5 * reach * np.sin(x[:1] / size * 0.7 * math.tau + turn * 0.8), out=map_y)
    return look_up(frame, map_x, map_y, ctx, edge(ctx))


@effect("mirror", opaque=True)
def mirror(
    frame: Image, ctx: Context, side: Literal["left", "right", "top", "bottom"] = "left"
) -> Image:
    """One half of the picture, reflected onto the other."""
    out = ctx.out()
    np.copyto(out, frame)
    width, height = ctx.size
    across, down = width // 2, height // 2
    if side == "left":
        out[:, width - across :] = frame[:, across - 1 :: -1] if across else 0
    elif side == "right":
        out[:, :across] = frame[:, : width - across - 1 : -1]
    elif side == "top":
        out[height - down :] = frame[down - 1 :: -1] if down else 0
    else:
        out[:down] = frame[: height - down - 1 : -1]
    return out


@effect("kaleidoscope", opaque=True)
def kaleidoscope(
    frame: Image,
    ctx: Context,
    segments: Positive = 6.0,
    angle: float = 0.0,
    zoom: Positive = 1.0,
    x: float = 0.0,
    y: float = 0.0,
    turn: float = 0.0,
) -> Image:
    """A wedge of the picture, reflected around the middle.

    `angle` turns the figure. `x`, `y`, as shares of the height, and `turn` move the wedge over
    the picture, so that the figure keeps opening.
    """
    across, down = places(ctx)

    def make() -> tuple[np.ndarray, np.ndarray]:
        return np.sqrt(across * across + down * down), np.arctan2(down, across)

    far, round_ = ctx.keep("polar", make)
    wedge = math.tau / max(1, round(segments))
    bend, map_x, map_y = (ctx.scratch(1, kind=np.float32) for _ in range(3))
    np.add(round_, math.radians(angle) + math.tau * 4, out=bend)
    np.mod(bend, wedge, out=bend)
    bend -= wedge / 2
    np.abs(bend, out=bend)
    # The wedge is taken from the upper part of the picture.
    bend -= math.pi / 2 - math.radians(turn)
    np.cos(bend, out=map_x)
    np.sin(bend, out=map_y)
    map_x *= far
    map_y *= far
    map_x /= max(0.01, zoom)
    map_y /= max(0.01, zoom)
    map_x += x * ctx.size[1]
    map_y += y * ctx.size[1]
    return look_up(frame, map_x, map_y, ctx, REFLECT if ctx.opaque else cv2.BORDER_CONSTANT)


@effect("tilt_shift", opaque=True)
def tilt_shift(
    frame: Image,
    ctx: Context,
    radius: Positive = 24.0,
    middle: Unit = 0.5,
    height: Unit = 0.25,
) -> Image:
    """Sharp in one band and soft above and below, so that it looks like a model."""

    def make() -> Image:
        rows = np.linspace(0, 1, ctx.size[1], dtype=np.float32)
        far = np.clip((np.abs(rows - middle) - height / 2) / 0.22, 0, 1)
        mask = np.rint(255 * far * far * (3 - 2 * far)).astype(np.uint8)
        return np.repeat(mask[:, None], ctx.size[0], axis=1)

    mask = ctx.keep(("tilt", round(middle, 3), round(height, 3)), make)
    return mix_by(frame, soft(frame, radius, ctx), mask, ctx)
