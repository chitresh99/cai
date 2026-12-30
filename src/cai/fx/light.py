"""Blur and light."""

import math

import cv2
import numpy as np

from cai.engine.context import Context
from cai.fx.tools import (
    Image,
    affine,
    bgr,
    cover_light,
    larger,
    light,
    mix,
    noise,
    smaller,
    smear,
    soft,
    tinted,
    within,
)  # fmt: skip
from cai.registry import Positive, Unit, effect


@effect("blur", opaque=True)
def blur(frame: Image, ctx: Context, radius: Positive = 20.0) -> Image:
    """An even blur."""
    return soft(frame, radius, ctx)


@effect("directional_blur", opaque=True)
def directional_blur(
    frame: Image, ctx: Context, length: Positive = 60.0, angle: float = 0.0
) -> Image:
    """Blur along a line, as if the camera moved. The angle is in degrees."""
    length *= ctx.scale
    x, y = length * math.cos(math.radians(angle)), length * math.sin(math.radians(angle))
    part = 2 if length > 16 else 1
    return smear(frame, ctx, length, lambda s: affine(ctx, dx=s * x, dy=s * y, part=part))


@effect("radial_blur", opaque=True)
def radial_blur(frame: Image, ctx: Context, degrees: Positive = 8.0) -> Image:
    """Blur around the middle, as if the camera turned."""
    reach = math.radians(degrees) * math.hypot(*ctx.size) / 2
    part = 2 if reach > 16 else 1
    return smear(frame, ctx, reach, lambda s: affine(ctx, angle=s * degrees, part=part))


@effect("zoom_blur", opaque=True)
def zoom_blur(frame: Image, ctx: Context, amount: Positive = 0.2) -> Image:
    """Blur along lines from the middle, as if the camera rushed in."""
    reach = amount * math.hypot(*ctx.size) / 2
    part = 2 if reach > 16 else 1
    return smear(frame, ctx, reach, lambda s: affine(ctx, zoom=(1 + amount) ** s, part=part))


def _bright(frame: Image, ctx: Context, threshold: float, gain: tuple[float, ...]) -> Image:
    """What is brighter than the threshold, at quarter size."""
    small = smaller(frame, ctx, 4)
    scale = 1 / max(0.02, 1 - threshold)
    matrix = np.zeros((4, 5), np.float32)
    for i, amount in enumerate(gain):
        matrix[i, i], matrix[i, 4] = amount * scale, -threshold * 255 * amount * scale
    return cv2.transform(small, matrix, dst=ctx.scratch(divide=4))


@effect("glow", opaque=True)
def glow(
    frame: Image,
    ctx: Context,
    radius: Positive = 30.0,
    strength: Positive = 0.8,
    threshold: Unit = 0.7,
) -> Image:
    """Light spreading from the bright parts, and around text."""
    if strength == 0:
        return frame
    small = _bright(frame, ctx, threshold, (strength,) * 3)
    wide = ctx.scratch(divide=4)
    sigma = max(0.3, radius * ctx.scale / 8)
    cv2.GaussianBlur(small, (0, 0), sigma, dst=small)
    cv2.GaussianBlur(small, (0, 0), sigma * 2.5, dst=wide)
    cv2.add(small, wide, dst=small)
    out = ctx.out()
    return cv2.add(frame, larger(cover_light(small, ctx), ctx), dst=out)


@effect("halation", opaque=True)
def halation(
    frame: Image,
    ctx: Context,
    radius: Positive = 40.0,
    strength: Positive = 0.7,
    threshold: Unit = 0.65,
) -> Image:
    """The red-orange fringe that film gives to bright lights."""
    small = _bright(frame, ctx, threshold, (0.08 * strength, 0.32 * strength, strength))
    cv2.GaussianBlur(small, (0, 0), max(0.3, radius * ctx.scale / 8), dst=small)
    return cv2.add(frame, larger(cover_light(small, ctx), ctx), dst=ctx.out())


@effect("light_leak", opaque=True)
def light_leak(
    frame: Image, ctx: Context, strength: Positive = 0.7, color: str = "#FF7A2E", speed: float = 0.6
) -> Image:
    """Warm light drifting in from the sides."""
    field = noise(ctx, "leak", 900, ctx.time * speed + 7)
    height, width = field.shape
    across = np.abs(np.linspace(-1, 1, width, dtype=np.float32)) ** 1.5
    amount = np.clip(field * 1.5 - 0.35, 0, 1) * (0.25 + 0.75 * across) * strength
    warm = tinted(amount, bgr(color), ctx)
    core = tinted(np.clip(amount - 0.45, 0, 1), (120, 190, 255), ctx)
    cv2.add(warm, core, dst=warm)
    return light(frame, warm, ctx)


def _towards(frame: Image, ctx: Context, color: str, amount: float) -> Image:
    if amount <= 0:
        return frame
    flat = ctx.scratch()
    flat[:] = (*bgr(color), 255)
    out = mix(frame, flat, min(1.0, amount), ctx.out())
    if not ctx.opaque:
        cv2.mixChannels([frame], [out], [3, 3])
    return within(ctx, out, frame)


@effect("flash", opaque=True)
def flash(
    frame: Image,
    ctx: Context,
    strength: Unit = 1.0,
    decay: Positive = 0.25,
    color: str = "#FFFFFF",
) -> Image:
    """A flash that fades. Use at= to put it on a beat."""
    left = 1 - ctx.time / decay if decay > 0 else 0.0
    return _towards(frame, ctx, color, strength * max(0.0, left) ** 2)


@effect("strobe", opaque=True)
def strobe(
    frame: Image,
    ctx: Context,
    rate: Positive = 3.0,
    strength: Unit = 1.0,
    color: str = "#FFFFFF",
) -> Image:
    """Flashes `rate` times a second. More than three can be unsafe to watch."""
    return _towards(frame, ctx, color, strength if (ctx.time * rate + 1e-6) % 1 < 0.35 else 0)
