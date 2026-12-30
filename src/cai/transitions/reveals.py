"""Transitions that uncover one clip through the other."""

import math
from typing import Literal

import cv2
import numpy as np

from cai.ease import in_out_cubic, in_out_sine
from cai.engine.context import Context
from cai.fx.film import burning
from cai.fx.glitch import block_glitch, rgb_split, slice_shift
from cai.fx.tools import Image, bgr, larger, mix, mix_by, noise, places, smaller
from cai.registry import Positive, Unit, transition


@transition("dissolve")
def dissolve(before: Image, after: Image, ctx: Context, t: float) -> Image:
    """One clip fades into the other."""
    return mix(before, after, in_out_sine(t), ctx.out())


@transition("dip")
def dip(before: Image, after: Image, ctx: Context, t: float, color: str = "#000000") -> Image:
    """Fade to a colour, then out of it."""
    flat = ctx.scratch()
    flat[:] = (*bgr(color), 255)
    return mix(before if t < 0.5 else after, flat, 1 - abs(2 * t - 1), ctx.out())


@transition("flash")
def flash(before: Image, after: Image, ctx: Context, t: float, color: str = "#FFFFFF") -> Image:
    """A burst of light hides the cut and fades from the new clip."""
    flat = ctx.scratch()
    flat[:] = (*bgr(color), 255)
    amount = (2 * t) ** 2 if t < 0.5 else (2 - 2 * t) ** 1.5
    lit = ctx.out()
    # Light is added before it is mixed, so bright parts burn out first.
    source = before if t < 0.5 else after
    cv2.addWeighted(source, 1 + amount, flat, 0, 0, dst=lit)
    return mix(lit, flat, amount, lit)


def _uncover(
    before: Image, after: Image, ctx: Context, field: Image, t: float, soft: float
) -> Image:
    """Show the new clip first where a grey `field` is dark."""
    # The level travels past both ends, so nothing is uncovered at 0 and everything is at 1.
    slope = 1 / max(0.01, soft)
    level = t * (1 + soft) * 255
    mask = ctx.scratch(1)
    cv2.addWeighted(field, -slope, field, 0, slope * level, dst=mask)
    return mix_by(before, after, mask, ctx)


@transition("wipe")
def wipe(
    before: Image, after: Image, ctx: Context, t: float, angle: float = 0.0, soft: Unit = 0.02
) -> Image:
    """An edge crosses the frame. At 0 degrees it travels to the right."""

    def make() -> Image:
        x, y = places(ctx)
        along = x * math.cos(math.radians(angle)) + y * math.sin(math.radians(angle))
        low, high = float(along.min()), float(along.max())
        return np.rint((along - low) / (high - low) * 255).astype(np.uint8)

    field = ctx.keep(("wipe", round(angle, 2)), make)
    return _uncover(before, after, ctx, field, in_out_cubic(t), max(soft, 0.005))


@transition("luma_wipe")
def luma_wipe(
    before: Image,
    after: Image,
    ctx: Context,
    t: float,
    first: Literal["dark", "bright"] = "dark",
    soft: Unit = 0.25,
) -> Image:
    """The new clip shows through the dark parts of the old one first, or the bright ones."""
    small, grey = smaller(before, ctx, 4), ctx.scratch(1, divide=4)
    cv2.cvtColor(small, cv2.COLOR_BGRA2GRAY, dst=grey)
    cv2.GaussianBlur(grey, (0, 0), max(0.5, 3 * ctx.scale), dst=grey)
    cv2.equalizeHist(grey, dst=grey)  # so that it spreads at an even rate
    if first == "bright":
        cv2.bitwise_not(grey, dst=grey)
    return _uncover(before, after, ctx, larger(grey, ctx), t, soft)


@transition("ink")
def ink(before: Image, after: Image, ctx: Context, t: float, size: Positive = 300.0) -> Image:
    """The new clip spreads like ink on wet paper."""

    def make() -> Image:
        broad = noise(ctx, "ink", size, 0.0, 4)
        fine = noise(ctx, "ink-fine", size / 6, 0.0, 4)
        height, width = broad.shape
        x = np.linspace(-1, 1, width, dtype=np.float32)
        y = np.linspace(-1, 1, height, dtype=np.float32)[:, None]
        field = np.sqrt(x * x + y * y) * 0.55 + broad * 0.9 + fine * 0.22
        field = (field - field.min()) / (field.max() - field.min())
        whole = cv2.resize(field, ctx.size, interpolation=cv2.INTER_CUBIC)
        return np.rint(np.clip(whole, 0, 1) * 255).astype(np.uint8)

    field = ctx.keep(("ink", size, int(ctx.fixed("ink").integers(1 << 30))), make)
    return _uncover(before, after, ctx, field, in_out_sine(t), 0.06)


@transition("shape_reveal")
def shape_reveal(
    before: Image,
    after: Image,
    ctx: Context,
    t: float,
    shape: Literal["circle", "diamond", "star", "heart"] = "circle",
) -> Image:
    """The new clip grows from the middle in a shape."""

    def make() -> Image:
        x, y = places(ctx)
        turn, far = np.arctan2(y, x), np.sqrt(x * x + y * y)
        if shape == "diamond":
            field = np.abs(x) + np.abs(y)
        elif shape == "star":
            point = np.abs(np.mod(turn + math.pi / 2, math.tau / 5) - math.pi / 5) / (math.pi / 5)
            field = far / (0.45 + 0.55 * point**1.6)
        elif shape == "heart":
            side, up = np.abs(x), -y
            top = np.sqrt((side * 0.95) ** 2 + (up - 0.62 * np.sqrt(side * far + 1)) ** 2)
            field = top
        else:
            field = far
        # Equal steps of area would start too fast, so distance is used as it is.
        return np.rint(field / field.max() * 255).astype(np.uint8)

    field = ctx.keep(("shape", shape), make)
    return _uncover(before, after, ctx, field, in_out_sine(t), 0.012)


@transition("mask_match")
def mask_match(before: Image, after: Image, ctx: Context, t: float, soft: Unit = 0.12) -> Image:
    """The new clip appears in the shape of whatever stands out in the old one, then spreads."""
    small = smaller(before, ctx, 4)
    difference = ctx.scratch(1, divide=4, kind=np.float32)
    # What stands out is what differs from the colour around the edge of the frame.
    rim = np.concatenate(
        [small[:2].reshape(-1, 4), small[:, :2].reshape(-1, 4), small[:, -2:].reshape(-1, 4)]
    )
    typical = np.median(rim, axis=0).astype(np.float32)[:3]
    np.max(np.abs(small[:, :, :3] - typical), axis=2, out=difference)
    across = np.linspace(-1, 1, small.shape[1], dtype=np.float32)
    down = np.linspace(-1, 1, small.shape[0], dtype=np.float32)[:, None]
    difference *= np.exp(-1.5 * (across**2 + down**2))  # subjects are seldom at the edge
    level = max(16.0, float(difference.max()) * 0.45)
    inside = (difference < level).astype(np.uint8)  # zero where the subject is
    if inside.all():
        inside[inside.shape[0] // 2, inside.shape[1] // 2] = 0
    away = cv2.distanceTransform(inside, cv2.DIST_L2, 5)
    grey = np.rint(away / max(1.0, float(away.max())) * 255).astype(np.uint8)
    # A fixed scale would jump as the subject moves, so the spread follows its own distance.
    return _uncover(before, after, ctx, larger(grey, ctx), t * t * (3 - 2 * t), soft)


@transition("glitch")
def glitch(before: Image, after: Image, ctx: Context, t: float, strength: Unit = 1.0) -> Image:
    """The signal breaks up, and comes back as the other clip."""
    near = 1 - abs(2 * t - 1)
    torn = near * strength
    source = before if float(ctx.steady(15).random()) * 0.5 + 0.25 > t else after
    picture = slice_shift(source, ctx, amount=40 + 260 * torn, slices=16, rate=20)
    picture = block_glitch(picture, ctx, amount=0.5 * torn, size=110, rate=20)
    return rgb_split(picture, ctx, amount=6 + 34 * torn)


@transition("film_burn")
def film_burn(before: Image, after: Image, ctx: Context, t: float) -> Image:
    """Fire-coloured light swallows one clip and leaves the other."""
    near = 1 - abs(2 * t - 1)
    glow = burning(ctx, 1.9 * near, 1.6)
    both = mix(before, after, in_out_cubic(t), ctx.out())
    return cv2.add(both, glow, dst=both)
