"""Film: grain, dirt, unsteady frames and burning."""

import math

import cv2
import numpy as np

from cai.engine.context import Context
from cai.fx.tools import (
    Image,
    add_noise,
    affine,
    edge,
    grain_sheet,
    light,
    noise,
    tinted,
    warp,
    within,
)  # fmt: skip
from cai.moves import noise as wander
from cai.registry import Positive, Unit, effect


@effect("grain", opaque=True)
def grain(frame: Image, ctx: Context, amount: Unit = 0.08, size: Positive = 1.4) -> Image:
    """Film grain, new on every frame."""
    if amount == 0:
        return frame
    return add_noise(frame, ctx, grain_sheet(ctx, "grain", size), amount * 1.25, ctx.out())


@effect("vignette", opaque=True)
def vignette(frame: Image, ctx: Context, strength: Unit = 0.35, size: Unit = 0.6) -> Image:
    """Darker towards the corners."""

    def make() -> Image:
        across = np.linspace(-1, 1, ctx.size[0], dtype=np.float32)
        down = np.linspace(-1, 1, ctx.size[1], dtype=np.float32)[:, None]
        far = np.sqrt((across**2 + down**2) / 2)
        u = np.clip((far - size * 0.6) / (1 - size * 0.6), 0, 1)
        shade = np.empty((*far.shape, 4), np.uint8)
        shade[:] = np.rint(255 * (1 - strength * u * u * (3 - 2 * u)))[:, :, None]
        shade[:, :, 3] = 255
        return shade

    table = ctx.keep(("vignette", round(strength, 3), round(size, 3)), make)
    return cv2.multiply(frame, table, dst=ctx.out(), scale=1 / 255)


@effect("gate_weave", opaque=True)
def gate_weave(frame: Image, ctx: Context, amount: Positive = 5.0, speed: Positive = 5.0) -> Image:
    """The frame wandering a little, as in an old projector."""
    seed = str(ctx.fixed("weave").integers(1 << 30))
    dx = wander(f"{seed}x", ctx.time * speed) * amount * ctx.scale
    dy = wander(f"{seed}y", ctx.time * speed) * amount * ctx.scale
    zoom = 1 + 2.2 * amount * ctx.scale / min(ctx.size) if ctx.opaque else 1  # hides the edges
    return warp(frame, affine(ctx, zoom=zoom, dx=dx, dy=dy), ctx.out(), edge(ctx))


def _marked(frame: Image, ctx: Context, marks: Image) -> Image:
    """Brighten where the marks are above 128 and darken where they are below."""
    out = ctx.out()
    four = ctx.scratch()
    cv2.merge([marks] * 4, four)
    four[:, :, 3] = 128
    cv2.addWeighted(frame, 1, four, 2, -256, dst=out)
    return within(ctx, out, frame)


@effect("dust", opaque=True)
def dust(frame: Image, ctx: Context, amount: Positive = 1.0) -> Image:
    """Specks and hairs that last a frame."""
    marks, rng = ctx.scratch(1), ctx.steady(18)
    marks[:] = 128
    width, height = ctx.size
    for _ in range(rng.poisson(9 * amount)):
        spot = int(rng.random() * width), int(rng.random() * height)
        level = 20 if rng.random() < 0.6 else 220
        size = max(1, round(rng.exponential(3.5) * ctx.scale))
        shape = size, max(1, round(size * rng.uniform(0.4, 1)))
        turn = rng.uniform(0, 180)
        cv2.ellipse(marks, spot, shape, turn, 0, 360, level, -1, cv2.LINE_AA)
    for _ in range(rng.poisson(0.7 * amount)):
        start = rng.random(2) * (width, height)
        bend = rng.uniform(-1, 1, 3)
        along = np.linspace(0, 1, 14)
        angle = rng.uniform(0, math.tau) + bend[0] * 3 * along + bend[1] * 4 * along**2
        steps = np.stack([np.cos(angle), np.sin(angle)], 1) * rng.uniform(5, 13) * ctx.scale
        line = (start + np.cumsum(steps, axis=0)).astype(np.int32)
        thick = max(1, round(1.6 * ctx.scale))
        cv2.polylines(marks, [line.reshape(-1, 1, 2)], False, 35, thick, cv2.LINE_AA)
    return _marked(frame, ctx, marks)


@effect("scratches", opaque=True)
def scratches(frame: Image, ctx: Context, amount: Positive = 1.0) -> Image:
    """Thin upright lines that drift and flicker."""
    marks, rng = ctx.scratch(1), ctx.rng
    marks[:] = 128
    width, height = ctx.size
    lines = ctx.steady(1.5)  # where they are changes slowly, how bright they are every frame
    for number in range(max(0, round(4 * amount))):
        x, pale, reach = lines.random(3)
        flicker, sway, top = rng.random(3)
        if flicker < 0.3:
            continue
        column = int((x + 0.004 * math.sin(ctx.time * 5 + number)) * width + sway)
        first = int(top * 0.5 * height * reach)
        level = int(128 + (90 if pale > 0.35 else -80) * (flicker - 0.2))
        thick = max(1, round(1.5 * ctx.scale))
        cv2.line(marks, (column, first), (column, height), level, thick)
    return _marked(frame, ctx, marks)


@effect("film_burn", opaque=True)
def film_burn(frame: Image, ctx: Context, strength: Positive = 1.0, speed: float = 1.6) -> Image:
    """Orange and white light flaring across the frame, as at the end of a reel."""
    return light(frame, burning(ctx, strength, speed), ctx)


def burning(ctx: Context, strength: float, speed: float) -> Image:
    """Fire-coloured light. At a strength of 2 it hides most of the picture."""
    broad = noise(ctx, "burn", 700, ctx.time * speed + 3)
    fine = noise(ctx, "burn-fine", 260, ctx.time * speed * 1.7 + 5)
    down = np.linspace(-1, 1, broad.shape[0], dtype=np.float32)[:, None]
    sway = math.sin(ctx.time * speed * 2.1)
    heat = np.clip((broad * 1.1 + fine * 0.5 + 0.35 * sway * down) * strength - 0.35, 0, 2)
    red = tinted(np.clip(heat * 1.6, 0, 1), (0, 0, 255), ctx)
    green = tinted(np.clip(heat * 1.3 - 0.3, 0, 1), (0, 255, 0), ctx)
    blue = tinted(np.clip(heat * 1.2 - 0.85, 0, 1), (255, 0, 0), ctx)
    cv2.add(red, green, dst=red)
    return cv2.add(red, blue, dst=red)


@effect("pixel_grid", opaque=True)
def pixel_grid(frame: Image, ctx: Context, size: Positive = 6.0, amount: Unit = 0.35) -> Image:
    """The fine grid of a display, filmed from close by."""

    def make() -> Image:
        step = max(2.0, size * ctx.scale)
        x, y = (np.cos(np.arange(side) * (math.tau / step)) for side in ctx.size)
        mask = (255 * (1 - amount * (0.5 - 0.25 * (x + y[:, None])))).clip(0, 255).astype(np.uint8)
        return cv2.merge([mask, mask, mask, np.full_like(mask, 255)])

    mask = ctx.keep(("pixel_grid", size, round(amount, 2), ctx.scale), make)
    return cv2.multiply(frame, mask, dst=ctx.out(), scale=1 / 255)
