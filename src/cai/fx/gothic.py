"""One colour in a grey world, and pictures made of stained glass."""

import math

import cv2
import numpy as np

from cai.engine.context import Context
from cai.fx.tools import Image, bgr, places, within
from cai.registry import AtLeastOne, Positive, Unit, effect


@effect("only_color", opaque=True, pointwise=True)
def only_color(
    frame: Image,
    ctx: Context,
    color: str = "#D0101A",
    width: Positive = 22.0,
    least: Unit = 0.42,
    contrast: Positive = 1.15,
    strength: Unit = 1.0,
) -> Image:
    """Black and white, except for what has nearly this colour, which becomes exactly it.

    `width` is how far from it a hue may be, in degrees, and `least` how strong it has to be.
    """
    blue, green, red = bgr(color)
    one = np.array([[[blue, green, red]]], np.uint8)
    hue = float(cv2.cvtColor(one, cv2.COLOR_BGR2HSV)[0, 0, 0])
    three, hsv = ctx.scratch(3), ctx.scratch(3)
    cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR, dst=three)
    cv2.cvtColor(three, cv2.COLOR_BGR2HSV, dst=hsv)
    hues = np.arange(256, dtype=np.float32)
    away = np.abs((hues - hue + 90) % 180 - 90) * 2
    near = np.clip((width - away) / max(1.0, width * 0.4) + 0.5, 0, 1)
    strong = np.clip((hues / 255 - least) / 0.12 + 0.5, 0, 1)
    parts = [ctx.scratch(1) for _ in range(3)]
    cv2.split(hsv, parts)
    mask, full, value = parts
    cv2.LUT(mask, np.rint(near * 255 * strength).astype(np.uint8), dst=mask)
    cv2.LUT(full, np.rint(strong * 255).astype(np.uint8), dst=full)
    cv2.multiply(mask, full, dst=mask, scale=1 / 255)
    grey = ctx.scratch(1)
    cv2.cvtColor(frame, cv2.COLOR_BGRA2GRAY, dst=grey)
    level = np.clip((hues / 255 - 0.5) * contrast + 0.5 - 0.02 * contrast, 0, 1)
    cv2.LUT(grey, np.rint(level * 255).astype(np.uint8), dst=grey)
    out, four, many = ctx.out(), ctx.scratch(), ctx.scratch()
    cv2.merge([grey, grey, grey, grey], out)
    bright = np.clip(hues / 205, 0, 1)  # the colour itself where the picture is light
    table = np.zeros((1, 256, 4), np.uint8)
    for channel, full_color in enumerate((blue, green, red, 255)):
        table[0, :, channel] = np.rint(bright * full_color)
    cv2.merge([value] * 4, four)
    cv2.LUT(four, table, dst=four)
    cv2.merge([mask] * 4, many)
    cv2.multiply(four, many, dst=four, scale=1 / 255)
    cv2.bitwise_not(many, dst=many)
    cv2.multiply(out, many, dst=out, scale=1 / 255)
    cv2.add(out, four, dst=out)
    alpha = ctx.scratch(1)
    cv2.extractChannel(frame, 3, alpha)
    cv2.insertChannel(alpha, out, 3)
    return out


@effect("vitrail")
def vitrail(
    frame: Image,
    ctx: Context,
    lit: Unit = 1.0,
    panes: AtLeastOne = 110,
    lead: Positive = 7.0,
    colors: str = "#F4EDE2 #D0101A #8C0A12 #B9B4AC #F4EDE2",
    flicker: Unit = 0.0,
    x: float = 0.5,
    y: float = 0.5,
) -> Image:
    """The picture in stained glass. Run `lit` from 0 to 1 and the panes light up from the middle.

    `x` and `y` are the middle of the window, as shares. `flicker` makes panes come and go.
    """
    count = min(200, max(1, round(panes)))

    def make() -> tuple[Image, Image, np.ndarray]:
        """Which pane each pixel is in, how solid the lead is there, and when each lights up."""
        rng = np.random.default_rng(11)
        wide, high = ctx.size
        # At most 256 seeds, so that a pane's number fits in a byte.
        rings, seeds = max(1, round(np.sqrt(count / 3.2))), [(0.0, 0.0)]
        for ring in range(1, rings + 1):
            around = max(4, round(6 * ring * count / (3 * rings * (rings + 1))))
            for i in range(around):
                angle = (i + 0.5 * (ring % 2) + rng.uniform(-0.16, 0.16)) / around * math.tau
                far = (ring + rng.uniform(-0.18, 0.18)) / rings * 1.12
                seeds.append((far * np.cos(angle), far * np.sin(angle)))
        del seeds[256:]
        half = np.hypot(wide, high) / 2
        middle = np.array([(x - 0.5) * wide, (y - 0.5) * high], np.float32)
        spots = np.array(seeds, np.float32) * half + middle
        across, down = places(ctx)
        label = np.zeros((high, wide), np.uint8)
        gap = np.zeros((high, wide), np.float32)
        for top in range(0, high, 24):
            part = slice(top, top + 24)
            px = np.broadcast_to(across, (high, wide))[part, :, None] - spots[:, 0]
            py = np.broadcast_to(down, (high, wide))[part, :, None] - spots[:, 1]
            far = np.sqrt(px * px + py * py)
            two = np.partition(far, 1, axis=2)
            label[part], gap[part] = far.argmin(2), two[:, :, 1] - two[:, :, 0]
        solid = np.clip(gap / max(0.5, lead * ctx.scale) - 0.35, 0, 1)
        order = np.hypot(*(np.array(seeds).T)) / 1.12 * 0.75 + rng.random(len(spots)) * 0.25
        return label, np.rint(solid * 255).astype(np.uint8), order

    label, solid, order = ctx.keep(("panes", count, lead, x, y, ctx.scale), make)
    on = np.clip((lit * 1.12 - order) / 0.1, 0, 1)
    if flicker:
        on = on * (1 - flicker * (ctx.steady(8).random(len(on)) > 0.72))
    inks = np.array([bgr(one) for one in colors.replace(",", " ").split()], np.float32)
    chosen = np.random.default_rng(3).integers(0, len(inks), len(on))
    glow = np.random.default_rng(4).uniform(0.75, 1.15, len(on))
    table = np.full((1, 256, 4), 255, np.uint8)
    table[0, : len(on), :3] = np.clip(inks[chosen] * (glow * (0.05 + 0.95 * on))[:, None], 0, 255)
    out, glass, four = ctx.out(), ctx.scratch(), ctx.scratch()
    cv2.merge([label] * 4, four)
    cv2.LUT(four, table, dst=glass)
    cv2.multiply(frame, glass, dst=out, scale=1.25 / 255)
    cv2.merge([solid] * 4, four)
    four[:, :, 3] = 255
    cv2.multiply(out, four, dst=out, scale=1 / 255)
    alpha = ctx.scratch(1)
    cv2.extractChannel(frame, 3, alpha)
    cv2.insertChannel(alpha, out, 3)
    return within(ctx, out, frame)
