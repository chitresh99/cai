"""Pictures turned into print, plots and text."""

import math
from typing import Literal

import cv2
import numpy as np
import skia

from cai.checks import invalid
from cai.engine.context import Context
from cai.fx.tools import Image, bgr, places, within
from cai.registry import Positive, Unit, effect


def _table(frame: Image, ctx: Context, colors: np.ndarray) -> Image:
    """A colour for each of 256 values, looked up separately for blue, green and red."""
    table = np.empty((1, 256, 4), np.uint8)
    table[0, :, :3] = colors
    table[0, :, 3] = np.arange(256)
    return cv2.LUT(frame, table, dst=ctx.out())


def _by_brightness(frame: Image, ctx: Context, colors: np.ndarray) -> Image:
    """A colour for each brightness."""
    grey, four = ctx.scratch(1), ctx.scratch()
    cv2.cvtColor(frame, cv2.COLOR_BGRA2GRAY, dst=grey)
    cv2.merge([grey] * 4, four)
    cv2.mixChannels([frame], [four], [3, 3])
    return _table(four, ctx, colors)


_RAMP = np.arange(256, dtype=np.float32) / 255


@effect("posterize", opaque=True, pointwise=True)
def posterize(frame: Image, ctx: Context, levels: Positive = 5.0) -> Image:
    """Only a few steps of each colour."""
    steps = max(2, round(levels)) - 1
    return _table(frame, ctx, np.rint(np.rint(_RAMP * steps) / steps * 255)[:, None])


@effect("invert", opaque=True, pointwise=True)
def invert(frame: Image, ctx: Context, amount: Unit = 1.0) -> Image:
    """The negative of the picture."""
    return _table(frame, ctx, np.rint(255 * (_RAMP + (1 - 2 * _RAMP) * amount))[:, None])


@effect("threshold", opaque=True, pointwise=True)
def threshold(
    frame: Image,
    ctx: Context,
    level: Unit = 0.5,
    dark: str = "#000000",
    light: str = "#FFFFFF",
) -> Image:
    """Two colours and nothing between them."""
    # A narrow ramp, so that edges are smooth.
    share = np.clip((_RAMP - level) * 24 + 0.5, 0, 1)[:, None]
    return _by_brightness(frame, ctx, np.rint(_blend(dark, light, share)))


def _blend(one: str, other: str, share: np.ndarray) -> np.ndarray:
    return np.array(bgr(one)) * (1 - share) + np.array(bgr(other)) * share


@effect("duotone", opaque=True, pointwise=True)
def duotone(frame: Image, ctx: Context, dark: str = "#1B1464", light: str = "#FFD23F") -> Image:
    """Shadows in one colour and highlights in another."""
    share = (_RAMP * _RAMP * (3 - 2 * _RAMP))[:, None]
    return _by_brightness(frame, ctx, np.rint(_blend(dark, light, share)))


@effect("gradient_map", opaque=True, pointwise=True)
def gradient_map(
    frame: Image, ctx: Context, colors: str = "#0B0033 #7A0BC0 #FA58B6 #FFF1A8"
) -> Image:
    """Brightness turned into a run of colours, given from dark to light."""
    names = colors.replace(",", " ").split()
    if len(names) < 2 or any(len(name) != 7 or name[0] != "#" for name in names):
        raise invalid(f"gradient_map cannot use {colors!r}.", 'use "#000000 #FF0055 #FFFFFF"')
    stops = np.array([bgr(name) for name in names], np.float32)
    at = np.linspace(0, 1, len(names))
    made = np.stack([np.interp(_RAMP, at, stops[:, i]) for i in range(3)], axis=1)
    return _by_brightness(frame, ctx, np.rint(made))


@effect("patch", opaque=True)
def patch(
    frame: Image,
    ctx: Context,
    x: Unit = 0.0,
    y: Unit = 0.0,
    w: Unit = 0.5,
    h: Unit = 0.5,
    colors: str = "#FFFFFF #3C5AFA #0E1696 #FFFAFF",
    jump: Positive = 0.0,
) -> Image:
    """Part of the picture in other colours, as shares of the frame. It moves `jump` times a second.

    The colours go from dark to light, so the usual ones make a negative.
    """
    if jump:
        x, y = ctx.steady(jump).random(2) * (1 - w, 1 - h)
    out = gradient_map(frame, ctx, colors)
    width, height = ctx.size
    left, top = round(x * width), round(y * height)
    right, bottom = round(min(1.0, x + w) * width), round(min(1.0, y + h) * height)
    out[:top], out[bottom:] = frame[:top], frame[bottom:]
    out[top:bottom, :left] = frame[top:bottom, :left]
    out[top:bottom, right:] = frame[top:bottom, right:]
    return out


@effect("edges", opaque=True)
def edges(
    frame: Image, ctx: Context, strength: Positive = 2.0, color: str = "#FFFFFF", keep: Unit = 0.0
) -> Image:
    """Outlines on black. `keep` leaves some of the picture behind them."""
    grey, across, down = (ctx.scratch(1, kind=np.uint8) for _ in range(3))
    cv2.cvtColor(frame, cv2.COLOR_BGRA2GRAY, dst=grey)
    cv2.GaussianBlur(grey, (0, 0), max(0.4, 1.3 * ctx.scale), dst=grey)
    slope = ctx.scratch(1, kind=np.int16)
    cv2.Sobel(grey, cv2.CV_16S, 1, 0, dst=slope)
    cv2.convertScaleAbs(slope, dst=across, alpha=strength * ctx.scale)
    cv2.Sobel(grey, cv2.CV_16S, 0, 1, dst=slope)
    cv2.convertScaleAbs(slope, dst=down, alpha=strength * ctx.scale)
    cv2.add(across, down, dst=across)
    out, lines = ctx.out(), ctx.scratch()
    cv2.merge([across] * 4, lines)
    cv2.multiply(lines, (*bgr(color), 0), dst=lines, scale=1 / 255)
    cv2.convertScaleAbs(frame, dst=out, alpha=keep)
    cv2.add(out, lines, dst=out)
    cv2.mixChannels([frame], [out], [3, 3])
    return within(ctx, out, frame)


def _cells(frame: Image, ctx: Context, size: float) -> tuple[Image, np.ndarray, np.ndarray]:
    """The average of each cell, and the column and row of cells every pixel is in."""
    side = max(2.0, size * ctx.scale)
    # A whole number of cells, so that none is cut off at an edge.
    columns, rows = (max(1, round(length / side)) for length in ctx.size)
    small = np.asarray(cv2.resize(frame, (columns, rows), interpolation=cv2.INTER_AREA))
    x = np.arange(ctx.size[0]) * columns // ctx.size[0]
    return small, x, np.arange(ctx.size[1]) * rows // ctx.size[1]


@effect("pixelate", opaque=True)
def pixelate(frame: Image, ctx: Context, size: Positive = 32.0) -> Image:
    """Large square pixels."""
    if size * ctx.scale < 1.5:
        return frame
    small, x, y = _cells(frame, ctx, size)
    return np.take(small[:, x], y, axis=0, out=ctx.out(), mode="clip")


@effect("halftone", opaque=True)
def halftone(
    frame: Image,
    ctx: Context,
    size: Positive = 14.0,
    angle: float = 30.0,
    ink: str = "#111111",
    paper: str = "#F4EFE4",
) -> Image:
    """Printed dots, larger where the picture is darker."""

    def make() -> Image:
        x, y = places(ctx)
        turn, step = math.radians(angle), max(3.0, size * ctx.scale) / math.tau
        across = (x * math.cos(turn) + y * math.sin(turn)) / step
        down = (y * math.cos(turn) - x * math.sin(turn)) / step
        return np.rint((np.cos(across) + np.cos(down)) * 63 + 128).astype(np.uint8)

    screen = ctx.keep(("halftone", size, angle), make)
    grey, dots = ctx.scratch(1), ctx.scratch(1)
    cv2.cvtColor(frame, cv2.COLOR_BGRA2GRAY, dst=grey)
    # Bright where the picture beats the screen, with a short ramp for smooth dots.
    cv2.addWeighted(grey, 5, screen, -5, 128, dst=dots)
    return _two_colors(frame, ctx, dots, ink, paper)


def _two_colors(frame: Image, ctx: Context, share: Image, dark: str, light: str) -> Image:
    four = ctx.scratch()
    cv2.merge([share] * 4, four)
    ramp = np.rint(_blend(dark, light, _RAMP[:, None]))
    out = _table(four, ctx, ramp)
    cv2.mixChannels([frame], [out], [3, 3])
    return within(ctx, out, frame)


_BAYER = np.array(
    [[0, 32, 8, 40, 2, 34, 10, 42], [48, 16, 56, 24, 50, 18, 58, 26]]
    + [[12, 44, 4, 36, 14, 46, 6, 38], [60, 28, 52, 20, 62, 30, 54, 22]]
    + [[3, 35, 11, 43, 1, 33, 9, 41], [51, 19, 59, 27, 49, 17, 57, 25]]
    + [[15, 47, 7, 39, 13, 45, 5, 37], [63, 31, 55, 23, 61, 29, 53, 21]],
    np.uint8,
)


@effect("dither", opaque=True)
def dither(
    frame: Image,
    ctx: Context,
    size: Positive = 4.0,
    dark: str = "#0F0F0F",
    light: str = "#F2F2F2",
) -> Image:
    """Two colours in a pattern of large pixels, like an early computer."""
    small, x, y = _cells(frame, ctx, size)
    grey = np.asarray(cv2.cvtColor(small, cv2.COLOR_BGRA2GRAY))
    pattern = np.tile(_BAYER * 4 + 1, (len(small) // 8 + 1, small.shape[1] // 8 + 1))
    pattern = pattern[: len(small), : small.shape[1]]
    lit = np.asarray(grey > pattern).astype(np.uint8) * np.uint8(255)
    whole = ctx.scratch(1)
    np.take(lit[:, x], y, axis=0, out=whole, mode="clip")
    return _two_colors(frame, ctx, whole, dark, light)


_LETTERS = " .:-=+*#%@"


@effect("ascii", opaque=True)
def ascii_art(
    frame: Image, ctx: Context, size: Positive = 20.0, background: str = "#050505"
) -> Image:
    """The picture typed in letters."""
    high, wide = max(6, round(size * ctx.scale)), max(4, round(size * 0.6 * ctx.scale))

    def make() -> Image:
        from cai.look import label_font

        sheet = np.zeros((high, wide * len(_LETTERS), 4), np.uint8)
        canvas = skia.Canvas(sheet, colorType=skia.kBGRA_8888_ColorType)
        font = label_font(high * 0.95)
        paint = skia.Paint(AntiAlias=True, Color=skia.ColorWHITE)
        for i, letter in enumerate(_LETTERS):
            left = i * wide + (wide - font.measureText(letter)) / 2
            canvas.save()
            canvas.clipRect(skia.Rect.MakeXYWH(i * wide, 0, wide, high))
            canvas.drawString(letter, left, high * 0.8, font, paint)
            canvas.restore()
        return sheet[:, :, 3].reshape(high, len(_LETTERS), wide).transpose(1, 0, 2).copy()

    letters = ctx.keep(("ascii", high, wide), make)
    width, height = ctx.size
    columns, rows = math.ceil(width / wide), math.ceil(height / high)
    small = np.asarray(cv2.resize(frame, (columns, rows), interpolation=cv2.INTER_AREA))
    grey = np.asarray(cv2.cvtColor(small, cv2.COLOR_BGRA2GRAY)).astype(int)
    # Dark pictures would be nearly empty, so the middle tones are raised.
    which = np.minimum((grey / 255) ** 0.6 * len(_LETTERS), len(_LETTERS) - 1).astype(int)
    mask, out, ink = ctx.scratch(1), ctx.out(), ctx.scratch()
    typed = letters[which].transpose(0, 2, 1, 3).reshape(rows * high, columns * wide)
    np.copyto(mask, typed[:height, :width])
    x, y = np.arange(width) // wide, np.arange(height) // high
    # The letters take the colour of the picture, brightened, because most of a cell is empty.
    bright = np.asarray(cv2.convertScaleAbs(small, alpha=2.2))
    np.take(bright[:, x], y, axis=0, out=ink, mode="clip")
    four = ctx.scratch()
    cv2.merge([mask] * 4, four)
    cv2.multiply(ink, four, dst=ink, scale=1 / 255)
    out[:] = (*bgr(background), 255)
    cv2.bitwise_not(four, dst=four)
    cv2.multiply(out, four, dst=out, scale=1 / 255)
    cv2.add(out, ink, dst=out)
    cv2.mixChannels([frame], [out], [3, 3])
    return within(ctx, out, frame)


@effect("line_screen", opaque=True)
def line_screen(
    frame: Image,
    ctx: Context,
    pitch: Positive = 26.0,
    shape: Literal["bars", "discs"] = "bars",
    ink: str = "#FF5628",
    paper: str = "#09090B",
) -> Image:
    """The picture cut out of clean upright bars or discs, thicker where it is brighter."""
    x, y = places(ctx)
    step = max(3.0, pitch * ctx.scale)
    grey, soft = ctx.scratch(1), ctx.scratch(1)
    cv2.cvtColor(frame, cv2.COLOR_BGRA2GRAY, dst=grey)
    cv2.GaussianBlur(grey, (0, 0), step * 0.3, dst=soft)
    low, high = np.percentile(soft[::8, ::8], (8, 97))
    # The middle of the bar or disc that each pixel belongs to.
    across, down, away = (ctx.scratch(1, kind=np.float32) for _ in range(3))
    np.divide(x, step, out=across)
    np.floor(across, out=across)
    across += 0.5
    across *= step
    if shape == "discs":
        np.divide(y, step, out=down)
        np.floor(down, out=down)
        down += 0.5
        down *= step
        rise = ctx.scratch(1, kind=np.float32)
        np.subtract(x, across, out=away)
        np.subtract(y, down, out=rise)
        cv2.magnitude(away, rise, magnitude=away)
    else:
        down[:] = y
        np.subtract(x, across, out=away)
        np.abs(away, out=away)
    across += (ctx.size[0] - 1) / 2
    down += (ctx.size[1] - 1) / 2
    cv2.remap(soft, across, down, cv2.INTER_LINEAR, dst=grey, borderMode=cv2.BORDER_REPLICATE)
    light = np.clip((np.arange(256) - low) / max(float(high - low), 25.0), 0, 1)
    size = np.sqrt(light) * 0.52 if shape == "discs" else light * 0.47
    table = np.where(light > 0.04, size * step + 0.5, -1).astype(np.float32)
    wide = down  # no longer needed
    cv2.LUT(grey, table[None], dst=wide)
    wide -= away
    share = ctx.scratch(1)
    cv2.convertScaleAbs(cv2.max(wide, 0, dst=wide), dst=share, alpha=255)
    return _two_colors(frame, ctx, share, paper, ink)
