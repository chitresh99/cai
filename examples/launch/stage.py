"""The shapes of the launch film. One black shape carries it, from a prompt to the last frame."""

import math
from collections.abc import Callable
from typing import Any

import skia

from cai import ease

INK, PAPER, HOT = "#0B0B0C", "#F4F2EC", "#FF5A1F"
GREY, DIM = "#3A3A3D", "#D9D6CD"
# Track, left, width, colour. The first five grow out of the lines of code.
CLIPS = (
    (0, 0, 380, PAPER), (1, 0, 1480, GREY), (0, 400, 520, HOT), (2, 180, 460, PAPER),
    (2, 660, 300, GREY), (0, 940, 540, PAPER), (2, 980, 500, PAPER),
)  # fmt: skip


def go(
    t: float, start: float, end: float, curve: Callable[[float], float] = ease.out_expo
) -> float:
    return curve(min(1.0, max(0.0, (t - start) / (end - start))))


def mix(a: float, b: float, k: float) -> float:
    return a + (b - a) * k


def _paint(color: str, alpha: float = 1.0) -> skia.Paint:
    n = int(color[1:], 16)
    return skia.Paint(
        AntiAlias=True, Color=skia.Color(n >> 16, n >> 8 & 255, n & 255, round(255 * alpha))
    )


def _box(
    canvas: skia.Canvas, x: float, y: float, w: float, h: float, r: float, paint: skia.Paint
) -> None:
    if w > 0.5 and h > 0.5:
        canvas.drawRoundRect(skia.Rect.MakeXYWH(x, y, w, h), min(r, w / 2), min(r, h / 2), paint)


def stage(canvas: skia.Canvas, frame: Any) -> None:
    t = frame.time
    if t < 6:
        canvas.drawColor(_paint(PAPER).getColor())
        _window(canvas, t)
    elif t < 7:
        canvas.drawColor(_paint(HOT).getColor())
    elif t < 8:
        canvas.drawColor(_paint(INK).getColor())
    elif t < 12:
        canvas.drawColor(_paint(PAPER).getColor())
        _bars(canvas, t)
    else:
        canvas.drawColor(_paint(INK).getColor())


def _window(canvas: skia.Canvas, t: float) -> None:
    a, b, c = go(t, 0.1, 0.7), go(t, 2.0, 2.6), go(t, 4.0, 4.6)
    w = mix(mix(mix(10, 1240, a), 1280, b), 1600, c)
    h = mix(mix(mix(100, 150, a), 720, b), 400, c)
    y = mix(540, 720, c)
    left, top = 960 - w / 2, y - h / 2
    _box(canvas, left, top, w, h, mix(mix(75, 30, b), 36, c), _paint(INK))
    press = 1 - 0.18 * math.sin(math.pi * go(t, 1.6, 1.85, ease.linear))
    size = 50 * go(t, 0.35, 0.8, ease.out_back) * press * (1 - go(t, 1.95, 2.08))
    if size > 0.5:
        x = left + w - 78
        canvas.drawCircle(x, y, size, _paint(HOT))
        arrow = _paint(PAPER)
        arrow.setStyle(skia.Paint.kStroke_Style)
        arrow.setStrokeWidth(size * 0.15)
        arrow.setStrokeCap(skia.Paint.kRound_Cap)
        s = size * 0.4
        canvas.drawLine(x, y + s, x, y - s, arrow)
        canvas.drawLine(x, y - s, x - s * 0.8, y - s * 0.2, arrow)
        canvas.drawLine(x, y - s, x + s * 0.8, y - s * 0.2, arrow)
    if b > 0.3 and c < 0.5:
        for n in range(3):
            dot = _paint(HOT if n == 0 else GREY, go(t, 2.15, 2.4) * (1 - 2 * c))
            canvas.drawCircle(left + 52 + n * 34, top + 48, 9, dot)
    if t < 4:
        return
    for n, (track, x, wide, color) in enumerate(CLIPS):
        k = go(t, 4.12 + n * 0.06, 4.7 + n * 0.06)
        _box(canvas, left + 60 + x, top + 62 + track * 98, wide * k, 80, 14, _paint(color))
    # The playhead runs through it, then opens until it is the whole frame.
    sweep, flood = go(t, 4.6, 5.7, ease.in_out_cubic), go(t, 5.65, 6.0, ease.in_expo)
    if t > 4.5:
        x = left + 60 + 1480 * sweep
        lit = go(t, 4.5, 4.7)
        half = mix(3, 1800, flood)
        up = mix(top + 200 - 210 * lit, 0, flood)
        down = mix(top + 200 + 210 * lit, 1080, flood)
        canvas.drawRect(skia.Rect.MakeLTRB(x - half, up, x + half, down), _paint(HOT))
        if flood < 0.02:
            canvas.drawCircle(x, up, 13 * lit, _paint(HOT))


def _bars(canvas: skia.Canvas, t: float) -> None:
    """48 bars of sound, which close up into the 12 parts of a film."""
    k = go(t, 8.9, 9.4, ease.in_out_cubic)
    beat = (t % 0.5) / 0.5
    done = go(t, 10.75, 11.45, ease.in_out_cubic)
    for n in range(48):
        part, inside = divmod(n, 4)
        shape = 0.35 + 0.65 * abs(math.sin(n * 0.71) * math.cos(n * 0.23 + 0.6))
        move = 0.55 + 0.45 * math.exp(-3 * beat) * (0.6 + 0.4 * math.sin(n * 1.9 + t * 9))
        rise = go(t, 8.0 + abs(n - 23.5) * 0.008, 8.35 + abs(n - 23.5) * 0.008, ease.out_back)
        tall = mix(430 * shape * move * rise, 150, k)
        x = mix(176 + n * 33, 168 + part * 133 + inside * 30, k)
        color = INK
        if part == 7 and t >= 10.5:
            color = DIM
        _box(canvas, x, 730 - tall / 2, mix(18, 31, k), tall, mix(9, 1.5, k), _paint(color))
    if t >= 10.5:
        x, grow = 168 + 7 * 133, go(t, 11.6, 12.0, ease.in_expo)
        rect = skia.Rect.MakeLTRB(
            mix(x, 0, grow),
            mix(655, 0, grow),
            mix(x + 121 * done, 1920, grow),
            mix(805, 1080, grow),
        )
        canvas.drawRect(rect, _paint(HOT))


def ball(canvas: skia.Canvas, frame: Any) -> None:
    """A disc that crosses the word, then swallows the frame. It is blended as a difference."""
    t = frame.time
    x = mix(-260, 960, go(t, 0, 0.62, ease.out_cubic))
    radius = 250 + 1100 * go(t, 0.62, 1.0, ease.in_expo)
    canvas.drawCircle(x, 540, radius, _paint("#FFFFFF"))
