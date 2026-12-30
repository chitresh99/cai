"""Shared pieces of generators."""

from pathlib import Path

import skia

from cai.checks import color

Colors = list[skia.Color]


def colors(text: str) -> Colors:
    """A list of #RRGGBB or #RRGGBBAA, with commas or spaces between."""
    found = [color("colors", one) for one in text.replace(",", " ").split()]
    return [skia.Color(red, green, blue, alpha) for blue, green, red, alpha in found]


def faded(color: skia.Color, share: float) -> skia.Color:
    return skia.ColorSetA(color, round(skia.ColorGetA(color) * min(1.0, max(0.0, share))))


def ink(color: skia.Color, line: float = 0) -> skia.Paint:
    """Paint that fills, or that draws lines of a width."""
    paint = skia.Paint(AntiAlias=True, Color=color)
    if line:
        paint.setStyle(skia.Paint.kStroke_Style)
        paint.setStrokeWidth(line)
        paint.setStrokeCap(skia.Paint.kRound_Cap)
    return paint


def write(
    canvas: skia.Canvas,
    text: str,
    x: float,
    y: float,
    size: float,
    font: str,
    paint: skia.Paint,
    weight: float | None = None,
) -> None:
    """One line of text with the middle of its capitals at a point."""
    from cai.text.fonts import cap_height, paragraph, resolve

    face = resolve(font, size, weight, None, Path())
    line = paragraph(text, face, size, 0, paint)
    down = y + cap_height(face, size) / 2 - line.AlphabeticBaseline
    line.paint(canvas, x - line.MaxIntrinsicWidth / 2, down)
