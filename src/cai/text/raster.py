"""Draw a sprite. This is the only place text becomes pixels."""

import math
from dataclasses import dataclass

import cv2
import numpy as np
import skia

from cai.plan import Sprite
from cai.text.fonts import paragraph

LARGEST = 4096  # pixels on a side
_SOFTEST = 5  # pixels of blur, beyond which a smaller drawing looks the same

_PAINTS = {
    "fill": skia.Paint.kFill_Style,
    "stroke": skia.Paint.kStroke_Style,
    "both": skia.Paint.kStrokeAndFill_Style,
}


@dataclass(frozen=True)
class Raster:
    image: np.ndarray  # premultiplied BGRA
    x: int  # where the image's corner is from the sprite's origin, in its own pixels
    y: int
    detail: float  # pixels for each unit of the sprite


def raster(sprite: Sprite, detail: float) -> Raster | None:
    """Draw at `detail` times its size, cropped to what can be seen. None if nothing can."""
    blue, green, red, alpha = sprite.color
    paint = skia.Paint(
        AntiAlias=True,
        Color=skia.Color(red, green, blue, alpha),
        Style=_PAINTS[sprite.paint],
        StrokeWidth=sprite.line,
        StrokeJoin=skia.Paint.kRound_Join,
    )
    line = None
    width, height, radius = sprite.box
    above = 0.0
    if sprite.font:
        line = paragraph(sprite.text, sprite.font, sprite.size, sprite.tracking, paint)
        width, height, above = line.MaxIntrinsicWidth, line.Height, line.AlphabeticBaseline
    # Accents, swashes and vowel signs can reach outside a font's own idea of its size.
    room = sprite.size * 0.6 + sprite.line + sprite.blur * 3 + 2
    detail = min(detail, LARGEST / (max(width, height) + 2 * room))
    if sprite.blur:  # there is no detail left to keep
        detail = min(detail, _SOFTEST / sprite.blur)
    pad = math.ceil(room * detail)
    across = math.ceil(width * detail) + 2 * pad
    down = math.ceil(height * detail) + 2 * pad
    image = np.zeros((down, across, 4), np.uint8)
    canvas = skia.Canvas(
        image, colorType=skia.kBGRA_8888_ColorType, alphaType=skia.kPremul_AlphaType
    )
    top = pad + round(above * detail)
    canvas.translate(pad, top)
    canvas.scale(detail, detail)
    if line:
        line.paint(canvas, sprite.shift, -above)
    else:
        canvas.drawRoundRect(skia.Rect.MakeWH(width, height), radius, radius, paint)
    del canvas
    if sprite.blur:
        cv2.GaussianBlur(image, (0, 0), sprite.blur * detail, dst=image)
    left, high, wide, tall = cv2.boundingRect(image[:, :, 3])
    if not wide:
        return None
    return Raster(
        image[high : high + tall, left : left + wide].copy(), left - pad, high - top, detail
    )
