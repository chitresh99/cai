"""Pointed arches: one as a window or a line, and a flight through many, with pictures inside."""

import cv2
import numpy as np
import skia

from cai import ease
from cai.engine.drawing import Frame
from cai.generate.tools import colors as listed
from cai.generate.tools import ink
from cai.media.strip import GAP
from cai.registry import AtLeastOne, Picture, Positive, Unit, generator

_SMOOTH = skia.SamplingOptions(skia.FilterMode.kLinear, skia.MipmapMode.kLinear)


def pointed(box: skia.Rect) -> skia.Path:
    """A gothic arch that fills a box: two arcs that meet in a point, on straight sides."""
    wide, rise = box.width(), min(box.height(), box.width() * 0.866)
    path = skia.Path()
    path.moveTo(box.left(), box.bottom())
    path.lineTo(box.left(), box.top() + rise)
    small, way = skia.Path.ArcSize.kSmall_ArcSize, skia.PathDirection.kCW
    path.arcTo(wide, wide, 0, small, way, box.centerX(), box.top())
    path.arcTo(wide, wide, 0, small, way, box.right(), box.top() + rise)
    path.lineTo(box.right(), box.bottom())
    path.close()
    return path


@generator("arch")
def arch(
    canvas: skia.Canvas,
    frame: Frame,
    x: float = 0.35,
    y: float = 0.08,
    w: Positive = 0.3,
    h: Positive = 0.84,
    line: Positive = 0,
    land: Positive = 0,
    color: str = "#FFFFFF",
) -> None:
    """A pointed arch at left, top, width and height, as shares. Give it to mask(), or a `line`.

    It rises from its foot in `land` seconds.
    """
    wide, high = frame.size
    up = ease.out_expo(min(1.0, (frame.time + 1 / frame.fps) / land)) if land else 1.0
    tall = h * high * up
    box = skia.Rect.MakeXYWH(x * wide, (y + h) * high - tall, w * wide, tall)
    if tall > 1:
        canvas.drawPath(pointed(box), ink(listed(color)[0], line))


@generator("nave_flight", opaque=True)
def nave_flight(
    canvas: skia.Canvas,
    frame: Frame,
    strip: Picture = "",
    count: AtLeastOne = 1,
    travel: float = 4,
    ratio: Unit = 0.36,
    jerk: Unit = 0.0,
    line: Positive = 9,
    offset: float = 0,
    edge: str = "#B9B4AC",
    color: str = "#000000",
) -> None:
    """A flight through pointed arches, one inside the other, each with a picture in it.

    `strip` is one tall picture made of `count`. It passes `travel` arches, and with `jerk` it
    jumps from each to the next instead of gliding. Each is `ratio` as large as the one around it.
    """
    pictures = max(1, round(count))

    def make() -> list[skia.Image]:
        sheet = cv2.imread(strip, cv2.IMREAD_COLOR)
        assert sheet is not None
        high = sheet.shape[0] // pictures
        found = []
        for i in range(pictures):
            part = cv2.cvtColor(sheet[i * high : (i + 1) * high - GAP], cv2.COLOR_BGR2BGRA)
            whole = skia.Image.fromarray(part, colorType=skia.kBGRA_8888_ColorType, copy=True)
            found.append(whole.withDefaultMipmaps())
        return found

    shown = frame.ctx.keep(("nave", strip, pictures), make)
    canvas.clear(listed(color)[0])
    wide, high = frame.size
    gone = frame.progress * travel
    whole, part = divmod(gone, 1)
    gone = whole + part * (1 - jerk) + ease.out_expo(part) * jerk + offset
    share = min(0.9, max(0.05, ratio))
    first = int(np.floor(gone)) - 2
    for i in range(first, first + 9):  # the nearest is drawn first, and the rest inside it
        size = share ** (i - gone)
        across = wide * 0.5 * size
        if across < 3 or across > wide * 60:
            continue
        down = across * 4 / 3
        middle = high * 0.5 + (size - 1) * high * 0.02
        box = skia.Rect.MakeXYWH(wide / 2 - across / 2, middle - down / 2, across, down)
        path = pointed(box)
        canvas.save()
        canvas.clipPath(path, True)
        canvas.drawImageRect(shown[i % pictures], box, _SMOOTH)
        near = min(1.0, max(0.0, 1.0 - (i - gone) * 0.22))
        canvas.drawColor(skia.Color(0, 0, 0, round(255 * (1 - near))))
        canvas.restore()
        thick = line * min(4.0, size)
        canvas.drawPath(path, ink(skia.ColorBLACK, thick * 3))
        canvas.drawPath(path, ink(listed(edge)[0], thick * 0.6))
