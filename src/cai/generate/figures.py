"""Single things to look at: a shape that breathes, sound made visible, and a number that runs."""

import math
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
import skia

from cai import ease
from cai.engine.drawing import Frame
from cai.generate.tools import colors as listed
from cai.generate.tools import faded, ink
from cai.registry import AtLeastOne, FontName, Positive, SoundFile, Unit, generator


@generator("blob")
def blob(
    canvas: skia.Canvas,
    frame: Frame,
    colors: str = "#FF3CAC #784BA0 #2B86C5",
    size: Positive = 640,
    wobble: Unit = 0.35,
    speed: Positive = 0.4,
) -> None:
    """A round shape in the middle whose edge never settles. Several colours make a gradient."""
    width, height = frame.size
    shades = listed(colors)
    phase = frame.fixed("blob").random(5) * math.tau
    turn = frame.time * speed * math.tau if speed else 0.0
    around = np.linspace(0, math.tau, 181)[:-1]
    out = np.ones(around.size)
    for i, waves in enumerate((2, 3, 4, 5, 7)):
        way = 1 if i % 2 else -1
        out += (
            wobble * 0.34 / waves * np.sin(waves * around + phase[i] + way * turn * (0.5 + i / 9))
        )
    x = width / 2 + np.cos(around) * out * size / 2
    y = height / 2 + np.sin(around) * out * size / 2
    path = skia.Path()
    path.addPoly([skia.Point(float(a), float(b)) for a, b in zip(x, y, strict=True)], True)
    paint = ink(shades[0])
    if len(shades) > 1:
        reach = size * 0.45
        ends = (
            skia.Point(width / 2 - reach, height / 2 - reach),
            skia.Point(width / 2 + reach, height / 2 + reach),
        )
        paint.setShader(skia.GradientShader.MakeLinear(ends, shades))
        paint.setDither(True)
    canvas.drawPath(path, paint)


@generator("waveform")
def waveform(
    canvas: skia.Canvas,
    frame: Frame,
    file: SoundFile = "",
    start: Positive = 0,
    color: str = "#FFFFFF",
    band: Literal["all", "bass", "mid", "high"] = "all",
    bars: AtLeastOne = 41,
    width: Positive = 860,
    height: Positive = 260,
    seconds: Annotated[float, (0.1, 60.0)] = 3.0,
) -> None:
    """The loudness of a sound as bars that pass by, with now in the middle.

    Give `start` the value the sound has. What is still to come is fainter.
    """

    def load() -> np.ndarray:
        from cai.audio.beats import analyse

        found = analyse(Path(file))
        return np.array([*found.levels[band], found.level_step], np.float32)

    kept = frame.ctx.keep(("levels", file, band), load)
    levels, step = kept[:-1], float(kept[-1])
    now, long = start + frame.time, seconds / bars
    slot = width / bars
    left, middle = frame.size[0] / 2, frame.size[1] / 2
    shade = listed(color)[0]
    first = math.floor(now / long - bars / 2)
    for i in range(first, first + math.ceil(bars) + 2):  # a bar is always the same moment
        away = (i + 0.5) * long - now
        x = left + away / long * slot
        inside = min(1.0, (width / 2 - abs(x - left)) / slot)
        if inside <= 0:
            continue
        from_, to = (
            round(i * long / step),
            max(round(i * long / step) + 1, round((i + 1) * long / step)),
        )
        part = levels[max(0, from_) : max(0, to)]
        tall = max(slot * 0.56, height * (float(part.max()) if part.size else 0.0))
        played = min(1.0, max(0.0, 0.5 - away / long))
        paint = ink(faded(shade, inside * (0.35 + 0.65 * played)))
        box = skia.Rect.MakeXYWH(x - slot * 0.28, middle - tall / 2, slot * 0.56, tall)
        canvas.drawRoundRect(box, slot * 0.28, slot * 0.28, paint)


@generator("counter")
def counter(
    canvas: skia.Canvas,
    frame: Frame,
    first: float = 0,
    last: float = 100,
    over: Positive = 0,
    decimals: Annotated[float, (0.0, 6.0)] = 0,
    prefix: str = "",
    suffix: str = "",
    font: FontName = "Anton",
    size: Positive = 320,
    color: str = "#FFFFFF",
    stroke: Positive = 0,
    stroke_color: str = "#000000",
) -> None:
    """A number running from `first` to `last`, fast and then slower, and then resting.

    It takes `over` seconds, or four fifths of the layer when that is 0.
    """
    from cai.text.fonts import cap_height, measure, paragraph, require_glyphs, resolve

    share = frame.time / over if over else frame.progress / 0.8
    value = first + (last - first) * ease.out_cubic(min(1.0, share))
    places = round(decimals)
    number = f"{value:,.{places}f}"
    if float(number.replace(",", "")) == 0:
        number = number.lstrip("-")
    text = f"{prefix}{number}{suffix}"
    face = resolve(font, size, None, None, Path())
    require_glyphs(face, text)
    # Every digit has the same room, or the whole number would tremble as it runs.
    room = max(measure(digit, face, size) for digit in "0123456789")
    digits = range(len(prefix), len(prefix) + len(number))
    pieces = [(prefix, measure(prefix, face, size))] if prefix else []
    pieces += [
        (text[i], room if text[i].isdigit() else measure(text[i], face, size)) for i in digits
    ]
    pieces += [(suffix, measure(suffix, face, size))] if suffix else []
    down = frame.size[1] / 2 + cap_height(face, size) / 2
    paints = [ink(listed(stroke_color)[0], stroke * 2)] if stroke else []
    for paint in [*paints, ink(listed(color)[0])]:
        x = (frame.size[0] - sum(wide for _, wide in pieces)) / 2
        for piece, wide in pieces:
            line = paragraph(piece, face, size, 0, paint)
            line.paint(
                canvas, x + (wide - line.MaxIntrinsicWidth) / 2, down - line.AlphabeticBaseline
            )
            x += wide


@generator("glint")
def glint(
    canvas: skia.Canvas,
    frame: Frame,
    x: float = 0,
    y: float = 0,
    power: Positive = 1.0,
    reach: Positive = 700,
    color: str = "#96AFFF",
) -> None:
    """A point of light with long thin arms, shifted from the middle. Run `power` down to 0."""
    if power <= 0:
        return
    middle = skia.Point(frame.size[0] / 2 + x, frame.size[1] / 2 + y)
    tint, white = listed(color)[0], skia.ColorWHITE
    for share, light, shade in ((0.5, 0.16, tint), (0.16, 0.4, tint), (0.045, 1.0, white)):
        size = max(1.0, reach * share * power)
        inside = faded(shade, light * power)
        glow = skia.GradientShader.MakeRadial(middle, size, [inside, faded(shade, 0)])
        paint = skia.Paint(AntiAlias=True, Shader=glow, BlendMode=skia.BlendMode.kPlus)
        canvas.drawCircle(middle, size, paint)
    for across, down in ((reach, 0.0), (0.0, reach * 0.55)):
        ends = middle - skia.Point(across, down), middle + skia.Point(across, down)
        shades = [faded(white, 0), faded(white, 0.9 * power), faded(white, 0)]
        paint = ink(white, 2.5)
        paint.setBlendMode(skia.BlendMode.kPlus)
        paint.setShader(skia.GradientShader.MakeLinear(ends, shades))
        canvas.drawLine(*ends, paint)


@generator("button")
def button(
    canvas: skia.Canvas,
    frame: Frame,
    text: str = "Follow",
    after: str = "Following",
    click: Positive = 0.6,
    size: Positive = 90,
    color: str = "#FF4D2E",
    ink_color: str = "#FFFFFF",
    font: FontName = "Inter",
) -> None:
    """A button that a pointer comes to and presses at `click` seconds, with rings."""
    from cai.generate.tools import write
    from cai.text.fonts import measure, resolve

    face = resolve(font, size, None, None, Path())
    wide = max(measure(text, face, size), measure(after, face, size)) / 2 + size * 1.1
    tall, since = size * 0.95, frame.time - click
    shade, letters = listed(color)[0], listed(ink_color)[0]
    canvas.translate(frame.size[0] / 2, frame.size[1] / 2)
    for i in range(6 if 0 <= since < 0.8 else 0):
        light = max(0.0, 0.85 - since * 1.4 - i * 0.05)
        canvas.drawCircle(0, 0, wide + i * size + since * 1300, ink(faded(shade, light), 9 - i))
    canvas.save()
    press = 1 - 0.1 * math.exp(-((since / 0.06) ** 2))
    canvas.scale(press, press)
    box = skia.Rect.MakeLTRB(-wide, -tall, wide, tall)
    pressed = since >= 0
    canvas.drawRoundRect(box, tall, tall, ink(letters if pressed else shade))
    words = ink(shade if pressed else letters)
    write(canvas, after if pressed else text, 0, 0, size, font, words)
    canvas.restore()
    come = ease.in_out_cubic(min(1.0, frame.time / max(0.01, click * 0.85)))
    x, y = wide * (1.9 - 1.4 * come), tall * (5.5 - 5.1 * come)
    shape = ((0, 0), (0, 40), (9.5, 31), (16, 46), (22, 43), (15.5, 28.5), (28, 28))
    grow = size / 42
    arrow = skia.Path()
    arrow.addPoly([skia.Point(x + a * grow, y + b * grow) for a, b in shape], True)
    canvas.drawPath(arrow, ink(skia.ColorBLACK, 0.12 * size))
    canvas.drawPath(arrow, ink(skia.ColorWHITE))


@generator("ring_text")
def ring_text(
    canvas: skia.Canvas,
    frame: Frame,
    text: str = "round and round * ",
    radius: Positive = 420,
    size: Positive = 60,
    speed: float = 40,
    color: str = "#FFFFFF",
    font: FontName = "Anton",
    x: float = 0,
    y: float = 0,
) -> None:
    """Text that runs round a circle, repeated until it is full. `speed` is degrees a second."""
    from cai.generate.tools import write
    from cai.text.fonts import measure, require_glyphs, resolve

    if radius < size or not text.strip():
        return
    require_glyphs(resolve(font, size, None, None, Path()), text)
    face, around = resolve(font, 100, None, None, Path()), math.tau * radius
    widths = [max(0.2, measure(letter, face, 100) / 100) * size for letter in text]
    times = max(1, round(around / sum(widths)))
    stretch = around / (sum(widths) * times)
    paint = ink(listed(color)[0])
    canvas.translate(frame.size[0] / 2 + x, frame.size[1] / 2 + y)
    canvas.rotate(speed * frame.time)
    for _ in range(times):
        for letter, wide in zip(text, widths, strict=True):
            half = math.degrees(wide * stretch / radius) / 2
            canvas.rotate(half)
            if letter.strip():
                write(canvas, letter, 0, -radius, size, font, paint)
            canvas.rotate(half)
