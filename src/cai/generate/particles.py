"""Many small things at once. Where each one is follows from the time alone."""

import math
from typing import Literal

import numpy as np
import skia

from cai.engine.drawing import Frame
from cai.generate.tools import colors as listed
from cai.generate.tools import faded, ink
from cai.registry import Positive, Unit, generator

Count = Positive
_GOLDEN = 0.6180339887  # moves a particle somewhere new each time it starts again


@generator("particles")
def particles(
    canvas: skia.Canvas,
    frame: Frame,
    colors: str = "#FFFFFF #FFE9A8",
    count: Count = 90,
    size: Positive = 9,
    speed: Positive = 90,
    direction: float = -90,
    spread: float = 40,
    life: Positive = 4,
) -> None:
    """Dust or sparks floating in a direction, in degrees where -90 is up. They fade in and out."""
    width, height = frame.size
    shades, number = listed(colors), round(count)
    start, side, down, turn, rate, big, sway = frame.fixed("particles").random((7, number))
    life = max(0.1, life)
    age = frame.time / life + start
    turns = np.floor(age)
    share = age - turns
    angle = np.radians(direction + (turn - 0.5) * 2 * spread)
    gone = (share - 0.5) * life * speed * (0.4 + 1.2 * rate)
    x = (side + turns * _GOLDEN) % 1 * width + np.cos(angle) * gone
    y = (down + turns * _GOLDEN**2) % 1 * height + np.sin(angle) * gone
    x += np.sin(share * 5 + sway * math.tau) * size
    bright = np.sin(np.pi * share)
    paint = ink(shades[0])
    for i in range(number):
        paint.setColor(faded(shades[i % len(shades)], float(bright[i])))
        canvas.drawCircle(float(x[i]), float(y[i]), float(size * (0.3 + 0.7 * big[i] ** 2)), paint)


@generator("starfield")
def starfield(
    canvas: skia.Canvas,
    frame: Frame,
    color: str = "#FFFFFF",
    count: Count = 350,
    speed: Positive = 0.35,
    size: Positive = 5,
    streak: Unit = 0.25,
) -> None:
    """Flying through stars. `speed` is how many times a second the deepest one is reached."""
    width, height = frame.size
    shade, number = listed(color)[0], round(count)
    angle, far, start = frame.fixed("stars").random((3, number))
    age = start + frame.time * speed if speed else start
    turns = np.floor(age)
    depth = 1 - (age - turns)
    angle = (angle + turns * _GOLDEN) * math.tau
    reach = math.hypot(width, height) / 2 * (0.06 + 0.94 * far)
    paint = ink(shade, 1)

    def place(at: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        out = reach * 0.35 / np.maximum(at, 0.02)
        return width / 2 + np.cos(angle) * out, height / 2 + np.sin(angle) * out

    x, y = place(depth)
    tail_x, tail_y = place(np.minimum(1, depth + streak * 0.12 * min(1.0, speed * 3)))
    for i in range(number):
        near = 1 - float(depth[i])
        paint.setColor(faded(shade, near * 3))
        paint.setStrokeWidth(size * (0.15 + 0.85 * near**2))
        # The least length keeps a star that stands still a dot.
        canvas.drawLine(float(tail_x[i]), float(tail_y[i]), float(x[i]) + 0.01, float(y[i]), paint)


@generator("confetti")
def confetti(
    canvas: skia.Canvas,
    frame: Frame,
    colors: str = "#FF3B6B #FFD23F #3BCEAC #3A86FF #FFFFFF",
    kind: Literal["burst", "rain"] = "burst",
    count: Count = 180,
    size: Positive = 34,
    speed: Positive = 1.0,
) -> None:
    """Paper pieces, thrown up from both lower corners or falling from above without end."""
    width, height = frame.size
    shades, number = listed(colors), round(count)
    side, start, turn, push, flip, tilt, big = frame.fixed("confetti").random((7, number))
    time = frame.time * speed
    if kind == "rain":
        fall = height * (0.22 + 0.2 * push)  # pixels a second
        whole = height + 4 * size
        path = start * whole + fall * time
        turns = np.floor(path / whole)
        x = (side + turns * _GOLDEN) % 1 * width
        y = path - turns * whole - 2 * size
    else:
        # Thrown, slowed by the air, and then falling at a steady speed. Solved, not stepped.
        right = np.arange(number) % 2 == 1
        angle = np.radians(-90 + (12 + 38 * turn) * np.where(right, -1, 1))
        drag, sink = 2.6, height * (0.16 + 0.14 * start)
        gone = (1 - math.exp(-drag * time)) / drag
        throw = height * (1.1 + 2.0 * push)
        x = np.where(right, width * 1.02, -width * 0.02) + np.cos(angle) * throw * gone
        y = height * 0.95 + np.sin(angle) * throw * gone + sink * (time - gone)
    x = x + np.sin(time * (1.5 + 2 * flip) + tilt * math.tau) * size * 0.9
    spin = tilt * 360 + time * (flip - 0.5) * 500
    face = np.cos(time * (4 + 7 * flip) + turn * math.tau)
    paint = ink(shades[0])
    for i in range(number):
        if not (-size < x[i] < width + size and -2 * size < y[i] < height + size):
            continue
        shade = shades[i % len(shades)]
        if face[i] < 0:  # the back is in shadow
            red, green, blue = (
                round(part(shade) * 0.72)
                for part in (skia.ColorGetR, skia.ColorGetG, skia.ColorGetB)
            )
            shade = skia.Color(red, green, blue, skia.ColorGetA(shade))
        paint.setColor(shade)
        wide = size * (0.6 + 0.6 * float(big[i]))
        tall = wide * 0.55 * max(0.08, abs(float(face[i])))
        canvas.save()
        canvas.translate(float(x[i]), float(y[i]))
        canvas.rotate(float(spin[i]))
        canvas.drawRect(skia.Rect.MakeXYWH(-wide / 2, -tall / 2, wide, tall), paint)
        canvas.restore()
