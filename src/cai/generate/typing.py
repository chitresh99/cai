"""Walls of typed text."""

import math
from pathlib import Path

import numpy as np
import skia

from cai.engine.drawing import Frame
from cai.generate.tools import colors as listed
from cai.generate.tools import ink
from cai.registry import AtLeastOne, FontName, Positive, Unit, generator

_WRONG = "#%/\\&@!?X0+=<>[]{}"


@generator("typed_wall")
def typed_wall(
    canvas: skia.Canvas,
    frame: Frame,
    text: str = "all work and no play. ",
    turned: str = "",
    odd: Unit = 0.0,
    wrong: Unit = 0.0,
    typed: Unit = 1.0,
    size: AtLeastOne = 44,
    leading: Positive = 1.32,
    scroll: float = 0,
    rate: Positive = 12,
    color: str = "#FFFFFF",
    accent: str = "#F02020",
    font: FontName = "JetBrains Mono",
    weight: Positive = 700,
) -> None:
    """One line typed until it fills the frame. It needs a font whose letters are all as wide.

    `typed` runs from 0 to 1 as it is written. `odd` is the share of lines that say `turned`, in
    the accent, and `wrong` the share of letters that have gone bad. Both change `rate` times a
    second. `scroll` is in pixels a second.
    """
    from cai.text.fonts import cap_height, measure, paragraph, require_glyphs, resolve

    if not text.strip():
        return
    face = resolve(font, size, weight, None, Path())
    require_glyphs(face, text + turned)
    wide, (width, height) = measure("0" * 20, face, size) / 20, frame.size
    tall, columns = size * max(0.5, leading), math.ceil(width / wide) + 1
    gone = scroll * frame.time
    first, count = math.floor(gone / tall), math.ceil(height / tall) + 2
    left = typed * count * columns  # letters still to be written
    plain, hot = (ink(listed(one)[0]) for one in (color, accent))
    step = int(frame.time * rate + 1e-6)
    top = cap_height(face, size) + 0.4 * size
    for row in range(first, first + count):
        written = columns if typed >= 1 else round(min(columns, left - (row - first) * columns))
        if written <= 0:
            break
        rng = frame.fixed(f"{row}/{step}")
        other = bool(turned.strip()) and rng.random() < odd
        words = turned if other else text
        begin = row * 7 % len(words)  # so that the words do not stand in columns
        line = (words * (columns // len(words) + 2))[begin : begin + written]
        bad = np.flatnonzero(rng.random(columns) < wrong)
        if bad.size:
            letters = list(line)
            for place in bad[bad < len(letters)]:
                letters[place] = _WRONG[int(rng.integers(len(_WRONG)))]
            line = "".join(letters)
        if typed < 1 and written < columns:
            line += "_"
        made = paragraph(line, face, size, 0, hot if other else plain)
        made.paint(canvas, 0, top + row * tall - gone - made.AlphabeticBaseline)
