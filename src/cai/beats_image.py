"""The picture `cai beats` writes, so an agent can check the beats before trusting them."""

import math
from pathlib import Path

import numpy as np
import skia

from cai.audio.beats import Analysis
from cai.look import label_font, save

_WIDTH, _ROW, _LEFT = 1600, 150, 8
_ROWS = 10


def draw(sound: np.ndarray, found: Analysis, path: Path) -> list[Path]:
    """Rows of waveform, with a line on every beat and a brighter one on every downbeat."""
    seconds = min(20.0, max(4.0, found.duration / _ROWS))
    rows = max(1, math.ceil(found.duration / seconds))
    pages = math.ceil(rows / _ROWS)
    paths: list[Path] = []
    for page in range(pages):
        shown = range(page * _ROWS, min(rows, (page + 1) * _ROWS))
        name = path if pages == 1 else path.with_stem(f"{path.stem}-{page + 1}")
        save(name, _page(sound, found, seconds, shown))
        paths.append(name)
    return paths


def _page(sound: np.ndarray, found: Analysis, seconds: float, rows: range) -> np.ndarray:
    image = np.full((len(rows) * _ROW + 34, _WIDTH, 4), 24, np.uint8)
    image[:, :, 3] = 255
    canvas = skia.Canvas(image, colorType=skia.kBGRA_8888_ColorType)
    font = label_font(17)
    text = skia.Paint(AntiAlias=True, Color=skia.ColorWHITE)
    wave = skia.Paint(Color=skia.Color(90, 150, 210))
    beat = skia.Paint(Color=skia.Color(255, 190, 60, 200), StrokeWidth=1.5)
    bar = skia.Paint(Color=skia.Color(255, 80, 70), StrokeWidth=3)
    verdict = "" if found.confidence >= 0.6 else "   LOW: check by ear, or use beats(bpm=...)"
    title = f"{found.bpm:.2f} bpm   confidence {found.confidence:.2f}{verdict}"
    canvas.drawString(f"{title}   red = downbeat, amber = beat", _LEFT, 22, font, text)

    mono = np.abs(sound).max(axis=0)
    top_level = max(float(mono.max()), 1e-6)
    rate = sound.shape[1] / found.duration
    width = _WIDTH - 2 * _LEFT
    downbeats = set(found.downbeats)
    for line, row in enumerate(rows):
        top = 34 + line * _ROW
        middle = top + _ROW / 2 + 6
        start = row * seconds
        marks = ((start + np.arange(width + 1) / width * seconds) * rate).astype(int)
        for x in range(width):
            part = mono[marks[x] : marks[x + 1]]
            if part.size:
                height = float(part.max()) / top_level * (_ROW / 2 - 14)
                canvas.drawLine(_LEFT + x, middle - height, _LEFT + x, middle + height, wave)
        for time in found.beats:
            if start <= time < start + seconds:
                x = _LEFT + (time - start) / seconds * width
                down = time in downbeats
                canvas.drawLine(x, top + 18, x, top + _ROW - 4, bar if down else beat)
                if down:
                    canvas.drawString(f"{time:.2f}", x + 3, top + 16, font, text)
    return image
