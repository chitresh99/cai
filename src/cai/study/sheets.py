"""The images `cai study` writes, so that a style can be seen as well as measured."""

import math
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
import skia

from cai.look import MAX_CELLS, contact, label_font, save
from cai.study import motion
from cai.study.measure import Seen
from cai.study.scan import pictures

_SHORT = 360  # pixels on the shorter side of the pictures shown
_STRIP = 12  # frames in one moment
_MOMENTS = 10
_MOST_CUTS, _MOST_TEXTS = 20, 40

Sheet = tuple[str, list[tuple[int, str]]]  # a file, and the frames on it with their labels


def write(path: Path, seen: Seen, folder: Path) -> list[Path]:
    """Every sheet of one video. The video is read once for all of them."""
    planned = [*_overview(seen), *_moments(seen), *_transitions(seen), *_texts(seen)]
    wanted = {index for _, cells in planned for index, _ in cells}
    kept: dict[int, np.ndarray] = {}
    for picture in pictures(path, _SHORT, wanted):
        # Compressed, because a long video can need hundreds of them.
        made = cv2.imencode(".jpg", picture.image, [cv2.IMWRITE_JPEG_QUALITY, 95])[1]
        kept[picture.index] = np.asarray(made)
    written: list[Path] = []
    for name, cells in planned:
        images = [cv2.imdecode(kept[index], cv2.IMREAD_COLOR) for index, _ in cells]
        file = folder / name
        save(
            file,
            _sheet(
                [
                    (label, np.asarray(image))
                    for (_, label), image in zip(cells, images, strict=True)
                ]
            ),
        )
        written.append(file)
    save(folder / "timeline.png", _timeline(seen))
    return [*written, folder / "timeline.png"]


def _sheet(cells: Sequence[tuple[str, np.ndarray]]) -> np.ndarray:
    height, width = cells[0][1].shape[:2]
    return contact(len(cells), (width, height), lambda i: cells[i])


def _pages(name: str, cells: list[tuple[int, str]]) -> list[Sheet]:
    pages = [cells[i : i + MAX_CELLS] for i in range(0, len(cells), MAX_CELLS)]
    return [
        (f"{name}-{i}.png" if len(pages) > 1 else f"{name}.png", page)
        for i, page in enumerate(pages, 1)
    ]


def _overview(seen: Seen) -> list[Sheet]:
    """One frame from every shot, from past any flash or entrance at its start."""
    scan = seen.scan
    cells: list[tuple[int, str]] = []
    for first, end in motion.shots(scan, seen.cuts):
        index = first + (end - first) * 3 // 5
        length = (end - first) / scan.fps
        cells.append((index, f"{scan.times[first]:.2f}s  {length:.2f}s long"))
    return _pages("overview", cells)


def _moments(seen: Seen) -> list[Sheet]:
    """Consecutive frames from the busiest moments."""
    scan = seen.scan
    count = min(_STRIP, len(scan.times))
    # Movement and sudden change both count, each against its own usual size.
    busy = sum(
        values / max(float(np.percentile(values, 95)), 1e-6)
        for values in (scan.same, scan.moves[:, 4])
    )
    total = np.convolve(np.asarray(busy), np.ones(count), mode="valid")
    chosen: list[int] = []
    for i in np.argsort(-total):
        if len(chosen) == _MOMENTS:
            break
        if all(abs(int(i) - other) >= count for other in chosen):
            chosen.append(int(i))
    return [
        (f"moments/{scan.times[first]:07.2f}s.png", _row(seen, first, count))
        for first in sorted(chosen)
    ]


def _row(seen: Seen, first: int, count: int) -> list[tuple[int, str]]:
    return [(i, f"{seen.scan.times[i]:.3f}s") for i in range(first, first + count)]


def _transitions(seen: Seen) -> list[Sheet]:
    last = len(seen.scan.times) - 1
    made: list[Sheet] = []
    for cut in [cut for cut in seen.cuts if cut.kind != "hard"][:_MOST_CUTS]:
        first, end = max(0, cut.first - 1), min(last, cut.end + 1)
        picks = np.unique(np.linspace(first, end, min(12, end - first + 1)).round().astype(int))
        cells = [(int(i), f"{seen.scan.times[i]:.3f}s") for i in picks]
        made.append((f"transitions/{seen.scan.times[cut.frame]:07.2f}s-{cut.kind}.png", cells))
    return made


def _texts(seen: Seen) -> list[Sheet]:
    cells = [(i, f"{seen.scan.times[i]:.2f}s {what}") for i, what in seen.texts[:_MOST_TEXTS]]
    return [("text/text.png", cells)] if cells else []


# The timeline.

_WIDTH, _LEFT, _ROW = 1600, 84, 120


def _timeline(seen: Seen) -> np.ndarray:
    """Cuts, beats, loudness and movement on one time axis, in rows of at most 20 seconds."""
    scan = seen.scan
    length = float(scan.times[-1]) + 1 / scan.fps
    span = max(4.0, min(20.0, length), length / 6)
    rows = math.ceil(length / span - 1e-6)
    tall = 2 * _ROW + 40
    image = np.full((rows * tall + 34, _WIDTH, 4), 24, np.uint8)
    image[:, :, 3] = 255
    canvas = skia.Canvas(image, colorType=skia.kBGRA_8888_ColorType)
    font, small = label_font(17), label_font(13)
    white = skia.Paint(AntiAlias=True, Color=skia.ColorWHITE)
    gray = skia.Paint(AntiAlias=True, Color=skia.Color(150, 150, 150))
    beat = skia.Paint(Color=skia.Color(255, 190, 60, 150), StrokeWidth=1)
    cut = skia.Paint(Color=skia.Color(255, 80, 70), StrokeWidth=2)
    soft = skia.Paint(Color=skia.Color(120, 220, 120), StrokeWidth=2)
    fill = skia.Paint(Color=skia.Color(90, 150, 210))
    move = skia.Paint(Color=skia.Color(190, 130, 230))
    canvas.drawString("red = cut   green = transition   amber = beat", _LEFT, 22, font, white)
    wide = _WIDTH - _LEFT - 8
    pace = np.nan_to_num(motion.speeds(scan, seen.cuts))
    top_pace = max(float(np.percentile(pace, 98)), 1e-6)
    for row in range(rows):
        top, start = 34 + row * tall, row * span
        canvas.drawString("loudness", 6, top + _ROW - 6, small, gray)
        canvas.drawString("movement", 6, top + 2 * _ROW + 6, small, gray)

        def across(time: float, start: float = start) -> float:
            return _LEFT + (time - start) / span * wide

        for x in range(wide):
            time = start + x / wide * span
            if time >= length:
                break
            at = min(int(time / seen.level_step), len(seen.levels) - 1)
            if seen.levels:
                loud = seen.levels[at] * (_ROW - 24)
                canvas.drawLine(_LEFT + x, top + _ROW - loud, _LEFT + x, top + _ROW, fill)
            speed = min(1.0, pace[min(int(time * scan.fps), len(pace) - 1)] / top_pace)
            foot = top + 2 * _ROW + 12
            canvas.drawLine(_LEFT + x, foot - speed * (_ROW - 24), _LEFT + x, foot, move)
        for time in seen.beats:
            if start <= time < start + span:
                canvas.drawLine(across(time), top + 20, across(time), top + _ROW, beat)
        for one in seen.cuts:
            time = float(scan.times[one.frame])
            if start <= time < start + span:
                paint = cut if one.kind == "hard" else soft
                canvas.drawLine(across(time), top + 8, across(time), top + 2 * _ROW + 12, paint)
        free = 0.0  # so that the names of marks do not cover each other
        for kind, time, _ in seen.marks:
            if start <= time < start + span and across(time) >= free:
                canvas.drawString(kind, across(time) + 3, top + _ROW + 12, small, white)
                free = across(time) + small.measureText(kind) + 8
        for second in range(math.ceil(start), math.floor(min(start + span, length)) + 1):
            if across(second) < _WIDTH - 30:
                canvas.drawString(f"{second}s", across(second), top + 2 * _ROW + 28, small, gray)
    return image


def side_by_side(videos: Sequence[tuple[str, Path, int]], path: Path, count: int = 8) -> None:
    """Evenly spaced frames of each video, given with its number of frames, one to a row."""
    rows: list[np.ndarray] = []
    for name, file, total in videos:
        picks = [(2 * i + 1) * total // (2 * count) for i in range(count)]
        cells = [(f"{one.time:.2f}s", one.image) for one in pictures(file, 240, picks)]
        cells += [cells[-1]] * (count - len(cells))
        scale = 184 / cells[0][1].shape[1]
        size = 184, max(1, round(cells[0][1].shape[0] * scale))
        strip = np.full((size[1] + 54, 1600, 4), 32, np.uint8)
        strip[:, :, 3] = 255
        canvas = skia.Canvas(strip, colorType=skia.kBGRA_8888_ColorType)
        paint = skia.Paint(AntiAlias=True, Color=skia.ColorWHITE)
        canvas.drawString(name, 10, 20, label_font(18), paint)
        for i, (label, image) in enumerate(cells):
            left = 8 + i * 198
            canvas.drawString(label, left, 40, label_font(14), paint)
            small = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
            strip[46 : 46 + size[1], left : left + size[0], :3] = small
        rows.append(strip)
    save(path, np.vstack(rows))
