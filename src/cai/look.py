"""Stills and contact sheets, so an agent can see the edit."""

import math
from collections.abc import Callable, Sequence
from pathlib import Path

import cv2
import numpy as np
import skia

from cai.engine.worker import FrameRenderer
from cai.errors import CaiError
from cai.plan import Plan
from cai.preview import live
from cai.timing import to_seconds

MAX_SIDE = 1600
MAX_CELLS = 40  # more than this and the frames are too small to judge
GAP = 8
LABEL = 26


def stills(plan: Plan, frames: Sequence[int], folder: Path) -> list[Path]:
    """Write each frame as a full-size PNG."""
    paths: list[Path] = []
    with FrameRenderer(plan) as renderer:
        for index in frames:
            path = folder / f"frame-{index:05d}.png"
            image = renderer.frame(index)
            save(path, image)
            live.show(index, image, always=True)
            paths.append(path)
    return paths


def sheets(plan: Plan, frames: Sequence[int], folder: Path, name: str) -> list[Path]:
    """Write frames in reading order on labelled sheets, at most MAX_CELLS on each."""
    pages = [frames[i : i + MAX_CELLS] for i in range(0, len(frames), MAX_CELLS)]
    paths: list[Path] = []
    with FrameRenderer(plan) as renderer:
        for number, page in enumerate(pages, 1):
            path = folder / (f"{name}-{number}.png" if len(pages) > 1 else f"{name}.png")
            save(
                path,
                contact(len(page), renderer.size, lambda i, page=page: _cell(renderer, page[i])),
            )
            paths.append(path)
    return paths


def grid(count: int, size: tuple[int, int]) -> tuple[int, int, int]:
    """Columns, cell width and cell height giving the largest cells within MAX_SIDE.

    Columns are even, so the two sides of a cut always share a row.
    """
    best = (1, 0, 0)
    for columns in [1, *range(2, count + 2, 2)]:
        if columns == 1 and count > 1:
            continue
        rows = math.ceil(count / columns)
        across = (MAX_SIDE - GAP * (columns + 1)) / columns / size[0]
        down = (MAX_SIDE - GAP * (rows + 1) - LABEL * rows) / rows / size[1]
        scale = min(across, down, 1.0)
        if scale * size[0] > best[1]:
            best = (columns, int(scale * size[0]), int(scale * size[1]))
    return best


def _cell(renderer: FrameRenderer, index: int) -> tuple[str, np.ndarray]:
    label = f"{to_seconds(index, renderer.plan.fps):.3f}s  f{index}"
    image = renderer.frame(index)
    live.show(index, image, always=True)
    return label, image


def contact(
    count: int, size: tuple[int, int], cell: Callable[[int], tuple[str, np.ndarray]]
) -> np.ndarray:
    """A sheet of labelled pictures in reading order. They are asked for one at a time."""
    columns, width, height = grid(count, size)
    rows = math.ceil(count / columns)
    sheet = np.full(
        (rows * (height + LABEL + GAP) + GAP, columns * (width + GAP) + GAP, 4), 32, np.uint8
    )
    sheet[:, :, 3] = 255
    canvas = skia.Canvas(sheet, colorType=skia.kBGRA_8888_ColorType)
    font = label_font(17)
    paint = skia.Paint(AntiAlias=True, Color=skia.ColorWHITE)
    for i in range(count):
        row, column = divmod(i, columns)
        left, top = GAP + column * (width + GAP), GAP + row * (height + LABEL + GAP)
        text, image = cell(i)
        canvas.drawString(text, left + 2, top + LABEL - 8, font, paint)
        top += LABEL
        made = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
        sheet[top : top + height, left : left + width, :3] = made[:, :, :3]
    return sheet


def label_font(size: float) -> skia.Font:
    manager = skia.FontMgr()
    for family in ("DejaVu Sans", "Liberation Sans", "Noto Sans", "Arial", "Helvetica"):
        face = manager.matchFamilyStyle(family, skia.FontStyle.Normal())
        if face:
            return skia.Font(face, size)
    raise CaiError(
        "E004", "No font was found for sheet labels.", fix="install DejaVu Sans or Noto Sans"
    )


def save(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    done, data = cv2.imencode(".png", image[:, :, :3], [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not done:
        raise RuntimeError(f"could not encode {path}")
    path.write_bytes(data.tobytes())
