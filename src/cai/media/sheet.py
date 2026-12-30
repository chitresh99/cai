"""Small moving copies of many files on one picture, for generators that show them all."""

import math
import os
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from cai.errors import CaiError
from cai.files import complete

CELL, FRAMES = 240, 8  # the side of a copy, and how many moments of each file there are
TILE, ACROSS = (256, 144), 16  # a picture in an album, and how many there are in a row
_STILLS = (".jpg", ".jpeg", ".png", ".webp")
_APART = 1 / 15  # seconds


def sheet(files: Sequence[Path]) -> Path:
    """A picture with a row for each file, made once."""
    from cai.engine import cache
    from cai.media.decode import Reader
    from cai.media.probe import probe

    key = cache.key_of([cache.identify(file) for file in files], cache.code_version("media"))
    path = cache.entry("sheets", key, ".jpg")
    if cache.find(path):
        return path
    rows: list[np.ndarray] = []
    for file in files:
        source = probe(file)
        begin = float(source.duration) * 0.2
        reader = Reader(source)
        cells = [_square(reader.read(_index(source, begin + i * _APART))) for i in range(FRAMES)]
        reader.close()
        rows.append(np.hstack(cells))
    made = cv2.imencode(".jpg", np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 93])[1]
    with complete(path) as partial:
        partial.write_bytes(made.tobytes())
    return path


def expand(given: str, root: Path) -> list[Path]:
    """Files with commas between. A folder is all the pictures in it, by name."""
    found: list[Path] = []
    for name in filter(None, (one.strip() for one in given.split(","))):
        path = (root / name).resolve()
        if path.is_dir():
            found += sorted(one for one in path.iterdir() if one.suffix.lower() in _STILLS)
        else:
            found.append(path)
    return found


def album(files: Sequence[Path], upright: bool = False) -> Path:
    """Every picture whole, small and evenly lit, in rows of `ACROSS`. Made once."""
    from cai.engine import cache

    wide, high = TILE[::-1] if upright else TILE
    made_by = cache.code_version("media", "looks")
    key = cache.key_of("album", [cache.identify(file) for file in files], wide, made_by)
    path = cache.entry("sheets", key, ".jpg")
    if cache.find(path):
        return path
    # Reading photographs leaves Python free to do other work, so threads are enough.
    with ThreadPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
        tiles = list(pool.map(lambda file: _tile(file, wide, high), files))
    rows = math.ceil(len(tiles) / ACROSS)
    whole = np.zeros((rows * high, ACROSS * wide, 3), np.uint8)
    for i, tile in enumerate(tiles):
        row, column = divmod(i, ACROSS)
        whole[row * high : (row + 1) * high, column * wide : (column + 1) * wide] = tile
    made = cv2.imencode(".jpg", whole, [cv2.IMWRITE_JPEG_QUALITY, 94])[1]
    with complete(path) as partial:
        partial.write_bytes(made.tobytes())
    return path


def _tile(file: Path, wide: int, high: int) -> np.ndarray:
    from cai.looks.colors import level
    from cai.looks.measure import NARROW, power

    image = cv2.imread(str(file), cv2.IMREAD_REDUCED_COLOR_4)
    if image is None or min(image.shape[1] / wide, image.shape[0] / high) < 1:
        image = cv2.imread(str(file), cv2.IMREAD_COLOR)
    if image is None:
        raise CaiError("E001", f"{file.name} is not a picture.", fix="take it out of the folder")
    grow = max(wide / image.shape[1], high / image.shape[0])
    size = max(wide, round(image.shape[1] * grow)), max(high, round(image.shape[0] * grow))
    image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    top, left = (size[1] - high) // 3, (size[0] - wide) // 2  # what matters is seldom at the foot
    colors = image[top : top + high, left : left + wide, ::-1].astype(np.float32) / 255
    light = colors @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    black, white = (float(value) for value in np.percentile(light, (1, 99.4)))
    white = max(white, black + NARROW)
    middle = float(np.clip((light - black) / (white - black), 0, 1).mean())
    done = level(colors, black, white, power(middle, 0.42), 1.0)
    return np.asarray(np.rint(np.clip(done, 0, 1) * 255).astype(np.uint8)[:, :, ::-1])


def _index(source: object, seconds: float) -> int:
    from fractions import Fraction

    from cai.plan import Source

    assert isinstance(source, Source)
    last = len(source.pts) - 1
    return min(last, source.frame_at(Fraction(seconds).limit_denominator(1000))) if last else 0


def _square(image: np.ndarray) -> np.ndarray:
    height, width = image.shape[:2]
    side = min(height, width)
    top, left = (height - side) // 2, (width - side) // 2
    part = image[top : top + side, left : left + side, :3]
    return np.asarray(cv2.resize(part, (CELL, CELL), interpolation=cv2.INTER_AREA))
