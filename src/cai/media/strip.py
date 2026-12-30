"""Many pictures joined into one long strip, for the generator that makes them rush past."""

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np

from cai.errors import CaiError
from cai.files import complete

if TYPE_CHECKING:
    from cai.scenes import Pic

LONGEST = 60_000  # pixels, a little less than a JPEG can be
GAP = 10
_LIGHT = 0.27  # how bright each is on average, so that none flashes as it passes


def strip(
    pics: Sequence["Pic"], root: Path, size: tuple[int, int], colors: Sequence[str], turned: bool
) -> Path:
    """A column of all `pics`, each filling `size`, in `colors` from dark to light. Made once.

    Without colours they keep their own. `turned` is for a strip that will run sideways.
    """
    from cai.engine import cache
    from cai.media.files import require

    files = [require((root / pic.path).resolve()) for pic in pics]
    wide, high = size
    along = wide if turned else high
    small = min(1.0, LONGEST / (len(pics) * (along + GAP)))
    wide, high = max(16, round(wide * small)), max(16, round(high * small))
    known = [(cache.identify(file), repr(pic)) for file, pic in zip(files, pics, strict=True)]
    key = cache.key_of(
        "strip", known, wide, high, list(colors), turned, cache.code_version("media")
    )
    path = cache.entry("sheets", key, ".jpg")
    if cache.find(path):
        return path
    cells = []
    for file, pic, tint in zip(files, pics, colors, strict=True):
        cell = _cell(_read(file, pic), pic, wide, high, tint)
        if turned:  # it is turned back as it is drawn
            cell = cv2.transpose(cell)
        cells.append(cv2.copyMakeBorder(cell, 0, GAP, 0, 0, cv2.BORDER_CONSTANT))
    made = cv2.imencode(".jpg", np.vstack(cells), [cv2.IMWRITE_JPEG_QUALITY, 92])[1]
    with complete(path) as partial:
        partial.write_bytes(made.tobytes())
    return path


def _read(file: Path, pic: "Pic") -> np.ndarray:
    from fractions import Fraction

    from cai.media.decode import Reader
    from cai.media.probe import probe

    image = cv2.imread(str(file), cv2.IMREAD_COLOR)
    if image is not None:
        return image
    source = probe(file)  # a clip, of which one frame is shown
    reader = Reader(source)
    try:
        index = source.frame_at(Fraction(pic.start).limit_denominator(1000))
        return reader.read(min(index, len(source.pts) - 1))[:, :, :3].copy()
    finally:
        reader.close()


def _cell(image: np.ndarray, pic: "Pic", wide: int, high: int, tint: str) -> np.ndarray:
    height, width = image.shape[:2]
    if pic.crop:
        x, y, w, h = pic.crop
        image = image[round(y * height) : round((y + h) * height)]
        image = image[:, round(x * width) : round((x + w) * width)]
    if not image.size:
        raise CaiError("E007", f"Nothing is left of {pic.path}.", fix="use a larger crop")
    height, width = image.shape[:2]
    grow = max(wide / width, high / height)
    size = max(wide, round(width * grow)), max(high, round(height * grow))
    image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    left = min(size[0] - wide, max(0, round(pic.focus[0] * size[0] - wide / 2)))
    top = min(size[1] - high, max(0, round(pic.focus[1] * size[1] - high / 2)))
    colors = image[top : top + high, left : left + wide].astype(np.float32)
    light = colors @ np.array([0.0722, 0.7152, 0.2126], np.float32)
    low, bright = (float(one) for one in np.percentile(light, (2, 99.3)))
    span = max(30.0, bright - low)
    share = np.clip((light - low) / span, 0, 1)
    middle = float(np.clip(share.mean(), 0.05, 0.95))
    power = float(np.clip(np.log(_LIGHT) / np.log(middle), 0.6, 2.6))
    if not tint:
        even = np.clip((colors - low) / span, 0, 1) ** power
        return np.asarray(np.rint(even * 255), np.uint8)
    names = tint.split()
    stops = np.array([[int(name[i : i + 2], 16) for i in (5, 3, 1)] for name in names], np.float32)
    steps = np.linspace(0, 1, 256)
    ramp = [np.interp(steps, np.linspace(0, 1, len(names)), stops[:, i]) for i in range(3)]
    index = np.rint(share**power * 255).astype(np.uint8)
    return np.asarray(np.rint(np.stack(ramp, 1)), np.uint8)[index]
