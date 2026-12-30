"""How dark, how bright and how even a source is, for level()."""

import json
import math

import numpy as np

from cai.engine import cache
from cai.files import complete
from cai.media.decode import Reader
from cai.plan import Source

_LUMA = np.array([0.0722, 0.7152, 0.2126], np.float32)
_SIDE = 480  # pixels of the copy that is measured
NARROW = 0.25  # a flat picture is not stretched by more than its range allows


def measure(source: Source, frames: tuple[int, ...]) -> tuple[float, float, float]:
    """Black, white and the average between them, over a few frames of a source."""
    picks = sorted({frames[len(frames) * part // 4] for part in (0, 1, 2, 3)})
    key = cache.key_of("level", source.identity, picks, cache.code_version("looks", "media"))
    path = cache.entry("probe", key, ".json")
    if cache.find(path):
        black, white, middle = json.loads(path.read_text())
        return black, white, middle
    part = min(1.0, _SIDE / max(source.width, source.height))
    size = max(2, round(source.width * part)), max(2, round(source.height * part))
    reader = Reader(source, size=size)
    try:
        seen = [reader.read(i) for i in picks]
        light = np.concatenate([(one[:, :, :3] @ _LUMA)[one[:, :, 3] > 250] for one in seen])
    finally:
        reader.close()
    light = light / 255 if light.size else np.array([0.0, 1.0], np.float32)
    black, white = (float(value) for value in np.percentile(light, (1, 99.4)))
    white = max(white, black + NARROW)
    middle = float(np.clip((light - black) / (white - black), 0, 1).mean())
    with complete(path) as partial:
        partial.write_text(json.dumps([black, white, middle]))
    return black, white, middle


def power(middle: float, wanted: float) -> float:
    """The curve that brings an average to another, without crushing or washing out the rest."""
    made = math.log(wanted) / math.log(min(0.9, max(0.02, middle)))
    return min(1.9, max(0.85, made))
