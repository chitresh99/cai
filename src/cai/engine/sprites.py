"""Draw text layers from sprites that are each rasterised once."""

import math
from collections import OrderedDict

import numpy as np

from cai.engine.composite import draw_sprite
from cai.engine.pool import FramePool
from cai.plan import Matrix, Sprite, TextLayer
from cai.text.raster import Raster, raster

_BUDGET = 64 * 1024**2  # bytes of sprites kept by each worker


class Sprites:
    def __init__(self) -> None:
        self._kept: OrderedDict[tuple[Sprite, float], Raster | None] = OrderedDict()
        self._bytes = 0

    def draw(
        self,
        canvas: np.ndarray,
        layer: TextLayer,
        frame: int,
        scale: tuple[float, float],
        pool: FramePool,
    ) -> None:
        _, stamps, pose = layer.look(frame)
        for stamp in stamps:
            opacity = stamp.opacity * pose.opacity
            if opacity <= 0:
                continue
            whole = [_onto(sample, stamp.matrix, scale) for sample in pose.samples]
            drawn = self._get(layer.sprites[stamp.sprite], _detail(whole[0]))
            if drawn:
                matrices = [_from_pixels(matrix, drawn) for matrix in whole]
                spread = pose.spread * max(scale)
                draw_sprite(canvas, drawn.image, matrices, spread, opacity, pool)

    def _get(self, sprite: Sprite, detail: float) -> Raster | None:
        key = sprite, detail
        if key in self._kept:
            self._kept.move_to_end(key)
            return self._kept[key]
        made = self._kept[key] = raster(sprite, detail)
        self._bytes += made.image.nbytes if made else 0
        while self._bytes > _BUDGET and len(self._kept) > 1:
            _, old = self._kept.popitem(last=False)
            self._bytes -= old.image.nbytes if old else 0
        return made


def _onto(outer: Matrix, inner: Matrix, scale: tuple[float, float]) -> np.ndarray:
    """From a sprite's units to canvas pixels."""
    a, b, c, d, e, f = outer
    p, q, r, s, t, u = inner
    x, y = scale
    return np.array(
        [
            [x * (a * p + b * s), x * (a * q + b * t), x * (a * r + b * u + c)],
            [y * (d * p + e * s), y * (d * q + e * t), y * (d * r + e * u + f)],
        ]
    )


def _detail(matrix: np.ndarray) -> float:
    """How finely to draw a sprite: exactly at rest, or the next of a few steps while it grows.

    A move is served by a handful of drawings, and none is stretched or shrunk by much.
    """
    size = float(np.sqrt((matrix[:, :2] ** 2).sum(axis=0)).max())
    if size <= 0:
        return 0.125
    step = math.ceil(2 * math.log2(size) - 1e-3) / 2
    return 2 ** min(3.0, max(-3.0, step))


def _from_pixels(matrix: np.ndarray, drawn: Raster) -> np.ndarray:
    """The same placement, for the sprite's image and OpenCV's pixel centres."""
    made = matrix.copy()
    made[:, :2] /= drawn.detail
    made[:, 2] += made[:, :2] @ (drawn.x + 0.5, drawn.y + 0.5) - 0.5
    return made
