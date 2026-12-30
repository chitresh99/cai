"""Give drawing code a canvas over frame memory, in the pixels of the project."""

from collections.abc import Callable
from dataclasses import replace
from typing import Any

import numpy as np
import skia

from cai.engine.context import Context
from cai.plan import Pose


class Frame:
    """The moment being drawn. Its size, like the canvas, is that of the project."""

    def __init__(self, ctx: Context, size: tuple[int, int], pixels: np.ndarray) -> None:
        self.ctx = ctx  # what an effect is given, for work on the pixels themselves
        self.size = size
        self.fps = ctx.fps
        self.pixels = pixels  # the canvas's memory: premultiplied BGRA, half size in a draft

    @property
    def index(self) -> int:
        """Frames since the layer began."""
        return self.ctx.index

    @property
    def time(self) -> float:
        """Seconds since the layer began."""
        return self.ctx.time

    @property
    def progress(self) -> float:
        """0 to 1 over the layer."""
        return self.ctx.progress

    @property
    def rng(self) -> np.random.Generator:
        """The same numbers whenever this frame is drawn."""
        return self.ctx.rng

    def fixed(self, label: object) -> np.random.Generator:
        """Numbers that stay the same for the whole layer."""
        return self.ctx.fixed(label)


def on_canvas(function: Callable[..., Any], size: tuple[int, int]) -> Callable[..., np.ndarray]:
    """A function(canvas, frame, ...) as something that is run like an effect."""

    def run(pixels: np.ndarray, ctx: Context, **values: Any) -> np.ndarray:
        canvas = skia.Canvas(
            pixels, colorType=skia.kBGRA_8888_ColorType, alphaType=skia.kPremul_AlphaType
        )
        canvas.scale(pixels.shape[1] / size[0], pixels.shape[0] / size[1])
        function(canvas, Frame(ctx, size, pixels), **values)
        return pixels

    return run


def resized(pose: Pose, scale: tuple[float, float]) -> Pose:
    """A pose for a picture drawn at the size of the output instead of the project's."""
    if scale == (1, 1):
        return pose
    x, y = 1 / scale[0], 1 / scale[1]
    samples = tuple((a * x, b * y, c, d * x, e * y, f) for a, b, c, d, e, f in pose.samples)
    return replace(pose, samples=samples)
