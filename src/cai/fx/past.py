"""Effects that show earlier frames. Each says how many it can need."""

import cv2
import numpy as np

from cai.engine.context import Context
from cai.fx.tools import Image
from cai.registry import Positive, Unit, effect

_MOST = 8


@effect("echo", history=_MOST, opaque=True)
def echo(
    frame: Image, ctx: Context, delay: Positive = 2.0, copies: Positive = 3.0, fade: Unit = 0.55
) -> Image:
    """Ghosts of earlier frames, `delay` frames apart and at most 8 frames back."""
    out = ctx.out()
    total = 1.0
    np.copyto(out, frame)
    for copy in range(1, max(0, round(copies)) + 1):
        age = round(copy * max(1.0, delay))
        if age > _MOST:
            break
        weight = fade**copy
        total += weight
        cv2.addWeighted(out, 1 - weight / total, ctx.past(age), weight / total, 0, dst=out)
    return out


@effect("trails", history=_MOST, opaque=True)
def trails(frame: Image, ctx: Context, fade: Unit = 0.75) -> Image:
    """Bright things leave streaks of light."""
    out, dim = ctx.out(), ctx.scratch()
    np.copyto(out, frame)
    for age in range(1, _MOST + 1):
        cv2.convertScaleAbs(ctx.past(age), dst=dim, alpha=fade**age)
        cv2.max(out, dim, dst=out)
    return out


@effect("frame_hold", history=_MOST, opaque=True)
def frame_hold(frame: Image, ctx: Context, frames: Positive = 3.0) -> Image:
    """Each frame shown for several, as in stop motion. At most 9."""
    age = ctx.index % min(_MOST + 1, max(1, round(frames)))
    return ctx.past(age) if age else frame


@effect("slit_scan", history=_MOST, opaque=True)
def slit_scan(frame: Image, ctx: Context, delay: Unit = 1.0) -> Image:
    """The bottom of the picture is later than the top, so movement bends."""
    out, height = ctx.out(), ctx.size[1]
    np.copyto(out, frame)
    # Neighbouring moments are mixed in thin strips, or the joins would show as steps.
    strips = min(height, _MOST * 24)
    for strip in range(strips):
        first, last = strip * height // strips, (strip + 1) * height // strips
        back = delay * _MOST * (1 - strip / max(1, strips - 1))
        age = min(_MOST - 1, int(back))
        rows = slice(first, last)
        one, other = ctx.past(age)[rows], ctx.past(age + 1)[rows]
        cv2.addWeighted(one, 1 - (back - age), other, back - age, 0, dst=out[rows])
    return out
