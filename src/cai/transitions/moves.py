"""Transitions that move the camera from one clip to the other.

Each is given both pictures and `t`, which runs from just above 0 to just below 1.
"""

import math
from typing import Literal

import cv2
import numpy as np

from cai.ease import in_cubic, in_out_cubic, out_cubic
from cai.engine.context import Context
from cai.fx.tools import REFLECT, Image, affine, mix, smear, warp
from cai.registry import Positive, transition

Direction = Literal["left", "right", "up", "down"]
_WAYS = {"left": (-1, 0), "right": (1, 0), "up": (0, -1), "down": (0, 1)}


def _side_by_side(before: Image, after: Image, ctx: Context, direction: str, share: float) -> Image:
    """Both pictures in a row, with the camera `share` of the way from one to the other."""
    out = ctx.out()
    across, down = _WAYS[direction]
    length = ctx.size[0] if across else ctx.size[1]
    gone = round(share * length)
    if not across:
        out, before, after = (image.transpose(1, 0, 2) for image in (out, before, after))
    left = length - gone
    if across + down < 0:
        out[:, :left], out[:, left:] = before[:, gone:], after[:, :gone]
    else:
        out[:, gone:], out[:, :gone] = before[:, :left], after[:, left:]
    return out if across else out.transpose(1, 0, 2)


@transition("push")
def push(
    before: Image, after: Image, ctx: Context, t: float, direction: Direction = "left"
) -> Image:
    """The new clip pushes the old one out."""
    return _side_by_side(before, after, ctx, direction, in_out_cubic(t))


@transition("whip")
def whip(
    before: Image, after: Image, ctx: Context, t: float, direction: Direction = "left"
) -> Image:
    """A fast blurred pan that starts on one clip and stops on the other."""
    share = in_out_cubic(t)
    moved = _side_by_side(before, after, ctx, direction, share)
    across, down = _WAYS[direction]
    length = ctx.size[0] if across else ctx.size[1]
    step = 0.02
    speed = (in_out_cubic(min(1, t + step)) - in_out_cubic(max(0, t - step))) / 2 / step
    reach = min(0.45, 0.17 * speed) * length
    size = max(1, round(reach) if across else 1), max(1, round(reach) if down else 1)
    out = ctx.out()
    return np.asarray(cv2.blur(np.ascontiguousarray(moved), size, out, borderType=REFLECT))


@transition("slide")
def slide(
    before: Image, after: Image, ctx: Context, t: float, direction: Direction = "left"
) -> Image:
    """The new clip slides over the old one, which moves away more slowly."""
    out, across_down = ctx.out(), _WAYS[direction]
    share = out_cubic(t)
    width, height = ctx.size
    x, y = across_down
    shift = 0.3 * share
    dim = ctx.scratch()
    warp(before, affine(ctx, dx=x * shift * width, dy=y * shift * height), out, REFLECT)
    cv2.convertScaleAbs(out, dst=dim, alpha=1 - 0.5 * share)
    cv2.mixChannels([out], [dim], [3, 3])
    np.copyto(out, dim)
    in_x, in_y = round((1 - share) * width) * -x, round((1 - share) * height) * -y
    target = out[max(0, in_y) : height + min(0, in_y), max(0, in_x) : width + min(0, in_x)]
    target[:] = after[max(0, -in_y) : height - max(0, in_y), max(0, -in_x) : width - max(0, in_x)]
    return out


def _part(reach: float) -> int:
    return 2 if reach > 16 else 1


@transition("zoom_through")
def zoom_through(
    before: Image, after: Image, ctx: Context, t: float, amount: Positive = 1.6
) -> Image:
    """Rush into the old clip and arrive in the new one."""
    first = t < 0.5
    share = in_cubic(2 * t) if first else out_cubic(2 * t - 1)
    zoom = 1 + amount * share if first else 1 / (1 + 0.45 * (1 - share))
    picture = warp(before if first else after, affine(ctx, zoom=zoom), ctx.scratch(), REFLECT)
    blur = 0.35 * (share if first else 1 - share)
    reach = blur * math.hypot(*ctx.size) / 2
    part = _part(reach)
    return smear(picture, ctx, reach, lambda s: affine(ctx, zoom=(1 + blur) ** s, part=part))


@transition("spin")
def spin(before: Image, after: Image, ctx: Context, t: float, degrees: float = 180.0) -> Image:
    """Turn away from one clip and into the other."""
    first = t < 0.5
    share = in_cubic(2 * t) if first else 1 - out_cubic(2 * t - 1)
    angle = degrees / 2 * share * (1 if first else -1)
    zoom = 1 + 0.35 * share
    picture = ctx.scratch()
    warp(before if first else after, affine(ctx, zoom=zoom, angle=angle), picture, REFLECT)
    blur = abs(degrees) / 5 * share
    reach = math.radians(blur) * math.hypot(*ctx.size) / 2
    part = _part(reach)
    return smear(picture, ctx, reach, lambda s: affine(ctx, angle=s * blur, part=part))


@transition("stretch")
def stretch(
    before: Image, after: Image, ctx: Context, t: float, direction: Direction = "left"
) -> Image:
    """The old clip is pulled thin, and the new one springs back into shape."""
    first = t < 0.5
    share = in_cubic(2 * t) if first else 1 - out_cubic(2 * t - 1)
    x, y = _WAYS[direction]
    pull = 1 + 7 * share
    matrix = affine(ctx)
    width, height = ctx.size
    # The side the picture is pulled towards is where it is held.
    held_x = (width - 1 if x * (1 if first else -1) > 0 else 0) if x else 0
    held_y = (height - 1 if y * (1 if first else -1) > 0 else 0) if y else 0
    if x:
        matrix[0, 0], matrix[0, 2] = pull, held_x * (1 - pull)
    else:
        matrix[1, 1], matrix[1, 2] = pull, held_y * (1 - pull)
    picture = warp(before if first else after, matrix, ctx.scratch(), REFLECT)
    near = max(0.0, 1 - abs(t - 0.5) * 6)  # the two are mixed where both are only streaks
    if near <= 0:
        return picture
    other = ctx.scratch()
    turned = affine(ctx)
    turned[0 if x else 1, 0 if x else 1] = 8.0
    end = (width - 1) if x else (height - 1)
    ahead = (x or y) * (-1 if first else 1) > 0
    turned[0 if x else 1, 2] = (end if ahead else 0) * -7.0
    warp(after if first else before, turned, other, REFLECT)
    return mix(picture, other, 0.5 * near, ctx.out())
