"""Boxes that follow what is in a clip, through everything the clip does."""

import json
from collections.abc import Sequence
from fractions import Fraction
from functools import lru_cache
from typing import Literal

import skia

from cai.checks import invalid, length, number
from cai.drawing import DrawClip
from cai.engine.drawing import Frame
from cai.errors import CaiError
from cai.generate.tools import colors, ink, write
from cai.layer import VideoClip
from cai.media.track import Find, tracks
from cai.plan import Layer, Matrix, Source, VideoLayer
from cai.registry import FontName, Positive, drawing

Placed = tuple[int, float, float, float, float]  # which thing, then left, top, width and height


def boxes(
    canvas: skia.Canvas,
    frame: Frame,
    found: str = "[]",
    label: str = "",
    shape: Literal["box", "corners", "circle"] = "box",
    color: str = "#FFFFFF",
    thick: Positive = 3,
    size: Positive = 26,
    font: FontName = "Inter",
) -> None:
    """Drawn by p.boxes(), which finds out where they belong."""
    moments = _read(found)
    paint, letters = ink(colors(color)[0], thick), ink(colors(color)[0])
    placed = moments[frame.index] if frame.index < len(moments) else []
    ranked = sorted(one[1] for one in placed)
    for which, x, y, w, h in placed:
        age = frame.time - (which * 0.37 % 1) * 0.2  # they do not all arrive at once
        if age < 0:
            continue
        grow = 1 + 0.5 * max(0.0, 1 - age / 0.12)
        wide, high = w * grow, h * grow
        left, top = x + (w - wide) / 2, y + (h - high) / 2
        box = skia.Rect.MakeXYWH(left, top, wide, high)
        if shape == "circle":
            reach = max(wide, high) / 2
            canvas.drawCircle(box.centerX(), box.centerY(), reach, paint)
            top = box.centerY() - reach
        elif shape == "box":
            canvas.drawRect(box, paint)
        else:
            arm = min(wide, high) * 0.25
            for a, sx in ((left, 1), (left + wide, -1)):
                for b, sy in ((top, 1), (top + high, -1)):
                    canvas.drawLine(a, b, a + sx * arm, b, paint)
                    canvas.drawLine(a, b, a, b + sy * arm, paint)
        if label and w > size:
            words = label.replace("#", str(ranked.index(x) + 1))
            above = top - size
            down = above if above > size else top + high + size
            write(canvas, words, left + wide / 2, down, size, font, letters)


@lru_cache(8)
def _read(found: str) -> list[list[Placed]]:
    return json.loads(found)


class BoxClip(DrawClip):
    """Boxes on a clip. Where they are is worked out when the clip is known in full."""

    def __init__(
        self,
        clip: VideoClip,
        find: Find,
        most: int,
        small: bool,
        when: tuple[float | None, float | None],
        z: float,
        name: str,
        given: dict[str, object],
    ) -> None:
        if not isinstance(clip, VideoClip):
            raise invalid("boxes() takes a clip.", "pass what p.video() or p.image() returned")
        if isinstance(find, str):
            if find != "faces":
                raise invalid(f"boxes() cannot find {find!r}.", 'use "faces", or (x, y, w, h)')
        elif not isinstance(find, tuple) or len(find) != 4:
            raise invalid(
                f"{find!r} is not a box.", "use shares of the source: (0.4, 0.2, 0.1, 0.1)"
            )
        else:
            x, y = number("x", find[0], low=0), number("y", find[1], low=0)
            find = x, y, length("w", find[2]), length("h", find[3])
        if not isinstance(most, int) or most < 1:
            raise invalid(f"most is {most!r}.", "use a whole number from 1")
        at = clip.at if when[0] is None else when[0]
        until = clip.until if when[1] is None else when[1]
        if at < clip.at or until > clip.until:
            raise invalid("The boxes reach past their clip.", "leave out at and until")
        super().__init__(drawing(boxes), at, until, z, name, given)
        self.clip, self.find, self.most, self.small = clip, find, most, small

    def follow(
        self, layers: Sequence[Layer], sources: Sequence[Source], size: tuple[int, int], first: int
    ) -> None:
        """Find what is asked for, and write down where it is on every frame."""
        layer = next((one for one in layers if one.name == self.clip.name), None)
        if not isinstance(layer, VideoLayer):
            raise CaiError(
                "E007",
                f'"{self.name}" cannot be drawn before "{self.clip.name}".',
                fix="add the boxes after the clip, with a z that is not lower",
                location=self.location,
            )
        source = sources[layer.source]
        begin = first - layer.start
        frames = layer.frames[begin:]
        found = tracks(source, min(frames), max(frames), self.find, self.small, frames[0])
        found.sort(key=lambda one: -max(box[2] for box in one.values()))
        columns, rows = layer.shape(source)
        part = layer.part or (0.0, 0.0, 1.0, 1.0)
        shift = part[0] * source.width, part[1] * source.height
        moments: list[list[Placed]] = []
        for i, index in enumerate(frames, begin):
            matrix = (
                layer.poses[i].samples[0]
                if layer.poses
                else _fitted(layer.fit, columns, rows, source.pixel_aspect, size)
            )
            shown = [
                (which, *_through(matrix, box[0] - shift[0], box[1] - shift[1], box[2], box[3]))
                for which, one in enumerate(found)
                if (box := one.get(index))
            ]
            inside = [
                one for one in shown if -one[3] < one[1] < size[0] and -one[4] < one[2] < size[1]
            ]
            moments.append(inside[: self.most])
        self.call.values["found"] = json.dumps(moments, separators=(",", ":"))


def _through(
    matrix: Matrix, x: float, y: float, w: float, h: float
) -> tuple[float, float, float, float]:
    """The upright box around a box that has been placed, turned and scaled."""
    a, b, c, d, e, f = matrix
    corners = [(x + i * w, y + j * h) for i in (0, 1) for j in (0, 1)]
    across = [a * p + b * q + c for p, q in corners]
    down = [d * p + e * q + f for p, q in corners]
    left, top = min(across), min(down)
    return tuple(round(v, 1) for v in (left, top, max(across) - left, max(down) - top))  # type: ignore[return-value]


def _fitted(fit: str, wide: int, high: int, aspect: Fraction, size: tuple[int, int]) -> Matrix:
    across, down = size[0] / (wide * float(aspect)), size[1] / high
    if fit != "stretch":
        across = down = max(across, down) if fit == "cover" else min(across, down)
    across *= float(aspect)
    return across, 0.0, (size[0] - wide * across) / 2, 0.0, down, (size[1] - high * down) / 2
