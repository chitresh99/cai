"""Combine everything that moves a layer into one matrix per frame."""

import math
from dataclasses import replace
from fractions import Fraction

from cai.ease import Curve
from cai.errors import CaiError
from cai.layer import ANCHORS, Layer
from cai.moves import Drift, Move, Offset, Shake, Spin
from cai.plan import Matrix, Pose, Window
from cai.timing import to_frame

_LONGEST_STEP = 12  # pixels between blur samples before they show as separate copies
_MOST_SAMPLES = 32
_EPSILON = 1e-6

# A linear map and an offset, relative to the centre of the frame: a, b, d, e, x, y.
_Affine = tuple[float, float, float, float, float, float]


def poses(
    clip: Layer,
    shape: tuple[int, int, Fraction],
    size: tuple[int, int],
    fps: Fraction,
    seed: int,
    lead: int = 0,
    tail: int = 0,
) -> tuple[tuple[Pose, ...], tuple[bool, ...]]:
    """A pose for each frame, and whether the layer then fills the frame.

    `shape` is the width, height and pixel aspect of what is placed. Both results are empty for
    a clip that only fits the frame. `lead` and `tail` add frames before and after the layer.
    """
    first, end = to_frame(clip.at, fps), to_frame(clip.until, fps)
    count = end - first
    still = not (clip.moves or clip.whips or clip.shift != (0, 0) or clip.anchor != "center")
    if clip.opening and clip.fit_mode == "blur_fill":
        raise CaiError(
            "E007",
            f'"{clip.name}" cannot have a window with fit("blur_fill").',
            fix='use fit("cover") or fit("contain")',
            location=clip.location,
        )
    still = still and not (clip.opening or clip.pinned or clip.interest)
    if still and clip.fit_mode != "none" and not clip.curves.keys() - {"speed"}:
        return (), ()
    frames = range(-lead, count + tail)
    return _Poser(clip, shape, size, fps, seed, frames).all(frames)


class _Poser:
    def __init__(
        self,
        clip: Layer,
        shape: tuple[int, int, Fraction],
        size: tuple[int, int],
        fps: Fraction,
        seed: int,
        frames: range,
    ) -> None:
        self.clip = clip
        self.fps = float(fps)
        self.frame = size
        largest: tuple[float, float] = size
        if clip.opening:  # fitted to the window at its largest, so that opening it only reveals
            boxes = [self._box(i / self.fps) for i in frames]
            largest = max(1, *(box[2] for box in boxes)), max(1, *(box[3] for box in boxes))
        self.width, self.height = largest
        wide, high, aspect = shape[0], shape[1], float(shape[2])
        ratios = self.width / (wide * aspect), self.height / high
        if clip.fit_mode == "none":
            ratios = 1.0, 1.0
        elif clip.fit_mode != "stretch":
            ratios = (max(ratios) if clip.fit_mode == "cover" else min(ratios),) * 2
        self.fit_x, self.fit_y = ratios[0] * aspect, ratios[1]
        self.half_x, self.half_y = wide * self.fit_x / 2, high * self.fit_y / 2
        self.middle = wide / 2, high / 2

        def begins(at: float) -> float:
            """Seconds from the layer's first frame to the frame `at` falls on."""
            return float((to_frame(at, fps) - to_frame(clip.at, fps)) / fps)

        def seeded(move: Move) -> Move:
            if isinstance(move, (Shake, Drift)):
                return replace(move, seed=f"{seed}/{move.seed}")
            return move

        self.moves = [(begins(move.at), seeded(move)) for move in clip.moves]
        self.whips = [(begins(whip.at), whip) for whip in clip.whips]

    def _curve(self, name: str, time: float, default: float) -> float:
        found: Curve | None = self.clip.curves.get(name)
        return found.at(time) if found else default

    def _box(self, time: float) -> tuple[float, float, float, float]:
        """Left, top, width and height of the window with its slanted sides, in pixels."""
        opening = self.clip.opening
        assert opening
        lean = abs(opening.slant.at(time))
        x, w = opening.x.at(time) * self.frame[0], opening.w.at(time) * self.frame[0]
        y, h = opening.y.at(time) * self.frame[1], opening.h.at(time) * self.frame[1]
        return x - lean, y, w + 2 * lean, h

    def _middle(self, time: float) -> tuple[float, float]:
        """The point of the frame that everything is measured from."""
        if not self.clip.opening:
            return self.width / 2, self.height / 2
        x, y, w, h = self._box(time)
        return x + w / 2, y + h / 2

    def _window(self, time: float, full: bool) -> Window | None:
        opening = self.clip.opening
        if not opening:
            return None
        x, y, w, h = self._box(time)
        lean = opening.slant.at(time)
        if not lean and max(x, y) <= 0.01 and x + w > self.frame[0] - 0.01:
            if y + h > self.frame[1] - 0.01:
                return None  # as large as the frame
        left, right, wide = max(lean, 0) * 2, max(-lean, 0) * 2, 2 * abs(lean)
        top = (x + left, y), (x + w - wide + left, y)
        bottom = (x + w - wide + right, y + h), (x + right, y + h)
        return Window((*top, *bottom), full)

    def _pinned(self, time: float) -> tuple[float, float, float]:
        """The placement that puts a point of the source on a point of the frame."""
        pin = self.clip.pinned
        assert pin
        x, y = self._pivot()
        wide, high = 2 * self.half_x, 2 * self.half_y
        scale = pin.radius / (pin.r * wide)
        if pin.reach:
            across = (self.width / 2 + x) / pin.x, (self.width / 2 - x) / (1 - pin.x)
            down = (self.height / 2 + y) / pin.y, (self.height / 2 - y) / (1 - pin.y)
            scale = max(scale, max(across) / wide, max(down) / high)
        scale *= self._curve("scale", time, 1.0)
        return x - (pin.x - 0.5) * wide * scale, y - (pin.y - 0.5) * high * scale, scale

    def _pivot(self) -> tuple[float, float]:
        """What camera moves turn and zoom about, from the middle."""
        pin = self.clip.pinned
        return ((pin.to[0] - 0.5) * self.width, (pin.to[1] - 0.5) * self.height) if pin else (0, 0)

    def _placement(self, time: float) -> tuple[float, float, float]:
        """Centre of the layer relative to the centre of the frame, and its scale."""
        if self.clip.pinned:
            x, y, scale = self._pinned(time)
            x += self.clip.shift[0] + self._curve("x", time, 0.0)
            y += self.clip.shift[1] + self._curve("y", time, 0.0)
            return x, y, scale
        scale = self._curve("scale", time, 1.0)
        across, down = ANCHORS[self.clip.anchor]
        x = across * (self.width / 2 - self.half_x * scale)
        y = down * (self.height / 2 - self.half_y * scale)
        if self.clip.interest and self.clip.anchor == "center":
            # Bring the point to the middle, as far as the picture reaches.
            for_x, for_y = self.half_x * scale, self.half_y * scale
            spare_x = max(0.0, for_x - self.width / 2)
            spare_y = max(0.0, for_y - self.height / 2)
            x = min(spare_x, max(-spare_x, (1 - 2 * self.clip.interest[0]) * for_x))
            y = min(spare_y, max(-spare_y, (1 - 2 * self.clip.interest[1]) * for_y))
        x += self.clip.shift[0] + self._curve("x", time, 0.0)
        y += self.clip.shift[1] + self._curve("y", time, 0.0)
        if self.clip.opening and self.clip.fit_mode == "cover" and self.clip.edges == "cover":
            # A picture that drifts inside its window stops where its edge would show.
            spare_x = max(0.0, self.half_x * scale - self.width / 2)
            spare_y = max(0.0, self.half_y * scale - self.height / 2)
            x, y = min(spare_x, max(-spare_x, x)), min(spare_y, max(-spare_y, y))
        return x, y, scale

    def _fills(self, time: float) -> bool:
        """Whether the clip fills the frame where it was placed, before turns and camera moves."""
        x, y, scale = self._placement(time)
        wide = self.half_x * scale - abs(x) >= self.width / 2 - 0.01
        return wide and self.half_y * scale - abs(y) >= self.height / 2 - 0.01

    def _affine(self, time: float, about_frame: bool) -> _Affine:
        x, y, scale = self._placement(time)
        camera_x, camera_y, zoom, turn = 0.0, 0.0, 1.0, 0.0
        for start, move in self.moves:
            offset: Offset = move.offset(time - start)
            camera_x += offset.x
            camera_y += offset.y
            zoom *= offset.zoom
            turn += offset.angle
        if about_frame:  # the camera moves, so the frame's centre is the pivot
            cos, sin = math.cos(math.radians(turn)), math.sin(math.radians(turn))
            to_x, to_y = self._pivot()
            x, y = x - to_x, y - to_y
            x, y = zoom * (cos * x - sin * y) + to_x, zoom * (sin * x + cos * y) + to_y
        angle = math.radians(turn + self._curve("angle", time, 0.0))
        cos, sin = scale * zoom * math.cos(angle), scale * zoom * math.sin(angle)
        return cos, -sin, sin, cos, x + camera_x, y + camera_y

    def _shortfall(self, affine: _Affine) -> float:
        """How much bigger the layer must be, about the frame's centre, to fill the frame."""
        a, b, d, e, x, y = affine
        size = a * e - b * d
        if size <= 0:
            return math.inf
        needed = 0.0
        for row, half in (((e, -b), self.half_x), ((-d, a), self.half_y)):
            reach = (abs(row[0]) * self.width + abs(row[1]) * self.height) / 2 / size
            room = half - abs(row[0] * x + row[1] * y) / size
            needed = max(needed, reach / room if room > 0 else math.inf)
        return needed

    def _matrix(
        self, affine: _Affine, grow: float, whip: tuple[float, float], time: float
    ) -> Matrix:
        a, b, d, e, x, y = (value * grow for value in affine)
        a, b, d, e = a * self.fit_x, b * self.fit_y, d * self.fit_x, e * self.fit_y
        middle = self._middle(time)
        x += middle[0] + self.width * whip[0]
        y += middle[1] + self.height * whip[1]
        across, down = self.middle
        return a, b, x - a * across - b * down, d, e, y - d * across - e * down

    def _whip(self, time: float, about_frame: bool, grow: float) -> tuple[float, float]:
        """Whips in frame sizes, or in sizes of the clip when its mirror image has to line up."""
        x = y = 0.0
        for start, whip in self.whips:
            across, down = whip.travel(time - start)
            x, y = x + across, y + down
        if about_frame:
            scale = self._curve("scale", time, 1.0) * grow
            x *= 2 * self.half_x * scale / self.width
            y *= 2 * self.half_y * scale / self.height
        return x, y

    def _shift(self, one: Matrix, other: Matrix) -> float:
        """The furthest any corner of the clip moves, in pixels."""
        a, b, c, d, e, f = (p - q for p, q in zip(one, other, strict=True))
        corners = [(x, y) for x in (0, 2 * self.middle[0]) for y in (0, 2 * self.middle[1])]
        return max(math.hypot(a * x + b * y + c, d * x + e * y + f) for x, y in corners)

    def all(self, frames: range) -> tuple[tuple[Pose, ...], tuple[bool, ...]]:
        times = [i / self.fps for i in frames]
        # A clip placed so that its edge shows is a picture in the frame. Leave its edges alone.
        fills = self.clip.fit_mode != "none" and all(self._fills(time) for time in times)
        cover = fills and self.clip.edges == "cover"
        mirror = fills and (self.clip.edges == "mirror" or bool(self.whips))
        about = fills or self.clip.pinned is not None
        affines = [self._affine(time, about) for time in times]
        grow = [1.0] * len(times)
        if cover:
            needs = [
                max(
                    self._shortfall(affine),
                    self._shortfall(self._affine(time + 0.5 / self.fps, about)),
                )
                for affine, time in zip(affines, times, strict=True)
            ]
            grow = self._smooth(needs)

        found: list[Pose] = []
        covers: list[bool] = []
        for i, time in enumerate(times):

            def at(moment: float, i: int = i) -> Matrix:
                affine = self._affine(moment, about)
                return self._matrix(affine, grow[i], self._whip(moment, fills, grow[i]), moment)

            whip = self._whip(time, fills, grow[i])
            samples = (self._matrix(affines[i], grow[i], whip, time),)
            spread = 0.0
            blur = self._blur(time)
            if blur and self._shift(samples[0], at(time + 1 / self.fps)) > 2:
                open_for = blur[1] / 360 / self.fps
                spread = self._shift(samples[0], at(time + open_for))
                number = max(blur[0], min(_MOST_SAMPLES, math.ceil(spread / _LONGEST_STEP)))
                samples = tuple(at(time + open_for * j / (number - 1)) for j in range(number))
            opacity = min(1.0, max(0.0, self._curve("opacity", time, 1.0)))
            filled = cover or mirror or self._shortfall(affines[i]) <= 1 + _EPSILON
            window = self._window(time, filled)
            found.append(Pose(samples, spread, opacity, mirror, window))
            covers.append(filled and opacity == 1 and window is None)
        return tuple(found), tuple(covers)

    def _blur(self, time: float) -> tuple[int, float] | None:
        if self.clip.blur:
            return self.clip.blur if self.clip.blur[0] else None
        quick = [(start, move.duration) for start, move in self.whips]
        quick += [(start, move.duration) for start, move in self.moves if isinstance(move, Spin)]
        return (8, 180.0) if any(0 <= time - s < length for s, length in quick) else None

    def _smooth(self, needs: list[float]) -> list[float]:
        """Ease in and out of the extra size, never going below what a frame needs."""
        worst = max(needs)
        if worst <= 1 + _EPSILON:
            return [1.0] * len(needs)
        if worst > 4:
            raise CaiError(
                "E007",
                f'Layer "{self.clip.name}" moves so far that it cannot cover the frame.',
                fix='use a smaller amount, or fit("cover", edges="mirror")',
                location=self.clip.location,
            )
        reach = max(1, round(self.fps * 0.15))
        padded = [max(1.0, *needs[max(0, i - reach) : i + reach + 1]) for i in range(len(needs))]
        windows = [padded[max(0, i - reach) : i + reach + 1] for i in range(len(needs))]
        return [sum(window) / len(window) for window in windows]
