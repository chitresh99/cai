"""The Plan: everything rendering needs, and the only thing it is given."""

from bisect import bisect_right
from dataclasses import dataclass
from fractions import Fraction
from functools import cached_property


@dataclass(frozen=True, slots=True)
class Source:
    """A media file, with the exact timestamp of every frame in it."""

    path: str
    identity: str  # changes when the file does
    width: int  # upright, after rotation
    height: int
    rotation: int  # degrees counter-clockwise needed to make it upright
    pixel_aspect: Fraction  # upright, width over height
    opaque: bool
    time_base: Fraction
    pts: tuple[int, ...]  # sorted, in time_base units
    keyframes: tuple[int, ...]  # sorted, in time_base units
    end: int  # when the last frame stops showing

    @property
    def duration(self) -> Fraction:
        """Seconds from the first frame to the end of the last."""
        return (self.end - self.pts[0]) * self.time_base

    @property
    def tolerance(self) -> Fraction:
        """Containers round timestamps to their time base. This absorbs that rounding."""
        return min(self.time_base / 2, Fraction(1, 1000))

    def frame_at(self, seconds: Fraction) -> int:
        """Index of the frame on screen at a time measured from the first frame."""
        target = self.pts[0] + (seconds + self.tolerance) / self.time_base
        return max(0, bisect_right(self.pts, target) - 1)


# Maps source pixels to output pixels: x' = a*x + b*y + c, y' = d*x + e*y + f.
Matrix = tuple[float, float, float, float, float, float]


@dataclass(frozen=True, slots=True)
class Window:
    """The part of the frame a layer is seen through."""

    corners: tuple[tuple[float, float], ...]  # four of them, in pixels of the project
    full: bool  # whether the picture reaches every edge of it

    @property
    def upright(self) -> bool:
        (a, b), (c, d), (e, f), (g, h) = self.corners
        return a == g and c == e and b == d and f == h


@dataclass(frozen=True, slots=True)
class Pose:
    """Where a moving layer is on one frame."""

    samples: tuple[Matrix, ...]  # more than one when there is motion blur
    spread: float  # pixels moved between the first and last sample
    opacity: float
    mirror: bool  # fill beyond the edge with a reflection
    window: Window | None = None  # None for the whole frame


Settings = tuple[tuple[str, str | bool | float | tuple[float, ...]], ...]


# Changes of colour, each with its parameters.
Steps = tuple[tuple[str, tuple[tuple[str, float], ...]], ...]


@dataclass(frozen=True, slots=True)
class Fx:
    """An effect, a colour change or a transition, with its parameters worked out."""

    kind: str  # effect, color, transition, generator or drawing
    name: str
    module: str  # where a worker finds it
    file: str
    identity: str  # changes when its code does
    location: str | None  # in the edit, for errors
    history: int
    opaque: bool
    first: int  # its own time runs from here
    end: int
    start: int  # it is drawn from here, which is earlier than `first` during a transition
    stop: int
    seed: str
    settings: Settings  # a tuple of numbers has one for each frame from start to stop

    def active(self, frame: int) -> bool:
        return self.start <= frame < self.stop

    def at(self, frame: int) -> dict[str, str | bool | float]:
        i = frame - self.start
        return {
            name: value[i] if isinstance(value, tuple) else value for name, value in self.settings
        }

    def key(self, frame: int) -> tuple[object, ...]:
        """Everything that decides what it does on a frame."""
        moment = frame - self.first, self.end - self.first
        return self.kind, self.name, self.identity, self.seed, moment, tuple(self.at(frame).items())


def cropped(
    part: tuple[float, float, float, float] | None, width: int, height: int
) -> tuple[slice, slice]:
    """The rows and columns of a picture that a crop keeps."""
    x, y, w, h = part or (0, 0, 1, 1)
    left, top = min(width - 1, round(x * width)), min(height - 1, round(y * height))
    right, bottom = round((x + w) * width), round((y + h) * height)
    return slice(top, max(top + 1, bottom)), slice(left, max(left + 1, right))


def _hides(layer: "Layer", frame: int) -> bool:
    if layer.blend != "normal" or not layer.fills(frame):
        return False
    return all(fx.opaque for fx in layer.fx if fx.active(frame))


@dataclass(frozen=True, slots=True)
class VideoLayer:
    name: str
    source: int  # index into Plan.sources
    first: int  # first output frame
    end: int  # one past the last output frame
    start: int  # the output frame that `frames`, `poses` and `covers` begin at
    frames: tuple[int, ...]  # source frame index for each output frame
    fit: str
    poses: tuple[Pose, ...]  # one for each output frame, or empty when nothing moves
    covers: tuple[bool, ...]  # for each output frame, whether it is solid and fills the frame
    fx: tuple[Fx, ...] = ()
    blend: str = "normal"
    cutout: str = ""  # which model finds the subject, when only that is kept
    part: tuple[float, float, float, float] | None = None  # of the source: left, top, width, height
    again: bool = False  # the subject of a clip, drawn a second time over what is behind it
    cuts: bool = True  # whether its start and end count as cuts
    mask: "TextLayer | DrawLayer | None" = None  # it is seen only where this is
    flip: bool = False  # or only where this is not
    colors: Steps = ()  # of a still picture, which is coloured once and not on every frame

    def shape(self, source: Source) -> tuple[int, int]:
        """Width and height of the part that is used, in pixels of the source."""
        rows, columns = cropped(self.part, source.width, source.height)
        return columns.stop - columns.start, rows.stop - rows.start

    def look(self, frame: int) -> tuple[int, str, Pose | None, bool, str, object, Steps]:
        """Everything that decides how the layer appears on an output frame, before effects."""
        i = frame - self.start
        pose = self.poses[i] if self.poses else None
        return self.frames[i], self.fit, pose, self.covers[i], self.cutout, self.part, self.colors

    def fills(self, frame: int) -> bool:
        return self.covers[frame - self.start]

    def hides(self, frame: int) -> bool:
        """Whether nothing beneath can be seen."""
        return _hides(self, frame)

    def gone(self, frame: int) -> bool:
        return bool(self.poses) and self.poses[frame - self.start].opacity == 0


@dataclass(frozen=True, slots=True)
class Font:
    """One face at one place on its axes."""

    family: str
    path: str  # empty for an installed family, which is found by name and weight
    weight: int
    axes: tuple[tuple[str, float], ...]
    identity: str


@dataclass(frozen=True, slots=True)
class Sprite:
    """A piece of text, or a box, drawn once and then moved about."""

    font: Font | None  # None for a box
    text: str
    size: float
    tracking: float  # pixels
    color: tuple[int, int, int, int]  # BGRA, not premultiplied
    paint: str  # fill, stroke, or both
    line: float = 0  # width of the stroke
    blur: float = 0  # sigma
    shift: float = 0  # part of a pixel, drawn into the sprite so that it can sit on whole ones
    box: tuple[float, float, float] = (0, 0, 0)  # width, height, corner radius


@dataclass(frozen=True, slots=True)
class Stamp:
    """A sprite on one frame. Its origin is the start of the baseline, or a box's corner."""

    sprite: int  # index into TextLayer.sprites
    matrix: Matrix  # to pixels of the text block
    opacity: float


@dataclass(frozen=True, slots=True)
class TextLayer:
    name: str
    first: int
    end: int
    identity: str  # a hash of the sprites
    sprites: tuple[Sprite, ...]
    stamps: tuple[tuple[Stamp, ...], ...]  # for each output frame, in drawing order
    poses: tuple[Pose, ...]  # for each output frame, from the text block to the output
    fx: tuple[Fx, ...] = ()
    blend: str = "normal"

    def look(self, frame: int) -> tuple[str, tuple[Stamp, ...], Pose]:
        i = frame - self.first
        return self.identity, self.stamps[i], self.poses[i]

    def fills(self, frame: int) -> bool:
        return False

    def hides(self, frame: int) -> bool:
        return False

    def gone(self, frame: int) -> bool:
        return self.poses[frame - self.first].opacity == 0


@dataclass(frozen=True, slots=True)
class DrawLayer:
    """A picture made by code, the size of the frame, and then moved about."""

    name: str
    first: int
    end: int
    painter: Fx
    poses: tuple[Pose, ...]  # one for each output frame, or empty when nothing moves
    covers: tuple[bool, ...]
    fx: tuple[Fx, ...] = ()
    blend: str = "normal"
    mask: "TextLayer | DrawLayer | None" = None
    flip: bool = False

    def look(self, frame: int) -> tuple[dict[str, str | bool | float], Pose | None, bool]:
        i = frame - self.first
        return self.painter.at(frame), self.poses[i] if self.poses else None, self.covers[i]

    def fills(self, frame: int) -> bool:
        return self.covers[frame - self.first]

    def hides(self, frame: int) -> bool:
        return _hides(self, frame)

    def gone(self, frame: int) -> bool:
        return bool(self.poses) and self.poses[frame - self.first].opacity == 0


@dataclass(frozen=True, slots=True)
class AdjustLayer:
    """Effects on everything beneath."""

    name: str
    first: int
    end: int
    fx: tuple[Fx, ...] = ()
    blend: str = "normal"

    def look(self, frame: int) -> str:
        return "adjust"

    def fills(self, frame: int) -> bool:
        return True  # what it works on always has the background under it

    def hides(self, frame: int) -> bool:
        return False  # it needs to see what is beneath

    def gone(self, frame: int) -> bool:
        return not any(fx.active(frame) for fx in self.fx)


@dataclass(frozen=True, slots=True)
class CutLayer:
    """Two clips for as long as the transition between them lasts."""

    name: str
    first: int
    end: int
    middle: int  # the frame of the cut itself
    before: VideoLayer
    after: VideoLayer
    transition: Fx
    fx: tuple[Fx, ...] = ()
    blend: str = "normal"

    def look(self, frame: int) -> tuple[object, ...]:
        return self.first - frame, self.end - frame, self.transition.key(frame)

    def fills(self, frame: int) -> bool:
        return self.before.hides(frame) and self.after.hides(frame)

    def hides(self, frame: int) -> bool:
        return self.fills(frame)

    def gone(self, frame: int) -> bool:
        return False


Layer = VideoLayer | TextLayer | DrawLayer | AdjustLayer | CutLayer


def mask_of(layer: Layer) -> "TextLayer | DrawLayer | None":
    return layer.mask if isinstance(layer, (VideoLayer, DrawLayer)) else None


@dataclass(frozen=True, slots=True)
class Sound:
    """One sound in the mix. Times are exact seconds, never rounded to frames."""

    path: str  # empty for a built-in effect
    identity: str
    effect: str  # empty for a file
    anchor: str
    at: float
    start: float
    length: float
    gain: float  # dB
    fade_in: float
    fade_out: float
    ducks: tuple[tuple[int, float], ...]  # index into Plan.sounds, and dB


@dataclass(frozen=True, slots=True)
class Segment:
    """A run of output frames, rendered and cached as one piece."""

    first: int
    end: int  # one past the last frame

    @property
    def length(self) -> int:
        return self.end - self.first


_SPAN = 32  # frames in one entry of Plan._nearby


@dataclass(frozen=True)
class Plan:
    size: tuple[int, int]
    fps: Fraction
    background: tuple[int, int, int]  # BGR
    seed: int
    frames: int
    sources: tuple[Source, ...]
    layers: tuple[Layer, ...]  # bottom first
    segments: tuple[Segment, ...] = ()
    sounds: tuple[Sound, ...] = ()
    loudness: float = -14

    @cached_property
    def _nearby(self) -> list[list[Layer]]:
        """Layers that touch each short span, top first, so a frame need not look at them all."""
        spans: list[list[Layer]] = [[] for _ in range(self.frames // _SPAN + 1)]
        for layer in reversed(self.layers):
            for span in spans[layer.first // _SPAN : (layer.end - 1) // _SPAN + 1]:
                span.append(layer)
        return spans

    def visible(self, frame: int) -> tuple[Layer, ...]:
        """Layers that can be seen on a frame, bottom first."""
        found: list[Layer] = []
        for layer in self._nearby[frame // _SPAN]:
            if layer.first <= frame < layer.end:
                if layer.gone(frame):
                    continue
                found.append(layer)
                if layer.hides(frame):
                    break
        return tuple(reversed(found))

    def cuts(self) -> list[int]:
        """Frames where the visible clips differ from the frame before. Text does not cut.

        A transition counts as one cut, in its middle.
        """
        edges: set[int] = set()
        for layer in self.layers:
            if isinstance(layer, VideoLayer) and not layer.again and layer.cuts:
                edges |= {layer.first, layer.end}
            elif isinstance(layer, CutLayer):
                edges.add(layer.middle)

        def seen(frame: int) -> list[str]:
            names: list[str] = []
            for layer in self.visible(frame):
                if isinstance(layer, VideoLayer) and not layer.again:
                    names.append(layer.name)
                elif isinstance(layer, CutLayer):
                    names.append((layer.before if frame < layer.middle else layer.after).name)
            return names

        return [
            edge
            for edge in sorted(edges)
            if 0 < edge < self.frames and seen(edge - 1) != seen(edge)
        ]
