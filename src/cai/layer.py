"""Layers. These only record what the edit asked for."""

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Self

from cai.checks import invalid, length, number
from cai.ease import Curve, Ease, Signal, Value, curve, linear
from cai.errors import unknown_name
from cai.filters import BLENDS, Filtered
from cai.moves import DIRECTIONS, Drift, Move, Punch, Push, Shake, Spin, Whip
from cai.timing import Freeze, Stutter

FITS = ("cover", "contain", "stretch", "blur_fill")
EDGES = ("cover", "show", "mirror")
SUBJECTS = ("anything", "person")  # what cutout() can look for
ANCHORS = {  # which side of the frame, across and down
    "center": (0, 0),
    "left": (-1, 0),
    "right": (1, 0),
    "top": (0, -1),
    "bottom": (0, 1),
    "top_left": (-1, -1),
    "top_right": (1, -1),
    "bottom_left": (-1, 1),
    "bottom_right": (1, 1),
}


@dataclass(frozen=True)
class Opening:
    """A window as the edit asks for it. Everything but the slant is a share of the frame."""

    x: Curve
    y: Curve
    w: Curve
    h: Curve
    slant: Curve  # pixels


@dataclass(frozen=True)
class Pin:
    """A round thing in the source, and where on the frame it has to be."""

    x: float  # shares of the source, and the radius as a share of its width
    y: float
    r: float
    to: tuple[float, float]
    radius: float  # pixels
    reach: bool


class Layer(Filtered):
    """Placing and moving, for anything that can be seen."""

    fit_mode = "cover"
    edges = "cover"

    def __init__(self, at: float, until: float, z: float, name: str) -> None:
        super().__init__(at, until, z, name)
        self.anchor = "center"
        self.shift = (0.0, 0.0)
        self.curves: dict[str, Curve] = {}  # x, y, scale, angle, opacity and so on
        self.moves: list[Move] = []
        self.whips: list[Whip] = []
        self.blur: tuple[int, float] | None = None  # samples and shutter angle
        self.blend_mode = "normal"
        self.front: VideoClip | None = None  # whose subject is drawn over this layer
        self.finds = SUBJECTS[0]  # and what that subject is
        self.opening: Opening | None = None
        self.interest: tuple[float, float] | None = None  # what stays in view when it is cropped
        self.pinned: Pin | None = None
        self.shape: tuple[Layer, bool] | None = None  # a mask, and whether it is turned round

    # Placing. Keyframe times are relative to the start of the layer.

    def place(self, anchor: str = "center", dx: float = 0, dy: float = 0) -> Self:
        """Line the layer up with a side or corner of the frame, then shift it in pixels."""
        if anchor not in ANCHORS:
            raise unknown_name("anchor", anchor, ANCHORS)
        self.anchor = anchor
        self.shift = (number("dx", dx), number("dy", dy))
        return self

    def move(self, x: Value | Signal = 0, y: Value | Signal = 0, ease: Ease = linear) -> Self:
        """Shift in pixels, right and down."""
        self.curves["x"], self.curves["y"] = self._curve("x", x, ease), self._curve("y", y, ease)
        return self

    def scale(self, value: Value | Signal, ease: Ease = linear) -> Self:
        """Size, where 1 is the fitted size."""
        self.curves["scale"] = self._positive("scale", value, ease)
        return self

    def rotate(self, degrees: Value | Signal, ease: Ease = linear) -> Self:
        """Turn clockwise."""
        self.curves["angle"] = self._curve("rotate", degrees, ease)
        return self

    def opacity(self, value: Value | Signal, ease: Ease = linear) -> Self:
        """0 is invisible, 1 is solid."""
        self.curves["opacity"] = self._curve("opacity", value, ease)
        if any(not 0 <= v <= 1 for v in self.curves["opacity"].values):
            raise invalid(f"opacity cannot be {value!r}.", "use values from 0 to 1")
        return self

    def blend(self, mode: str) -> Self:
        """How the layer mixes with what is beneath it."""
        if mode not in BLENDS:
            raise unknown_name("blend", mode, BLENDS)
        self.blend_mode = mode
        return self

    def window(
        self,
        x: Value | Signal = 0,
        y: Value | Signal = 0,
        w: Value | Signal = 1,
        h: Value | Signal = 1,
        slant: Value | Signal = 0,
        ease: Ease = linear,
    ) -> Self:
        """Show the layer through part of the frame: left, top, width and height, as shares.

        The layer is fitted to the window and moves inside it. Keyframes move the window itself.
        `slant` leans the sides: their tops go right by so many pixels, and their feet left.
        """
        self.opening = Opening(
            self._curve("x", x, ease),
            self._curve("y", y, ease),
            self._positive("w", w, ease),
            self._positive("h", h, ease),
            self._curve("slant", slant, ease),
        )
        return self

    def mask(self, shape: "Layer", invert: bool = False) -> Self:
        """Show this only where `shape` is, such as a photograph inside letters.

        The shape is text or a drawing. It is no longer drawn by itself.
        """
        if isinstance(shape, VideoClip) or not isinstance(shape, Layer) or shape is self:
            raise invalid("mask() takes text or a drawing.", "pass what p.text() returned")
        self.shape = shape, bool(invert)
        return self

    def behind(self, clip: "VideoClip", subject: str = "anything") -> Self:
        """Put this behind whoever or whatever stands out in a clip beneath it."""
        if subject not in SUBJECTS:
            raise unknown_name("subject", subject, SUBJECTS)
        if not isinstance(clip, VideoClip):
            raise invalid("behind() takes a clip.", "pass what p.video() or p.image() returned")
        self.front, self.finds = clip, subject
        return self

    def motion_blur(self, samples: int = 8, shutter: float = 180) -> Self:
        """Blur frames where the layer moves more than two pixels. 0 samples turns it off."""
        if samples != 0 and not 2 <= samples <= 64:
            raise invalid(f"motion_blur samples is {samples}.", "use 2 to 64, or 0 for none")
        if not 0 < shutter <= 360:
            raise invalid(f"shutter is {shutter}.", "use an angle up to 360")
        self.blur = (samples, float(shutter))
        return self

    # Camera moves. Every `at` is on the output timeline, so beats can be used directly.

    def punch(self, at: float | None = None, amount: float = 0.18, decay: float = 0.25) -> Self:
        """Zoom in at once, then settle."""
        amount = number("amount", amount, low=0)
        self.moves.append(Punch(self._inside(at), amount, length("decay", decay)))
        return self

    def shake(self, at: float | None = None, amount: float = 20, decay: float = 0.3) -> Self:
        """Shake by up to `amount` pixels, fading out."""
        start, amount = self._inside(at), number("amount", amount, low=0)
        self.moves.append(Shake(start, amount, length("decay", decay), seed=self._seed()))
        return self

    def drift(self, amount: float = 12) -> Self:
        """Slow handheld movement of up to `amount` pixels."""
        self.moves.append(Drift(self.at, number("amount", amount, low=0), seed=self._seed()))
        return self

    def push(self, amount: float = 0.1) -> Self:
        """Zoom steadily for as long as the layer lasts. A negative amount pulls back."""
        amount = number("amount", amount)
        self.moves.append(Push(self.at, amount, self.until - self.at))
        return self

    def pulse(self, beats: Iterable[float], amount: float = 0.05, decay: float = 0.2) -> Self:
        """A small punch on each beat that falls inside the layer."""
        amount, decay = number("amount", amount, low=0), length("decay", decay)
        inside = [number("beat", b) for b in beats if self.at <= b < self.until]
        self.moves += [Punch(beat, amount, decay) for beat in inside]
        return self

    def spin(self, at: float | None = None, degrees: float = 360, duration: float = 0.4) -> Self:
        """Turn quickly by `degrees` with blur, always landing upright."""
        start, degrees = self._inside(at), number("degrees", degrees)
        self.moves.append(Spin(start, degrees, length("duration", duration)))
        return self

    def whip(self, direction: str = "left", duration: float = 0.3, at: float | None = None) -> Self:
        """Pan quickly with blur, then settle in place."""
        if direction not in DIRECTIONS:
            raise unknown_name("direction", direction, DIRECTIONS)
        self.whips.append(Whip(self._inside(at), direction, length("duration", duration)))
        return self

    def _seed(self) -> str:
        return f"{self.name}/{len(self.moves)}"

    def _curve(self, label: str, value: Value | Signal, ease: Ease) -> Curve:
        if isinstance(value, Signal):
            return value.between(self.at, self.until)
        return curve(label, value, ease)

    def _positive(self, label: str, value: Value | Signal, ease: Ease) -> Curve:
        made = self._curve(label, value, ease)
        if min(made.values) < 0 or max(made.values) == 0:
            raise invalid(f"{label} cannot be {value!r}.", "use values above 0")
        return made


def _share(label: str, value: float) -> float:
    if number(label, value, low=0) > 1:
        raise invalid(f"{label} is {value}.", "use a share from 0 to 1")
    return float(value)


class VideoClip(Layer):
    """A video layer."""

    def __init__(
        self, path: str, at: float, until: float, start: float, z: float, name: str
    ) -> None:
        super().__init__(at, until, z, name)
        self.path = path
        self.start = number("start", start, low=0)
        self.breaks: list[Freeze | Stutter] = []
        self.backwards = False
        self.subject = ""  # one of SUBJECTS, when only that is kept
        self.part = (0.0, 0.0, 1.0, 1.0)
        self.levelled: tuple[float, float] | None = None  # brightness and strength
        self.cuts = True  # False for the parts of a scene that follow its cut

    def crop(self, x: float = 0, y: float = 0, w: float = 1, h: float = 1) -> Self:
        """Use only part of the source: its left, top, width and height, as shares from 0 to 1."""
        x, y = number("x", x, low=0), number("y", y, low=0)
        w, h = length("w", w), length("h", h)
        if x + w > 1 + 1e-6 or y + h > 1 + 1e-6:
            raise invalid(
                "The crop reaches past the edge of the source.", "keep x + w and y + h to 1"
            )
        self.part = (x, y, w, h)
        return self

    def focus(self, x: float = 0.5, y: float = 0.5) -> Self:
        """The point to keep in view when the source does not fit, as shares of it."""
        self.interest = _share("x", x), _share("y", y)
        return self

    def pin(
        self,
        x: float,
        y: float,
        r: float,
        radius: float = 300,
        to: tuple[float, float] = (0.5, 0.5),
        reach: bool = True,
    ) -> Self:
        """Put something round in the source at one place and size, to match it across cuts.

        `x` and `y` are its middle as shares of the source, and `r` its radius as a share of the
        width. It lands on `to`, as shares of the frame, with a `radius` in pixels. It is made
        larger than that if the source would not reach the edges, unless `reach` is False.
        """
        x, y, r = _share("x", x), _share("y", y), length("r", r)
        if not (0 < x < 1 and 0 < y < 1):
            raise invalid("The middle is on the edge of the source.", "use shares between 0 and 1")
        if not isinstance(to, tuple) or len(to) != 2:
            raise invalid(f"to is {to!r}.", "use a point such as (0.5, 0.5)")
        place = _share("to", to[0]), _share("to", to[1])
        self.pinned = Pin(x, y, r, place, length("radius", radius), bool(reach))
        return self

    def level(self, brightness: float = 0.34, strength: float = 1.0) -> Self:
        """Measure the source and correct it, so that pictures from many places sit together.

        Black and white are stretched to the ends, and the average is brought to `brightness`.
        """
        if not 0.05 <= number("brightness", brightness) <= 0.9:
            raise invalid(f"brightness is {brightness}.", "use 0.05 to 0.9, usually 0.34")
        self.levelled = float(brightness), _share("strength", strength)
        return self

    def cutout(self, subject: str = "anything") -> Self:
        """Keep the subject and let what is beneath show around it. Needs the cutout extra.

        "person" is made for people: it keeps their hands and feet, and leaves out what is not
        part of them. It takes twice as long, and needs one person who stands clear of others.
        """
        if subject not in SUBJECTS:
            raise unknown_name("subject", subject, SUBJECTS)
        self.subject = subject
        return self

    def fit(self, mode: str, edges: str = "cover") -> Self:
        """How the clip fills the frame, and what happens where a move would show its edge."""
        if mode not in FITS:
            raise unknown_name("fit", mode, FITS)
        if edges not in EDGES:
            raise unknown_name("edges", edges, EDGES)
        self.fit_mode, self.edges = mode, edges
        return self

    # Time.

    def speed(self, value: Value | Signal, ease: Ease = linear) -> Self:
        """Playback rate, as a number or as keyframes for a ramp."""
        self.curves["speed"] = self._positive("speed", value, ease)
        return self

    def reverse(self) -> Self:
        """Play the same stretch of source backwards."""
        self.backwards = True
        return self

    def freeze(self, at: float, hold: float) -> Self:
        """Hold the frame shown at `at`, then carry on from it."""
        self.breaks.append(Freeze(self._inside(at), length("hold", hold)))
        return self

    def stutter(self, at: float, frames: int = 3, repeats: int = 4) -> Self:
        """Play the same few frames several times, then carry on."""
        if not all(isinstance(n, int) and n >= 1 for n in (frames, repeats)):
            raise invalid("stutter needs whole numbers.", "stutter(at=2.0, frames=3, repeats=4)")
        self.breaks.append(Stutter(self._inside(at), frames, repeats))
        return self


class ImageClip(VideoClip):
    """A still picture. It is a clip whose footage never changes and never ends."""

    def __init__(self, path: str, at: float, until: float, z: float, name: str) -> None:
        super().__init__(path, at, until, 0, z, name)

    def speed(self, value: Value | Signal, ease: Ease = linear) -> Self:
        raise invalid("A still picture has no speed.", "move it instead, with push() or scale()")
