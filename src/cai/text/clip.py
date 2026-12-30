"""A text layer. It only records what the edit asked for."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Self

from cai.checks import color, invalid, length, number
from cai.ease import Value, linear
from cai.errors import unknown_name
from cai.layer import Layer
from cai.text.names import ALIGN, ANIMATIONS, UNITS

if TYPE_CHECKING:
    from cai.text.captions import Spoken

Color = tuple[int, int, int, int]  # BGRA


@dataclass(frozen=True)
class Animation:
    name: str
    by: str
    stagger: float | None  # None picks one that fits
    duration: float


@dataclass(frozen=True)
class Shadow:
    dx: float
    dy: float
    blur: float
    color: Color


@dataclass(frozen=True)
class Box:
    color: Color
    pad: tuple[float, float]
    radius: float


class TextClip(Layer):
    fit_mode = "none"  # drawn at its own size
    edges = "show"

    def __init__(
        self,
        text: str,
        at: float,
        until: float,
        font: str,
        size: float,
        fill: str,
        z: float,
        name: str,
    ) -> None:
        super().__init__(at, until, z, name)
        if not isinstance(text, str) or not text.strip():
            raise invalid(f"There is nothing to write in {text!r}.", "pass some text")
        self.text = text.strip("\n")
        self.font = str(font)
        self.size = length("size", size)
        self.color = color("color", fill)
        self.outline: tuple[Color, float] | None = None
        self.line: float | None = None  # when only the edges of the letters are drawn
        self.shade: Shadow | None = None
        self.panel: Box | None = None
        self.wrap_width: float | None = None
        self.fit_width: float | None = None
        self.max_lines = 1
        self.align = "center"
        self.leading: float | None = None
        self.track = 0.0
        self.enter: Animation | None = None
        self.leave: Animation | None = None
        self.spoken: Spoken | None = None  # for a caption, when each word is said

    def window(self, *args: Any, **values: Any) -> Self:
        raise invalid("Text has no window.", "place it, and use fit(width) to size it")

    def axes(self, weight: Value | None, width: Value | None) -> None:
        for label, value in (("weight", weight), ("width", width)):
            if value is not None:
                self.curves[label] = self._positive(label, value, linear)

    @property
    def inks(self) -> set[Color]:
        """The colours its letters can have."""
        spoken = {self.spoken.highlight, self.spoken.on_highlight} if self.spoken else set()
        return {self.color, *spoken}

    # Looks.

    def stroke(self, stroke: str = "#000000", width: float = 8) -> Self:
        """An outline that reaches `width` pixels out from the letters, behind them."""
        self.outline = color("stroke", stroke), length("width", width)
        return self

    def hollow(self, width: float = 3) -> Self:
        """Only the edges of the letters, `width` pixels thick, with nothing inside them."""
        self.line = length("width", width)
        return self

    def shadow(
        self, dx: float = 0, dy: float = 8, blur: float = 16, color: str = "#00000099"
    ) -> Self:
        blur = number("blur", blur, low=0)
        self.shade = Shadow(number("dx", dx), number("dy", dy), blur, _color("shadow", color))
        return self

    def box(self, fill: str, pad: tuple[float, float] = (28, 18), radius: float = 0) -> Self:
        """A panel behind the text. `pad` is the space at the sides, then above and below."""
        if not isinstance(pad, tuple) or len(pad) != 2:
            raise invalid(f"pad is {pad!r}.", "use pad=(28, 18)")
        sides = number("pad", pad[0], low=0), number("pad", pad[1], low=0)
        self.panel = Box(color("box", fill), sides, number("radius", radius, low=0))
        return self

    # Layout.

    def wrap(
        self, width: float | None = None, align: str = "center", leading: float | None = None
    ) -> Self:
        """Break lines at `width` pixels. `leading` is the line spacing, in text sizes."""
        if align not in ALIGN:
            raise unknown_name("align", align, ALIGN)
        self.wrap_width = None if width is None else length("width", width)
        self.leading = None if leading is None else length("leading", leading)
        self.align = align
        return self

    def fit(self, width: float, max_lines: int = 1) -> Self:
        """Use the largest size that fits `width` pixels in at most `max_lines` lines."""
        if not isinstance(max_lines, int) or max_lines < 1:
            raise invalid(f"max_lines is {max_lines!r}.", "use a whole number from 1")
        self.fit_width, self.max_lines = length("width", width), max_lines
        return self

    def tracking(self, amount: float) -> Self:
        """Extra space between letters, in text sizes. -0.02 is slightly tighter."""
        self.track = number("tracking", amount, low=-0.5)
        return self

    # Animation.

    def animate(
        self,
        name: str,
        by: str | None = None,
        stagger: float | None = None,
        duration: float | None = None,
    ) -> Self:
        """How the text arrives. Each unit starts `stagger` seconds after the one before."""
        self.enter = _animation(name, by, stagger, duration)
        return self

    def exit(
        self,
        name: str,
        by: str | None = None,
        stagger: float | None = None,
        duration: float | None = None,
    ) -> Self:
        """How the text leaves. The last unit is gone as the layer ends."""
        self.leave = _animation(name, by, stagger, duration)
        return self


_color = color  # shadow() has a parameter of the same name


def _animation(
    name: str, by: str | None, stagger: float | None, duration: float | None
) -> Animation:
    if name not in ANIMATIONS:
        raise unknown_name("animation", name, ANIMATIONS)
    if by is not None and by not in UNITS:
        raise unknown_name("by", by, UNITS)
    usual, unit = ANIMATIONS[name]
    if stagger is not None:
        stagger = number("stagger", stagger, low=0)
    seconds = usual if duration is None else number("duration", duration, low=0)
    return Animation(name, by or unit, stagger, seconds)
