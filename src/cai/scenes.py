"""Whole scenes in one call: panels, strips, matched shapes, collages, posters and pages.

Each is made of ordinary layers, which are returned, so that anything about them can be changed.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, cast

from cai import ease
from cai.checks import color, invalid, length, number
from cai.errors import unknown_name
from cai.layer import SUBJECTS
from cai.looks.names import LOOKS
from cai.style import GOLD, LETTERS, STEEL

if TYPE_CHECKING:
    from cai.drawing import DrawClip
    from cai.layer import VideoClip
    from cai.project import Project
    from cai.text.clip import TextClip

_STILLS = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff")
TINTS = {  # from dark to light
    "blood": "#050003 #5C000A #D60C12 #FF603C #FFEED4",
    "ultra": "#03010E #0C0A64 #1E28EC #78A8FF #F6F9FF",
    "gold": "#060302 #461E06 #C47012 #F8C85A #FFF8E0",
    "violet": "#06020E #340C5C #8C28BE #F08CA0 #FFF0DE",
    "mono": "#040406 #343438 #7A7A7E #C4C4C6 #FCFCFA",
}

PLACES = (  # where frames() puts them unless told otherwise
    (0.06, 0.14, 0.42, 0.50),
    (0.52, 0.30, 0.40, 0.56),
    (0.20, 0.08, 0.60, 0.44),
    (0.10, 0.42, 0.36, 0.48),
    (0.58, 0.10, 0.34, 0.42),
    (0.28, 0.24, 0.46, 0.56),
)


@dataclass(frozen=True)
class Pic:
    """A picture or a clip, with what every scene that uses it has to know."""

    path: str
    focus: tuple[float, float] = (0.5, 0.45)  # what to keep in view, as shares
    circle: tuple[float, float, float] | None = None  # middle and radius of what match() lines up
    start: float = 0  # of a clip: where it begins, in seconds
    speed: float = 1
    tint: str = ""  # one of TINTS, or colours from dark to light
    look: str = ""
    level: float | None = None  # how bright on average. None is the style's, 0 leaves it alone
    crop: tuple[float, float, float, float] | None = None  # left, top, width, height, as shares
    cut: str = ""  # "person" or "anything", to keep only the subject
    reach: bool = True  # False when its edges are black, and may be seen in match()

    def __post_init__(self) -> None:
        if self.tint and self.tint not in TINTS:
            if not self.tint.startswith("#"):
                raise unknown_name("tint", self.tint, TINTS)
            for one in self.tint.split():
                color("tint", one)
        if self.cut and self.cut not in SUBJECTS:
            raise unknown_name("cut", self.cut, SUBJECTS)
        if self.look and self.look not in LOOKS:
            raise unknown_name("look", self.look, LOOKS)


@dataclass(frozen=True)
class Card:
    """A page of a poster: one thing said very large. A / in `big` starts a new line."""

    big: str
    small: str = ""  # above it
    foot: str = ""  # beneath a line, at the bottom
    back: str = ""  # colours, or those of the style
    ink: str = ""


Shown = str | Pic


@dataclass(frozen=True)
class _Line:
    """What the lines of one card share."""

    ink: str
    font: str
    left: float
    slide: list[tuple[float, float]]
    span: tuple[float, float]
    z: float


def blend(color: str, other: str, share: float) -> str:
    """A colour with a share of another in it."""
    pairs = zip(bytes.fromhex(color[1:7]), bytes.fromhex(other[1:7]), strict=True)
    return "#" + "".join(f"{round(a + (b - a) * share):02X}" for a, b in pairs)


def _pic(given: Shown) -> Pic:
    if isinstance(given, Pic):
        return given
    if not isinstance(given, str):
        raise invalid(f"{given!r} is not a picture.", 'use a path, or Pic("photo.jpg", focus=...)')
    return Pic(given)


def _pics(given: Sequence[Shown], label: str) -> list[Pic]:
    if isinstance(given, (str, Pic)) or not given:
        raise invalid(f"{label} needs a list of pictures.", f'{label}(["one.jpg", "two.jpg"], ...)')
    return [_pic(one) for one in given]


class Scenes:
    """The scenes of a Project. Times are in seconds on the output timeline."""

    @property
    def _project(self) -> Project:
        return cast("Project", self)

    def pic(self, pic: Shown, at: float, until: float, z: float = 0) -> VideoClip:
        """A picture or a clip as a layer that fills the frame, in the colours of its Pic."""
        given = _pic(pic)
        if given.path.lower().endswith(_STILLS):
            made = self._project.image(given.path, at, until, z=z)
        else:
            made = self._project.video(given.path, at, until, given.start, z=z)
            if given.speed != 1:
                made.speed(given.speed)
        if given.crop:
            made.crop(*given.crop)
        if given.cut:
            made.cutout(given.cut)
        made.focus(*given.focus)
        level = self._project.design.level if given.level is None else given.level
        if level:
            made.level(level)
        if given.look:
            made.look(given.look)
        if given.tint:
            made.fx("gradient_map", colors=TINTS.get(given.tint, given.tint))
        return made

    def solid(
        self, color: str, at: float, until: float, z: float = 0, name: str | None = None
    ) -> DrawClip:
        """A flat colour. With window() it is a panel or a bar."""
        return self._project.draw("gradient", at, until, z=z, name=name, colors=color)

    def surface(
        self,
        color: str,
        at: float,
        until: float,
        name: str | None = None,
        z: float = 0,
        drift: float = 0.03,
    ) -> VideoClip | DrawClip:
        """A real wall, sheet of metal or stretch of ground in one colour, lit in the middle.

        Without a name it has the surface of the project's style, or is flat if that has none.
        """
        path = self._project.design.surface_file(name)
        if not path:
            return self.solid(color, at, until, z)
        made = self._project.image(path, at, until, z=z).fit("cover")
        made.scale([(0, 1.02), (until - at, 1.02 + drift * (until - at))])
        dark = blend(color, "#000000", 0.82)
        made.fx("gradient_map", colors=f"{dark} {color} {blend(color, '#FFFFFF', 0.16)}")
        made.fx("vignette", strength=0.55)
        made.cuts = False
        return made

    def _made_of(self, line: TextClip, letters: str | None) -> TextClip:
        """Give large words a material, or that of the style."""
        letters = self._project.design.letters if letters is None else letters
        if letters not in LETTERS:
            raise unknown_name("letters", letters, [name for name in LETTERS if name])
        if letters == "worn":
            return line.fx("worn", amount=0.2)
        if letters:
            return line.fx("steel", colors=GOLD if letters == "gold" else STEEL)
        return line

    def shot(
        self,
        pic: Shown,
        at: float,
        until: float,
        hit: float = 0.10,
        push: float = 0.05,
        zoom: float = 1.03,
        z: float = 0,
    ) -> VideoClip:
        """One picture, whole. It lands hard and keeps coming, by `push` a second."""
        made = self.pic(pic, at, until, z)
        made.scale([(0, zoom), (until - at, zoom + push * (until - at))])
        return made.punch(at, hit) if hit else made

    def split(
        self,
        pics: Sequence[Shown],
        at: float,
        until: float,
        edges: Sequence[float] | None = None,
        wipe: float = 0.2,
        slant: float = 0,
        z: float = 0,
    ) -> list[VideoClip]:
        """Tall panels side by side, whose edges arrive from the sides in `wipe` seconds.

        `edges` are the places between them as shares of the width. Without them all are equal.
        """
        shown = _pics(pics, "split")
        count = len(shown)
        inner = [i / count for i in range(1, count)] if edges is None else list(edges)
        if len(inner) != count - 1 or sorted(inner) != inner:
            raise invalid(f"{count} panels have {count - 1} edges.", "give them from left to right")
        if any(not 0 < number("edge", edge) < 1 for edge in inner):
            raise invalid("An edge is outside the frame.", "use shares between 0 and 1")
        long = until - at
        lean = slant / self._project.size[0]
        ends = [0.0, *inner, 1.0]
        made: list[VideoClip] = []
        for i, pic in enumerate(shown):
            left = ends[i] - (lean if i == 0 else 0)
            right = ends[i + 1] + (lean if i == count - 1 else 0.001)  # under the next one
            # Every other edge comes from the left, and the rest from the right.
            from_left = left if i == 0 else (1.0 if i % 2 else 0.0)
            from_right = right if i == count - 1 else (0.0 if i % 2 else 1.0)
            made.append(self.pic(pic, at, until, z).punch(at, 0.08))
            made[-1].scale([(0, 1.08), (long, 1.08 + 0.05 * long)])
            made[-1].move(y=[(0, (-1) ** i * 0.018 * self._project.size[1]), (long, 0)])
            if wipe and count > 1 and wipe < long:
                begin, end = min(from_left, from_right), max(from_left, from_right)
                x = [(0, begin), (wipe, left)]
                w = [(0, max(0.001, end - begin)), (wipe, right - left)]
                made[-1].window(x=x, w=w, slant=slant, ease=ease.out_quart)
            else:
                made[-1].window(x=left, w=right - left, slant=slant)
            made[-1].cuts = i == 0
        return made

    def strips(
        self,
        sets: Sequence[Sequence[Shown]],
        times: Sequence[float],
        until: float,
        slant: float = 130,
        stagger: float = 0.035,
        z: float = 0,
    ) -> list[VideoClip]:
        """Slanted strips whose pictures change one strip after another.

        `sets` has the pictures of all strips for each of `times`. One that stays the same from
        a set to the next is left alone.
        """
        rows = [_pics(one, "strips") for one in sets]
        count = len(rows[0]) if rows else 0
        if len(rows) != len(times) or any(len(row) != count for row in rows) or not count:
            raise invalid(
                "strips() needs a set for each time, all with as many pictures.",
                "strips([[a, b, c], [a, d, c]], times=[beat[0], beat[1]], until=beat[4])",
            )
        lean = slant / self._project.size[0]
        pitch = (1 + 2 * abs(lean)) / count
        made: list[VideoClip] = []
        for i in range(count):
            late = stagger * (i * 5 % count)
            left = i * pitch - abs(lean)
            begin = 0
            for k in range(1, len(rows) + 1):
                if k < len(rows) and rows[k][i] == rows[begin][i]:
                    continue
                first = times[begin] + (late if begin else 0)
                last = times[k] + late + 0.25 if k < len(rows) else until  # beneath the next one
                layer = self.pic(rows[begin][i], first, min(last, until), z)
                layer.window(x=left, w=pitch + 0.001, slant=slant)
                layer.scale(1.12).push(0.05 * (until - first))
                if begin:
                    layer.punch(first, 0.28, 0.22)
                    tall = (-1) ** i * 0.20
                    layer.window(
                        x=left,
                        w=pitch + 0.001,
                        slant=slant,
                        y=[(0, tall), (0.22, 0)],
                        ease=ease.out_quart,
                    )
                layer.cuts = i == 0
                made.append(layer)
                begin = k
        return made

    def match(
        self,
        pics: Sequence[Shown],
        times: Sequence[float],
        until: float,
        radius: float = 300,
        to: tuple[float, float] = (0.5, 0.5),
        push: float = 0.10,
        z: float = 0,
    ) -> list[VideoClip]:
        """The same shape in the same place, in one picture after another.

        Every Pic needs its `circle`: the middle as shares, and the radius as a share of the
        width. A single slow zoom runs through all of them.
        """
        shown = _pics(pics, "match")
        if len(shown) != len(times):
            raise invalid(f"{len(shown)} pictures have {len(times)} times.", "give one for each")
        begin, long = float(times[0]), length("until - times[0]", until - times[0])
        made: list[VideoClip] = []
        for pic, first, last in zip(shown, times, [*times[1:], until], strict=True):
            if pic.circle is None:
                raise invalid(
                    f"{pic.path} has no circle to line up.",
                    f'Pic("{pic.path}", circle=(0.5, 0.5, 0.14))',
                )
            layer = self.pic(pic, first, last, z)
            layer.pin(*pic.circle, radius=radius, to=to, reach=pic.reach)
            zooms = [(0.0, 1 + push * (first - begin) / long)]
            zooms.append((last - first, 1 + push * (last - begin) / long))
            made.append(layer.scale(zooms))
        return made

    def kaleido(
        self,
        pic: Shown,
        at: float,
        until: float,
        petals: int = 6,
        spin: float = 20,
        drift: float = 0.10,
        zoom: float = 1.4,
        z: float = 0,
    ) -> VideoClip:
        """A picture folded into a rose window that turns by `spin` degrees a second and opens."""
        long = until - at
        made = self.pic(pic, at, until, z)
        return made.fx(
            "kaleidoscope",
            segments=petals * 2,
            angle=[(0, 0), (long, spin * long)],
            turn=[(0, 0), (long, spin * 1.5 * long)],
            x=[(0, 0), (long, drift * long)],
            y=[(0, 0.35), (long, 0.35 + 0.6 * drift * long)],
            zoom=[(0, zoom * 0.75), (min(0.5, long), zoom, ease.out_quart)],
        )

    def lines(
        self,
        pic: Shown,
        at: float,
        until: float,
        ink: str | None = None,
        paper: str | None = None,
        shape: str = "bars",
        pitch: float = 26,
        z: float = 0,
    ) -> VideoClip:
        """A picture cut out of bars or discs in one colour, growing slowly."""
        long = until - at
        made = self.pic(pic, at, until, z).scale([(0, 1), (long, 1 + 0.1 * long)])
        grown = [(0, pitch), (long, pitch * (1 + 0.1 * long))]
        design = self._project.design
        ink, paper = ink or design.accent, paper or design.dark
        return made.fx("line_screen", pitch=grown, shape=shape, ink=ink, paper=paper)

    def collage(
        self,
        parts: Sequence[tuple[float, float, float, float, Shown]],
        at: float,
        until: float,
        back: str | None = None,
        stagger: float = 0.033,
        z: float = 0,
    ) -> list[VideoClip | DrawClip]:
        """Sheets of colour and photographs laid over each other, one a moment after another.

        Each part is left, top, width and height as shares, then a picture or a #colour.
        """
        made: list[VideoClip | DrawClip] = [
            self.solid(back or self._project.design.dark, at, until, z)
        ]
        for i, (x, y, w, h, what) in enumerate(parts):
            first = at + i * stagger
            if first >= until:
                break
            flat = isinstance(what, str) and what.startswith("#")
            if flat:
                layer = self.solid(str(what), first, until, z)
            else:
                layer = self.pic(what, first, until, z).scale(1.08).push(0.06 * (until - first))
                layer.cuts = i == 0
            slide = [(0, x + (-1) ** i * 0.06), (min(0.28, until - first), x)]
            made.append(layer.window(x=slide, y=y, w=w, h=h, ease=ease.out_quart))
        return made

    def poster(
        self,
        panels: Sequence[tuple[float, Shown | Card]],
        at: float,
        until: float,
        font: str | None = None,
        arrive: float = 0.24,
        z: float = 0,
    ) -> list[VideoClip | DrawClip | TextClip]:
        """Pages that slide in side by side: a photograph, or a Card with one thing set large.

        Each panel is its share of the width, and what is on it. They cover what is beneath, so
        let the last picture run on under them for `arrive` seconds.
        """
        if abs(sum(number("width", wide) for wide, _ in panels) - 1) > 0.01:
            raise invalid("The panels do not fill the width.", "make their widths add up to 1")
        width, height = self._project.size
        unit = min(width, height) / 1080
        design = self._project.design
        font, heavy = font or design.font, design.weight
        made: list[VideoClip | DrawClip | TextClip] = []
        x = 0.0
        for i, (share, what) in enumerate(panels):
            side = (-1) ** i
            down = [(0, float(side)), (arrive, 0.0)]
            box: dict[str, Any] = {"x": x, "w": share + 0.001, "ease": ease.out_quart}
            if not isinstance(what, Card):
                layer = self.pic(what, at, until, z).scale(1.05).push(0.05 * (until - at))
                layer.cuts = i == 0
                made.append(layer.window(y=down, **box))
                x += share
                continue
            back = what.back or design.light
            ink = what.ink or (design.ink_on(back) if what.back else design.dark)
            made.append(self.solid(back, at, until, z).window(y=down, **box))
            wide, left = share * width, x * width
            pad = 55 * unit
            slide = [(0, side * float(height)), (arrive, 0.0)]

            line = _Line(ink, font, left + pad, slide, (at, until), z)
            rows = what.big.split("/")
            sizes = [self.size_for(row, wide - 2 * pad, font, heavy) for row in rows]
            size = min(*sizes, 700 * unit / len(rows), sizes[0])
            top = 190 * unit
            for k, row in enumerate(rows):
                made.append(self._line(line, row, size, top + size * (0.42 + 0.86 * k), heavy))
            if what.small:
                made.append(
                    self._line(line, what.small, 34 * unit, 100 * unit, 600 if heavy else None)
                )
            if what.foot:
                made.append(
                    self._line(
                        line, what.foot, 30 * unit, height - 75 * unit, 600 if heavy else None
                    )
                )
                rule = self.solid(ink, at + arrive / 2, until, z)
                long = min(0.5, (until - at) * 0.6)
                reach = [(0, 0.001), (long, share - 2 * pad / width)]
                rule.window(
                    x=x + pad / width,
                    w=reach,
                    y=1 - 130 * unit / height,
                    h=3 * unit / height,
                    ease=ease.out_quart,
                )
                made.append(rule)
            x += share
        return made

    def _line(self, how: _Line, text: str, size: float, y: float, weight: float | None) -> TextClip:
        """A line of a poster, from its left edge, with its middle at `y`."""
        p, (width, height) = self._project, self._project.size
        line = p.text(text, *how.span, font=how.font, size=size, color=how.ink, z=how.z)
        line.axes(weight, None)
        line.tracking(-0.045 if size > 60 else -0.01).move(y=how.slide, ease=ease.out_quart)
        shift = how.left + self.wide(line) / 2 - width / 2
        return line.place("center", dx=shift, dy=y - height / 2)

    def page(
        self,
        words: Sequence[str],
        times: Sequence[float],
        until: float,
        back: str | None = None,
        ink: str | None = None,
        pic: Shown | None = None,
        font: str | None = None,
        letters: str | None = None,
        z: float = 0,
    ) -> list[TextClip | VideoClip | DrawClip]:
        """Words that fill the frame, one at each of `times`. With `pic` it shows through them."""
        if isinstance(words, str) or len(words) != len(times) or not words:
            raise invalid(
                "page() needs a list of words and a time for each.", 'page(["ONE"], [0], 1)'
            )
        width, height = self._project.size
        design = self._project.design
        ink = ink or (design.ink_on(back) if back else design.dark)
        back, font, heavy = back or design.light, font or design.font, design.weight
        made: list[TextClip | VideoClip | DrawClip] = [self.surface(back, times[0], until, z=z)]
        for word, first, last in zip(words, times, [*times[1:], until], strict=True):
            size = min(self.size_for(word, width * 0.916, font, heavy), height * 0.83)
            line = self._project.text(
                word, first, last, font=font, size=size, color=ink, weight=heavy, z=z
            )
            line.tracking(-0.045).punch(first, 0.12, 0.2)
            line.scale([(0, 1), (last - first, 1 + 0.05 * (last - first))])
            if pic is None:
                self._made_of(line, letters)
            made.append(line)
            if pic is not None:
                made.append(self.pic(pic, first, last, z).scale(1.05).mask(line))
        return made

    def performer(
        self,
        clip: Shown,
        at: float,
        until: float,
        back: Shown | None = None,
        words: Sequence[tuple[float, str]] = (),
        flips: Sequence[float] = (),
        hold: float = 0.12,
        copies: int = 0,
        spread: float = 0.2,
        lag: float = 0,
        hit: float = 0.08,
        push: float = 0.04,
        ink: str | None = None,
        font: str | None = None,
        radius: float = 0,
        to: tuple[float, float] = (0.5, 0.5),
        letters: str | None = None,
        z: float = 0,
    ) -> list[VideoClip | DrawClip | TextClip]:
        """One person who holds the shot while everything behind them changes.

        `back` is a #colour or a picture to put them on, or None for the place they were filmed.
        `words` are huge and behind them, each from its time to the next. An empty one clears.
        At each of `flips` the person and the space turn into the colours of a Flip of the style
        for `hold` seconds, one Flip after another. `copies` is how many more of them stand on
        each side, `spread` of the width apart, each `lag` seconds later than the one inside it.

        The clip needs one person who stands clear of others. A still works too, such as a statue:
        with a `circle` around its face, and a `radius` in pixels, the face is put at `to`.
        """
        design, (width, height) = self._project.design, self._project.size
        long = length("until - at", until - at)
        given = _pic(clip)
        if number("copies", copies, low=0) != int(copies):
            raise invalid(f"copies is {copies}.", "use a whole number, such as 2")
        length("spread", spread)
        turned = sorted(number("flip", time) for time in flips)
        said = [(number("word", time), str(word).strip()) for time, word in words]
        if any(not at - 1e-6 <= time < until for time in [*turned, *(time for time, _ in said)]):
            raise invalid(
                "A flip or a word is outside the scene.", f"use times from {at:.3f} to {until:.3f}"
            )
        if said != sorted(said, key=lambda one: one[0]):
            raise invalid("The words are not in order.", "give them by time")
        turns = [
            (first, min(first + length("hold", hold), *turned[i + 1 : i + 2], until), flip)
            for i, first in enumerate(turned)
            for flip in [design.turns()[i % len(design.turns())]]
        ]

        pinned = bool(radius and given.circle)

        def person(late: float = 0, beside: float = 0) -> VideoClip:
            begin = max(0.0, given.start - late * given.speed)
            shown = replace(given, start=begin, cut=given.cut or "person")
            made = self.pic(shown, at, until, z).fit("cover", edges="show")
            if pinned and given.circle:
                there = min(1.0, max(0.0, to[0] + beside)), to[1]
                made.pin(*given.circle, radius=radius, to=there, reach=False)
            else:
                made.place("center", dx=beside * width)
            made.cuts = False
            for first, last, flip in turns:
                if flip.tint and last - first > 1e-6:
                    made.fx("gradient_map", at=first, until=last, colors=flip.tint)
            if design.shadow and back is not None:
                made.fx("cast_shadow", dark=design.shadow)
            return made

        def moved(layer: VideoClip, size: float = 1) -> VideoClip:
            layer.scale([(0, size), (long, size * (1 + push * long))])
            for time in [at, *turned] if hit else []:
                layer.punch(time, hit, 0.2)
            return layer

        made: list[VideoClip | DrawClip | TextClip] = []
        if back is None:
            made.append(moved(self.pic(given, at, until, z).fit("cover", edges="show")))
        elif isinstance(back, str) and back.startswith("#"):
            made.append(self.surface(back, at, until, z=z))
        else:
            made.append(self.shot(back, at, until, 0, push, z=z))
        for first, last, flip in turns:
            if last - first > 1e-6:
                made.append(self.surface(flip.back, first, last, z=z))
        family, heavy = font or design.font, design.weight
        flat = back if isinstance(back, str) and back.startswith("#") else ""
        usual = ink or (design.ink_on(flat) if flat else design.light)
        ends = [*(time for time, _ in said[1:]), until]
        for (first, word), last in zip(said, ends, strict=False):
            if not word:
                continue
            size = min(self.size_for(word, width * 0.88, family, heavy), height * 0.92)
            line = self._project.text(
                word, first, last, font=family, size=size, color=usual, weight=heavy, z=z
            )
            line.tracking(-0.045).punch(first, 0.10, 0.2)
            self._made_of(line, letters)
            for begin, end, flip in turns:
                low, high = max(begin, first), min(end, last)
                if high - low > 1e-6:
                    color = flip.ink or design.ink_on(flip.back)
                    line.fx("gradient_map", at=low, until=high, colors=f"{color} {color}")
            made.append(line)
        for k in range(int(copies), 0, -1):  # the furthest first, so that nearer ones cover it
            for side in (-1, 1):
                made.append(moved(person(k * lag, side * k * spread), 1 - 0.06 * k))
        if made[1:] or back is not None:  # otherwise nothing is between them and the clip
            made.append(moved(person()))
        return made

    def frames(
        self,
        back: Shown,
        pics: Sequence[Shown],
        times: Sequence[float],
        until: float,
        places: Sequence[tuple[float, float, float, float]] = PLACES,
        keep: int = 0,
        soft: float = 26,
        dim: float = -1.1,
        hit: float = 0.10,
        z: float = 0,
    ) -> list[VideoClip]:
        """Sharp small frames that jump to a new place at each of `times`, over a soft large shot.

        `places` are left, top, width and height as shares, and are used in turn, as `pics` are.
        `keep` is how many earlier frames stay underneath, so that they pile up. `soft` is the
        blur of the large shot in pixels, and `dim` its change in light in stops.
        """
        shown = _pics(pics, "frames")
        when = [number("time", time) for time in times]
        if not when or when != sorted(when) or when[-1] >= until or not places:
            raise invalid("frames() needs times in order, before until.", "times=beat[0:4]")
        large = self.shot(back, when[0], until, 0, 0.05, 1.08, z)
        large.grade(exposure=dim)
        if soft:
            large.fx("blur", radius=soft)
        made, ends = [large], [*when[1:], *[until] * (keep + 1)]
        for i, first in enumerate(when):
            last = ends[i + int(keep)]
            x, y, w, h = places[i % len(places)]
            layer = self.pic(shown[i % len(shown)], first, last, z)
            layer.window(x=x, y=y, w=w, h=h).scale([(0, 1.04), (last - first, 1.10)])
            if hit:
                layer.punch(first, hit, 0.16)
            layer.cuts = i > 0 and not keep
            made.append(layer)
        return made

    def rows(
        self,
        text: str,
        at: float,
        until: float,
        count: int = 5,
        solid: Sequence[int] = (2,),
        speed: float = 260,
        ink: str | None = None,
        lit: str | None = None,
        font: str | None = None,
        letters: str | None = None,
        z: float = 0,
    ) -> list[TextClip]:
        """One title in rows from edge to edge, sliding opposite ways. Most are only outlines.

        `solid` are the rows, from 0 at the top, that are filled, in the colour `lit`.
        """
        if not isinstance(count, int) or count < 1:
            raise invalid(f"count is {count!r}.", "use a whole number from 1")
        design, (width, height) = self._project.design, self._project.size
        family, long = font or design.font, length("until - at", until - at)
        tall = height / count
        made: list[TextClip] = []
        for i in range(count):
            full = i in solid
            color = (lit or design.accent) if full else (ink or design.light)
            line = self._project.text(
                text, at, until, font=family, size=tall * 1.12, color=color,
                weight=design.weight, z=z,
            )  # fmt: skip
            line.tracking(-0.03)
            one = self.wide(line) + tall * 0.3
            times = math.ceil((width + abs(speed) * long) / one) + 1
            line.text = "  ".join([line.text] * times)
            line.tracking(-0.03)
            if full:
                self._made_of(line, letters)
            else:
                line.hollow(max(1.5, height / 400))
            way = (-1) ** i * speed * long / 2
            line.place("center", dy=(i + 0.5) * tall - height / 2)
            made.append(line.move(x=[(0, -way), (long, way)]))
        return made

    def bars(
        self,
        at: float,
        until: float,
        moves: Sequence[tuple[float, float]] = (),
        height: float = 0.07,
        slam: float = 0.09,
        color: str = "#000000",
        z: float = 80,
    ) -> list[DrawClip]:
        """Black bars above and below. At each of `moves`, a time and a share, they snap to that.

        0.5 closes them. They cover the picture and not text or marks above `z`.
        """
        keys: list[tuple[float, ...]] = [(0.0, max(0.0005, height))]
        for time, share in moves:
            if not at <= time < until or not 0 <= share <= 0.5:
                raise invalid(f"The bars cannot go to {share} at {time}.", "use shares to 0.5")
            begin = max(time - at, keys[-1][0] + 1e-4)
            keys.append((begin, keys[-1][1]))
            keys.append((begin + slam, max(0.0005, share), ease.out_expo))  # type: ignore[arg-type]
        lower = [(key[0], 1 - key[1], *key[2:]) for key in keys]
        top = self.solid(color, at, until, z).window(h=keys)  # type: ignore[arg-type]
        foot = self.solid(color, at, until, z).window(y=lower, h=keys)  # type: ignore[arg-type]
        return [top, foot]

    def wall(
        self,
        files: str,
        at: float,
        until: float,
        text: str = "2026",
        hero: str = "",
        land: float = 2.25,
        z: float = 0,
        **values: Any,
    ) -> DrawClip:
        """Pull back from one photograph until a folder of them spells `text`."""
        upright = self._project.size[1] > self._project.size[0]
        values = {"upright": upright, **values}
        made = self._project.draw(
            "photo_wall", at, until, z=z, files=files, hero=hero, text=text, land=land, **values
        )
        return made.push(0.03)  # so that it never quite stands still

    def mark(
        self, text: str, at: float, until: float, radius: float = 38, z: float = 90
    ) -> DrawClip:
        """Letters in a ring that never move, black or white over whatever is behind them."""
        unit = min(self._project.size) / 1080
        made = self._project.draw(
            "mark", at, until, z=z, text=text, radius=radius * unit, line=radius * unit * 0.12
        )
        return made.blend("contrast")

    def size_for(
        self, text: str, wide: float, font: str = "Inter", weight: float | None = 900
    ) -> float:
        """The text size at which one line of text is `wide` pixels long."""
        from pathlib import Path

        from cai.text.fonts import measure, resolve

        face = resolve(font, 100, weight, None, Path())
        tight = 0.045 * 100 * max(0, len(text) - 1)
        return max(8.0, wide / max(1.0, measure(text, face, 100) - tight) * 100)

    def wide(self, line: TextClip) -> float:
        """How long a line of text is, in pixels."""
        from pathlib import Path

        from cai.text.fonts import measure, resolve

        found = line.curves.get("weight")
        face = resolve(line.font, line.size, found.values[0] if found else None, None, Path())
        letters = max(0, len(line.text) - 1)
        return measure(line.text, face, line.size) + line.track * line.size * letters
