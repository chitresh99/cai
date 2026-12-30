"""Scenes of many pictures at speed: rushing columns, slices, piles, and words over them."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, cast

from cai.checks import invalid, length, number
from cai.errors import unknown_name
from cai.scenes import TINTS, Pic, Shown, _pics

if TYPE_CHECKING:
    from cai.drawing import DrawClip
    from cai.layer import VideoClip
    from cai.project import Project
    from cai.text.clip import TextClip

_QUICK = 0.1  # seconds a piece takes to reach its place
LAYOUTS: dict[str, tuple[tuple[float, float, float, float], ...]] = {
    "pair": ((0.06, 0.0, 0.20, 1.0), (0.62, 0.12, 0.30, 0.62)),
    "cross": ((0.30, 0.0, 0.16, 1.0), (0.50, 0.30, 0.44, 0.40)),
    "far": ((0.04, 0.22, 0.38, 0.50), (0.74, 0.0, 0.18, 1.0)),
    "three": ((0.10, 0.0, 0.24, 1.0), (0.38, 0.0, 0.24, 1.0), (0.66, 0.0, 0.24, 1.0)),
    "band": ((0.0, 0.22, 1.0, 0.50),),
    "centre": ((0.27, 0.16, 0.46, 0.60),),
    "tall": ((0.38, 0.0, 0.24, 1.0),),
    "row": tuple((0.02 + i * 0.194, 0.30, 0.184, 0.40) for i in range(5)),
}


class Rushes:
    """More scenes of a Project. Times are in seconds on the output timeline."""

    @property
    def _film(self) -> Project:
        return cast("Project", self)

    def rush(
        self,
        pics: Sequence[Shown],
        at: float,
        until: float,
        columns: int = 4,
        travel: float = 9000,
        sideways: bool = False,
        settle: bool = True,
        gap: float = 10,
        offset: float = 0,
        tint: str = "",
        accent: str = "",
        every: int = 6,
        z: float = 0,
    ) -> DrawClip:
        """Columns of pictures that fly past, every other one the opposite way, and brake hard.

        `pics` can have a folder in it. `tint` colours all of them, and `accent` every sixth, or
        as `every` says. sideways=True makes rows, and one row is a camera thrown sideways.
        """
        from cai.media.sheet import expand
        from cai.media.strip import strip
        from cai.project import asset_root

        root = asset_root.get() or Path.cwd()
        shown: list[Pic] = []
        for pic in _pics(pics, "rush"):
            if (root / pic.path).is_dir():
                shown += [Pic(str(file)) for file in expand(pic.path, root)]
            else:
                shown.append(pic)
        if not shown:
            raise invalid("rush has no pictures.", "give files, or a folder that has pictures")
        if columns < 1 or every < 1:
            raise invalid("columns and every start at 1.", "columns=4, every=6")
        across = self._film.size[1 if sideways else 0] / columns
        size = round(across), round(across * 3 / 4)
        if sideways:
            size = round(across * 4 / 3), round(across)
        colors = [
            accent if accent and i % every == every // 2 else pic.tint or tint
            for i, pic in enumerate(shown)
        ]
        for name in {one for one in colors if one}:
            Pic("", tint=name)  # which says so when it is not one
        colors = [TINTS.get(name, name) for name in colors]
        path = strip(shown, root, size, colors, sideways)
        return self._film.draw(
            "photo_rush",
            at,
            until,
            z=z,
            strip=str(path),
            columns=columns,
            travel=travel,
            sideways=sideways,
            settle=settle,
            gap=gap,
            offset=offset,
            color=self._film.design.dark,
        )

    def slices(
        self,
        pics: Sequence[Shown],
        times: Sequence[float],
        until: float,
        layouts: Sequence[str] = ("pair", "cross", "far", "band", "three"),
        places: Sequence[tuple[float, float, float, float]] = (),
        slide: float = 0.12,
        keep: bool = False,
        z: float = 0,
    ) -> list[VideoClip]:
        """Pieces of pictures that shoot into new places at each of `times`, on nothing.

        Each time takes the next of `layouts`, and the next pictures to fill it. `places`, as
        left, top, width and height in shares, are used one for each time instead. `keep` leaves
        them all until the end.
        """
        shown = _pics(pics, "slices")
        when = _times(times, until)
        for name in layouts:
            if name not in LAYOUTS:
                raise unknown_name("layout", name, LAYOUTS)
        if not places and not layouts:
            raise invalid("slices has nowhere to put them.", 'layouts=["pair", "band"]')
        made: list[VideoClip] = []
        for i, first in enumerate(when):
            last = until if keep or i + 1 == len(when) else when[i + 1]
            each = (places[i % len(places)],) if places else LAYOUTS[layouts[i % len(layouts)]]
            for place in each:
                way = slide * (-1) ** len(made)
                made.append(self._piece(shown[len(made) % len(shown)], first, last, place, way, z))
        return made

    def pile(
        self,
        pics: Sequence[Shown],
        at: float,
        until: float,
        every: float = 1 / 15,
        start: tuple[float, float] = (0.02, 0.05),
        end: tuple[float, float] = (0.67, 0.36),
        size: tuple[float, float] = (0.31, 0.42),
        back: Shown | None = None,
        z: float = 0,
    ) -> list[VideoClip]:
        """Small frames that pile up along a path, one `every` so many seconds.

        `start` and `end` are the left and top of the first and the last, and `size` is that of
        each, all in shares. `back` is one large soft picture behind them.
        """
        shown, step = _pics(pics, "pile"), length("every", every)
        if at + step * (len(shown) - 1) >= until:
            most = int((until - at) / step)
            raise invalid(f"{len(shown)} frames do not fit.", f"use {most}, or a smaller every")
        made: list[VideoClip] = []
        if back is not None:
            large = self._film.shot(back, at, until, 0, 0.1, 1.3, z)
            made.append(large.fx("blur", radius=18).grade(exposure=-1.6))
        for i, pic in enumerate(shown):
            share = i / max(1, len(shown) - 1)
            x, y = (a + (b - a) * share for a, b in zip(start, end, strict=True))
            made.append(self._piece(pic, at + i * step, until, (x, y, *size), 0.04, z))
        return made

    def _piece(
        self,
        pic: Shown,
        at: float,
        until: float,
        place: tuple[float, float, float, float],
        slide: float,
        z: float,
    ) -> VideoClip:
        """A piece of a picture that shoots into its place and keeps creeping."""
        x, y, w, h = place
        long = until - at
        made, land = self._film.pic(pic, at, until, z), min(_QUICK, long / 2)

        def way(to: float) -> list[tuple[float, float]]:
            return [(0, to - slide), (land, to), (long, to + slide * 0.15)]

        if w > 0.9:
            made.window(way(x), y, w, h)
        else:
            made.window(x, way(y), w, h)
        made.cuts = False
        return made.scale([(0, 1.18), (long, 1.05)])

    def word(
        self,
        text: str,
        at: float,
        until: float,
        size: float = 130,
        x: float = 0,
        y: float = 0,
        color: str = "",
        smear: float = 0.13,
        ghost: float = 0,
        font: str | None = None,
        z: float = 50,
    ) -> list[TextClip]:
        """A word that lands as an upright streak of light, `smear` seconds long.

        Without a colour each part of it is black or white, whichever can be read there. `ghost`
        adds its outline for three frames, that many times as large, in the accent colour.
        """
        design = self._film.design
        family, weight = font or design.font, design.weight

        def line(end: float, large: float, ink: str, depth: float) -> TextClip:
            made = self._film.text(
                text, at, end, font=family, size=large, color=ink, weight=weight, z=depth
            )
            return made.tracking(-0.04)

        made = line(until, size, color or design.light, z).place("center", dx=x, dy=y)
        if smear:
            last = min(until, at + length("smear", smear))
            keys = [(0, size * 2.2), (last - at, 0)]
            made.fx("directional_blur", until=last, length=keys, angle=90)
        if not color:
            made.blend("contrast")
        both = [made]
        if ghost:
            end = min(until, at + 3 / float(self._film.fps))
            both.append(line(end, size * ghost, design.accent, z - 1).place("center").hollow(3))
        return both

    def letters(
        self,
        text: str,
        pics: Sequence[Shown],
        at: float,
        until: float,
        wide: float = 0.92,
        columns: int = 5,
        travel: float = 6000,
        exposure: float = 1.3,
        tint: str = "",
        accent: str = "",
        font: str | None = None,
        z: float = 0,
    ) -> DrawClip:
        """Pictures that rush past inside very large letters, `wide` as a share of the frame."""
        design = self._film.design
        family = font or design.font
        size = self._film.size_for(text, wide * self._film.size[0], family, design.weight)
        line = self._film.text(text, at, until, font=family, size=size, weight=design.weight, z=z)
        line.tracking(-0.05).place("center")
        made = self.rush(pics, at, until, columns, travel, gap=0, tint=tint, accent=accent, z=z)
        return made.mask(line).grade(exposure=number("exposure", exposure))


def _times(times: Sequence[float], until: float) -> list[float]:
    when = [number("time", time, low=0) for time in times]
    if not when or any(b <= a for a, b in zip(when, [*when[1:], until], strict=True)):
        raise invalid("The times are not in order, before until.", "times=[0, 0.1, 0.2]")
    return when
