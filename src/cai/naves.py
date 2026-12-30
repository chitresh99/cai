"""Gothic scenes: pictures in pointed arches, and a flight through a cathedral of them."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from cai.checks import invalid, length
from cai.scenes import TINTS, Pic, Shown, _pics

if TYPE_CHECKING:
    from cai.drawing import DrawClip
    from cai.layer import Layer
    from cai.project import Project

ALTAR = ((0.045, 0.16, 0.26, 0.84), (0.34, 0.04, 0.32, 0.96), (0.695, 0.16, 0.26, 0.84))


class Naves:
    """Gothic scenes of a Project. Times are in seconds on the output timeline."""

    @property
    def _church(self) -> Project:
        return cast("Project", self)

    def nave(
        self,
        pics: Sequence[Shown],
        at: float,
        until: float,
        travel: float = 4,
        ratio: float = 0.36,
        jerk: float = 0,
        offset: float = 0,
        line: float = 9,
        edge: str = "",
        tint: str = "",
        z: float = 0,
    ) -> DrawClip:
        """A flight through pointed arches, one inside the other, with a picture in each.

        It passes `travel` arches. jerk=1 jumps from one to the next, so one for each beat lands
        on the beats. `pics` can have a folder in it.
        """
        from cai.media.sheet import expand
        from cai.media.strip import strip
        from cai.project import asset_root

        root = asset_root.get() or Path.cwd()
        shown: list[Pic] = []
        for pic in _pics(pics, "nave"):
            if (root / pic.path).is_dir():
                shown += [Pic(str(file)) for file in expand(pic.path, root)]
            else:
                shown.append(pic)
        if not shown:
            raise invalid("nave has no pictures.", "give files, or a folder that has pictures")
        if tint:
            Pic("", tint=tint)  # which says so when it is not one
        colors = [TINTS.get(pic.tint or tint, pic.tint or tint) for pic in shown]
        path = strip(shown, root, (1200, 1600), colors, False)
        design = self._church.design
        return self._church.draw(
            "nave_flight",
            at,
            until,
            z=z,
            strip=str(path),
            count=len(shown),
            travel=travel,
            ratio=ratio,
            jerk=jerk,
            offset=offset,
            line=line,
            edge=edge or design.light,
            color=design.dark,
        )

    def arches(
        self,
        pics: Sequence[Shown],
        times: Sequence[float],
        until: float,
        places: Sequence[tuple[float, float, float, float]] = ALTAR,
        land: float = 0.16,
        line: float = 5,
        edge: str = "",
        push: float = 0.06,
        z: float = 0,
    ) -> list[Layer]:
        """Pictures in gothic windows, each rising from its foot at one of `times`, and staying.

        `places` are left, top, width and height in shares: an altarpiece of three, unless told
        otherwise. line=0 leaves out the edge.
        """
        shown = _pics(pics, "arches")
        if len(shown) != len(times) or not places:
            raise invalid(f"{len(shown)} pictures have {len(times)} times.", "give one for each")
        length("land", land)
        made: list[Layer] = []
        for i, (pic, at) in enumerate(zip(shown, times, strict=True)):
            x, y, w, h = places[i % len(places)]
            layer = self._church.pic(pic, at, until, z)
            layer.window(x, y, w, h).scale([(0, 1.12), (until - at, 1.12 + push * (until - at))])
            layer.cuts = False
            spot: dict[str, Any] = {"x": x, "y": y, "w": w, "h": h, "land": land}
            layer.mask(self._church.draw("arch", at, until, z=z, **spot))
            made.append(layer)
            if line:
                shade = edge or self._church.design.light
                drawn = self._church.draw("arch", at, until, z=z, line=line, color=shade, **spot)
                made.append(drawn)
        return made
