"""One style for a whole film: its colours, lettering, light and texture, kept in one place."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from cai.checks import color, invalid, number
from cai.errors import unknown_name
from cai.looks.names import LOOKS

if TYPE_CHECKING:
    from cai.project import Project


_FOLDER = Path(__file__).parent / "surfaces"
SURFACES = {
    "rust": "Metal that has rusted through its paint",
    "streaks": "Painted metal with long dark runs",
    "concrete": "A stained concrete wall",
    "slabs": "Clean concrete slabs with bolt holes",
    "earth": "Dry earth, cracked open",
    "paint": "A painted wall that peels",
    "plaster": "Smooth plaster, almost flat",
    "scraped": "A floor scraped down through its paint",
    "marble": "Split marble",
    "leather": "Worn hide, soft and cloudy",
    "metal": "Scratched metal plates",
    "flaking": "A wall that falls off in flakes",
    "crackle": "Fine deep cracks all over",
    "asphalt": "A road with cracks",
}
LETTERS = ("", "steel", "gold", "worn")
# What metal reflects, from top to bottom.
STEEL = "#F6F8FA #AEB8C2 #5C6772 #14181D #6F7A85 #D9E0E6 #FFFFFF #8C97A2 #23282E"

GOLD = "#FFF3C4 #E0A83A #7A4A0C #2A1503 #B57A1E #FFE7A0 #FFFFFF #A86E18 #3A1E04"


@dataclass(frozen=True)
class Flip:
    """What a performer and the space behind them turn into for a few frames."""

    back: str  # the colour behind them
    tint: str = ""  # colours for the performer, from dark to light, or "" to leave them
    ink: str = ""  # the words, or "" for whichever end of the style can be read on `back`


@dataclass(frozen=True)
class Style:
    """Pass it as Project(style=...). Scenes take their colours and lettering from it.

    The light and texture are put over the whole film, words included, so that everything looks
    as if it was made in one place.
    """

    dark: str = "#09090B"
    light: str = "#F4F1EB"
    accent: str = "#FF5628"
    deep: str = "#1C1C20"  # a dark colour with some hue, for backgrounds in place of black
    second: str = "#8A8A90"  # quieter than the accent, and used less
    flips: tuple[Flip, ...] = ()  # without them they are made from the three colours
    font: str = "Inter"  # a family, or the path of a font file
    weight: float | None = 900  # of large words. None for a font that has only one
    level: float = 0.34  # how bright pictures are made on average
    look: str = ""
    strength: float = 1.0  # of the look
    glow: float = 0  # these five go from 0 to 1
    halation: float = 0
    vignette: float = 0
    grain: float = 0
    wear: float = 0  # how much of the texture shows
    texture: str = ""  # a picture of paper, plastic or dust
    blend: str = "screen"  # for a dark texture. "multiply" is for a light one
    surface: str = ""  # what flat colours behind people and words are made of, by name or path
    letters: str = ""  # what large words are made of: "steel", "gold", "worn" or "" for plain
    shadow: float = 0  # from 0 to 1, that a performer casts on what is behind them
    follows: str = ""  # the folder in references/ that it was learned from

    def __post_init__(self) -> None:
        for name in ("dark", "light", "accent", "deep", "second"):
            color(name, getattr(self, name))
        for flip in self.flips:
            if not isinstance(flip, Flip):
                raise invalid(f"{flip!r} is not a Flip.", 'flips=(Flip("#D60C12"),)')
            for one in (flip.back, *flip.tint.split(), *([flip.ink] if flip.ink else [])):
                color("flip", one)
        if self.look and not self.look.lower().endswith(".cube") and self.look not in LOOKS:
            raise unknown_name("look", self.look, LOOKS)
        for name in ("strength", "glow", "halation", "vignette", "grain", "wear", "shadow"):
            if number(name, getattr(self, name), low=0) > 1:
                raise invalid(f"{name} is {getattr(self, name)}.", "use a share from 0 to 1")
        if self.wear and not self.texture:
            raise invalid("There is no texture to show.", 'texture="assets/paper.jpg"')

        if self.letters not in LETTERS:
            raise unknown_name("letters", self.letters, [name for name in LETTERS if name])
        self.surface_file()

    @classmethod
    def named(cls, name: str, **changes: Any) -> Style:
        """One from the catalogue, such as "blood". See docs/styles.md or `cai list styles`."""
        from cai.styles import STYLES  # it is made of these

        if name not in STYLES:
            raise unknown_name("style", name, STYLES)
        return replace(STYLES[name].style, **changes)

    def surface_file(self, name: str | None = None) -> str:
        """The path of a surface, or "" for none."""
        name = self.surface if name is None else name
        if not name or Path(name).suffix:
            return name
        if name not in SURFACES:
            raise unknown_name("surface", name, SURFACES)
        return str(_FOLDER / f"{name}.jpg")

    def turns(self) -> tuple[Flip, ...]:
        """The flips it was given, or three made from its colours."""
        if self.flips:
            return self.flips
        return (
            Flip(self.accent, f"{self.dark} {self.light}"),
            Flip(self.light, f"{self.dark} {self.accent}"),
            Flip(self.dark, f"{self.light} {self.accent} {self.dark}"),  # a negative
        )

    def palette(self) -> tuple[str, ...]:
        """Its five colours, from dark to light, with the accent in the middle."""
        return self.dark, self.deep, self.accent, self.second, self.light

    def ink_on(self, back: str) -> str:
        """The dark or the light colour, whichever is further from `back`."""
        there = _light(back)
        far = abs(_light(self.dark) - there) > abs(_light(self.light) - there)
        return self.dark if far else self.light

    def finish(self, project: Project) -> None:
        """Put its light over the whole of a project."""
        if self.look:
            project._over_all().look(self.look, self.strength)
        for name in ("halation", "glow"):
            if getattr(self, name):
                project._over_all().fx(name, strength=getattr(self, name))
        if self.vignette:
            project.vignette(self.vignette)
        if self.grain:
            project.grain(self.grain)


def _light(value: str) -> float:
    blue, green, red, _ = color("colour", value)
    return 0.114 * blue + 0.587 * green + 0.299 * red
