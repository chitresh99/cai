"""Names used by text, without loading anything that draws it."""

from typing import NamedTuple

UNITS = ("block", "line", "word", "char")

# How long each animation takes for one unit, in seconds, and what it moves unless told otherwise.
ANIMATIONS: dict[str, tuple[float, str]] = {
    "fade": (0.25, "block"),
    "rise": (0.35, "word"),
    "drop": (0.4, "word"),
    "slam": (0.25, "block"),
    "pop": (0.3, "word"),
    "slide": (0.35, "line"),
    "type": (0.0, "char"),
    "scramble": (0.4, "char"),
    "flip": (0.35, "char"),
    "stretch": (0.35, "block"),
    "blur_in": (0.4, "block"),
    "wave": (0.3, "char"),
    "outline_fill": (0.6, "block"),
    "glitch_in": (0.35, "block"),
    "glide": (0.25, "word"),
}
STAGGER = {"block": 0.0, "line": 0.12, "word": 0.08, "char": 0.03}


class Style(NamedTuple):
    """How a kind of caption looks unless told otherwise. Sizes are shares of the short side."""

    about: str
    words: int  # at most, in a phrase
    font: str
    weight: float | None
    size: float
    stroke: float  # share of the text size


CAPTIONS = {
    "pop": Style("The word being said jumps and changes colour", 3, "Anton", None, 0.1, 0.09),
    "karaoke": Style("Words take the colour as they are said", 5, "Inter", 800, 0.07, 0.09),
    "box": Style("A coloured box on the word being said", 4, "Inter", 800, 0.07, 0.0),
    "minimal": Style("Plain and small", 7, "Inter", 600, 0.045, 0.0),
    "typed": Style("Written as it is said, by a block", 7, "Inter", 500, 0.045, 0.0),
    "single_word": Style("One large word at a time", 1, "Anton", None, 0.17, 0.08),
}
ALIGN = ("left", "center", "right")
