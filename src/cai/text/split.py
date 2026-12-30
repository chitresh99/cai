"""Split text into the pieces that can move on their own without breaking its script."""

import re
import unicodedata

# Letters in these change shape beside their neighbours, so a word cannot be taken apart.
_JOINED = ("ARABIC", "SYRIAC", "MONGOLIAN", "NKO", "MANDAIC", "ADLAM", "HANIFI")
_JOINERS = "\u200c\u200d"


def _script(char: str) -> str:
    return unicodedata.name(char, "").split(" ")[0]


def joined(text: str) -> bool:
    """Whether letters connect to each other, as in Arabic."""
    return any(_script(char) in _JOINED for char in text)


def connected(text: str) -> bool:
    """Whether space between letters would tear the writing, as it does along a headline."""
    headline = ("DEVANAGARI", "BENGALI", "GURMUKHI")
    return joined(text) or any(_script(char) in headline for char in text)


def clusters(text: str) -> list[str]:
    """What a reader sees as single letters: a base with its marks, or a whole conjunct."""
    found: list[str] = []
    for char in text:
        extends = unicodedata.category(char)[0] == "M" or char in _JOINERS
        extends = extends or 0x1F3FB <= ord(char) <= 0x1F3FF  # skin tones
        if found and not extends:
            before = found[-1].rstrip(_JOINERS)
            virama = bool(before) and unicodedata.combining(before[-1]) == 9
            extends = (virama and char.isalpha()) or found[-1][-1] == "\u200d"
        if found and extends:
            found[-1] += char
        else:
            found.append(char)
    return found


def rightward(text: str) -> bool | None:
    """Whether text reads left to right, or None if nothing in it says."""
    for char in text:
        kind = unicodedata.bidirectional(char)
        if kind in ("L", "R", "AL"):
            return kind == "L"
    return None


def words(line: str) -> list[tuple[int, int]]:
    """Where each word starts and ends."""
    return [match.span() for match in re.finditer(r"\S+", line)]


def visual_order(line: str) -> list[int]:
    """Indices of a line's words from left to right on screen."""
    base = rightward(line) is not False
    runs: list[tuple[bool, list[int]]] = []
    for i, (first, end) in enumerate(words(line)):
        direction = rightward(line[first:end])
        if direction is None:
            direction = base
        if runs and runs[-1][0] == direction:
            runs[-1][1].append(i)
        else:
            runs.append((direction, [i]))
    ordered = [run if direction else run[::-1] for direction, run in runs]
    return [i for run in (ordered if base else ordered[::-1]) for i in run]
