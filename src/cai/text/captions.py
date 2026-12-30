"""Turn spoken words into text layers: short phrases, each shown while it is said."""

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

from cai.checks import color, invalid, length, number
from cai.ease import out_back
from cai.errors import unknown_name
from cai.text.animate import REST, Look
from cai.text.clip import Color, TextClip
from cai.text.names import CAPTIONS

if TYPE_CHECKING:
    from cai.project import Project

_PAUSE = 0.6  # seconds of silence that end a phrase
_LINGER = 0.25  # how long a phrase stays when nothing follows
_ENDS = (".", "!", "?", "…", "।", "。", "！", "？", "؟")
_TIMES = re.compile(
    r"(?:(\d+):)?(\d+):(\d+)[,.](\d{1,3})\s*-->\s*(?:(\d+):)?(\d+):(\d+)[,.](\d{1,3})"
)


class Word(NamedTuple):
    start: float  # seconds
    end: float
    text: str


@dataclass(frozen=True)
class Spoken:
    """When each word of a caption is said, and how that shows."""

    style: str
    highlight: Color
    starts: tuple[float, ...]  # on the output timeline

    @property
    def on_highlight(self) -> Color:
        """Black or white, whichever is easier to read on the highlight colour."""
        blue, green, red, _ = self.highlight
        bright = 0.114 * blue + 0.587 * green + 0.299 * red > 140
        return (16, 16, 16, 255) if bright else (255, 255, 255, 255)

    def look(self, order: int, now: int, age: float) -> Look | None:
        """A word, when word `now` was begun `age` seconds ago."""
        if self.style in ("minimal", "typed"):
            return REST
        if self.style == "single_word":
            size = 0.7 + 0.3 * out_back(min(1.0, (age + 0.03) / 0.16))
            return Look(wide=size, tall=size)
        if self.style == "karaoke":
            return Look(color=self.highlight) if order <= now else REST
        if order != now:
            return REST
        if self.style == "box":
            return Look(color=self.on_highlight)
        size = 1 + 0.16 * max(0.0, 1 - age / 0.16)
        return Look(wide=size, tall=size, color=self.highlight)


def captions(
    words: str | Iterable[tuple[float, float, str]],
    look: tuple[str, int | None, str | None, str | None, float | None, str],
    when: tuple[float, float, float | None],
    project: "Project",
    root: Path,
) -> list[TextClip]:
    """One text layer for each phrase. `when` is at, start and until, as for the sound."""
    style, most, highlight, font, size, fill = look
    if style not in CAPTIONS:
        raise unknown_name("caption style", style, CAPTIONS)
    usual = CAPTIONS[style]
    most = usual.words if most is None else most
    if not isinstance(most, int) or most < 1:
        raise invalid(f"max_words is {most!r}.", "use a whole number from 1")
    if style == "single_word" and most != 1:
        raise invalid("single_word shows one word at a time.", 'leave max_words out, or use "pop"')
    at, start = number("at", when[0], low=0), number("start", when[1], low=0)
    until = float("inf") if when[2] is None else length("until", when[2])
    usually = fill if style == "typed" else "#FFE600"
    marked = color("highlight", highlight or usually)
    cues = read_srt(root / words) if isinstance(words, str) else [_checked(words)]
    frame = 1 / float(project.fps)
    phrases = [
        phrase for cue in cues for phrase in group(_moved(cue, at - start, at, until, frame), most)
    ]
    if not phrases:
        raise invalid(
            "There are no words to show between these times.",
            "give at= and start= the values the sound has, and check the words",
        )
    width, height = project.size
    _, below, sides = project.safe_area
    short = min(width, height)
    made: list[TextClip] = []
    for i, phrase in enumerate(phrases):
        first = phrase[0].start
        ends = phrase[-1].end + _LINGER
        if i + 1 < len(phrases):  # stay until the next, unless there is a pause
            following = phrases[i + 1][0].start
            ends = following if following - phrase[-1].end < _PAUSE else min(ends, following)
        clip = TextClip(
            " ".join(word.text for word in phrase),
            first,
            max(first + frame, min(ends, until)),
            font or usual.font,
            size or round(short * usual.size),
            fill,
            0,
            "caption",
        )
        clip.axes(usual.weight if font is None else None, None)
        clip.wrap(width=round(width * (1 - 2 * sides) * 0.94))
        if usual.stroke:
            clip.stroke("#000000", round(clip.size * usual.stroke, 1))
        if style != "typed":  # which has a plate
            clip.shadow(dy=clip.size * 0.05, blur=clip.size * 0.14, color="#000000AA")
        clip.place("bottom", dy=-round(height * (below + 0.05)))
        clip.spoken = Spoken(style, marked, tuple(word.start for word in phrase))
        made.append(clip)
    return made


def _checked(words: Iterable[tuple[float, float, str]]) -> list[Word]:
    found: list[Word] = []
    for word in words:
        if not isinstance(word, (tuple, list)) or len(word) != 3 or not isinstance(word[2], str):
            raise invalid(
                f"{word!r} is not a word.", 'use (start, end, text), as in (0.2, 0.5, "hi")'
            )
        start, end = number("start", word[0], low=0), number("end", word[1], low=0)
        if end < start:
            raise invalid(f'"{word[2]}" ends before it starts.', f"use an end from {start:.3f}")
        found += spread(start, end, word[2])
    return sorted(found, key=lambda word: word.start)


def spread(start: float, end: float, text: str) -> list[Word]:
    """Divide a time between the words said in it, by how long they are."""
    parts = text.split()
    total = sum(len(part) + 1 for part in parts)
    found: list[Word] = []
    done = 0
    for part in parts:
        first = start + (end - start) * done / total
        done += len(part) + 1
        found.append(Word(first, start + (end - start) * done / total, part))
    return found


def read_srt(path: Path) -> list[list[Word]]:
    """The words of each subtitle in an .srt file. Their times within it are estimates."""
    from cai.media.files import require

    path = require(path.resolve())
    if path.suffix.lower() != ".srt":
        raise invalid(f"{path.name} is not an .srt file.", "p.captions(p.transcribe(...))")
    text = path.read_text("utf-8-sig", errors="replace").replace("\r\n", "\n")
    found: list[list[Word]] = []
    marks = list(_TIMES.finditer(text))
    for i, mark in enumerate(marks):
        last = marks[i + 1].start() if i + 1 < len(marks) else len(text)
        said = text[mark.end() : last]
        if i + 1 < len(marks):  # the number of the next subtitle comes before its time
            said = re.sub(r"\n\s*\d+\s*$", "", said)
        said = re.sub(r"<[^>]*>|\{\\[^}]*\}", "", said)
        first, end = _seconds(mark.groups()[:4]), _seconds(mark.groups()[4:])
        if said.strip() and end > first:
            found.append(spread(first, end, said))
    if not found:
        raise invalid(f"There are no subtitles in {path.name}.", "check that it is an .srt file")
    return sorted(found, key=lambda cue: cue[0].start)


def _seconds(parts: Sequence[str | None]) -> float:
    hours, minutes, seconds, rest = parts
    whole = int(hours or 0) * 3600 + int(minutes or 0) * 60 + int(seconds or 0)
    return whole + int((rest or "0").ljust(3, "0")) / 1000


def _moved(
    words: Sequence[Word], shift: float, at: float, until: float, frame: float
) -> list[Word]:
    """Words on the output timeline, leaving out those that are not heard.

    Each starts at least a frame after the one before, so that every word is seen.
    """
    found: list[Word] = []
    for word in words:
        start, end = word.start + shift, word.end + shift
        if end <= at or start >= until:
            continue
        start = max(start, at, found[-1].start + frame if found else 0)
        if start < until:
            found.append(Word(start, max(end, start + frame), word.text))
    return found


def group(words: Sequence[Word], most: int) -> list[list[Word]]:
    """Phrases of at most `most` words, which also end at a pause or the end of a sentence."""
    found: list[list[Word]] = []
    for word in words:
        last = found[-1] if found else []
        full = not last or len(last) >= most
        if full or last[-1].text.endswith(_ENDS) or word.start - last[-1].end >= _PAUSE:
            found.append([word])
        else:
            last.append(word)
    return found
