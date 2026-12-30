"""Break text into lines, and place every piece that can move."""

import math
from collections.abc import Sequence
from dataclasses import dataclass

from cai.errors import CaiError
from cai.plan import Font
from cai.text import split
from cai.text.clip import TextClip
from cai.text.fonts import cap_height, measure, natural_leading

_SAMPLE = 100.0  # size that widths are measured at when choosing a size


@dataclass(frozen=True)
class Piece:
    """Text that moves as one. Positions are in pixels of the text block."""

    text: str
    x: float  # start of the baseline
    y: float
    pivot: tuple[float, float]  # what it turns and grows about
    order: int  # which unit it belongs to, in reading order


@dataclass(frozen=True)
class Block:
    """Laid out lines. It reaches from the top of the first capitals to the last baseline."""

    width: int  # even, so that a centred block sits on whole pixels
    height: int
    size: float
    lines: tuple[Piece, ...]


def arrange(clip: TextClip, fonts: Sequence[Font]) -> list[Block]:
    """The same lines set in each font, in a block wide enough for all of them."""
    size, lines = _break(clip, fonts)
    track = clip.track * size
    widest = max(measure(line, font, size, track) for font in fonts for line in lines) - track
    width = _even(widest)
    leading = clip.leading
    if leading is None:
        plain = all(char.isascii() for char in clip.text)
        leading = 1.1 if plain else max(natural_leading(font) for font in fonts)
    cap = max(cap_height(font, size) for font in fonts)
    height = _even(cap + (len(lines) - 1) * leading * size)
    blocks: list[Block] = []
    for font in fonts:
        placed: list[Piece] = []
        for i, line in enumerate(lines):
            wide = measure(line, font, size, track) - track
            free = {"left": 0.0, "center": 0.5, "right": 1.0}[clip.align] * (width - wide)
            y = round(cap + i * leading * size)
            placed.append(Piece(line, free - track / 2, y, (free + wide / 2, y - cap / 2), order=i))
        blocks.append(Block(width, height, size, tuple(placed)))
    return blocks


def pieces(block: Block, font: Font, tracking: float, by: str) -> list[Piece]:
    """The block's units: everything at once, lines, words or letters."""
    if by == "line":
        return list(block.lines)
    if by == "block":
        middle = block.width / 2, block.height / 2
        return [Piece(line.text, line.x, line.y, middle, 0) for line in block.lines]
    found: list[Piece] = []
    size = block.size
    order = 0
    for line in block.lines:
        half = line.y - line.pivot[1]
        spots = _words(line.text, font, size, tracking)
        for (first, end), x in zip(split.words(line.text), spots, strict=True):
            word = line.text[first:end]
            whole = by == "word" or split.joined(word)
            letters = [word] if whole else split.clusters(word)
            for letter, offset in zip(
                letters, _letters(letters, font, size, tracking), strict=True
            ):
                left = line.x + x + offset
                middle = left + measure(letter, font, size, tracking) / 2, line.y - half
                found.append(Piece(letter, left, line.y, middle, order))
                order += 1
    return found


def _words(line: str, font: Font, size: float, tracking: float) -> list[float]:
    """Where each word of a line starts."""
    spans = split.words(line)
    if all(split.rightward(line[a:b]) is not False for a, b in spans):
        # What comes before a word, with any kerning between them.
        return [
            measure(line[:end], font, size, tracking)
            - measure(line[first:end], font, size, tracking)
            for first, end in spans
        ]
    space = measure(" ", font, size, tracking)
    places = [0.0] * len(spans)
    x = 0.0
    for i in split.visual_order(line):
        places[i] = x
        x += measure(line[slice(*spans[i])], font, size, tracking) + space
    return places


def _letters(letters: list[str], font: Font, size: float, tracking: float) -> list[float]:
    """Where each letter starts within its word."""
    word = "".join(letters)
    widths = [measure(letter, font, size, tracking) for letter in letters]
    ends = [measure("".join(letters[: i + 1]), font, size, tracking) for i in range(len(letters))]
    if split.rightward(word) is False:
        return [ends[-1] - end for end in ends]
    return [end - width for end, width in zip(ends, widths, strict=True)]


def _break(clip: TextClip, fonts: Sequence[Font]) -> tuple[float, list[str]]:
    """The size, and the text of each line."""
    given = [" ".join(line.split()) if clip.wrap_width else line for line in clip.text.split("\n")]
    font = max(fonts, key=lambda one: measure(max(given, key=len), one, _SAMPLE))
    size, limit = clip.size, clip.wrap_width
    if clip.fit_width:
        if len(given) > clip.max_lines:
            raise CaiError(
                "E007",
                f"The text already has {len(given)} lines.",
                fix=f"use max_lines={len(given)}, or take out the line breaks",
            )
        # The narrowest column at a sample size that keeps to the number of lines.
        wide = max(measure(line, font, _SAMPLE, clip.track * _SAMPLE) for line in given)
        low, high = 0.0, 1.02 * wide + 1  # word by word can add up to a little more
        lines = given
        for _ in range(40):
            middle = (low + high) / 2
            fitted = _fill(given, font, _SAMPLE, clip.track, middle)
            if fitted is not None and len(fitted) <= clip.max_lines:
                high, lines = middle, fitted
            else:
                low = middle
        # These lines are final. Measured again at the new size, a word can round up past them.
        widest = max(measure(line, font, _SAMPLE, clip.track * _SAMPLE) for line in lines)
        return math.floor(clip.fit_width / widest * _SAMPLE * 10) / 10, lines
    if limit is None:
        return size, given
    lines = _fill(given, font, size, clip.track, limit)
    while lines is None and clip.spoken:  # nobody chose which words these are
        size = math.floor(size * 0.95)
        lines = _fill(given, font, size, clip.track, limit)
    if lines is None:
        words = clip.text.split()
        longest = max(words, key=lambda word: measure(word, font, size, clip.track * size))
        smaller = size * limit / measure(longest, font, size, clip.track * size)
        raise CaiError(
            "E007",
            f'"{longest}" is wider than the {limit:g} pixels lines are wrapped at.',
            fix=f"size={math.floor(smaller)}, or fit(width={limit:g}, max_lines=...)",
        )
    return size, lines


def _fill(
    given: list[str], font: Font, size: float, track: float, limit: float
) -> list[str] | None:
    """Put as many words on each line as fit. None if a word is too wide by itself."""
    lines: list[str] = []
    space = measure(" ", font, size, track * size)
    for line in given:
        used, row = 0.0, list[str]()
        for word in line.split():
            wide = measure(word, font, size, track * size)
            if wide > limit:
                return None
            if row and used + space + wide > limit:
                lines.append(" ".join(row))
                used, row = 0.0, []
            used += wide + (space if row else 0)
            row.append(word)
        lines.append(" ".join(row))
    return lines


def _even(length: float) -> int:
    return max(2, 2 * math.ceil(length / 2 - 0.01))
