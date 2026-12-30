"""Turn the words of a command into the values that cai takes."""

import re
import typing
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, fields
from fractions import Fraction
from pathlib import Path
from typing import Any

from cai import ease
from cai.errors import CaiError, unknown_name
from cai.registry import Param
from cai.scenes import Card, Pic
from cai.style import Flip, Style
from cai_cli.film import Args

ON_TIMELINE = {"at", "until", "time", "times", "beats", "flips", "moves", "words"}
_TERM = r"[+-]?(?:\d+\.?\d*|\.\d+)[bfs]?"
_NUMBER = re.compile(rf"{_TERM}(?:[+-](?:\d+\.?\d*|\.\d+)[bfs]?)*")
_COLOR = r"(?:@[a-z]+|#?[0-9A-Fa-f]{6}(?:[0-9A-Fa-f]{2})?)"
_COLORS = re.compile(rf"{_COLOR}(?:[ /]{_COLOR})*")
_COLORED = {"color", "colors", "tint", "accent", "ink", "lit", "paper", "back", "fill", "stroke",
            "background", "dark", "light", "deep", "second", "glow", "foot"}  # fmt: skip
_OPTIONS = re.compile(r":(?=[a-z_]+=)")  # photo.jpg:focus=0.5,0.3:tint=mono
_WORDS = {"text", "words", "label", "big", "small"}  # what is said, and never a colour


@dataclass
class Reader:
    """What values can refer to: the beat, the style, the named pictures and the other items."""

    root: Path
    fps: float = 30
    bpm: float | None = None
    offset: float = 0
    style: Style = field(default_factory=Style)
    pics: Mapping[str, Args] = field(default_factory=dict)
    layer: Callable[[str], Any] | None = None  # an item by name, or None if there is none

    def seconds(self, label: str, word: str, on_timeline: bool = False) -> float:
        """A number, which can be in beats or frames, such as 2b, 4f or 6b+0.1."""
        if not _NUMBER.fullmatch(word):
            raise _bad(label, word, f"--{label} 1.5, or in beats and frames: 2b, 4f, 6b+3f")
        total, beats = 0.0, False
        for term in re.findall(_TERM, word):
            unit = term[-1] if term[-1] in "bfs" else ""
            value = float(term.removesuffix(unit))
            if unit == "b":
                if not self.bpm:
                    raise CaiError(
                        "E007",
                        f"--{label} {word} is in beats, but the film has no beat.",
                        fix="cai set film --bpm 120, or cai beats track.mp3 to find it",
                    )
                value, beats = value * 60 / self.bpm, True
            elif unit == "f":
                value /= self.fps
            total += value
        return round(total + (self.offset if beats and on_timeline else 0), 6)

    def read(self, label: str, kind: Any, words: Sequence[str]) -> Any:
        """The value of an option from its type."""
        kinds = _kinds(kind)
        if type(None) in kinds and list(words) == ["none"]:
            return None
        if any(_is_key(one) for one in kinds):
            return self.moving(label, words)
        many = next((one for one in kinds if _origin(one) in (Sequence, "many")), None)
        if many is not None and not (str in kinds and len(words) == 1 and "," not in words[0]):
            inner = typing.get_args(many)[0]
            return self._list(label, inner, words)
        if len(words) != 1 and str not in kinds and bool not in kinds:
            raise _bad(label, " ".join(words), "one value")
        return self._one(label, kinds, " ".join(words))

    def param(self, param: Param, words: Sequence[str]) -> Any:
        """The value of an option of an effect, a transition or a generator."""
        if isinstance(param.default, bool):
            return self._one(param.name, [bool], " ".join(words))
        if param.numeric:
            return self.moving(param.name, words)
        text = self._one(param.name, [str], " ".join(words))
        if param.names in ("album", "pictures"):
            return ", ".join(self.pics[one][""][0] if one in self.pics else one for one in words)
        if param.names and text in self.pics:
            return self.pics[text][""][0]
        return text

    def moving(self, label: str, words: Sequence[str]) -> Any:
        """A number, keyframes such as 0:1 0.4:1.2:out_expo, or a sound: drop1~bass~1~1.2"""
        if len(words) == 1 and "~" in words[0]:
            return self._signal(label, words[0])
        if len(words) == 1 and ":" not in words[0]:
            return self.seconds(label, words[0])
        keys: list[tuple[Any, ...]] = []
        for word in words:
            parts = word.split(":")
            if len(parts) not in (2, 3):
                raise _bad(label, word, f"--{label} 1.5, or keyframes: --{label} 0:1 0.4:1.2")
            key = self.seconds(label, parts[0]), self.seconds(label, parts[1])
            keys.append((*key, _ease(parts[2])) if len(parts) == 3 else key)
        return keys

    def _signal(self, label: str, word: str) -> Any:
        name, band, *ends = word.split("~")
        sound = self.layer(name) if self.layer else None
        if sound is None or not hasattr(sound, "level") or len(ends) not in (0, 2):
            raise _bad(label, word, "an audio item, a band, and two values: drop1~bass~1~1.2")
        level = sound.level(band or "all")
        return level.map(*(self.seconds(label, one) for one in ends)) if ends else level

    def _list(self, label: str, inner: Any, words: Sequence[str]) -> list[Any]:
        kinds = _kinds(inner)
        if Pic in kinds:
            return [self.pic(label, one) for word in words for one in self._files(word)]
        if any(_origin(one) in (Sequence, "many") for one in kinds):
            deeper = typing.get_args(kinds[0])[0]
            return [self._list(label, deeper, word.split("|")) for word in words]
        found: list[Any] = []
        for word in words:
            if kinds[0] in (int, float):
                for part in word.split(","):
                    found += self._range(label, part) if ".." in part else [
                        self._one(label, kinds, part)
                    ]  # fmt: skip
            else:
                found.append(self._one(label, kinds, word))
        return found

    def _range(self, label: str, word: str) -> list[float]:
        """Times such as 0b..4b, a beat apart, or 0b..4b/0.5b. The last is not one of them."""
        ends, _, step = word.partition("/")
        first, _, last = ends.partition("..")
        low, high = (self.seconds(label, one, label in ON_TIMELINE) for one in (first, last))
        by = self.seconds(label, step or "1b")
        if by <= 0 or high <= low or (high - low) / by > 10_000:
            raise _bad(label, word, "first..last/step, such as 0b..4b/0.5b")
        count = int((high - low) / by - 1e-6) + 1
        return [round(low + i * by, 6) for i in range(count)]

    def _files(self, word: str) -> list[str]:
        """The files of a pattern, or the word itself."""
        path, *more = _OPTIONS.split(word)
        if not re.search(r"[*?]", path):
            return [word]
        found = sorted(str(one.relative_to(self.root)) for one in self.root.glob(path))
        if not found:
            raise CaiError("E001", f"No file matches {path}.", fix="check the folder and pattern")
        return [":".join([one, *more]) for one in found]

    def _one(self, label: str, kinds: Sequence[Any], word: str) -> Any:
        for one in kinds:
            if _origin(one) is tuple and not (str in kinds and "," not in word):
                return self._tuple(label, typing.get_args(one), word)
        if Pic in kinds:
            if Card in kinds and word.startswith("card="):
                return self._made(label, Card, word.removeprefix("card="))
            if str in kinds and word[:1] in ("#", "@"):  # a sheet of colour
                return self._color(word)
            return self.pic(label, word)
        if Flip in kinds:
            return self._made(label, Flip, word)
        layers = [one for one in kinds if isinstance(one, type) and hasattr(one, "__mro__")]
        if any(one.__module__.startswith("cai.") for one in layers):
            made = self.layer(word) if self.layer else None
            if made is not None or str not in kinds:
                if made is None:
                    raise _bad(label, word, "the id of an item above it; cai show lists them")
                return made
        if bool in kinds:
            if word.lower() not in ("true", "false", ""):
                raise _bad(label, word, f"--{label} or --no-{label}")
            return word.lower() != "false"
        if any(_origin(one) is Callable for one in kinds) and str not in kinds:
            return _ease(word)
        if str in kinds:
            return self._text(label, word)
        if Fraction in kinds and "/" in word:
            return Fraction(word)
        value = self.seconds(label, word, label in ON_TIMELINE)
        if int in kinds and float not in kinds:
            if value != round(value):
                raise _bad(label, word, "a whole number")
            return round(value)
        return value

    def _tuple(self, label: str, inner: tuple[Any, ...], word: str) -> Any:
        if len(inner) == 2 and inner[1] is Ellipsis:
            return tuple(self._one(label, _kinds(inner[0]), one) for one in word.split(" "))
        parts = word.split(",", len(inner) - 1)
        if len(parts) != len(inner):
            raise _bad(label, word, f"{len(inner)} values with commas between")
        # Only the first is a time: the others are places, sizes and words.
        return tuple(
            self._one(label if i == 0 else f"{label}'s value", _kinds(one), part)
            for i, (one, part) in enumerate(zip(inner, parts, strict=True))
        )

    def _text(self, label: str, word: str) -> str:
        if label in _WORDS or label.startswith("words"):
            return word.replace("\\n", "\n")
        exact = _COLORS.fullmatch(word)
        if exact and ("@" in word or label in _COLORED):
            return " ".join(self._color(one) for one in re.split(r"[ /]", word))
        return word

    def _color(self, word: str) -> str:
        if word.startswith("@"):
            names = ("dark", "light", "accent", "deep", "second")
            if word[1:] not in names:
                raise unknown_name("colour", word, [f"@{name}" for name in names])
            return str(getattr(self.style, word[1:]))
        return word if word.startswith("#") else f"#{word}"

    def pic(self, label: str, word: str) -> Pic:
        """A picture by path or by the name it was given, with options after colons."""
        path, *more = _OPTIONS.split(word)
        options: Args = {}
        if path in self.pics:
            options = {name: words for name, words in self.pics[path].items() if name}
            path = self.pics[path][""][0]
        for one in more:
            name, _, value = one.partition("=")
            options[name] = [value]
        types = {one.name: one.type for one in _pic_fields()}
        for name in options:
            if name not in types:
                raise unknown_name("option of a picture", name, types)
        return Pic(path, **{name: self.read(name, types[name], w) for name, w in options.items()})

    def _made(self, label: str, what: type, word: str) -> Any:
        first, *more = _OPTIONS.split(word)
        names = [one.name for one in fields(what)]
        given = {names[0]: first} | dict(one.split("=", 1) for one in more)
        for name in given:
            if name not in names:
                raise unknown_name(f"option of --{label}", name, names)
        return what(**{name: self._text(name, value) for name, value in given.items()})


def negative(time: str) -> str:
    """A time with every term the other way round."""
    if not _NUMBER.fullmatch(time):
        return time
    signed = time if time[0] in "+-" else f"+{time}"
    return signed.translate(str.maketrans("+-", "-+"))


def shifted(word: str, by: str) -> str:
    """A time moved by another, in the units they were written in. Handles 0b..4b and 1b,0.1"""
    first, comma, rest = word.partition(",")
    if comma and re.search(rf"^{_TERM}$", rest) is None and not _NUMBER.fullmatch(first):
        return word
    if ".." in first:
        ends, slash, step = first.partition("/")
        moved = "..".join(shifted(one, by) for one in ends.split(".."))
        return moved + slash + step + comma + rest
    if not _NUMBER.fullmatch(first):
        return word
    total: dict[str, float] = {}
    for term in re.findall(_TERM, first) + re.findall(_TERM, by):
        unit = term[-1] if term[-1] in "bf" else ""
        total[unit] = total.get(unit, 0) + float(term.rstrip("bfs"))
    left = [f"{round(value, 6):+g}{unit}" for unit, value in total.items() if round(value, 6)]
    return ("".join(left).lstrip("+") or "0") + comma + rest


def _pic_fields() -> tuple[Any, ...]:
    from cai_cli.shapes import pic_options

    return pic_options()


def _kinds(kind: Any) -> list[Any]:
    """The members of a union, or the type alone."""
    import types

    if typing.get_origin(kind) in (typing.Union, types.UnionType):
        return [one for part in typing.get_args(kind) for one in _kinds(part)]
    return [kind]


def _origin(kind: Any) -> Any:
    import collections.abc as abc

    origin = typing.get_origin(kind)
    if origin in (abc.Sequence, abc.Iterable):
        return "many"
    return Callable if origin is abc.Callable else origin


def _is_key(kind: Any) -> bool:
    """Whether this is a list of keyframes, whose third member is an easing."""
    if _origin(kind) != "many":
        return False
    return any(
        _origin(one) is tuple and any(_origin(part) is Callable for part in typing.get_args(one))
        for one in _kinds(typing.get_args(kind)[0])
    )


def _ease(name: str) -> Callable[[float], float]:
    if name not in ease.NAMES:
        raise unknown_name("easing", name, ease.NAMES)
    return getattr(ease, name)


def _bad(label: str, word: str, use: str) -> CaiError:
    return CaiError("E007", f"--{label} cannot use {word!r}.", fix=f"use {use}")
