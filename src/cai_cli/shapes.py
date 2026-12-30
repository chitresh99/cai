"""What can be added and changed, read from cai itself, so that a new scene is a new command."""

import inspect
import typing
from collections.abc import Callable
from dataclasses import dataclass, fields
from functools import cache
from typing import Any

from cai.boxes import BoxClip, boxes
from cai.drawing import DrawClip
from cai.errors import unknown_name
from cai.filters import Adjustment
from cai.layer import Layer, VideoClip
from cai.project import Project
from cai.registry import Param, drawing, find
from cai.scenes import Card, Pic
from cai.sound import AudioClip, Effect
from cai.style import Flip, Style
from cai.text.clip import TextClip

# These answer a question, or are for code only.
_NOT_KINDS = {"transcribe", "size_for", "wide"}
_NOT_STEPS = {"follow", "axes", "beats", "downbeats", "hits", "section"}
_NAMED = {"draw": "generator", "fx": "effect", "cut": "transition"}  # what their name finds
_KNOWN = {
    "VideoClip": VideoClip,
    "TextClip": TextClip,
    "DrawClip": DrawClip,
    "Layer": Layer,
    "Project": Project,
    "AudioClip": AudioClip,
    "Effect": Effect,
    "Pic": Pic,
    "Card": Card,
    "Flip": Flip,
}


@dataclass(frozen=True)
class Option:
    name: str
    type: Any
    default: Any = inspect.Parameter.empty

    @property
    def needed(self) -> bool:
        return self.default is inspect.Parameter.empty


@dataclass(frozen=True)
class Shape:
    """Something with options: a scene, a change, or the film itself."""

    name: str
    about: str
    options: tuple[Option, ...]
    finds: str = ""  # effect, transition or generator, when more options come with its name
    extra: str = ""  # the generator whose options it takes as well


def _hint(function: Callable[..., Any], given: Any) -> Any:
    if not isinstance(given, str):
        return given
    inner = inspect.unwrap(function)
    return eval(given, {**vars(typing), **inner.__globals__, **_KNOWN})  # cai's own annotations


def _shape(name: str, function: Callable[..., Any]) -> Shape:
    options = [
        Option(one.name, _hint(function, one.annotation), one.default)
        for one in inspect.signature(function).parameters.values()
        if one.kind is not one.VAR_KEYWORD and one.name != "self"
    ]
    about = " ".join((inspect.getdoc(function) or "").split("\n\n")[0].split())
    extra = {"wall": "photo_wall", "boxes": "boxes"}.get(name, "")
    return Shape(name, about, tuple(options), _NAMED.get(name, ""), extra)


def _public(owner: type, but: set[str]) -> dict[str, Shape]:
    return {
        name: _shape(name, function)
        for name, function in inspect.getmembers(owner, inspect.isfunction)
        if not name.startswith("_") and name not in but
    }


@cache
def kinds() -> dict[str, Shape]:
    """What `cai add` can add."""
    return _public(Project, _NOT_KINDS)


@cache
def steps() -> dict[str, Shape]:
    """What can be done to an item. Not every one suits every item."""
    found: dict[str, Shape] = {}
    sound = _public(AudioClip, {*_NOT_STEPS, "level"})
    for owner in (Adjustment, BoxClip, DrawClip, TextClip, VideoClip):
        found |= _public(owner, _NOT_STEPS)
    return dict(sorted((sound | found).items()))


@cache
def film_options() -> tuple[Option, ...]:
    """What the film as a whole has: its format, its style and its beat."""
    project = [one for one in _shape("film", Project.__init__).options if one.name != "style"]
    style = [
        Option(one.name, _hint(Style.named, one.type), None)
        for one in fields(Style)
        if one.name != "follows"
    ]
    grid = [Option("style", str, None), Option("bpm", float, None), Option("offset", float, 0.0)]
    return (*project, *grid, *style)


def pic_options() -> tuple[Option, ...]:
    types = typing.get_type_hints(Pic)
    return tuple(
        Option(one.name, types[one.name], Option.default if one.name == "path" else one.default)
        for one in fields(Pic)
    )


def pick(kind: str, name: str) -> Shape:
    known = kinds() if kind == "kind" else steps()
    if name not in known:
        raise unknown_name(kind, name, known)
    return known[name]


def more(shape: Shape, name: str) -> tuple[Param, ...]:
    """The options that come with an effect, a transition or a generator."""
    if shape.finds and not (shape.name == "cut" and name == "hard"):
        return find(shape.finds, name).params
    if shape.extra == "boxes":
        # The clip and what was found in it are filled in by p.boxes().
        return tuple(one for one in drawing(boxes).params if one.name not in ("found", "label"))
    return find("generator", shape.extra).params if shape.extra else ()
