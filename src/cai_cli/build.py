"""Turn a film file into a Project, the same as an edit in Python would make."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from cai.errors import CaiError, unknown_name
from cai.filters import Filtered
from cai.project import Project, asset_root
from cai.style import Style
from cai_cli import shapes
from cai_cli.film import Args, Film, Item, Step, read
from cai_cli.values import Reader

Call = tuple[Callable[..., Any], dict[str, Any]]


def load(path: Path) -> Project:
    """What cai calls for a film.json."""
    return Built(read(path)).project


class Built:
    """A Project, and which of its parts each item made."""

    def __init__(self, film: Film) -> None:
        self.film = film
        self.made: dict[str, list[Any]] = {}
        root = film.path.parent
        self.reader = Reader(root, pics=film.pics, layer=self._layer)
        token = asset_root.set(root)
        try:
            _own_effects(root)
            self.project = self._start()
            for item in film.items:
                self.made[item.id] = self._item(item)
            # Changes come after all items, so that one can be masked by another below it.
            for item in film.items:
                for step in item.then:
                    self._step(item, step)
        finally:
            asset_root.reset(token)

    def _start(self) -> Project:
        given, reader = dict(self.film.options), self.reader
        types = {one.name: one.type for one in shapes.film_options()}
        for name in given:
            if name not in types:
                raise unknown_name("option of the film", name, types)
        for name in ("fps", "bpm", "offset"):  # beats and frames are counted with these
            if name in given:
                setattr(reader, name, float(reader.read(name, types[name], given[name])))
        project = {"size", "fps", "background", "seed", "loudness", "safe_area"}
        where = f"{self.film.path.name}#film"

        def values(which: set[str]) -> dict[str, Any]:
            return {n: reader.read(n, types[n], w) for n, w in given.items() if n in which}

        def start() -> Call:
            look = values(set(given) - project - {"bpm", "offset", "style"})
            if "font" in look and "weight" not in look:
                look["weight"] = _heaviest(look["font"], self.film.path.parent)
            style = None
            if "style" in given:
                style = Style.named(given["style"][0], **look)
            elif look:
                style = Style(**look)
            reader.style = style or Style()
            return Project, {**values(project), "style": style}

        return _located(start, where, 1)

    def _where(self, item: Item) -> tuple[str, int]:
        return f"{self.film.path.name}#{item.id}", self.film.line(item)

    def _layer(self, name: str) -> Any:
        """What an item made, or one part of it, as in frames1.0"""
        base, _, part = name.rpartition(".")
        if part.isdigit() and base in self.made:
            return self._parts(base, int(part))[0]
        found = self.made.get(name)
        return found[0] if found else None

    def _parts(self, name: str, part: int | None) -> list[Any]:
        made = self.made[name]
        if part is None:
            return made
        if not 0 <= part < len(made):
            raise CaiError(
                "E007", f"{name} has no part {part}.", fix=f"use {name}.0 to {name}.{len(made) - 1}"
            )
        return [made[part]]

    def _item(self, item: Item) -> list[Any]:
        shape = shapes.pick("kind", item.kind)

        def make() -> Call:
            values = self._values(shape, item.args, None)
            names = {one.name for one in shape.options}
            if "name" in names - set(values) and item.kind not in ("surface", "cut", "sfx"):
                values["name"] = item.id
            if item.kind == "captions" and str(values.get("words", "")).endswith(".json"):
                values["words"] = _transcript(self.reader.root / values["words"])
            return getattr(self.project, item.kind), values

        made = _located(make, *self._where(item))
        return made if isinstance(made, list) else [] if made is None else [made]

    def _step(self, item: Item, step: Step) -> None:
        shape = shapes.pick("change", step.do)

        able = [one for one in self.made[item.id] if hasattr(one, step.do)]

        def change(part: Any) -> Call:
            if part is None:
                raise CaiError(
                    "E007",
                    f"{step.do} does not suit {item.id}, which is made by {item.kind}.",
                    fix=f"cai help {item.kind} and cai help {step.do} say what they take",
                )
            return getattr(part, step.do), self._values(shape, step.args, part)

        def chosen() -> Call:
            return change(
                next((one for one in self._parts(item.id, step.part) if one in able), None)
            )

        if step.part is not None or not able:
            _located(chosen if step.part is not None else lambda: change(None), *self._where(item))
            return
        for one in able:
            _located(lambda one=one: change(one), *self._where(item))

    def _values(self, shape: shapes.Shape, given: Args, onto: Any) -> dict[str, Any]:
        """Options as Python values. `onto` is the layer that a change is made to."""
        words = dict(given)
        begins = onto.at if isinstance(onto, Filtered) else 0.0
        named = next((one for one in ("what", "name") if one in words), "") if shape.finds else ""
        extra = {one.name: one for one in shapes.more(shape, words[named][0])} if named else {}
        if shape.extra:
            extra = {one.name: one for one in shapes.more(shape, "")}
        own = {one.name: one for one in shape.options}
        length = words.pop("for", None) if "until" in own else None
        values: dict[str, Any] = {}
        for name, typed in words.items():
            if name in own:
                # On a change, +0.1 is counted from where the layer begins.
                late = onto is not None and name in ("at", "until") and typed[0].startswith("+")
                if late:
                    values[name] = begins + self.reader.seconds(name, typed[0])
                else:
                    values[name] = self.reader.read(name, own[name].type, typed)
            elif name in extra:
                values[name] = self.reader.param(extra[name], typed)
            else:
                known = [*own, *extra, *(["for"] if "until" in own else [])]
                raise unknown_name(f"option of {shape.name}", name, known)
        if length:
            starts = values.get("at", values.get("times", [begins]))
            first = starts[0] if isinstance(starts, list) else starts
            values["until"] = first + self.reader.seconds("for", length[0])
        needed = [one.name for one in shape.options if one.needed]
        missing = [f"--{name}" for name in needed if name not in values]
        if missing:
            raise CaiError(
                "E007",
                f"{shape.name} needs {' and '.join(missing)}.",
                fix=f"cai help {shape.name} shows what it takes",
            )
        return values


def _located(ready: Callable[[], Call], name: str, line: int) -> Any:
    """Make the call that `ready` returns so that cai's errors point at the item in the film.

    cai says where an edit went wrong by the nearest file that is not its own.
    """
    space: dict[str, Any] = {}
    try:
        space["call"], space["values"] = ready()
        exec(compile("\n" * (line - 1) + "made = call(**values)", name, "exec"), space)
    except CaiError as error:
        error.location = name
        raise
    return space["made"]


def _heaviest(font: str, root: Path) -> float | None:
    """The boldest a font can be, since not all of them reach the 900 of a plain style."""
    from cai.text.fonts import resolve

    for weight in (900, 800, 700, 600):
        try:
            resolve(font, 100, weight, None, root)
        except CaiError:
            continue
        return weight
    return None


def _transcript(path: Path) -> list[tuple[float, float, str]]:
    """What `cai transcribe FILE --json` printed."""
    from cai.media.files import require

    found = json.loads(require(path).read_text())
    return [(one["start"], one["end"], one["text"]) for one in found["words"]]


def _own_effects(root: Path) -> None:
    """Effects of the project's own, in effects.py beside the film."""
    import sys
    from importlib.util import module_from_spec, spec_from_file_location

    from cai.registry import execute

    path = root / "effects.py"
    if not path.is_file():
        return
    spec = spec_from_file_location("effects", path)
    assert spec is not None
    sys.modules["effects"] = module = module_from_spec(spec)
    execute(module, path)
