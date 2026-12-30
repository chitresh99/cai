"""The film file: what the commands change. Values are kept as they were typed."""

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from cai.errors import CaiError
from cai.files import complete

VERSION = 1
UNDO = 50  # earlier states that are kept
Args = dict[str, list[str]]  # by option, the words typed for it


@dataclass
class Step:
    """One change to an item, such as an effect."""

    do: str
    args: Args = field(default_factory=dict)
    part: int | None = None  # of the layers an item is made of, or all of them


@dataclass
class Item:
    id: str
    kind: str
    args: Args = field(default_factory=dict)
    then: list[Step] = field(default_factory=list)


@dataclass
class Film:
    path: Path
    options: Args = field(default_factory=dict)
    pics: dict[str, Args] = field(default_factory=dict)
    items: list[Item] = field(default_factory=list)

    def item(self, name: str) -> Item:
        from cai.errors import unknown_name

        for one in self.items:
            if one.id == name:
                return one
        if not self.items:
            raise CaiError("E005", f"There is no {name!r}. The film is empty.", fix="cai add ...")
        raise unknown_name("item", name, [one.id for one in self.items])

    def line(self, item: Item) -> int:
        """Where an item is in the file, for errors."""
        return 5 + len(self.pics) + self.items.index(item)

    def text(self) -> str:
        """JSON with a line for each thing, so that a change is a small diff."""

        def rows(found: list[str]) -> str:
            return "".join(f"\n  {row}{',' * (i + 1 < len(found))}" for i, row in enumerate(found))

        pics = [f"{json.dumps(name)}: {_packed(args)}" for name, args in self.pics.items()]
        items = []
        for item in self.items:
            then = [
                {"do": step.do}
                | ({} if step.part is None else {"part": step.part})
                | {"args": _short(step.args)}
                for step in item.then
            ]
            made = {"id": item.id, "add": item.kind, "args": _short(item.args)}
            items.append(json.dumps(made | ({"then": then} if then else {}), ensure_ascii=False))
        return (
            f'{{"cai": {VERSION},\n "film": {_packed(self.options)},\n "pics": {{{rows(pics)}\n }},'
            f'\n "items": [{rows(items)}\n ]}}\n'
        )

    def save(self) -> None:
        """Write the file, and remember what was there for `cai undo`."""
        old = self.path.read_text() if self.path.exists() else None
        new = self.text()
        if old == new:
            return
        if old is not None:
            _write(_history(self.path), json.dumps([*_earlier(self.path), old][-UNDO:]))
        _write(self.path, new)


def _short(args: Args) -> dict[str, Any]:
    return {name: words[0] if len(words) == 1 else words for name, words in args.items()}


def _packed(args: Args) -> str:
    return json.dumps(_short(args), ensure_ascii=False)


def _write(path: Path, text: str) -> None:
    with complete(path) as partial:
        partial.write_text(text)


def _history(path: Path) -> Path:
    return path.with_name(f".{path.stem}.undo.json")


def _earlier(path: Path) -> list[str]:
    try:
        return list(json.loads(_history(path).read_text()))
    except (OSError, ValueError):
        return []


def undo(path: Path) -> int:
    """Go back one change. Returns how many more there are."""
    earlier = _earlier(path)
    if not earlier:
        raise CaiError("E007", "There is nothing to undo.", fix="cai show prints the film as it is")
    _write(path, earlier.pop())
    _write(_history(path), json.dumps(earlier))
    return len(earlier)


def _long(args: Any) -> Args:
    """Options from the file, where a person may have written a number or true."""

    def word(value: Any) -> str:
        return str(value).lower() if isinstance(value, bool) else str(value)

    return {
        str(name): [word(one) for one in (value if isinstance(value, list) else [value])]
        for name, value in dict(args).items()
    }


def read(path: Path) -> Film:
    if not path.is_file():
        raise CaiError("E008", f"There is no film at {path}.", fix="make one: cai new my-film")
    try:
        found = json.loads(path.read_text())
        if found["cai"] > VERSION:
            raise CaiError("E008", f"{path.name} was made by a newer cai.", fix="update cai")
        items = [
            Item(
                str(one["id"]),
                str(one["add"]),
                _long(one.get("args", {})),
                [
                    Step(str(step["do"]), _long(step.get("args", {})), step.get("part"))
                    for step in one.get("then", [])
                ],
            )
            for one in found["items"]
        ]
        pics = {str(name): _long(args) for name, args in found.get("pics", {}).items()}
        return Film(path, _long(found.get("film", {})), pics, items)
    except (KeyError, TypeError, ValueError, AttributeError) as error:
        raise CaiError(
            "E008",
            f"{path.name} is not a film file: {type(error).__name__}: {error}",
            fix="cai undo, or correct it by hand",
        ) from error


def find(given: str | None) -> Path:
    """The film to work on: --film, CAI_FILM, or film.json here."""
    path = Path(given or os.environ.get("CAI_FILM") or "film.json")
    if path.is_dir():
        path = path / "film.json"
    if not path.is_file():
        near = sorted(str(one) for one in Path().glob("*/film.json"))
        fix = f"add --film {near[0]}" if near else "make one with cai new my-film"
        raise CaiError("E008", f"There is no film at {path}.", fix=fix)
    return path.resolve()
