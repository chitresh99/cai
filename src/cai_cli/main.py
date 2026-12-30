"""The `cai` command: what changes a film is here, and all else goes to the engine."""

import json
import sys
import traceback
from importlib.resources import files
from typing import Any

from cai.cli import main as engine
from cai.errors import CaiError

OWN = ("new", "add", "pic", "fx", "on", "set", "move", "remove", "undo", "show", "do", "help",
       "guide")  # fmt: skip
_ON_A_FILM = ("render", "look", "check", "explain")
_ABOUT = """cai edits films with commands, and with Python where you want it.

  cai guide     how to make a film with commands. Read this first
  cai help      everything that can be added to a film, and every change
  new, add, pic, fx, on, set, move, remove, undo, show, do      make and change a film
  render, look, check, preview      see it. Without a file they use film.json here

The other commands of the engine:
"""


def main() -> None:
    from cai.compile import LOADERS

    words = sys.argv[1:]
    LOADERS[".json"] = _load
    if words and words[0] in OWN:
        sys.exit(_run(words[0], words[1:]))
    if not words or words[0] in ("-h", "--help"):
        print(_ABOUT)
        sys.argv = [sys.argv[0], "--help"]
    elif words[0] in _ON_A_FILM:
        try:
            sys.argv[2:] = _with_film(words[1:])
        except CaiError as error:
            sys.exit(_failed(error, "--json" in words))
    engine()


def _load(path: Any) -> Any:
    from cai_cli.build import load

    return load(path)


def _with_film(words: list[str]) -> list[str]:
    """Put the film where the engine wants a file, unless one was given."""
    from cai_cli.commands import _taken
    from cai_cli.film import find

    given = _taken(words, "--film")
    if given is None and words and not words[0].startswith("-"):
        return words
    if given is None and {"-h", "--help"} & set(words):
        return words
    return [str(find(given)), *words]


def _run(name: str, words: list[str]) -> int:
    plain = "--json" not in words
    words = [word for word in words if word != "--json"]
    try:
        result = _result(name, words)
    except CaiError as error:
        return _failed(error, not plain)
    except Exception as error:
        traceback.print_exc()
        if not plain:
            print(json.dumps({"ok": False, "error": {"code": "internal", "message": repr(error)}}))
        return 3
    print(result["summary"] if plain else json.dumps(result))
    return 0


def _failed(error: CaiError, as_json: bool) -> int:
    print(error, file=sys.stderr)
    if as_json:
        print(json.dumps({"ok": False, "error": error.as_dict()}))
    return 2 if error.code == "E016" else 1


def _result(name: str, words: list[str]) -> dict[str, Any]:
    from cai_cli import commands

    if name == "guide":
        return {"ok": True, "summary": files("cai_cli").joinpath("guide.md").read_text().strip()}
    if name == "help":
        return commands.help_(words)
    if name == "new":
        return commands.new(words)
    given = commands._taken(words, "--film")
    if name in commands.CHANGES:
        return commands.change(name, words, given)
    run = {"undo": commands.back, "show": commands.show, "do": commands.do}[name]
    return run(words, given)
