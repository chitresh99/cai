"""The commands that make and change a film. A change is kept only if the film still works."""

import re
import shlex
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from cai.errors import CaiError, unknown_name
from cai_cli import shapes
from cai_cli.build import Built
from cai_cli.film import Args, Film, Item, Step, find, read, undo
from cai_cli.values import ON_TIMELINE, _kinds, _origin, negative, shifted

Result = dict[str, Any]


def usage(message: str, fix: str) -> CaiError:
    return CaiError("E016", message, fix=fix)


# Reading a command.


def split(words: Sequence[str]) -> tuple[list[str], list[list[str]]]:
    """An item and the changes to it, which begin with a + that stands alone."""
    parts: list[list[str]] = [[]]
    for word in words:
        if word == "+":
            parts.append([])
        else:
            parts[-1].append(word)
    return parts[0], parts[1:]


def options(words: Sequence[str], known: Sequence[shapes.Option], what: str) -> Args:
    """Words as options. Those before the first --option fill the options in their order."""
    types = {one.name: one.type for one in known}
    first: list[str] = []
    found: Args = {}
    into: list[str] = first
    for word in words:
        if re.match(r"--[A-Za-z]", word):
            name, equals, value = word[2:].partition("=")
            name = name.replace("-", "_")
            if f"{name}_" in types:  # a word that Python keeps for itself
                name += "_"
            if name not in types and name.startswith("no_"):
                name, equals, value = name[3:], "=", "false"
            if name in found:
                raise usage(f"--{name} is there twice.", "give it all its values at once")
            into = found[name] = [value] if equals else []
        else:
            into.append(word)
    for name, given in found.items():
        if not given:
            if name in types and bool not in _kinds(types[name]):
                raise usage(f"--{name} has no value.", f"cai help {what} shows what it takes")
            given.append("true")
    left = list(first)
    for one in known:
        if not left:
            break
        if one.name in found:
            continue
        many = any(_origin(kind) == "many" for kind in _kinds(one.type)) and one.type is not str
        # A list takes all that is left, but words that may also be one file take one.
        take = len(left) if many and str not in _kinds(one.type) else 1
        found[one.name], left = left[:take], left[take:]
    if left:
        raise usage(
            f"{what} has no place for {left[0]!r}.", "quote text with spaces, and name options"
        )
    names = [one.name for one in known if one.name in found]
    return {name: found[name] for name in [*names, *(one for one in found if one not in names)]}


def _changes(parts: Sequence[Sequence[str]], part: int | None) -> list[Step]:
    made = []
    for words in parts:
        if not words:
            raise usage("There is nothing after a +.", "add shot a.jpg --at 0 --for 2b + punch")
        shape = shapes.pick("change", words[0])
        made.append(Step(words[0], options(words[1:], shape.options, words[0]), part))
    return made


def _target(film: Film, name: str) -> tuple[Item, int | None]:
    """An item, or one of the layers it is made of, as in frames1.0"""
    base, _, part = name.rpartition(".")
    if part.isdigit() and any(one.id == base for one in film.items):
        return film.item(base), int(part)
    return film.item(name), None


def _taken(words: list[str], name: str) -> str | None:
    """Take one option of the command itself out of the words."""
    if name not in words:
        return None
    i = words.index(name)
    if i + 1 >= len(words):
        raise usage(f"{name} has no value.", f"{name} something")
    value = words[i + 1]
    del words[i : i + 2]
    return value


# The changes. Each takes a film and words, and returns the names of what it touched.


def add(film: Film, words: list[str]) -> list[str]:
    """add KIND ... [--id NAME] [+ CHANGE ...]"""
    if not words:
        raise usage("Add what?", "cai help lists everything that can be added")
    main, changes = split(words)
    name = _taken(main, "--id")
    kind, rest = main[0], main[1:]
    shape = shapes.pick("kind", kind)
    if kind == "audio":
        for own in ("bpm", "offset"):  # the beat of the track is that of the film
            given = _taken(rest, f"--{own}")
            if given is not None:
                film.options[own] = [given]
    taken = {one.id for one in film.items}
    if name is None:
        count = 1
        while f"{kind}{count}" in taken:
            count += 1
        name = f"{kind}{count}"
    if name in taken:
        raise usage(f"There is a {name!r} already.", f"cai set {name} ..., or another --id")
    if not re.fullmatch(r"[A-Za-z][\w-]*", name):
        raise usage(f"{name!r} cannot be an id.", "use letters, digits, - and _")
    item = Item(name, kind, options(rest, shape.options, kind), _changes(changes, None))
    film.items.append(item)
    return [name]


def pic(film: Film, words: list[str]) -> list[str]:
    """pic NAME FILE [options]"""
    if len(words) < 2 or words[1].startswith("--"):
        raise usage("A picture needs a name and a file.", "cai pic woman faust.mp4 --start 0.8")
    name = words[0]
    if not re.fullmatch(r"[A-Za-z][\w-]*", name):
        raise usage(f"{name!r} cannot be a name.", "use letters, digits, - and _, such as woman")
    found = options(words[1:], shapes.pic_options(), "pic")
    path = found.pop("path")
    film.pics[name] = {"": path, **found}
    return [name]


def fx(film: Film, words: list[str]) -> list[str]:
    """fx ID EFFECT [options]"""
    if len(words) < 2:
        raise usage("An effect needs an item and a name.", "cai fx shot1 woodcut --rough 0.6")
    return on(film, [words[0], "fx", *words[1:]])


def on(film: Film, words: list[str]) -> list[str]:
    """on ID CHANGE [options] [+ CHANGE ...]"""
    if len(words) < 2:
        raise usage("Change what, and how?", "cai on shot1 punch --amount 0.2 + place bottom")
    item, part = _target(film, words[0])
    first, others = split(words[1:])
    item.then += _changes([first, *others], part)
    return [item.id]


def _number(item: Item, word: str) -> int:
    if not word.isdigit() or not 1 <= int(word) <= len(item.then):
        raise usage(f"{item.id} has no change {word}.", f"cai show {item.id} numbers them")
    return int(word) - 1


def set_(film: Film, words: list[str]) -> list[str]:
    """set ID [CHANGE NUMBER] --option value ..., or set film --option value ..."""
    if len(words) < 2:
        raise usage("Set what?", "cai set shot1 --until 4b, or cai set film --bpm 150")
    name, rest = words[0], words[1:]
    without = _taken(rest, "--unset")
    if name == "film":
        args = film.options
        given = options(rest, shapes.film_options(), "film")
    elif name in film.pics:
        args = film.pics[name]
        given = options(rest, shapes.pic_options()[1:], "pic")
    else:
        item = film.item(name)
        args, shape = item.args, shapes.pick("kind", item.kind)
        if rest and not rest[0].startswith("--"):
            step = item.then[_number(item, rest.pop(0))]
            args, shape = step.args, shapes.pick("change", step.do)
        given = options(rest, shape.options, shape.name)
    if "for" in given:
        args.pop("until", None)
    if "until" in given:
        args.pop("for", None)
    args.update(given)
    if without is not None:
        wanted = without.lstrip("-").replace("-", "_")
        if wanted not in args or not wanted:
            raise unknown_name("option that is set", without, [one for one in args if one])
        del args[wanted]
    return [name]


def move(film: Film, words: list[str]) -> list[str]:
    """move ID ... --by TIME, or --to TIME, or --before ID"""
    rest = list(words)
    by, to, before = (_taken(rest, name) for name in ("--by", "--to", "--before"))
    if not rest or (by, to, before) == (None, None, None):
        raise usage("Move what, and where?", "cai move shot1 word1 --by 1b, or --to 4b")
    moved = [film.item(name) for name in rest]
    if to is not None:
        begins = [_begins(one) for one in moved if _begins(one) is not None]
        if not begins:
            raise usage(f"{rest[0]} has no time.", "move something that is on the timeline")
        by = shifted(to, negative(str(begins[0])))
    if by is not None:
        for item in moved:
            _shift(item.args, shapes.pick("kind", item.kind), by)
            for step in item.then:
                _shift(step.args, shapes.pick("change", step.do), by)
    if before is not None:  # what comes later in the film is drawn on top
        after = film.item(before)
        film.items = [one for one in film.items if one not in moved]
        if after not in film.items:
            raise usage("It cannot go before itself.", "name another item")
        place = film.items.index(after)
        film.items[place:place] = moved
    return rest


def _begins(item: Item) -> str | None:
    for name in ("at", "time", "times"):
        if name in item.args:
            return item.args[name][0].partition("..")[0]
    return None


def _shift(args: Args, shape: shapes.Shape, by: str) -> None:
    timed = {
        one.name for one in shape.options if one.name in ON_TIMELINE and "float" in str(one.type)
    }
    for name in timed & set(args):
        args[name] = [
            word if word.startswith("+") else ",".join(shifted(one, by) for one in word.split(","))
            if name in ("times", "beats", "flips")
            else shifted(word, by)
            for word in args[name]
        ]  # fmt: skip


def remove(film: Film, words: list[str]) -> list[str]:
    """remove ID ..., or remove ID CHANGE NUMBER"""
    if not words:
        raise usage("Remove what?", "cai remove shot1, or cai remove shot1 2 for its change 2")
    if len(words) == 2 and words[1].isdigit():
        item = film.item(words[0])
        del item.then[_number(item, words[1])]
        return [item.id]
    for name in words:
        if name in film.pics:
            del film.pics[name]
        else:
            film.items.remove(film.item(name))
    return words


CHANGES: dict[str, Callable[[Film, list[str]], list[str]]] = {
    "add": add,
    "pic": pic,
    "fx": fx,
    "on": on,
    "set": set_,
    "move": move,
    "remove": remove,
}


# Running them.


def checked(film: Film) -> Built:
    """The film as a Project. Raises whatever is wrong with it, and missing files too."""
    from cai.compile import compile_project
    from cai.filters import Adjustment

    built = Built(film)
    if any(not isinstance(layer, Adjustment) for layer in built.project.layers):
        compile_project(built.project, film.path.parent)
    return built


def change(name: str, words: list[str], given: str | None) -> Result:
    film = read(find(given))
    touched = CHANGES[name](film, words)
    built = checked(film)
    film.save()
    kept = [one for one in film.items if one.id in touched]
    lines = [_line(built, one) for one in kept] or [f"{name}: {' '.join(touched)}"]
    return {"ok": True, "changed": touched, "summary": "\n".join(lines)}


def do(words: list[str], given: str | None) -> Result:
    """Many commands at once, one on each line, from a file, or typed in. All of them or none."""
    if len(words) > 1:
        raise usage("do takes one file, or commands on its input.", "cai do < cuts.txt")
    text = sys.stdin.read() if not words or words[0] == "-" else _script(Path(words[0]))
    film = read(find(given))
    touched: list[str] = []
    lines: list[tuple[int, str]] = []
    for number, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("+ ") and lines:  # the changes to an item can have their own lines
            lines[-1] = lines[-1][0], f"{lines[-1][1]} {line}"
        else:
            lines.append((number, line))
    for number, line in lines:
        try:
            parts = shlex.split(line)
            parts = parts[1:] if parts[0] == "cai" else parts
            if parts[0] not in CHANGES:
                raise unknown_name("command", parts[0], CHANGES)
            touched += CHANGES[parts[0]](film, parts[1:])
        except CaiError as error:
            error.location = f"line {number}"
            raise
        except ValueError as error:
            raise CaiError(
                "E016", f"{error}.", fix="close the quote", location=f"line {number}"
            ) from error
    built = checked(film)
    film.save()
    names = list(dict.fromkeys(touched))
    ends = _length(built)
    return {
        "ok": True,
        "changed": names,
        "duration": ends,
        "summary": f"{len(lines)} commands done. The film is {ends:.2f}s, "
        f"with {len(film.items)} items.",
    }


def _script(path: Path) -> str:
    from cai.media.files import require

    return require(path.resolve()).read_text()


def new(words: list[str]) -> Result:
    """new FOLDER [--size wide] [--bpm 150] [--font ...] and the other options of a film"""
    if not words or words[0].startswith("--"):
        raise usage("A film needs a folder.", "cai new my-film --size wide --bpm 150")
    folder = Path(words[0])
    path = folder / "film.json"
    if path.exists():
        raise usage(f"There is a film at {path} already.", "choose another folder")
    film = Film(path.resolve(), options(words[1:], shapes.film_options(), "film"))
    checked(film)
    (folder / "assets").mkdir(parents=True, exist_ok=True)
    film.save()
    return {
        "ok": True,
        "film": str(path),
        "summary": f"Made {path}. Put pictures and sound in {folder}/assets, and run the other "
        f"commands from {folder}, or add --film {folder}",
    }


def back(words: list[str], given: str | None) -> Result:
    left = undo(find(given))
    return {"ok": True, "left": left, "summary": f"Undone. {left} earlier changes are left."}


# Showing.


def show(words: list[str], given: str | None) -> Result:
    film = read(find(given))
    if "--script" in words:
        return {"ok": True, "summary": script(film)}
    built = checked(film)
    items = [film.item(name) for name in words] if words else film.items
    lines = []
    if not words:
        lines.append(f"{film.path}  {_length(built):.2f}s  {_typed(film.options)}")
        lines += [_pic_line(name, args) for name, args in film.pics.items()]
    for item in items:
        lines.append(_line(built, item))
        lines += [f"    {i}  {_step(step)}" for i, step in enumerate(item.then, 1)]
    times = {one.id: _span(built, one) for one in items}
    return {
        "ok": True,
        "duration": _length(built),
        "items": [{"id": one.id, "kind": one.kind, "seconds": times[one.id]} for one in items],
        "summary": "\n".join(lines),
    }


def script(film: Film) -> str:
    """Every command that would make this film again."""
    lines = [f"set film {_typed(film.options)}"] if film.options else []
    lines += [_pic_line(name, args) for name, args in film.pics.items()]
    for item in film.items:
        whole = f"add {_whole(item)} --id {item.id}"
        lines.append("".join([whole, *(f"\n  + {_plain(s)}" for s in item.then if s.part is None)]))
        lines += [f"on {item.id}.{s.part} {_plain(s)}" for s in item.then if s.part is not None]
    return "\n".join(lines)


def _pic_line(name: str, args: Args) -> str:
    more = {one: words for one, words in args.items() if one}
    return f"pic {name} {shlex.quote(args[''][0])} {_typed(more)}".rstrip()


def _plain(step: Step) -> str:
    return f"{step.do} {_in_order(shapes.pick('change', step.do), step.args)}".rstrip()


def _step(step: Step) -> str:
    return _plain(step) + ("" if step.part is None else f"   (part {step.part} only)")


def _whole(item: Item) -> str:
    return f"{item.kind} {_in_order(shapes.pick('kind', item.kind), item.args)}"


def _in_order(shape: shapes.Shape, args: Args) -> str:
    """As a person would type it: what it is about first and without its name."""
    names = [one.name for one in shape.options if one.name in args]
    ordered = {name: args[name] for name in [*names, *(one for one in args if one not in names)]}
    first = shape.options[0] if shape.options else None
    plain = first and first.name in args and first.name not in ON_TIMELINE
    if not first or not plain or any(word.startswith("--") for word in args[first.name]):
        return _typed(ordered)
    if len(args[first.name]) > 1 and "Sequence" not in str(first.type):
        return _typed(ordered)
    return f"{shlex.join(ordered.pop(first.name))} {_typed(ordered)}".rstrip()


def _typed(args: Args) -> str:
    return " ".join(
        f"--{name.rstrip('_').replace('_', '-')} {shlex.join(words)}"
        for name, words in args.items()
    )


def _line(built: Built, item: Item) -> str:
    span = _span(built, item)
    when = f"{span[0]:.2f}-{span[1]:.2f}s" if span else "-"
    parts = len(built.made[item.id])
    many = f"  ({parts} parts)" if parts > 1 else ""
    return f"{item.id}  {when}  {_whole(item)}{many}"


def _span(built: Built, item: Item) -> tuple[float, float] | None:
    layers = [one for one in built.made[item.id] if getattr(one, "until", None) is not None]
    if not layers:
        return None
    return min(one.at for one in layers), max(one.until for one in layers)


def _length(built: Built) -> float:
    return max((one.until for one in built.project.layers), default=0.0)


# Help.


def help_(words: list[str]) -> Result:
    if not words:
        lines = ["ADD  cai add KIND ..."]
        lines += [f"  {one.name:12} {_brief(one.about)}" for one in shapes.kinds().values()]
        lines += ["", "CHANGE  cai on ID CHANGE ..., or after a + when adding"]
        lines += [f"  {one.name:12} {_brief(one.about)}" for one in shapes.steps().values()]
        lines += [
            "",
            "cai help NAME shows the options of one of these, or of an effect, a transition or a "
            "drawing. cai help film and cai help pic too. cai list effects lists those.",
            "cai guide says how it all works.",
        ]
        return {"ok": True, "summary": "\n".join(lines)}
    return {"ok": True, "summary": "\n\n".join(_about(name) for name in words)}


def _brief(about: str) -> str:
    return re.split(r"(?<=[.])\s", about)[0]


def _about(name: str) -> str:
    from cai.registry import entries, find

    if name in ("film", "pic"):
        known = shapes.film_options() if name == "film" else shapes.pic_options()
        about = "The film as a whole." if name == "film" else "A named picture or clip."
        return "\n".join([f"{name}: {about}", *_listed(known)])
    found = []
    for kind, group in (("add", shapes.kinds()), ("change", shapes.steps())):
        if name in group:
            shape = group[name]
            lines = [f"{kind} {name}: {shape.about}", *_listed(shape.options)]
            if shape.finds:
                lines.append(f"  and the options of the {shape.finds}: cai help NAME")
            if shape.extra:
                lines += [f"  --{one.describe()}" for one in shapes.more(shape, "")]
            found.append("\n".join(lines))
    for kind in ("effect", "transition", "generator"):
        if name in entries(kind):
            entry = find(kind, name)
            use = {"effect": "fx", "transition": "cut TIME", "generator": "draw"}[kind]
            lines = [f"{use} {name}: {entry.about}"]
            found.append("\n".join([*lines, *(f"  --{one.describe()}" for one in entry.params)]))
    if not found:
        every = [*shapes.kinds(), *shapes.steps(), "film", "pic"]
        every += [one for kind in ("effect", "transition", "generator") for one in entries(kind)]
        raise unknown_name("name", name, every)
    return "\n\n".join(found)


def _listed(known: Sequence[shapes.Option]) -> list[str]:
    return [
        f"  --{one.name.rstrip('_').replace('_', '-')} {_kind_name(one)}"
        + (" (needed)" if one.needed else "" if one.default is None else _default(one.default))
        for one in known
        if one.name != "name" or one.needed
    ]


def _default(value: Any) -> str:
    """A default as it would be typed."""
    if isinstance(value, (list, tuple)):
        nested = any(isinstance(one, (list, tuple)) for one in value)
        words = [",".join(map(str, one)) for one in value] if nested else map(str, value)
        value = (" " if nested or any(isinstance(one, str) for one in value) else ",").join(words)
    elif callable(value):
        value = value.__name__
    return f"  [{value}]" if value not in ("", None) else ""


def _kind_name(one: shapes.Option) -> str:
    text = str(one.type)
    for long, short in (
        ("Signal", "number or keyframes"),
        ("Callable[[float], float]]]", "number or keyframes"),
        ("Sequence[collections.abc.Sequence", "pictures|with|bars ..."),
        ("Card", "seconds,picture or seconds,card=BIG:small=..."),
        ("tuple[float, float, float, float, str", "left,top,width,height,picture ..."),
        ("Sequence[str | cai.scenes.Pic]", "picture ..."),
        ("Sequence[tuple[float, float, float, float]]", "left,top,width,height ..."),
        ("Sequence[tuple[float, float]]", "time,number ..."),
        ("Sequence[tuple[float, str]]", "time,text ..."),
        ("tuple[float, float, float, float]", "a,b,c,d"),
        ("tuple[float, float, float]", "a,b,c"),
        ("tuple[float, float]", "a,b"),
        ("Flip", "back:tint=...:ink=... ..."),
        ("Pic", "picture"),
        ("Sequence[float]", "number ..."),
        ("Iterable[float]", "time ..."),
        ("Sequence[int]", "number ..."),
        ("Sequence[str]", "text ..."),
        ("Callable[[float]", "easing"),
        ("Clip", "id"),
        ("Layer", "id"),
        ("bool", "(on or off)"),
        ("float", "number"),
        ("int", "number"),
    ):
        if long in text:
            return short
    return "text"
