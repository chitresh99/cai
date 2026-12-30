"""Effects, transitions and generators by name. Finding one loads its code, nothing sooner."""

import inspect
import math
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from importlib import import_module
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import ModuleType
from typing import Annotated, Any, Literal, get_args, get_origin, get_type_hints

from cai.checks import color, invalid
from cai.ease import Curve, Signal, Value, curve
from cai.errors import CaiError, caller_location, unknown_name

BUILT_IN = {
    "effect": (
        *("light", "glitch", "film", "lens", "graphic"),
        *("past", "layout", "space", "material", "dark", "gothic"),
    ),
    "transition": ("moves", "reveals"),
    "generator": (
        "backgrounds",
        "particles",
        "figures",
        "charts",
        "screens",
        "walls",
        "typing",
        "arches",
    ),
}
_FOLDERS = {"effect": "cai.fx", "transition": "cai.transitions", "generator": "cai.generate"}
_LONGEST_HISTORY = 24

Unit = Annotated[float, (0.0, 1.0)]
Positive = Annotated[float, (0.0, math.inf)]
AtLeastOne = Annotated[float, (1.0, math.inf)]
SoundFile = Annotated[str, "sound"]  # a path that starts where the edit's assets do
FontName = Annotated[str, "font"]
Album = Annotated[str, "album"]  # folders and pictures, each kept whole and small
Picture = Annotated[str, "picture"]  # one picture
Pictures = Annotated[str, "pictures"]  # pictures and clips, with commas between


@dataclass(frozen=True)
class Param:
    name: str
    default: Any
    low: float = -math.inf
    high: float = math.inf
    options: tuple[str, ...] = ()
    names: str = (
        ""  # sound, font or pictures, when it is the name of a file that decides the pixels
    )

    @property
    def numeric(self) -> bool:
        return isinstance(self.default, (int, float)) and not isinstance(self.default, bool)

    def describe(self) -> str:
        limits = ""
        if self.options:
            limits = " (" + ", ".join(self.options) + ")"
        elif self.numeric and self.low > -math.inf:
            limits = f" ({self.low:g} to {self.high:g})" if self.high < math.inf else " (0 or more)"
        return f"{self.name}={self.default!r}{limits}"


@dataclass(frozen=True)
class Entry:
    kind: str
    name: str
    function: Callable[..., Any]
    module: str
    file: str
    params: tuple[Param, ...]
    about: str
    version: int
    history: int  # earlier frames it can ask for
    opaque: bool  # whether a picture that fills the frame still does afterwards
    pointwise: bool  # whether each pixel depends only on itself


_entries: dict[tuple[str, str], Entry] = {}
_drawings: dict[tuple[str, str], Entry] = {}  # functions given to p.draw(), by file and name


def effect(
    name: str,
    version: int = 1,
    history: int = 0,
    opaque: bool = False,
    pointwise: bool = False,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Register a function(frame, ctx, ...) as an effect.

    Say `opaque=True` if it never makes a solid picture see-through, which saves drawing what is
    beneath, and `pointwise=True` if each pixel depends only on itself, so that see-through
    layers are given to it with their real colours.
    """
    return _register("effect", name, 2, version, history, opaque, pointwise)


def transition(name: str, version: int = 1) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Register a function(before, after, ctx, t, ...) where t goes from 0 to 1."""
    return _register("transition", name, 4, version, 0, True, False)


def generator(
    name: str, version: int = 1, opaque: bool = False
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Register a function(canvas, frame, ...) that p.draw() finds by name.

    Say `opaque=True` if it fills the frame, unless it is given see-through colours.
    """
    return _register("generator", name, 2, version, 0, opaque, False)


def drawing(function: Callable[..., Any]) -> Entry:
    """The entry of a function(canvas, frame, ...) that an edit passes to p.draw()."""
    if not inspect.isfunction(function) or "<" in function.__qualname__:
        raise invalid(
            f"p.draw() cannot use {getattr(function, '__qualname__', repr(function))}.",
            "define it with `def` at the top of effects.py, where render workers can import it",
        )
    if len(inspect.signature(function).parameters) < 2:
        raise invalid(
            f"{function.__name__}() cannot be drawn with.",
            f"def {function.__name__}(canvas, frame):",
        )
    file = str(Path(inspect.getfile(function)).resolve())
    made = Entry(
        kind="drawing",
        name=function.__name__,
        function=function,
        module=function.__module__,
        file=file,
        params=_params(function, 2),
        about=(inspect.getdoc(function) or "").split("\n")[0],
        version=1,
        history=0,
        opaque=False,
        pointwise=False,
    )
    _drawings[file, function.__name__] = made
    return made


def _register(
    kind: str, name: str, skip: int, version: int, history: int, opaque: bool, pointwise: bool
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    def add(function: Callable[..., Any]) -> Callable[..., Any]:
        if "<" in function.__qualname__:
            raise invalid(
                f'{kind} "{name}" is defined inside another function.',
                "define it at the top of a file, where render workers can import it",
            )
        if not 0 <= history <= _LONGEST_HISTORY:
            raise invalid(f"history is {history}.", f"use 0 to {_LONGEST_HISTORY} frames")
        file = str(Path(inspect.getfile(function)).resolve())
        if not function.__module__.startswith("cai."):
            entries(kind)  # so that a built-in name is not taken by accident
        known = _entries.get((kind, name))
        if known and known.file != file:
            raise invalid(f'There already is a {kind} named "{name}".', "choose another name")
        _entries[kind, name] = Entry(
            kind=kind,
            name=name,
            function=function,
            module=function.__module__,
            file=file,
            params=_params(function, skip),
            about=(inspect.getdoc(function) or "").split("\n")[0],
            version=version,
            history=history,
            opaque=opaque,
            pointwise=pointwise,
        )
        return function

    return add


def _params(function: Callable[..., Any], skip: int) -> tuple[Param, ...]:
    hints = get_type_hints(function, include_extras=True)
    found: list[Param] = []
    for parameter in list(inspect.signature(function).parameters.values())[skip:]:
        if parameter.default is inspect.Parameter.empty:
            raise invalid(f"{parameter.name} has no default.", f"{parameter.name}: float = 1.0")
        hint = hints.get(parameter.name)
        low, high, options, names = -math.inf, math.inf, (), ""
        if get_origin(hint) is Annotated and isinstance(get_args(hint)[1], str):
            names = get_args(hint)[1]
        elif get_origin(hint) is Annotated:
            low, high = get_args(hint)[1]
        elif get_origin(hint) is Literal:
            options = get_args(hint)
        found.append(Param(parameter.name, parameter.default, low, high, options, names))
    return tuple(found)


def entries(kind: str) -> dict[str, Entry]:
    """Every entry of a kind, with the built-in ones loaded."""
    for module in BUILT_IN[kind]:
        import_module(f"{_FOLDERS[kind]}.{module}")
    return {name: entry for (of, name), entry in _entries.items() if of == kind}


def find(kind: str, name: str) -> Entry:
    if (kind, name) not in _entries and name not in entries(kind):
        raise unknown_name(kind, name, entries(kind))
    return _entries[kind, name]


def execute(module: ModuleType, path: Path) -> None:
    """Run a file of the edit's as a module, always from its source.

    Python's cache of compiled files misses a change that is made within a second of the last and
    keeps the length of the file, which an agent does easily.
    """
    kept, sys.dont_write_bytecode = sys.dont_write_bytecode, True
    try:
        exec(compile(path.read_bytes(), str(path), "exec"), module.__dict__)
    finally:
        sys.dont_write_bytecode = kept


def load(kind: str, name: str, module: str, file: str) -> Entry:
    """The same entry inside a render worker, which has not run the edit."""
    if kind == "drawing":
        if (file, name) not in _drawings:
            drawing(getattr(_module(module, file), name))
        return _drawings[file, name]
    if (kind, name) in _entries and _entries[kind, name].file == file:
        return _entries[kind, name]
    if module.startswith("cai."):
        import_module(module)
    else:
        _module(module, file)
    return _entries[kind, name]


def _module(name: str, file: str) -> ModuleType:
    """A file of the edit's, run once however many of its functions are used."""
    known = sys.modules.get(name)
    if known and str(Path(getattr(known, "__file__", None) or "").resolve()) == file:
        return known
    folder = str(Path(file).parent)
    if folder not in sys.path:
        sys.path.insert(0, folder)
    spec = spec_from_file_location(name, file)
    assert spec and spec.loader
    made = module_from_spec(spec)
    sys.modules[name] = made
    execute(made, Path(file))
    return made


def settle(
    entry: Entry, given: Mapping[str, Any], begins: float, ends: float
) -> dict[str, Curve | str | bool]:
    """Check the parameters of a call. Numbers become curves, timed from `begins`."""
    known = {param.name: param for param in entry.params}
    for name in given:
        if name not in known:
            if not known:
                raise CaiError(
                    "E005",
                    f'"{entry.name}" has no parameters, but was given {name}.',
                    fix="leave it out",
                    location=caller_location(),
                )
            raise unknown_name(f'parameter of "{entry.name}"', name, known)
    settled: dict[str, Curve | str | bool] = {}
    for name, param in known.items():
        value = given.get(name, param.default)
        if param.numeric:
            settled[name] = numeric(param, value, begins, ends)
        elif isinstance(param.default, bool):
            settled[name] = bool(value)
        else:
            if param.options and value not in param.options:
                raise unknown_name(name, value, param.options)
            if str(param.default).startswith("#"):
                for one in str(value).replace(",", " ").split() or [value]:  # it may be a list
                    color(name, one)
            settled[name] = str(value)
    return settled


def numeric(param: Param, value: Value | Signal, begins: float, ends: float) -> Curve:
    if isinstance(value, Signal):
        made = value.between(begins, ends)
    else:
        made = curve(param.name, value)
    if min(made.values) < param.low or max(made.values) > param.high:
        top = f" to {param.high:g}" if param.high < math.inf else " or more"
        raise invalid(f"{param.name} cannot be {value!r}.", f"use {param.low:g}{top}")
    return made
