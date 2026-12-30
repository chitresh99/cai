"""Everything that can be used by name, for `cai list`."""

from pathlib import Path
from typing import Any

from cai.audio.names import DRUMS, SECTIONS, SOUNDS
from cai.ease import NAMES
from cai.errors import unknown_name
from cai.filters import BLENDS
from cai.looks.names import GRADE, LOOKS
from cai.registry import BUILT_IN, entries
from cai.style import SURFACES
from cai.styles import STYLES
from cai.text.names import ANIMATIONS, CAPTIONS, UNITS

_USE = {
    "styles": 'Project(style=Style.named("blood"))',
    "surfaces": 'p.surface("#D8120C", 0, 2, "rust")',
    "effects": 'layer.fx("glow", radius=30)',
    "looks": 'layer.look("bleach", strength=0.6)',
    "transitions": 'p.cut(2.0, "whip", duration=0.2)',
    "generators": 'p.draw("confetti", at=2.0, until=5.0, count=200)',
    "captions": 'p.captions(words, style="pop")',
    "animations": 'title.animate("slam", by="word")',
    "easings": "ease=ease.out_expo",
    "fonts": 'p.text("HI", at=0, until=1, font="Anton")',
    "sounds": 'p.sfx("whoosh", at=2.0)',
    "music": 'p.music("build:8 drop:16", bpm=120)',
    "blends": 'layer.blend("screen")',
}


def listing(kind: str | None) -> dict[str, Any]:
    if kind is not None and kind not in _USE and f"{kind}s" in _USE:
        kind = f"{kind}s"
    if kind is not None and kind not in _USE:
        raise unknown_name("kind", kind, _USE)
    found = {name: _of(name) for name in _USE if kind in (None, name)}
    lines: list[str] = []
    for name, items in found.items():
        lines += ["", f"{name.upper()}  {_USE[name]}"]
        if kind is None and name in (
            "effects",
            "styles",
            "transitions",
            "generators",
        ):  # parameters only when asked for
            lines += [f"  {item['name']:18} {item['about']}" for item in items]
            continue
        for item in items:
            lines.append(f"  {item['name']:18} {item.get('about', '')}".rstrip())
            lines += [f"  {'':18}   {parameter}" for parameter in item.get("parameters", [])]
    if kind is None:
        lines += ["", "Add a kind, as in `cai list effects`, to see parameters."]
    return {"items": found, "summary": "\n".join(lines[1:])}


def _of(kind: str) -> list[dict[str, Any]]:
    if kind in ("effects", "transitions", "generators"):
        single = kind.removesuffix("s")
        made = [
            {
                "name": entry.name,
                "group": entry.module.rsplit(".", 1)[-1],
                "about": entry.about,
                "parameters": [param.describe() for param in entry.params],
            }
            for entry in entries(single).values()
        ]
        if single == "transition":
            about = "A plain cut, the same as writing nothing."
            made.insert(0, {"name": "hard", "group": "moves", "about": about, "parameters": []})
        order = BUILT_IN[single]  # and effects written for one edit after those
        return sorted(
            made, key=lambda one: order.index(one["group"]) if one["group"] in order else 99
        )
    if kind == "styles":
        return [
            {
                "name": name,
                "about": one.mood,
                "parameters": [
                    f"colours: {' '.join(one.style.palette())}",
                    f"letters: {one.style.font}, {one.letters}",
                    f"effects: {', '.join(one.effects)}",
                    f"cuts: {', '.join(one.cuts)}",
                    f"avoid: {one.avoid}",
                ],
            }
            for name, one in STYLES.items()
        ]
    if kind == "surfaces":
        return [{"name": name, "about": about} for name, about in SURFACES.items()]
    if kind == "looks":
        grade = [f"{name}={low[0]:g} ({low[1]:g} to {low[2]:g})" for name, low in GRADE.items()]
        looks: list[dict[str, Any]] = [{"name": n, "about": about} for n, about in LOOKS.items()]
        table = {"name": "file.cube", "about": "Any .cube table, by its path"}
        return [*looks, table, {"name": "layer.grade()", "about": "By hand", "parameters": grade}]
    if kind == "captions":
        return [
            {"name": name, "about": f"{style.about}, up to {style.words} at a time"}
            for name, style in CAPTIONS.items()
        ]
    if kind == "animations":
        return [
            {"name": name, "about": f"{seconds:g}s for each {unit} unless told otherwise"}
            for name, (seconds, unit) in ANIMATIONS.items()
        ] + [{"name": "by=", "about": ", ".join(UNITS)}]
    if kind == "fonts":
        folder = Path(__file__).parent / "fonts"
        names = sorted(path.stem for path in folder.glob("*.ttf"))
        spoken = [_spaced(name) for name in names]
        return [{"name": n, "about": "bundled"} for n in spoken] + [
            {"name": "any other", "about": "an installed family, or the path of a font file"}
        ]
    if kind == "sounds":
        return [{"name": n, "about": f"{seconds:g}s"} for n, seconds in SOUNDS.items()]
    if kind == "music":
        drums = {"name": "drums=", "about": ", ".join(DRUMS)}
        return [{"name": n, "about": about} for n, about in SECTIONS.items()] + [drums]
    extra = ("bezier(x1, y1, x2, y2)", "spring(stiffness, damping)")
    return [{"name": name} for name in (BLENDS if kind == "blends" else (*NAMES, *extra))]


def _spaced(name: str) -> str:
    """AnekDevanagari as Anek Devanagari, but JetBrainsMono and DMSerif as they are known."""
    known = {"JetBrainsMono": "JetBrains Mono", "DMSerifDisplay": "DM Serif Display"}
    if name in known:
        return known[name]
    made = ""
    for before, letter in zip(" " + name, name, strict=False):
        starts = (letter.isupper() or letter.isdigit()) and before.islower()
        made += f" {letter}" if starts else letter
    return made
