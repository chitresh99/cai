"""Find fonts by name, and shape text with them. There is never a silent fallback."""

import difflib
import hashlib
import unicodedata
from functools import cache, lru_cache
from pathlib import Path

import skia

from cai.errors import CaiError
from cai.plan import Font
from cai.text.split import rightward

_FOLDER = Path(__file__).parent.parent / "fonts"
BUNDLED = {
    "Anek Devanagari": "AnekDevanagari.ttf",
    "Anton": "Anton.ttf",
    "Archivo": "Archivo.ttf",
    "Baloo 2": "Baloo2.ttf",
    "Bebas Neue": "BebasNeue.ttf",
    "Caveat": "Caveat.ttf",
    "DM Serif Display": "DMSerifDisplay.ttf",
    "Fredoka": "Fredoka.ttf",
    "Inter": "Inter.ttf",
    "JetBrains Mono": "JetBrainsMono.ttf",
    "Playfair Display": "PlayfairDisplay.ttf",
    "Unbounded": "Unbounded.ttf",
}
_FILES = (".ttf", ".otf", ".ttc")
_AXES = {"weight": "wght", "width": "wdth"}
_layout = skia.textlayout
_provider = _layout.TypefaceFontProvider()
_unicode = skia.Unicodes.ICU.Make()


def _plain(name: str) -> str:
    return "".join(name.lower().split())


@cache
def _installed() -> dict[str, str]:
    manager = skia.FontMgr()
    names = [manager.getFamilyName(i) for i in range(manager.countFamilies())]
    return {_plain(name): name for name in names}


def resolve(name: str, size: float, weight: float | None, width: float | None, root: Path) -> Font:
    """The face for a family name or a font file, at a weight and width."""
    bundled = {_plain(family): family for family in BUNDLED}
    if name.lower().endswith(_FILES):
        path = (root / name).resolve()
    elif _plain(name) in bundled:
        path = _FOLDER / BUNDLED[bundled[_plain(name)]]
    elif _plain(name) in _installed():
        return _system(_installed()[_plain(name)], weight, width)
    else:
        known = {**_installed(), **bundled}
        close = [known[key] for key in difflib.get_close_matches(_plain(name), known, n=3)]
        listed = " or ".join(f'"{family}"' for family in close)
        fix = f"use {listed or 'one of ' + ', '.join(BUNDLED)}, or a path to a font file"
        raise CaiError("E004", f'There is no font named "{name}".', fix=fix)
    if not path.is_file():
        raise CaiError("E004", f"There is no font file at {path}.", fix="check the path")
    stat = path.stat()
    family, axes, identity = _read(str(path), stat.st_mtime_ns)
    chosen: dict[str, float] = {}
    if "opsz" in axes:  # finer details at larger sizes
        chosen["opsz"] = min(max(size, axes["opsz"][0]), axes["opsz"][1])
    for label, value in (("weight", weight), ("width", width)):
        if value is None:
            continue
        if _AXES[label] not in axes:
            raise CaiError(
                "E007", f"{family} has only one {label}.", fix=f"leave {label} out, or use Archivo"
            )
        low, high = axes[_AXES[label]]
        if not low <= value <= high:
            raise CaiError(
                "E007",
                f"{family} has no {label} of {value:g}.",
                fix=f"use {low:g} to {high:g}",
            )
        chosen[_AXES[label]] = float(value)
    return Font(family, str(path), 0, tuple(sorted(chosen.items())), identity)


def _system(family: str, weight: float | None, width: float | None) -> Font:
    if width is not None:
        raise CaiError(
            "E007", "width needs a variable font file.", fix="use Archivo, or a path to a font"
        )
    wanted = round(weight or 400)
    face = _match(family, wanted)
    if weight is not None and face.fontStyle().weight() != wanted:
        found = face.fontStyle().weight()
        raise CaiError("E007", f"{family} has no weight {wanted}.", fix=f"use weight={found}")
    digest = hashlib.sha256()
    for tag in face.getTableTags():
        digest.update(repr((tag, face.getTableSize(tag))).encode())
    head = face.getTableData(int.from_bytes(b"head", "big"))
    digest.update(bytes(head) if head else b"")  # holds the font's own checksum
    return Font(family, "", wanted, (), digest.hexdigest())


def _match(family: str, weight: int) -> skia.Typeface:
    upright = skia.FontStyle(weight, 5, skia.FontStyle.kUpright_Slant)
    face = skia.FontMgr().matchFamilyStyle(family, upright)
    if face is None:
        raise CaiError("E004", f'"{family}" cannot be loaded.', fix="use a bundled font")
    return face


@cache
def _read(path: str, modified: int) -> tuple[str, dict[str, tuple[float, float]], str]:
    """A file's family, its axes, and a hash of its contents."""
    face = skia.Typeface.MakeFromFile(path)
    if face is None:
        raise CaiError("E004", f"{path} is not a font.", fix="use a .ttf or .otf file")
    axes = {
        axis.tag.to_bytes(4, "big").decode(): (axis.min, axis.max)
        for axis in face.getVariationDesignParameters()
    }
    return face.getFamilyName(), axes, hashlib.sha256(Path(path).read_bytes()).hexdigest()


@lru_cache(maxsize=256)
def _load(font: Font) -> tuple[skia.Typeface, str]:
    """The typeface, and the name it is registered under for layout."""
    if not font.path:
        face = _match(font.family, font.weight)
    else:
        face = skia.Typeface.MakeFromFile(font.path)
        if font.axes:
            made = skia.FontArguments.VariationPosition
            places = made.Coordinates(
                [made.Coordinate(int.from_bytes(tag.encode(), "big"), v) for tag, v in font.axes]
            )
            position = made(places)  # has to outlive makeClone
            face = face.makeClone(skia.FontArguments().setVariationDesignPosition(position))
    alias = hashlib.sha256(repr(font).encode()).hexdigest()
    _provider.registerTypeface(face, alias)
    return face, alias


def require_glyphs(font: Font, text: str) -> None:
    face, _ = _load(font)
    needed = {c for c in text if not c.isspace() and unicodedata.category(c) != "Cf"}
    missing = sorted(c for c in needed if not face.unicharToGlyph(ord(c)))
    if not missing:
        return
    others = [
        family
        for family, file in BUNDLED.items()
        if all(
            map(skia.Typeface.MakeFromFile(str(_FOLDER / file)).unicharToGlyph, map(ord, needed))
        )
    ]
    listed = " or ".join(f'"{family}"' for family in others[:3])
    raise CaiError(
        "E004",
        f"{font.family} has no glyph for {' '.join(missing[:8])}",
        fix=f"use font={listed}" if others else "use an installed font or a file that has them",
    )


def cap_height(font: Font, size: float) -> float:
    metrics = skia.Font(_load(font)[0], size).getMetrics()
    return metrics.fCapHeight or -metrics.fAscent * 0.75


def natural_leading(font: Font) -> float:
    metrics = skia.Font(_load(font)[0], 100).getMetrics()
    return (metrics.fDescent - metrics.fAscent) / 100


def paragraph(
    text: str, font: Font, size: float, tracking: float, paint: skia.Paint | None = None
) -> skia.textlayout_Paragraph:
    """One shaped line."""
    style = _layout.TextStyle()
    style.setFontFamilies([_load(font)[1]])
    style.setFontSize(size)
    style.setLetterSpacing(tracking)
    if paint:
        style.setForegroundPaint(paint)
    whole = _layout.ParagraphStyle()
    whole.setTextStyle(style)
    collection = _layout.FontCollection()
    collection.setDefaultFontManager(_provider)
    builder = _layout.ParagraphBuilder.make(whole, collection, _unicode)
    builder.pushStyle(style)
    # Skia lays every line out as left to right unless the text itself says otherwise.
    builder.addText(f"\u202b{text}\u202c" if rightward(text) is False else text)
    made = builder.Build()
    made.layout(1e6)
    return made


@lru_cache(maxsize=20000)
def measure(text: str, font: Font, size: float, tracking: float = 0) -> float:
    """The width of one shaped line, with half of `tracking` at either end."""
    return paragraph(text, font, size, tracking).MaxIntrinsicWidth if text else 0.0
