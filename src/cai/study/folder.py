"""Study a file or a folder, keep the results beside it, and compare a video with them."""

import json
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from typing import Any

from cai.engine import cache
from cai.errors import CaiError, unknown_name
from cai.files import complete
from cai.media.files import require
from cai.study.traits import TRAITS, Study, common, compare

VIDEOS = (".mp4", ".mov", ".mkv", ".webm", ".m4v", ".avi")
IMAGES = (".png", ".jpg", ".jpeg", ".webp")
SOUNDS = (".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg", ".mpeg")
OUTPUT = "study"  # the folder results go in, beside the references
_AT_ONCE = 3


def shared_root() -> Path:
    """The folder named by CAI_REFERENCES, or references/ in a checkout of cai, or else here."""
    named = os.environ.get("CAI_REFERENCES")
    if named:
        return Path(named)
    checkout = Path(__file__).parents[3]
    return (checkout if (checkout / "pyproject.toml").is_file() else Path.cwd()) / "references"


def media(folder: Path) -> list[Path]:
    known = (*VIDEOS, *IMAGES, *SOUNDS)
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in known)


def styles(root: Path) -> list[Path]:
    """Folders of references inside a folder."""
    return sorted(p for p in root.iterdir() if p.is_dir() and p.name != OUTPUT and media(p))


def study(path: Path) -> dict[str, Any]:
    """Study one file, a style, or every style in a folder. Only what is new is measured."""
    path = path.resolve()
    if not path.is_dir():
        require(path)
        if path.suffix.lower() not in (*VIDEOS, *IMAGES, *SOUNDS):
            raise CaiError(
                "E001", f"{path.name} is not a video, an image or a sound.",
                fix=f"use one of {', '.join((*VIDEOS, *IMAGES, *SOUNDS))}",
            )  # fmt: skip
        return {"files": _all([path]), "folder": str(path.parent / OUTPUT)}
    files, inside = media(path), styles(path)
    if not files and not inside:
        raise CaiError(
            "E001", f"There is nothing to study in {path}.", fix="put a few videos you like in it"
        )
    if not files:
        return {"styles": {folder.name: study(folder) for folder in inside}}
    found = _all(files)
    result: dict[str, Any] = {"files": found, "folder": str(path / OUTPUT)}
    videos = {name: one for name, one in found.items() if one["kind"] == "video"}
    if videos:
        result["common"] = {"videos": sorted(videos), **common(videos)}
        _write(path / OUTPUT / "common.json", result["common"])
    result["style"] = _style(path, found)
    notes = path / "notes.md"
    result["notes"] = notes.read_text(encoding="utf-8").strip() if notes.exists() else None
    if inside:
        result["styles"] = {folder.name: study(folder) for folder in inside}
    return result


def _style(folder: Path, found: dict[str, Study]) -> dict[str, Any]:
    """Whether STYLE.md is there, and was written after the last reference came or went."""
    file = folder / "STYLE.md"
    listing = folder / OUTPUT / "files.json"
    before = json.loads(listing.read_text()) if listing.exists() else {}
    names = sorted(found)
    if before.get("names") != names:
        before = {"names": names, "changed": time.time()}
        _write(listing, before)
    newest = max([before["changed"], *(one["added"] for one in found.values())])
    state = "missing" if not file.exists() else "current"
    if file.exists() and file.stat().st_mtime < newest:
        state = "out of date"
    return {"path": str(file), "state": state}


def _all(files: list[Path]) -> dict[str, Study]:
    todo = [file for file in files if _kept(file) is None]
    if len(todo) > 1:
        count = min(_AT_ONCE, len(todo), max(1, (os.cpu_count() or 1) // 2))
        with ProcessPoolExecutor(count, get_context("spawn")) as pool:
            list(pool.map(_study, todo))
    elif todo:
        _study(todo[0])
    made = {file.name: _kept(file) for file in files}
    return {name: one for name, one in made.items() if one is not None}


def _folder(file: Path) -> Path:
    return file.parent / OUTPUT / file.name


def _version(file: Path) -> str:
    return cache.key_of(cache.identify(file), cache.code_version("study", "audio", "looks"))


def _kept(file: Path) -> Study | None:
    """The results of an earlier study, if neither the file nor the way of studying changed."""
    result = _folder(file) / "study.json"
    if not result.exists():
        return None
    found = json.loads(result.read_text())
    return found if found.get("version") == _version(file) else None


def _study(file: Path) -> None:
    import cv2

    # The pictures are so small that more threads only get in each other's way.
    threads = cv2.getNumThreads()
    cv2.setNumThreads(1)
    try:
        _measure(file)
    finally:
        cv2.setNumThreads(threads)


def _measure(file: Path) -> None:
    folder = _folder(file)
    old = folder / "study.json"
    before: dict[str, Any] = json.loads(old.read_text()) if old.exists() else {}
    if folder.exists():
        shutil.rmtree(folder)  # made by an earlier study
    source = cache.identify(file)
    kind = _kind(file)
    found: Study = {"file": file.name, "kind": kind, "version": _version(file), "source": source}
    # A better way of measuring does not make a reference new.
    found["added"] = before["added"] if before.get("source") == source else time.time()
    if kind == "video":
        found |= _video(file, folder)
    elif kind == "image":
        found |= _image(file)
    else:
        found |= _sound(file, folder)
    _write(old, found)


def _kind(file: Path) -> str:
    suffix = file.suffix.lower()
    return "video" if suffix in VIDEOS else "image" if suffix in IMAGES else "sound"


def _video(file: Path, folder: Path) -> dict[str, Any]:
    from cai.study.measure import measure
    from cai.study.scan import scan
    from cai.study.sheets import write

    found, seen = measure(scan(file), file)
    return {**found, "images": [str(path) for path in write(file, seen, folder)]}


def _image(file: Path) -> dict[str, Any]:
    import cv2
    import numpy as np

    from cai.study.color import closest_look, palette, signature
    from cai.study.writing import lines

    image = cv2.imdecode(np.frombuffer(file.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise CaiError("E001", f"{file.name} cannot be read as an image.", fix="save it as PNG")
    height, width = image.shape[:2]
    small = cv2.resize(image, (64, 64), interpolation=cv2.INTER_AREA)
    scale = min(1.0, 360 / min(width, height))
    fine = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    look = signature(small)
    return {
        "size": [width, height],
        "color": {
            "palette": palette(small[None]),
            **{name: round(value, 3) for name, value in look.items()},
            "closest_look": closest_look(look),
        },
        "text": [
            [round(side, 3) for side in (line.left, line.top, line.right, line.bottom)]
            for line in lines(np.asarray(fine, np.uint8))
        ],
        "images": [str(file)],
    }


def _sound(file: Path, folder: Path) -> dict[str, Any]:
    from cai.audio.beats import analyse
    from cai.audio.decode import read
    from cai.beats_image import draw

    found = analyse(file)
    return {
        "duration": round(found.duration, 3),
        "bpm": found.bpm,
        "confidence": found.confidence,
        "beats": found.beats,
        "downbeats": found.downbeats,
        "images": [str(path) for path in draw(read(file), found, folder / "beats.png")],
    }


def _write(path: Path, found: object) -> None:
    with complete(path) as partial:
        partial.write_text(json.dumps(found, indent=1, ensure_ascii=False), encoding="utf-8")


# Comparing.


def compare_with(video: Path, style: str | None) -> dict[str, Any]:
    """Study a finished video, and set it beside the references it was meant to follow."""
    from cai.study.sheets import side_by_side

    video = video.resolve()
    require(video)
    folder = _references(video, style)
    known = study(folder)["files"]
    references = {name: one for name, one in known.items() if one["kind"] == "video"}
    if not references:
        raise CaiError(
            "E001", f"There are no videos in {folder} to compare with.", fix="add a video to it"
        )
    found = study(video)["files"][video.name]
    sheet = _folder(video) / "compare.png"
    rows = [(video.name, video, found["frames"])]
    rows += [(name, folder / name, one["frames"]) for name, one in references.items()]
    side_by_side(rows, sheet)
    traits = compare(found, list(references.values()))
    return {"style": folder.name, "folder": str(folder), "rows": traits, "sheet": str(sheet)}


def _references(video: Path, style: str | None) -> Path:
    """The style named, then the project's own references, then the style the edit names."""
    project = video.parent.parent if video.parent.name == "out" else video.parent
    if style is None:
        own = project / "reference"
        if own.is_dir() and media(own):
            return own
        style = _named(project, video)
    if style is None:
        raise CaiError(
            "E007", "There is no style to compare with.",
            fix="use --style NAME, put videos in the project's reference/ folder, "
            "or set Project(style=...)",
        )  # fmt: skip
    if Path(style).is_dir():
        return Path(style).resolve()
    root = shared_root()
    folder = root / style
    if not folder.is_dir():
        names = [one.name for one in styles(root)] if root.is_dir() else []
        if not names:
            raise CaiError("E005", f"Unknown style {style!r}.", fix=f"put its videos in {folder}")
        raise unknown_name("style", style, names)
    return folder


def _named(project: Path, video: Path) -> str | None:
    """The style in the edit a video was rendered from."""
    from cai.compile import load

    for suffix in ("", "-draft", "-best"):
        edit = project / f"{video.stem.removesuffix(suffix)}.py"
        if edit.is_file():
            return load(edit).style
    edit = project / "edit.py"
    return load(edit).style if edit.is_file() else None


# In words.


def describe(result: dict[str, Any], name: str = "") -> list[str]:
    """What an agent needs to know next."""
    said: list[str] = []
    if name:
        said.append(f"{name}:")
    for file, one in result.get("files", {}).items():
        said.append(f"{file}  {_line(one)}")
    shared = result.get("common")
    if shared and len(shared["videos"]) > 1:
        by_name = {trait.name: trait for trait in TRAITS}

        def show(key: str, row: dict[str, Any]) -> str:
            trait = by_name[key]
            text = trait.show(row["value"] if "value" in row else row["mean"])
            return f"{trait.label} {text}"

        said.append("Shared: " + ", ".join(show(*item) for item in shared["shared"].items()))
        said.append("Differs: " + ", ".join(by_name[key].label for key in shared["differs"]))
    if result.get("notes"):
        said.append(f"notes.md, which outranks all of this: {result['notes']}")
    style = result.get("style")
    if style and style["state"] != "current":
        verb = "write" if style["state"] == "missing" else "update"
        said.append(
            f"STYLE.md is {style['state']}: look at the images, then {verb} {style['path']}"
        )
    if "folder" in result:
        said.append(f"Images and numbers are in {result['folder']}")
    for style_name, inner in result.get("styles", {}).items():
        said += describe(inner, style_name)
    return said


def _line(one: Study) -> str:
    if one["kind"] == "image":
        return f"image, closest look {one['color']['closest_look']}"
    if one["kind"] == "sound":
        return f"{one['duration']:.1f}s, {one['bpm']:.1f} bpm, confidence {one['confidence']:.2f}"
    pacing, beats = one["pacing"], one["beats"]
    parts = [
        f"{one['duration']:.1f}s", one["aspect"], f"{pacing['shots']} shots",
        f"average {pacing['average_shot']:.2f}s",
        f"movement {one['motion']['strength']:.2f}",
        f"text {one['text']['share']:.0%} of the time",
        f"closest look {one['color']['closest_look']}",
    ]  # fmt: skip
    if beats and beats["cuts_on_beat"] is not None:
        parts.append(f"{beats['cuts_on_beat']:.0%} of cuts on a beat")
    if one["hdr"]:
        parts.append("HDR, so its colours are only rough")
    return ", ".join(parts)
