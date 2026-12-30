"""The cache: what identifies a result, where it is kept, and what is thrown away."""

import hashlib
import os
import shutil
from functools import cache
from importlib.metadata import version
from pathlib import Path

from cai.plan import CutLayer, DrawLayer, Layer, Plan, Segment, VideoLayer, mask_of

LIMIT = 10 * 1024**3
_KINDS = (
    "segments",
    "probe",
    "audio",
    "beats",
    "check",
    "masks",
    "speech",
    "sheets",
    "tracks",
    "music",
    "voice",
)
_PACKAGE = Path(__file__).parent.parent
_EDGE = 64 * 1024


def root() -> Path:
    """~/.cache/cai, or the folder named by CAI_CACHE."""
    return Path(os.environ.get("CAI_CACHE") or Path.home() / ".cache" / "cai")


def engine_version() -> str:
    """Changes whenever code that decides pixels does, so nobody has to remember a number."""
    return code_version("engine", "media", "text", "looks")


@cache
def code_version(*folders: str) -> str:
    """A hash of the source in some of cai's folders, and of the libraries beneath it."""
    digest = hashlib.sha256()
    for package in ("av", "numpy", "opencv-python-headless", "skia-python"):
        digest.update(f"{package}={version(package)};".encode())
    files = [file for folder in folders for file in _PACKAGE.glob(f"{folder}/*.py")]
    for file in sorted([_PACKAGE / "plan.py", *files]):
        digest.update(file.name.encode() + file.read_bytes())
    return digest.hexdigest()


def key_of(*parts: object) -> str:
    """A key made from anything whose repr says all there is to know about it."""
    return hashlib.sha256(repr(parts).encode()).hexdigest()


def identify(path: Path) -> str:
    """A hash of a file's path, size, modified time and both ends of its contents."""
    stat = path.stat()
    digest = hashlib.sha256(f"{path}|{stat.st_size}|{stat.st_mtime_ns}|".encode())
    with path.open("rb") as file:
        digest.update(file.read(_EDGE))
        file.seek(max(0, stat.st_size - _EDGE))
        digest.update(file.read(_EDGE))
    return digest.hexdigest()


def segment_key(plan: Plan, segment: Segment, size: tuple[int, int], encoder: object) -> str:
    """A hash of everything that decides the segment's pixels and packets.

    It describes what each frame shows, not when, so a segment that only moves is still found.
    """
    digest = hashlib.sha256()
    settings = (engine_version(), plan.size, size, plan.fps, encoder, plan.background)
    digest.update(repr(settings).encode())
    frames = range(segment.first, segment.end)
    earlier = max(reach(plan, i) for i in frames)
    digest.update(repr(segment.first - max(0, segment.first - earlier)).encode())
    for frame in range(max(0, segment.first - earlier), segment.end):
        shown = [_shown(plan, layer, frame) for layer in plan.visible(frame)]
        digest.update(repr(shown).encode())
    return digest.hexdigest()


def _shown(plan: Plan, layer: Layer, frame: int) -> tuple[object, ...]:
    effects = [fx.key(frame) for fx in layer.fx if fx.active(frame)]
    what: object = type(layer).__name__
    if isinstance(layer, VideoLayer):
        what = plan.sources[layer.source].identity
    elif isinstance(layer, DrawLayer):
        what = layer.painter.key(frame)
    elif isinstance(layer, CutLayer):
        what = _shown(plan, layer.before, frame), _shown(plan, layer.after, frame)
    mask = mask_of(layer)
    if mask is None:
        return what, layer.look(frame), effects, layer.blend
    assert isinstance(layer, (VideoLayer, DrawLayer))
    shape = _shown(plan, mask, frame) if mask.first <= frame < mask.end else None
    return what, layer.look(frame), effects, layer.blend, shape, layer.flip


def reach(plan: Plan, frame: int) -> int:
    """How many earlier frames decide what this one looks like."""
    return sum(_reach(layer, frame) for layer in plan.visible(frame))


def _reach(layer: Layer, frame: int) -> int:
    """How many earlier frames can be seen in this one, through effects such as trails."""
    own = sum(fx.history for fx in layer.fx if fx.active(frame))
    if isinstance(layer, CutLayer):
        return max(_reach(layer.before, frame), _reach(layer.after, frame))
    mask = mask_of(layer)
    if mask and mask.first <= frame < mask.end:
        return max(own, _reach(mask, frame))
    return own


def entry(kind: str, key: str, suffix: str) -> Path:
    return root() / kind / key[:2] / f"{key}{suffix}"


def find(path: Path) -> bool:
    """Whether an entry exists. Finding it marks it as recently used."""
    try:
        os.utime(path)
    except FileNotFoundError:
        return False
    return True


def _entries() -> list[tuple[float, int, Path]]:
    found: list[tuple[float, int, Path]] = []
    for kind in _KINDS:
        for path in (root() / kind).glob("*/*"):
            try:
                stat = path.stat()
            except FileNotFoundError:
                continue  # removed by another render since the listing
            found.append((stat.st_mtime, stat.st_size, path))
    return found


def size() -> tuple[int, int]:
    """Number of entries, and their total bytes."""
    entries = _entries()
    return len(entries), sum(item[1] for item in entries)


def evict(limit: int = LIMIT) -> None:
    """Delete the least recently used entries until the cache fits."""
    entries = sorted(_entries())
    total = sum(item[1] for item in entries)
    for _, length, path in entries:
        if total <= limit:
            return
        path.unlink(missing_ok=True)
        total -= length


def clear() -> None:
    """Delete every entry. Only folders cai made are touched."""
    for kind in _KINDS:
        shutil.rmtree(root() / kind, ignore_errors=True)
