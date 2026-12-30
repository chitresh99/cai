"""Effects, colour and transitions of a Project to those of a Plan."""

import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import cache
from pathlib import Path

from cai.ease import Curve
from cai.errors import CaiError
from cai.filters import CutCall, FxCall, lut_path
from cai.layer import VideoClip
from cai.plan import CutLayer, Fx, Layer, VideoLayer
from cai.registry import Entry
from cai.timing import exact, to_frame, to_seconds

_PACKAGE = Path(__file__).parent


def compile_fx(
    calls: Sequence[FxCall],
    owner: str,
    first: int,
    end: int,
    fps: Fraction,
    seed: int,
    root: Path,
    lead: int = 0,
    tail: int = 0,
) -> tuple[Fx, ...]:
    """The effects of a layer shown from `first` to `end`, and a little around that."""
    made: list[Fx] = []
    for number, call in enumerate(calls):
        begins = first if call.begins else max(first, to_frame(call.at, fps))
        ends = end if call.ends else min(end, to_frame(call.until, fps))
        if ends <= begins:
            continue  # shorter than a frame
        start = begins - (lead if begins == first else 0)
        stop = ends + (tail if ends == end else 0)
        name, identity = call.name, ""
        if call.entry:
            identity = _identity(call.entry.file, call.entry.module)
            call, files = _files(call, call.entry, root)
            identity += files
        elif name.startswith("lut:"):
            from cai.engine.cache import identify
            from cai.media.files import require

            try:
                file = require(lut_path(name, root))
            except CaiError as error:
                error.location = call.location
                raise
            name, identity = f"lut:{file}", identify(file)
        made.append(
            Fx(
                kind=call.entry.kind if call.entry else "color",
                name=name,
                module=call.entry.module if call.entry else "",
                file=call.entry.file if call.entry else "",
                identity=identity,
                location=call.location,
                history=call.entry.history if call.entry else 0,
                opaque=call.entry.opaque if call.entry else True,
                first=begins,
                end=ends,
                start=start,
                stop=stop,
                seed=f"{seed}/{owner}/{number}/{call.name}",
                settings=_settings(call.values, range(start, stop), begins, fps),
            )
        )
    return tuple(made)


def _settings(
    values: Mapping[str, Curve | str | bool], frames: range, begins: int, fps: Fraction
) -> tuple[tuple[str, str | bool | float | tuple[float, ...]], ...]:
    def settled(value: Curve | str | bool) -> str | bool | float | tuple[float, ...]:
        if not isinstance(value, Curve):
            return value
        if len(value.values) == 1:
            return value.values[0]
        rate = float(fps)
        return tuple(value.at(max(0, frame - begins) / rate) for frame in frames)

    return tuple((name, settled(value)) for name, value in values.items())


def _files(call: FxCall, entry: Entry, root: Path) -> tuple[FxCall, str]:
    """The call with its sound and font files found, and a hash of what is in them."""
    values, identity = dict(call.values), ""
    for param in entry.params:
        given = values[param.name]
        if not param.names:
            continue
        try:
            if param.names == "sound":
                from cai.audio.beats import analyse
                from cai.engine.cache import identify
                from cai.media.files import require

                if not given:
                    raise CaiError(
                        "E007",
                        f'"{entry.name}" needs a sound to follow.',
                        fix=f'{param.name}="assets/track.mp3"',
                    )
                file = require((root / str(given)).resolve())
                analyse(file)  # once here, so that workers find it in the cache
                values[param.name] = str(file)
                identity += identify(file)
            elif param.names == "pictures":
                from cai.engine.cache import identify
                from cai.media.files import require
                from cai.media.sheet import sheet

                named = [one.strip() for one in str(given).split(",") if one.strip()]
                if not named:
                    raise CaiError(
                        "E007",
                        f'"{entry.name}" needs pictures or clips to show.',
                        fix=f'{param.name}="assets/one.jpg, assets/two.mp4"',
                    )
                files = [require((root / one).resolve()) for one in named]
                values[param.name] = str(sheet(files))
                identity += "".join(identify(file) for file in files)
            elif param.names in ("album", "picture"):
                from cai.engine.cache import identify
                from cai.media.files import require
                from cai.media.sheet import album, expand

                if param.names == "picture" and not given:
                    continue
                files = expand(str(given), root)
                if not files:
                    raise CaiError(
                        "E007",
                        f'"{entry.name}" needs pictures to show.',
                        fix=f'{param.name}="assets/photos", or files with commas between',
                    )
                files = [require(file) for file in files]
                upright = bool(values.get("upright"))
                one = param.names == "picture"
                values[param.name] = str(files[0] if one else album(files, upright))
                identity += "".join(identify(file) for file in files)
            else:
                from cai.text.fonts import resolve

                font = resolve(str(given), 100, None, None, root)
                values[param.name] = font.path or font.family
                identity += font.identity
        except CaiError as error:
            error.location = error.location or call.location
            raise
    return replace(call, values=values), identity


def _identity(file: str, module: str) -> str:
    """A hash of the file that defines an effect, and of the helpers beside a built-in one."""
    files = [Path(file)]
    if module.startswith("cai."):
        files += [_PACKAGE / "fx" / "tools.py", _PACKAGE / "generate" / "tools.py"]
    return "".join(_hash(str(path), path.stat().st_mtime_ns) for path in files)


@cache
def _hash(file: str, modified: int) -> str:
    return hashlib.sha256(Path(file).read_bytes()).hexdigest()


@dataclass(frozen=True)
class Cut:
    call: CutCall
    entry: Entry
    before: str  # names of the clips
    after: str
    first: int
    end: int
    middle: int


def find_cuts(calls: Sequence[CutCall], clips: Sequence[VideoClip], fps: Fraction) -> list[Cut]:
    """Match every p.cut() to the two clips that meet there."""
    spans = {clip.name: (to_frame(clip.at, fps), to_frame(clip.until, fps)) for clip in clips}
    ranked = sorted(clips, key=lambda clip: clip.z, reverse=True)
    found: list[Cut] = []
    for call in calls:
        middle = to_frame(call.at, fps)
        before = next((c for c in ranked if spans[c.name][1] == middle), None)
        after = next((c for c in ranked if spans[c.name][0] == middle), None)
        if before is None or after is None:
            ends = {end for _, end in spans.values()} & {first for first, _ in spans.values()}
            near = min(ends, key=lambda frame: abs(frame - middle), default=None)
            raise CaiError(
                "E007",
                f"No clip ends and another starts at {call.at:.3f}s.",
                fix=f"p.cut({to_seconds(near, fps):.3f}, ...)"
                if near is not None
                else "make one clip start exactly where another ends",
                location=call.location,
            )
        if call.entry is None:
            continue
        length = max(2, to_frame(call.duration, fps))
        first = middle - length // 2
        cut = Cut(call, call.entry, before.name, after.name, first, first + length, middle)
        for clip in (before, after):
            _fits(cut, clip, spans[clip.name], found, fps)
        found.append(cut)
    return found


def _fits(
    cut: Cut, clip: VideoClip, span: tuple[int, int], others: Sequence[Cut], fps: Fraction
) -> None:
    room = cut.middle - span[0] if clip.name == cut.before else span[1] - cut.middle
    for other in others:
        if other.after == clip.name and clip.name == cut.before:
            room = min(room, cut.middle - other.end)
        elif other.before == clip.name and clip.name == cut.after:
            room = min(room, other.first - cut.middle)
        elif other.middle == cut.middle and clip.name in (other.before, other.after):
            room = 0
    needed = cut.middle - cut.first if clip.name == cut.before else cut.end - cut.middle
    if needed > room:
        raise CaiError(
            "E007",
            f'The transition at {cut.call.at:.3f}s takes longer than "{clip.name}" has room for.',
            fix=f"duration={max(0, 2 * room) / float(fps):.3f}" if room > 0 else "remove one cut",
            location=cut.call.location,
        )


def handles(cuts: Sequence[Cut], name: str) -> tuple[int, int]:
    """How many frames a clip needs before its start and after its end."""
    lead = max((cut.middle - cut.first for cut in cuts if cut.after == name), default=0)
    tail = max((cut.end - cut.middle for cut in cuts if cut.before == name), default=0)
    return lead, tail


def join(layers: list[Layer], cuts: Sequence[Cut], fps: Fraction, seed: int) -> list[Layer]:
    """Put a CutLayer wherever two clips overlap in a transition."""
    if not cuts:
        return layers
    clips = {layer.name: layer for layer in layers if isinstance(layer, VideoLayer)}
    order = [layer.name for layer in layers]
    places: dict[str, list[Layer]] = {}
    for cut in cuts:
        entry, span = cut.entry, range(cut.first, cut.end)
        fx = Fx(
            kind="transition",
            name=entry.name,
            module=entry.module,
            file=entry.file,
            identity=_identity(entry.file, entry.module),
            location=cut.call.location,
            history=0,
            opaque=True,
            first=cut.first,
            end=cut.end,
            start=cut.first,
            stop=cut.end,
            seed=f"{seed}/cut/{cut.before}/{cut.after}",
            settings=_settings(cut.call.values, span, cut.first, fps),
        )
        made = CutLayer(
            name=f"{entry.name} at {to_seconds(cut.middle, fps):.3f}s",
            first=cut.first,
            end=cut.end,
            middle=cut.middle,
            before=clips[cut.before],
            after=clips[cut.after],
            transition=fx,
        )
        lowest = min(cut.before, cut.after, key=order.index)
        places.setdefault(lowest, []).append(made)
    joined: list[Layer] = []
    for layer in layers:
        joined += places.get(layer.name, [])
        if layer.first < layer.end:  # a clip can be nothing but transitions
            joined.append(layer)
    return joined


def no_footage(
    clip: VideoClip, cut: Cut, missing: Fraction, side: str, room: float, fps: Fraction
) -> CaiError:
    """E003. `missing` is in seconds of source and `room` in seconds of output."""
    short = math.ceil(missing * 1000) / 1000
    fixes: list[str] = []
    if side == "before":
        fixes.append(f"start={math.ceil((exact(clip.start) + missing) * 1000) / 1000:.3f}")
    elif clip.start >= short:
        fixes.append(f"start={math.floor((clip.start - short) * 1000) / 1000:.3f}")
    if room * fps >= 1:
        fixes.append(f"duration={2 * room:.3f}")
    where = "before it starts" if side == "before" else "after it ends"
    return CaiError(
        "E003",
        f'"{cut.entry.name}" at {cut.call.at:.3f}s needs {short:.3f}s more of '
        f'"{clip.name}" {where}.',
        fix=" or ".join(fixes) or "use a longer source",
        location=cut.call.location,
    )
