"""Checks on the plan alone: gaps, cuts beside the beat, and clips that are enlarged."""

import math
from collections.abc import Iterator

from cai.check.finding import Finding
from cai.plan import AdjustLayer, CutLayer, Plan, VideoLayer
from cai.project import Project
from cai.sound import AudioClip
from cai.timing import to_frame, to_seconds

_NEAR = 0.1  # seconds from a beat that look like a miss, not a choice
_ENLARGED = 1.5
_SURE = 0.6  # confidence in beats the edit never asked about


def gaps(plan: Plan, places: dict[str, str | None]) -> list[Finding]:
    """W101: frames with nothing on them but the background."""
    empty = [
        all(isinstance(layer, AdjustLayer) for layer in plan.visible(i)) for i in range(plan.frames)
    ]
    found: list[Finding] = []
    first = 0
    while first < plan.frames:
        if not empty[first]:
            first += 1
            continue
        end = first
        while end < plan.frames and empty[end]:
            end += 1
        before = [layer for layer in plan.layers if _seen(layer) and layer.end <= first]
        after = [layer for layer in plan.layers if _seen(layer) and layer.first >= end]
        upto, start = to_seconds(end, plan.fps), to_seconds(first, plan.fps)
        if before:
            layer = max(before, key=lambda one: one.end)
            fix = f'end "{layer.name}" later, with until={upto:.3f}'
        elif after:
            layer = min(after, key=lambda one: one.first)
            fix = f'start "{layer.name}" at {start:.3f}'
        else:
            layer, fix = None, "put a layer there"
        name = layer.name if layer else None
        size = end - first
        found.append(
            Finding(
                "W101",
                f"Only the background shows for {upto - start:.3f}s "
                f"({size} frame{'s' * (size > 1)}).",
                fix,
                places.get(name or ""),
                name,
                start,
            )
        )
        first = end
    return found


def _seen(layer: object) -> bool:
    return not isinstance(layer, AdjustLayer)


def beats(plan: Plan, project: Project, places: dict[str, str | None]) -> list[Finding]:
    """W105: cuts a few frames from a beat."""
    marks = _marks(project)
    if not marks:
        return []
    grid = [(time, asked, i) for asked, times in marks for i, time in enumerate(times)]
    exact = {to_frame(time, plan.fps) for time, _, _ in grid}
    steady = [item for item in grid if item[1].startswith("beats(")] or grid
    near = max(2, math.floor(_NEAR * plan.fps))
    found: list[Finding] = []
    for cut in plan.cuts():
        if cut in exact:
            continue
        seconds = to_seconds(cut, plan.fps)
        time, asked, number = min(steady, key=lambda item: abs(item[0] - seconds))
        beat = to_frame(time, plan.fps)
        if abs(cut - beat) > near:
            continue
        name, change = _at_cut(plan, cut)
        frames = abs(cut - beat)
        side = "before" if cut < beat else "after"
        found.append(
            Finding(
                "W105",
                f"The cut is {frames} frame{'s' * (frames > 1)} {side} beat {number} "
                f"({time:.3f}s).",
                f"{change}={asked}[{number}], which is {time:.3f}{_neighbour(plan, cut, name)}",
                places.get(name),
                name,
                seconds,
            )
        )
    return found


def _marks(project: Project) -> list[tuple[str, tuple[float, ...]]]:
    """Beats the edit asked for. If it asked for none, those of music with a clear tempo."""
    clips = [sound for sound in project.sounds if isinstance(sound, AudioClip)]
    asked = [(name, tuple(times)) for clip in clips for name, times in clip.marks.items() if times]
    if asked:
        return asked
    found: list[tuple[str, tuple[float, ...]]] = []
    for clip in clips:
        if clip._file in project.transcripts:
            continue  # speech has a rhythm, but not one to cut to
        if clip._analysis().confidence >= _SURE:
            times = tuple(clip.beats())
            clip.marks.clear()  # the edit did not ask
            if times:
                found.append(("beats()", times))
    return found


def _at_cut(plan: Plan, cut: int) -> tuple[str, str]:
    """The clip a cut belongs to, and which of its times moves the cut."""
    for layer in plan.layers:
        if isinstance(layer, CutLayer) and layer.middle == cut:
            return layer.after.name, "at"
    clips = [layer for layer in plan.layers if isinstance(layer, VideoLayer)]
    starting = [layer for layer in clips if layer.first == cut]
    if starting:
        return starting[-1].name, "at"
    return next(layer.name for layer in reversed(clips) if layer.end == cut), "until"


def _neighbour(plan: Plan, cut: int, name: str) -> str:
    """The clip that has to end where the next one starts."""
    for layer in plan.layers:
        if isinstance(layer, CutLayer) and layer.middle == cut:
            return f', and end "{layer.before.name}" and the transition there too'
        if isinstance(layer, VideoLayer) and layer.end == cut and layer.name != name:
            return f', and end "{layer.name}" there too'
    return ""


def _clips(plan: Plan) -> Iterator[VideoLayer]:
    """Every clip once. One with a transition at each end is in several layers."""
    done: set[str] = set()
    for layer in plan.layers:
        parts = (layer.before, layer.after) if isinstance(layer, CutLayer) else (layer,)
        for part in parts:
            if isinstance(part, VideoLayer) and not part.again and part.name not in done:
                done.add(part.name)
                yield part


def enlarged(plan: Plan, places: dict[str, str | None]) -> list[Finding]:
    """W106: sources shown so large that they look soft. One finding for each file."""
    worst: dict[int, list[tuple[float, VideoLayer]]] = {}
    for clip in _clips(plan):
        size = _size(plan, clip)
        if size > _ENLARGED + 0.005:
            worst.setdefault(clip.source, []).append((size, clip))
    found: list[Finding] = []
    for index, clips in worst.items():
        source = plan.sources[index]
        size, clip = max(clips, key=lambda item: item[0])
        grow = size / _ENLARGED
        need = math.ceil(source.width * grow / 2) * 2, math.ceil(source.height * grow / 2) * 2
        name = source.path.replace("\\", "/").rsplit("/", 1)[-1]
        others = f", and too much in {len(clips) - 1} other layers" if len(clips) > 1 else ""
        found.append(
            Finding(
                "W106",
                f"{name} is {source.width}x{source.height}, and is enlarged {size:.1f} times "
                f"here{others}, so it will look soft.",
                f"use a copy of at least {need[0]}x{need[1]}, or show it smaller",
                places.get(clip.name),
                clip.name,
                to_seconds(clip.first, plan.fps),
            )
        )
    return found


def _size(plan: Plan, clip: VideoLayer) -> float:
    """How much a clip is usually enlarged. A punch-in for a moment does not count."""
    source = plan.sources[clip.source]
    if clip.poses:
        areas = [abs(m[0] * m[4] - m[1] * m[3]) for m in (pose.samples[0] for pose in clip.poses)]
        return math.sqrt(sorted(areas)[len(areas) // 2])
    wide, high = clip.shape(source)
    across = plan.size[0] / float(wide * source.pixel_aspect)
    down = plan.size[1] / high
    if clip.fit in ("contain", "blur_fill"):
        return min(across, down)
    return max(across, down)
