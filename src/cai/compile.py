"""Load an edit and turn its Project into a Plan."""

import importlib.util
import math
import sys
import traceback
from collections.abc import Callable, Sequence
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

from cai.compile_fx import Cut, compile_fx, find_cuts, handles, join, no_footage
from cai.compile_sound import compile_sounds
from cai.drawing import DrawClip
from cai.ease import Curve, curve
from cai.errors import CaiError
from cai.filters import Adjustment, Filtered, FxCall
from cai.layer import ImageClip, VideoClip
from cai.plan import (
    AdjustLayer,
    DrawLayer,
    Fx,
    Layer,
    Plan,
    Segment,
    Source,
    TextLayer,
    VideoLayer,
    cropped,
)
from cai.pose import poses
from cai.project import Project, asset_root
from cai.registry import execute
from cai.text.clip import TextClip
from cai.timing import exact, source_offsets, to_frame

Picture = VideoClip | TextClip | DrawClip


# Other kinds of edit file, by suffix. cai_cli adds film.json here.
LOADERS: dict[str, Callable[[Path], Project]] = {}


def load(path: Path) -> Project:
    """Import an edit file and call its edit() function."""
    path = path.resolve()
    if not path.is_file():
        raise CaiError("E008", f"There is no edit at {path}.", fix="check the path")
    if path.suffix in LOADERS:
        return LOADERS[path.suffix](path)
    spec = importlib.util.spec_from_file_location(path.stem, path)
    if spec is None or spec.loader is None:
        raise CaiError("E008", f"{path.name} is not a Python file.", fix="pass a .py file")
    module = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = module
    if str(path.parent) not in sys.path:
        sys.path.insert(0, str(path.parent))  # so the edit can import effects.py
    missing = CaiError(
        "E008",
        f"{path.name} does not return a Project from edit().",
        fix="define `def edit() -> Project:` and end it with `return p`",
        location=path.name,
    )
    try:
        execute(module, path)
        if not callable(getattr(module, "edit", None)):
            raise missing
        token = asset_root.set(path.parent)
        try:
            project = module.edit()
        finally:
            asset_root.reset(token)
    except CaiError:
        raise
    except Exception as error:
        raise _failed(path, error) from error
    if not isinstance(project, Project):
        raise missing
    return project


def _failed(path: Path, error: Exception) -> CaiError:
    lines = [s.lineno for s in traceback.extract_tb(error.__traceback__) if s.filename == str(path)]
    line = error.lineno if isinstance(error, SyntaxError) else (lines[-1] if lines else None)
    return CaiError(
        "E008",
        f"{type(error).__name__}: {error}",
        fix=f"correct {path.name} at this line",
        location=f"{path.name}:{line}" if line else path.name,
    )


def compile_project(project: Project, root: Path) -> Plan:
    """Resolve a project to frames. Asset paths are relative to `root`."""
    from cai.media.probe import probe

    pictures = [layer for layer in project.layers if not isinstance(layer, Adjustment)]
    if not pictures:
        raise CaiError("E007", "The project has no layers.", fix="add p.video(...) or p.text(...)")
    fps, seed = project.fps, project.seed
    cuts = find_cuts(project.transitions, [c for c in pictures if isinstance(c, VideoClip)], fps)
    length = max(to_frame(layer.until, fps) for layer in pictures)
    sources: dict[str, Source] = {}
    layers: list[Layer] = []
    worn = _texture(project, float(length / fps))
    whole = [*worn, *project.whole]
    for clip in sorted([*project.layers, *whole], key=lambda layer: layer.z):
        if isinstance(clip, Adjustment):
            first, end = _frames(clip, fps)
            if first < length:
                end = min(end, length)
                fx = compile_fx(clip.effects, clip.name, first, end, fps, seed, root)
                layers.append(AdjustLayer(clip.name, first, end, fx))
            continue
        if isinstance(clip, TextClip):
            from cai.text.build import build

            span = _frames(clip, fps)
            fx = compile_fx(clip.effects, clip.name, *span, fps, seed, root)
            text = build(clip, span, project.size, fps, seed, root)
            layers.append(replace(text, fx=fx, blend=clip.blend_mode))
            continue
        if isinstance(clip, DrawClip):
            sized = project.size
            clip.follow(layers, tuple(sources.values()), sized, _frames(clip, fps)[0])
            layers.append(_compile_drawing(clip, project, root))
            continue
        path = str((root / clip.path).resolve())
        if path not in sources:
            try:
                sources[path] = probe(Path(path))
            except CaiError as error:
                error.location = error.location or clip.location
                raise
        index = list(sources).index(path)
        layers.append(_compile_clip(clip, index, sources[path], project, cuts, root))
    layers = _in_front(join(_masked(layers, pictures), cuts, fps, seed), pictures)
    color = project.background
    plan = Plan(
        size=project.size,
        fps=project.fps,
        background=(int(color[5:7], 16), int(color[3:5], 16), int(color[1:3], 16)),
        seed=project.seed,
        frames=length,
        sources=tuple(sources.values()),
        layers=tuple(layers),
    )
    sounds = compile_sounds(project, root, plan.frames / plan.fps)
    return replace(plan, segments=_split(plan), sounds=sounds, loudness=project.loudness)


def _texture(project: Project, until: float) -> list[ImageClip]:
    """The texture of the style, over every picture and beneath its light."""
    design = project.design
    if not (design.texture and design.wear):
        return []
    made = ImageClip(design.texture, 0, until, math.inf, "texture of the style")
    made.cuts = False
    return [made.blend(design.blend).opacity(design.wear)]


def _compile_drawing(clip: DrawClip, project: Project, root: Path) -> DrawLayer:
    fps, seed = project.fps, project.seed
    first, end = _frames(clip, fps)
    placed, covers = poses(clip, (*project.size, Fraction(1)), project.size, fps, seed)
    solid = clip.solid
    return DrawLayer(
        name=clip.name,
        first=first,
        end=end,
        painter=compile_fx([clip.call], clip.name, first, end, fps, seed, root)[0],
        poses=placed,
        covers=(covers or (True,) * (end - first)) if solid else (False,) * (end - first),
        fx=compile_fx(clip.effects, clip.name, first, end, fps, seed, root),
        blend=clip.blend_mode,
    )


def _split(plan: Plan) -> tuple[Segment, ...]:
    """Split at cuts, joining shots under a second and dividing those over four."""
    shortest, longest = math.ceil(plan.fps), math.floor(plan.fps * 4)
    edges = [0]
    for cut in plan.cuts():
        if cut - edges[-1] >= shortest and plan.frames - cut >= shortest:
            edges.append(cut)
    edges.append(plan.frames)
    segments: list[Segment] = []
    for first, end in zip(edges, edges[1:], strict=False):
        parts = math.ceil((end - first) / longest)
        marks = [first + (end - first) * i // parts for i in range(parts + 1)]
        segments += [Segment(a, b) for a, b in zip(marks, marks[1:], strict=False)]
    return tuple(segments)


def _frames(clip: Filtered, fps: Fraction) -> tuple[int, int]:
    """The first output frame of a layer, and one past its last."""
    first, end = to_frame(clip.at, fps), to_frame(clip.until, fps)
    if end <= first:
        raise CaiError(
            "E007",
            f'Layer "{clip.name}" is shorter than one frame.',
            fix=f"make it last at least {float(1 / fps):.3f}s",
            location=clip.location,
        )
    return first, end


def _compile_clip(
    clip: VideoClip,
    index: int,
    source: Source,
    project: Project,
    cuts: Sequence[Cut],
    root: Path,
) -> VideoLayer:
    fps = project.fps
    first, end = _frames(clip, fps)
    count = end - first
    lead, tail = handles(cuts, clip.name)
    # A clip played backwards needs the footage of its last frames first.
    early, late = (tail, lead) if clip.backwards else (lead, tail)
    offsets = source_offsets(count + late, first, fps, clip.curves.get("speed"), clip.breaks, early)
    times = [exact(clip.start) + offset for offset in offsets]
    limit = source.duration - source.tolerance  # a frame starting at the very end does not exist
    shown = times[early : early + count + 1]
    if isinstance(clip, ImageClip):
        times = shown = [Fraction(0)] * len(times)
    if max(shown[:-1]) >= limit:
        fitting = next(i for i, time in enumerate(shown) if time >= limit)
        raise _too_short(clip, source, max(shown), fitting / fps)
    if times[0] < 0 or max(times[:-1]) >= limit:
        low = times[0] < 0
        starts = low != clip.backwards  # whether the handle is at the start of the clip
        if low:
            missing, spare = -times[0], sum(time >= 0 for time in times[:early])
        else:
            missing = max(times[:-1]) - limit + source.tolerance * 2
            spare = sum(time < limit for time in times[early + count : -1])
        cut = next(c for c in cuts if (c.after if starts else c.before) == clip.name)
        side = "before" if low else "after"
        raise no_footage(clip, cut, missing, side, float(spare / fps), fps)
    if clip.backwards:  # the same frames in the opposite order
        times = times[-2::-1]
    width, height = project.size
    part = None if clip.part == (0, 0, 1, 1) else clip.part
    rows, columns = cropped(part, source.width, source.height)
    wide, high = columns.stop - columns.start, rows.stop - rows.start
    same_shape = wide * source.pixel_aspect * height == high * width
    shape = wide, high, source.pixel_aspect
    placed, covers = poses(clip, shape, project.size, fps, project.seed, lead, tail)
    total = lead + count + tail
    if not placed or clip.fit_mode == "blur_fill":
        fills = clip.fit_mode != "contain" or same_shape
        solid = [pose.opacity == 1 for pose in placed] or [True] * total
        covers = tuple(fills and full for full in solid)
    joins = [cut for cut in cuts if clip.name in (cut.before, cut.after)]
    frames = tuple(source.frame_at(time) for time in times[:total])
    effects = [_level(clip, source, frames), *clip.effects] if clip.levelled else clip.effects
    fx = compile_fx(effects, clip.name, first, end, fps, project.seed, root, lead, tail)
    colors: list[tuple[str, tuple[tuple[str, float], ...]]] = []
    while isinstance(clip, ImageClip) and source.opaque and fx and _constant(fx[0]):
        colors.append((fx[0].name, tuple(fx[0].at(first).items())))  # type: ignore[arg-type]
        fx = fx[1:]
    return VideoLayer(
        name=clip.name,
        source=index,
        first=max([first, *(cut.end for cut in joins if cut.after == clip.name)]),
        end=min([end, *(cut.first for cut in joins if cut.before == clip.name)]),
        start=first - lead,
        frames=frames,
        fit=clip.fit_mode,
        poses=placed,
        covers=covers if source.opaque and not clip.subject else (False,) * total,
        fx=fx,
        colors=tuple(colors),
        blend=clip.blend_mode,
        cutout=_model(clip, clip.subject) if clip.subject else "",
        part=part,
        cuts=clip.cuts,
    )


def _constant(fx: Fx) -> bool:
    """Whether it is a change of colour that stays the same."""
    return fx.kind == "color" and not any(isinstance(value, tuple) for _, value in fx.settings)


def _level(clip: VideoClip, source: Source, frames: tuple[int, ...]) -> FxCall:
    """The correction that level() asks for, from what the source looks like."""
    from cai.looks.measure import measure, power

    assert clip.levelled
    brightness, strength = clip.levelled
    black, white, middle = measure(source, frames)
    values = {"black": black, "white": white, "power": power(middle, brightness)}
    settled: dict[str, Curve | str | bool] = {
        name: curve(name, value) for name, value in [*values.items(), ("strength", strength)]
    }
    return FxCall("level", None, clip.at, clip.until, True, True, settled, clip.location)


def _masked(layers: list[Layer], pictures: Sequence[Picture]) -> list[Layer]:
    """Take out the layers that are only the shape of another, and give them to it."""
    asked = {one.name: one for one in pictures if one.shape}
    if not asked:
        return layers
    found = {layer.name: layer for layer in layers}
    shapes = {one.shape[0].name for one in asked.values() if one.shape}
    made: list[Layer] = []
    for layer in layers:
        if layer.name in shapes:
            if layer.name in asked:
                raise CaiError(
                    "E007",
                    f'"{layer.name}" is a mask, and has a mask itself.',
                    fix="mask only the picture",
                    location=asked[layer.name].location,
                )
            continue
        clip = asked.get(layer.name)
        if clip and clip.shape:
            shape = found.get(clip.shape[0].name)
            if not isinstance(layer, (VideoLayer, DrawLayer)) or not isinstance(
                shape, (TextLayer, DrawLayer)
            ):
                raise CaiError(
                    "E007",
                    f'"{layer.name}" cannot be masked.',
                    fix="mask a clip, a picture or a drawing, with a layer of the same project",
                    location=clip.location,
                )
            nothing = (False,) * len(layer.covers)
            layer = replace(layer, mask=shape, flip=clip.shape[1], covers=nothing)
        made.append(layer)
    return made


def _in_front(layers: list[Layer], pictures: Sequence[Picture]) -> list[Layer]:
    """Draw the subject of a clip again over each layer that is behind it, while both are shown."""
    for one in pictures:
        clip = one.front
        if clip is None:
            continue
        names = [layer.name for layer in layers]
        low = names.index(clip.name) if clip.name in names else len(names)
        high = names.index(one.name) if one.name in names else -1
        shown, over = (layers[low], layers[high]) if low < high else (None, None)
        if (
            not isinstance(shown, VideoLayer)
            or over is None
            or max(shown.first, over.first) >= min(shown.end, over.end)
        ):
            raise CaiError(
                "E007",
                f'"{one.name}" cannot be behind "{clip.name}", which is not beneath it '
                "at the same time.",
                fix="add it after the clip, for a time when the clip is on screen",
                location=one.location,
            )
        subject = replace(
            shown,
            name=f"{clip.name} over {one.name}",
            first=max(shown.first, over.first),
            end=min(shown.end, over.end),
            covers=(False,) * len(shown.covers),
            cutout=_model(clip, clip.subject or one.finds),
            again=True,
        )
        layers.insert(high + 1, subject)
    return layers


def _model(clip: VideoClip, subject: str) -> str:
    """The model that finds subjects, fetched now if this machine does not have it."""
    from cai.engine.cutout import MODELS, prepare

    try:
        prepare(MODELS[subject])
    except CaiError as error:
        error.location = clip.location
        raise
    return MODELS[subject].sha256


def _too_short(clip: VideoClip, source: Source, needed: Fraction, fitting: Fraction) -> CaiError:
    short = needed - source.duration
    fixes: list[str] = []
    if exact(clip.start) >= short:
        fixes.append(f"start={math.floor((exact(clip.start) - short) * 1000) / 1000:.3f}")
    if fitting > 0:
        fixes.append(f"until={math.floor((exact(clip.at) + fitting) * 1000) / 1000:.3f}")
    return CaiError(
        "E002",
        f'Layer "{clip.name}" runs {float(short):.3f}s past the end of its source, '
        f"which is {float(source.duration):.3f}s long.",
        fix=" or ".join(fixes) or "use a longer source",
        location=clip.location,
    )
