"""E006: effects that draw the same frame differently the second time."""

from dataclasses import replace
from pathlib import Path

import numpy as np

import cai
from cai.check.finding import Finding, from_error
from cai.engine.render import FrameRenderer
from cai.errors import CaiError
from cai.plan import CutLayer, DrawLayer, Fx, Layer, Plan, mask_of
from cai.timing import to_seconds

_PACKAGE = Path(cai.__file__).parent
_SHORT = 270


def unsteady(plan: Plan) -> list[Finding]:
    """Try every effect that did not come with cai. Those that did are covered by its tests."""
    scale = min(1.0, _SHORT / min(plan.size))
    size = round(plan.size[0] * scale / 2) * 2, round(plan.size[1] * scale / 2) * 2
    found: list[Finding] = []
    done: set[str] = set()
    for number, layer in enumerate(plan.layers):
        for index, fx in _own(layer):
            if fx.name in done:
                continue
            done.add(fx.name)
            problem = _try(plan, number, layer, index, fx, size)
            if problem:
                found.append(problem)
    return found


def _own(layer: Layer) -> list[tuple[int, Fx]]:
    """The project's own code on a layer. What is not an effect of its own is number -1."""
    every = list(enumerate(layer.fx))
    if isinstance(layer, DrawLayer):
        every.insert(0, (-1, layer.painter))
    mask = mask_of(layer)
    if isinstance(mask, DrawLayer):
        every.insert(0, (-1, mask.painter))
    if isinstance(layer, CutLayer):
        every = [(-1, layer.transition)]
        for part in (layer.before, layer.after):
            every += [(-1, fx) for fx in part.fx]
    return [(i, fx) for i, fx in every if fx.file and not Path(fx.file).is_relative_to(_PACKAGE)]


def _try(
    plan: Plan, number: int, layer: Layer, index: int, fx: Fx, size: tuple[int, int]
) -> Finding | None:
    # Built-in effects beneath are harmless, but another unsteady one would be blamed on this.
    below = [replace(other, fx=()) if _own(other) else other for other in plan.layers[:number]]
    below = [one for one in below if not _own(one)]
    alone = replace(layer, fx=layer.fx[: index + 1])
    trial = replace(plan, layers=(*below, alone))
    first, end = max(fx.start, layer.first), min(fx.stop, layer.end)
    if end <= first:
        return None
    frames = sorted({first, (first + end) // 2, end - 1})
    try:
        one = _render(trial, frames, size)
        other = _render(trial, frames[::-1], size)
    except CaiError as error:
        return from_error(error)
    given = "frame" if fx.kind == "drawing" else "ctx"
    for frame in frames:
        if not np.array_equal(one[frame], other[frame]):
            return Finding(
                "E006",
                f'"{fx.name}" draws this frame differently each time, so a render would not match '
                "its previews.",
                f"take random numbers from {given}.rng and the time from {given}.time, and keep "
                "nothing between calls",
                fx.location,
                layer.name,
                to_seconds(frame, plan.fps),
            )
    return None


def _render(plan: Plan, frames: list[int], size: tuple[int, int]) -> dict[int, np.ndarray]:
    with FrameRenderer(plan, size) as renderer:
        return {frame: renderer.frame(frame).copy() for frame in frames}
