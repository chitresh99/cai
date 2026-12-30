"""Checks that look at every frame, in miniature."""

import io
import os
from bisect import bisect_right
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import numpy as np

from cai.check.finding import Finding
from cai.check.flashes import SAFE, Flashing, cells, find
from cai.engine import cache
from cai.engine.render import FrameRenderer
from cai.files import complete
from cai.media.decode import Reader
from cai.plan import CutLayer, Fx, Layer, Plan, Segment, VideoLayer
from cai.timing import to_seconds

_SHORT = 72  # pixels on the shorter side
_SOURCE = 120  # the same for sources, which are often enlarged
_BATCH = 1200  # frames whose sources are held in memory together, about 100 MB
_FLASHING = ("strobe", "flash", "invert", "film_burn")  # likely causes, the likeliest first


def flashes(plan: Plan) -> list[Finding]:
    """W108: more than three flashes in a second."""
    return [_unsafe(plan, one) for one in find(miniature(plan), float(plan.fps))]


def _unsafe(plan: Plan, found: Flashing) -> Finding:
    causes: list[tuple[int, str, Fx]] = []
    for layer in plan.layers:
        for fx in layer.fx:
            if fx.name in _FLASHING and fx.start < found.end and found.first < fx.stop:
                causes.append((_FLASHING.index(fx.name), layer.name, fx))
    cause = min(causes, key=lambda item: item[0], default=None)
    seconds = to_seconds(found.first, plan.fps), to_seconds(found.end, plan.fps)
    fix = "leave at least a third of a second between bright changes, or make them weaker"
    if cause:
        fix = f'take out or slow down "{cause[2].name}", or {fix}'
    return Finding(
        "W108",
        f"{found.flashes} flashes in one second, between {seconds[0]:.3f}s and {seconds[1]:.3f}s. "
        f"More than {SAFE} can cause seizures in people with photosensitive epilepsy.",
        fix,
        cause[2].location if cause else None,
        cause[1] if cause else None,
        seconds[0],
    )


def miniature(plan: Plan) -> np.ndarray:
    """Every frame, shrunk to a few cells. Parts that have not changed come from the cache."""
    scale = _SHORT / min(plan.size)
    size = round(plan.size[0] * scale / 2) * 2, round(plan.size[1] * scale / 2) * 2
    version = cache.code_version("check")
    entries = [
        cache.entry("check", cache.segment_key(plan, part, size, version), ".npy")
        for part in plan.segments
    ]
    todo = [
        (path, part)
        for path, part in zip(entries, plan.segments, strict=True)
        if not cache.find(path)
    ]
    small = _small(plan) if todo else plan
    while todo:
        batch = [todo.pop(0)]
        while todo and sum(part.length for _, part in batch) < _BATCH:
            batch.append(todo.pop(0))
        ready = _decode(plan, small, [part for _, part in batch])
        with FrameRenderer(small, size, ready=ready) as renderer:
            for path, part in batch:
                made = io.BytesIO()
                # Each frame is shrunk at once, because the next one is drawn over it.
                frames = [cells(renderer.frame(i)) for i in range(part.first, part.end)]
                np.save(made, np.stack(frames))
                with complete(path) as partial:
                    partial.write_bytes(made.getvalue())
    return np.concatenate([np.load(path) for path in entries])


def _small(plan: Plan) -> Plan:
    """The same plan, for sources that have been shrunk."""
    scales = [min(1.0, _SOURCE / min(one.width, one.height)) for one in plan.sources]
    sources = tuple(
        replace(one, width=max(2, round(one.width * k)), height=max(2, round(one.height * k)))
        for one, k in zip(plan.sources, scales, strict=True)
    )

    def shrink(layer: Layer) -> Layer:
        if isinstance(layer, CutLayer):
            before, after = shrink(layer.before), shrink(layer.after)
            assert isinstance(before, VideoLayer) and isinstance(after, VideoLayer)
            return replace(layer, before=before, after=after)
        if not isinstance(layer, VideoLayer) or not layer.poses:
            return layer
        old, new = plan.sources[layer.source], sources[layer.source]
        x, y = old.width / new.width, old.height / new.height
        poses = tuple(
            replace(
                pose,
                samples=tuple(
                    (a * x, b * y, c, d * x, e * y, f) for a, b, c, d, e, f in pose.samples
                ),
            )
            for pose in layer.poses
        )
        return replace(layer, poses=poses)

    return replace(plan, sources=sources, layers=tuple(shrink(layer) for layer in plan.layers))


def _decode(plan: Plan, small: Plan, parts: list[Segment]) -> dict[tuple[int, int], np.ndarray]:
    """The source frames that some segments show, each decoded once however often it is used."""
    wanted: set[tuple[int, int]] = set()
    for part in parts:
        reach = max(cache.reach(plan, i) for i in range(part.first, part.end))
        for i in range(max(0, part.first - reach), part.end):
            for layer in plan.visible(i):
                clips = (layer.before, layer.after) if isinstance(layer, CutLayer) else (layer,)
                for clip in clips:
                    if isinstance(clip, VideoLayer):
                        wanted.add((clip.source, clip.look(i)[0]))
    runs: dict[tuple[int, int], list[int]] = {}  # by source, and the keyframe they follow
    for index, frame in sorted(wanted):
        source = plan.sources[index]
        key = bisect_right(source.keyframes, source.pts[frame])
        runs.setdefault((index, key), []).append(frame)

    def read(run: tuple[tuple[int, int], list[int]]) -> list[tuple[tuple[int, int], np.ndarray]]:
        (index, _), frames = run
        shape = small.sources[index]
        reader = Reader(plan.sources[index], threads=1, size=(shape.width, shape.height))
        try:
            return [((index, frame), reader.read(frame).copy()) for frame in frames]
        finally:
            reader.close()

    # Decoding leaves Python free to do other work, so threads are enough.
    with ThreadPoolExecutor(os.cpu_count() or 1) as pool:
        return dict(pair for found in pool.map(read, runs.items()) for pair in found)
