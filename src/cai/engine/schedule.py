"""Decide what has to be rendered, share it between workers, and join the result."""

import os
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, replace
from multiprocessing import get_context
from pathlib import Path

from cai.engine import cache
from cai.errors import CaiError
from cai.media.presets import PRESETS
from cai.plan import CutLayer, Plan, Segment, VideoLayer
from cai.preview import live

WORKER_MEMORY = 500 * 1024**2  # the budget for one worker
SPARE_MEMORY = 1024**3  # left for everything else on the machine
FINDING_MEMORY = 400 * 1024**2  # what the model behind cutout() adds to that


@dataclass(frozen=True, slots=True)
class Job:
    segment: Segment
    path: Path  # where the cache keeps it
    cached: bool
    cost: int  # layers drawn, summed over frames


@dataclass(frozen=True, slots=True)
class Report:
    segments: int
    rendered: int
    workers: int
    peak_memory: int  # of the largest worker, 0 when unknown


def output_size(plan: Plan, mode: str) -> tuple[int, int]:
    """Drafts are half size, rounded to the even numbers H.264 needs."""
    if mode != "draft":
        return plan.size
    width, height = (max(2, round(side / 4) * 2) for side in plan.size)
    return width, height


def jobs(plan: Plan, mode: str) -> list[Job]:
    """Every segment in order, with its cache state."""
    size = output_size(plan, mode)
    found: list[Job] = []
    for segment in plan.segments:
        key = cache.segment_key(plan, segment, size, PRESETS[mode])
        path = cache.entry("segments", key, ".mp4")
        cost = sum(len(plan.visible(i)) for i in range(segment.first, segment.end))
        found.append(Job(segment, path, cache.find(path), cost))
    return found


def default_workers(extra: int = 0) -> int:
    """One per core, or fewer when free memory would not hold them.

    `extra` is what each needs besides the usual.
    """
    cores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    workers = cores or 1
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        fields = dict(line.split(":", 1) for line in meminfo.read_text().splitlines())
        free = int(fields["MemAvailable"].split()[0]) * 1024 - SPARE_MEMORY
        workers = min(workers, free // (WORKER_MEMORY + extra))
    return max(1, workers)


def _held(plan: Plan, mode: str) -> int:
    """Bytes needed for earlier frames, by effects such as trails, and for finding subjects."""
    width, height = output_size(plan, mode)
    looks_back = [fx.history for layer in plan.layers for fx in layer.fx]
    clips = [
        clip
        for layer in plan.layers
        for clip in ((layer.before, layer.after) if isinstance(layer, CutLayer) else (layer,))
    ]
    finding = any(isinstance(clip, VideoLayer) and clip.cutout for clip in clips)
    return 4 * width * height * max(looks_back, default=0) + finding * FINDING_MEMORY


def render(
    plan: Plan,
    path: Path,
    mode: str = "default",
    progress: Callable[[int], None] | None = None,
    workers: int | None = None,
    span: tuple[int, int] | None = None,
) -> Report:
    """Render what is not cached, then join everything into one file.

    `span` is a first frame and one past the last, to render only those with their sound.
    `progress` is given the number of finished frames each time a segment completes.
    """
    from cai.engine.join import join

    if span:
        inside = [
            Segment(max(part.first, span[0]), min(part.end, span[1]))
            for part in plan.segments
            if part.first < span[1] and part.end > span[0]
        ]
        plan = replace(plan, segments=tuple(inside))
    live.begin(*(span or (0, plan.frames)), float(plan.fps))
    every = jobs(plan, mode)
    for job in every:
        if job.cached:
            live.ready(job.path, job.segment.first)
    missing = {job.path: job for job in every if not job.cached}  # equal segments render once
    todo = sorted(missing.values(), key=lambda job: job.cost, reverse=True)
    finished = sum(job.segment.length for job in every if job.cached)
    if progress and finished:
        progress(finished)

    def done(job: Job) -> None:
        nonlocal finished
        finished += sum(other.segment.length for other in every if other.path == job.path)
        if progress:
            progress(finished)

    count = min(workers or default_workers(_held(plan, mode)), len(todo))
    peak = _run(plan, todo, mode, count, done) if todo else 0
    sound = None
    if plan.sounds:
        from cai.audio.mix import track

        sound = track(plan, span)
    join(path, [(job.path, job.segment.length) for job in every], plan.fps, sound)
    cache.evict()
    return Report(len(every), len(todo), count, peak)


def _run(plan: Plan, todo: list[Job], mode: str, count: int, done: Callable[[Job], None]) -> int:
    from cai.engine import worker

    size = output_size(plan, mode)
    if count == 1:  # starting a process would only add delay
        with worker.FrameRenderer(plan, size) as renderer:
            for job in todo:
                worker.render_segment(renderer, job.segment, job.path, mode)
                done(job)
        return worker.peak_memory()

    peak = 0
    pool = ProcessPoolExecutor(count, get_context("spawn"), worker.start, (plan, size))
    try:
        futures = {pool.submit(worker.run, job.segment, job.path, mode): job for job in todo}
        for future in as_completed(futures):
            peak = max(peak, future.result())
            done(futures[future])
    except BrokenProcessPool as error:
        raise CaiError(
            "E009",
            "A render worker stopped unexpectedly, most often because memory ran out.",
            fix="render again with fewer workers, such as --workers 2; finished parts are kept",
        ) from error
    finally:
        pool.shutdown(cancel_futures=True)
    return peak
