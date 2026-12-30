"""Render segments into files. Runs inside worker processes."""

import signal
import sys
from pathlib import Path

import cv2

from cai.engine.render import FrameRenderer
from cai.media.encode import Encoder
from cai.plan import Plan, Segment
from cai.preview import live


def render_segment(renderer: FrameRenderer, segment: Segment, path: Path, mode: str) -> None:
    with Encoder(path, renderer.size, renderer.plan.fps, mode) as encoder:
        for index in range(segment.first, segment.end):
            image = renderer.frame(index)
            encoder.write(image)
            live.show(index, image)


def peak_memory() -> int:
    """The most memory this process has used, in bytes. 0 where that is not reported."""
    if sys.platform == "win32":
        return 0
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


# One renderer per worker process, kept so that decoders stay open between segments.
_renderer: FrameRenderer | None = None


def _return_freed_frames() -> None:
    """Make glibc give large freed blocks back to the system.

    By default it keeps them, and after a few segments the leftovers double a worker's memory.
    """
    if not sys.platform.startswith("linux"):
        return
    import ctypes

    libc = ctypes.CDLL(None)
    if hasattr(libc, "gnu_get_libc_version"):
        trim_threshold, mmap_threshold = -1, -3  # from malloc.h
        libc.mallopt(mmap_threshold, 1 << 20)
        libc.mallopt(trim_threshold, 1 << 20)


def start(plan: Plan, size: tuple[int, int]) -> None:
    """Prepare a worker process. Parallelism comes from the number of workers, not threads."""
    global _renderer
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # the parent decides when to stop
    cv2.setNumThreads(1)
    _return_freed_frames()
    _renderer = FrameRenderer(plan, size, threads=1)


def run(segment: Segment, path: Path, mode: str) -> int:
    """Render one segment in a worker process. Returns its peak memory."""
    assert _renderer is not None, "start() runs first in every worker"
    render_segment(_renderer, segment, path, mode)
    return peak_memory()
