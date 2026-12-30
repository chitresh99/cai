"""Measure the engine against the budgets in the README."""

import os
import subprocess
import sys
import tempfile
import time
import tracemalloc
from collections.abc import Callable
from pathlib import Path
from typing import Any

from cai.compile import compile_project, load
from cai.errors import CaiError

SLACK = 1.15  # a budget is missed when it is exceeded by more than 15 percent
EDIT = Path(__file__).parents[2] / "benchmarks" / "cuts.py"
MOTION = EDIT.with_name("motion.py")
FAST = EDIT.with_name("fast_edit.py")


def bench() -> dict[str, Any]:
    if not EDIT.exists():
        raise CaiError("E008", f"{EDIT} is missing.", fix="run cai bench from a source checkout")
    make_footage(EDIT.parent / "assets")
    previous = os.environ.get("CAI_CACHE")
    # An empty cache of its own, so results are honest and the real cache is left alone.
    with tempfile.TemporaryDirectory(prefix="cai-bench-") as folder:
        os.environ["CAI_CACHE"] = folder
        try:
            rows = _measure(Path(folder))
        finally:
            os.environ.pop("CAI_CACHE")
            if previous is not None:
                os.environ["CAI_CACHE"] = previous
    lines = [
        f"{'ok  ' if row['ok'] else 'MISS'} {row['name']:42} {row['value']:>9.1f} "
        f"{row['unit']:6} {'at least' if row['higher'] else 'at most'} {row['budget']:g}"
        for row in rows
    ]
    return {"ok": all(row["ok"] for row in rows), "results": rows, "summary": "\n".join(lines)}


def _measure(folder: Path) -> list[dict[str, Any]]:
    from cai.engine.schedule import render

    rows: list[dict[str, Any]] = []

    def add(name: str, value: float, unit: str, budget: float, higher: bool = False) -> None:
        ok = value * SLACK >= budget if higher else value <= budget * SLACK
        row = {"name": name, "value": value, "unit": unit, "budget": budget, "higher": higher}
        rows.append({**row, "ok": ok})

    timed = "import time; t = time.perf_counter(); import cai; print(time.perf_counter() - t)"
    imports = [float(_python("-c", timed)) * 1000 for _ in range(5)]
    add("import cai", min(imports), "ms", 30)
    cli = ("-c", "from cai.cli import main; main()")
    add("cai --help", _best(lambda: _python(*cli, "--help")), "ms", 100)

    root = EDIT.parent
    plan = compile_project(load(EDIT), root)
    add("Compile, 41 layers", _best(lambda: compile_project(load(EDIT), root)), "ms", 50)

    look = (*cli, "look", str(EDIT), "--at", "14.9", "-o", str(folder / "look"))
    add("cai look --at, warm cache", _best(lambda: _python(*look)), "ms", 500)

    out = folder / "out.mp4"
    seconds, report = _timed(lambda: render(plan, out))
    add("Full render, cuts only", plan.frames / seconds, "fps", 30, higher=True)
    seconds, _ = _timed(lambda: render(plan, out, "draft"))
    add("Draft render, cuts only", plan.frames / seconds, "fps", 90, higher=True)

    moving = compile_project(load(MOTION), root)
    compiling = _best(lambda: compile_project(load(MOTION), root))
    add("Compile, a move on every cut", compiling, "ms", 50)
    seconds, moved = _timed(lambda: render(moving, folder / "motion.mp4"))
    add("Full render, a move on every cut", moving.frames / seconds, "fps", 30, higher=True)

    fast = compile_project(load(FAST), root)
    compiling = _best(lambda: compile_project(load(FAST), root))
    add("Compile the typical fast edit", compiling, "ms", 50)
    seconds, full = _timed(lambda: render(fast, folder / "fast.mp4"))
    add("Full render of the typical fast edit", fast.frames / seconds, "fps", 30, higher=True)
    seconds, _ = _timed(lambda: render(fast, folder / "fast-draft.mp4", "draft"))
    add("Draft render of the typical fast edit", fast.frames / seconds, "fps", 90, higher=True)

    peak = max(report.peak_memory, moved.peak_memory, full.peak_memory)
    if peak:
        add("Peak memory per worker", peak / 1024**2, "MB", 500)

    again = (*cli, "render", str(EDIT), "-o", str(out))
    add("Render with nothing changed", _best(lambda: _python(*again)), "ms", 1000)

    os.environ["CAI_BENCH_CHANGED"] = "1"
    try:
        changed = compile_project(load(EDIT), root)
    finally:
        del os.environ["CAI_BENCH_CHANGED"]
    add("Segments rendered after changing one clip", render(changed, out).rendered, "", 1)

    os.environ["CAI_BENCH_TITLE"] = "NO LIMITS"
    try:
        changed = compile_project(load(FAST), root)
    finally:
        del os.environ["CAI_BENCH_TITLE"]
    touched = sum(s.first < 397 and s.end > 307 for s in fast.segments)  # where the title shows
    rendered = render(changed, folder / "fast.mp4").rendered
    add("Segments rendered after changing one title", rendered, "", touched)

    from cai.check.edit import check_edit

    seconds, _ = _timed(lambda: check_edit(FAST))
    add("cai check on the typical fast edit", seconds, "s", 3)
    allocations = max(_allocations(plan), _allocations(moving), _allocations(fast))
    add("Full-frame allocations in the frame loop", allocations, "", 0)
    return rows


def _allocations(plan: Any) -> int:
    """Frame-sized blocks that Python or numpy still hold or briefly held over 100 frames."""
    from cai.engine.worker import FrameRenderer

    with FrameRenderer(plan) as renderer:
        for index in range(101):  # buffers are made the first time a move needs them
            renderer.frame(index)
        tracemalloc.start()
        try:
            before = tracemalloc.get_traced_memory()[0]
            for index in range(1, 101):
                renderer.frame(index)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
    return (peak - before) // (plan.size[0] * plan.size[1])


def _timed[T](action: Callable[[], T]) -> tuple[float, T]:
    started = time.perf_counter()
    result = action()
    return time.perf_counter() - started, result


def _best(action: Callable[[], object], runs: int = 3) -> float:
    """Milliseconds for the fastest run, which is the least disturbed by other programs."""
    return min(_timed(action)[0] for _ in range(runs)) * 1000


def _python(*args: str) -> str:
    done = subprocess.run([sys.executable, *args], capture_output=True, text=True, check=True)
    return done.stdout


def make_footage(folder: Path) -> None:
    """Four 8 second clips with movement and grain, so decoding costs something real."""
    import av
    import cv2
    import numpy as np
    from av.video.frame import VideoFrame

    from cai.files import complete

    for clip in range(4):
        path = folder / f"{clip}.mp4"
        if path.exists():
            continue
        rng = np.random.default_rng(clip)
        scene = cv2.resize(rng.integers(0, 255, (24, 16, 3), np.uint8), (1400, 2240))
        grain = rng.integers(0, 14, (2048, 1208, 3), np.uint8)
        with complete(path) as partial, av.open(str(partial), "w", format="mp4") as container:
            stream = container.add_stream("libx264", rate=30, options={"preset": "veryfast"})
            context = stream.codec_context
            context.width, context.height, context.pix_fmt = 1080, 1920, "yuv420p"
            for i in range(240):
                x, y = rng.integers(0, 128, 2)
                view = scene[i : i + 1920, i : i + 1080]
                image = np.asarray(cv2.add(view, grain[y : y + 1920, x : x + 1080]), np.uint8)
                container.mux(stream.encode(VideoFrame.from_ndarray(image, format="bgr24")))
            container.mux(stream.encode(None))
