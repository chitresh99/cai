"""Step 2: workers, segments, joining and the cache change speed, never the result."""

import hashlib
import os
import pickle
import tracemalloc
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from multiprocessing import get_context
from pathlib import Path

import av
import numpy as np
import pytest

from cai import CaiError, Project
from cai.compile import compile_project
from cai.engine import cache, worker
from cai.engine.schedule import jobs, render
from cai.engine.worker import FrameRenderer
from cai.media.encode import Encoder
from cai.plan import Plan, Segment
from tests.clips import SIZE, flat, make, read


def montage(root: Path, fps: Fraction | int = 30, swap: float = 0, title: str = "c") -> Plan:
    """Nine seconds: three shots, a long one, and a gap at the end of the second."""
    for clip in (1, 2, 3):
        if not (root / f"{clip}.mp4").exists():
            make(root / f"{clip}.mp4", clip, count=200, fps=fps)
    p = Project(size=SIZE, fps=fps, background="#102030")
    p.video("1.mp4", at=0, until=1.5)
    p.video("2.mp4", at=1.5, until=2.9, start=1 + swap)
    p.video("3.mp4", at=3.1, until=6, name=title)
    return compile_project(p, root)


def digests(segment: Segment) -> list[str]:
    """Runs in a worker process: a hash of each frame before encoding."""
    renderer = worker._renderer
    assert renderer is not None
    return [
        hashlib.sha256(renderer.frame(i).tobytes()).hexdigest()
        for i in range(segment.first, segment.end)
    ]


def test_frames_are_identical_on_any_worker(tmp_path: Path) -> None:
    plan = montage(tmp_path)
    with FrameRenderer(plan) as renderer:
        alone = [
            hashlib.sha256(renderer.frame(i).tobytes()).hexdigest() for i in range(plan.frames)
        ]
    pool = ProcessPoolExecutor(3, get_context("spawn"), worker.start, (plan, SIZE))
    with pool:
        shared = list(pool.map(digests, reversed(plan.segments)))
    assert [digest for part in reversed(shared) for digest in part] == alone


@pytest.mark.parametrize("fps", [24, Fraction(30000, 1001), 60])
def test_joins_are_invisible(tmp_path: Path, fps: Fraction | int) -> None:
    plan = montage(tmp_path, fps) if fps != 60 else montage_60(tmp_path)
    one = render(plan, tmp_path / "one.mp4", workers=1)
    cache.clear()
    many = render(plan, tmp_path / "many.mp4", workers=3)
    assert one.rendered == many.rendered == len(plan.segments) > 2
    assert many.workers == 3
    assert (tmp_path / "one.mp4").read_bytes() == (tmp_path / "many.mp4").read_bytes()

    with av.open(str(tmp_path / "many.mp4")) as container:
        stream = container.streams.video[0]
        assert stream.frames == plan.frames
        times = []
        for frame in container.decode(stream):
            assert frame.pts is not None and frame.time_base is not None
            times.append(Fraction(frame.pts) * Fraction(str(frame.time_base)))
    assert times == [i / plan.fps for i in range(plan.frames)]
    with FrameRenderer(plan) as renderer:
        from tests.clips import identify

        expected = [identify(renderer.frame(i)) for i in range(plan.frames)]
    assert read(tmp_path / "many.mp4") == expected


def montage_60(root: Path) -> Plan:
    for clip in (1, 2):
        make(root / f"{clip}.mp4", clip, count=200, fps=60)
    p = Project(size=SIZE, fps=60)
    p.video("1.mp4", at=0, until=1.7)
    p.video("2.mp4", at=1.7, until=3)
    p.video("1.mp4", at=3, until=6, start=0.2)
    return compile_project(p, root)


def test_segments_follow_cuts_and_stay_in_range(tmp_path: Path) -> None:
    make(tmp_path / "a.mp4", count=600)
    p = Project(size=SIZE)
    edges = [0, 0.3, 0.6, 2.0, 2.2, 2.4, 13.0, 13.4]
    for first, end in zip(edges, edges[1:], strict=False):
        p.video("a.mp4", at=first, until=end, start=first)
    plan = compile_project(p, tmp_path)
    assert plan.segments[0].first == 0
    assert plan.segments[-1].end == plan.frames
    for left, right in zip(plan.segments, plan.segments[1:], strict=False):
        assert left.end == right.first
    assert all(30 <= segment.length <= 120 for segment in plan.segments)
    assert 60 in {segment.first for segment in plan.segments}


def test_unchanged_edit_renders_nothing(tmp_path: Path) -> None:
    first = render(montage(tmp_path), tmp_path / "a.mp4", workers=1)
    again = render(montage(tmp_path), tmp_path / "b.mp4", workers=1)
    assert first.rendered == first.segments
    assert again.rendered == 0
    assert (tmp_path / "a.mp4").read_bytes() == (tmp_path / "b.mp4").read_bytes()


def test_only_changed_segments_render(tmp_path: Path) -> None:
    render(montage(tmp_path), tmp_path / "a.mp4", workers=1)
    assert render(montage(tmp_path, swap=0.1), tmp_path / "a.mp4", workers=1).rendered == 1
    # A name is not visible, so it does not count as a change.
    assert render(montage(tmp_path, title="new"), tmp_path / "a.mp4", workers=1).rendered == 0


def test_every_input_changes_the_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    make(tmp_path / "a.mp4", size=(160, 96))

    def key(
        mode: str = "default", fit: str = "contain", start: float = 0, back: str = "#000000"
    ) -> str:
        p = Project(size=SIZE, background=back)
        p.video("a.mp4", at=0, until=1, start=start).fit(fit)
        return jobs(compile_project(p, tmp_path), mode)[0].path.name

    base = key()
    assert key() == base
    changed = [key("draft"), key("best"), key(fit="cover"), key(start=0.1)]
    changed.append(key(back="#FFFFFF"))
    os.utime(tmp_path / "a.mp4", (1, 1))
    changed.append(key())
    make(tmp_path / "a.mp4", 2, size=(160, 96))
    changed.append(key())
    monkeypatch.setattr(cache, "engine_version", lambda: "newer")
    changed.append(key())
    assert len({base, *changed}) == len(changed) + 1


def test_repeated_segment_renders_once(tmp_path: Path) -> None:
    make(tmp_path / "a.mp4")
    p = Project(size=SIZE)
    p.video("a.mp4", at=0, until=1)
    p.video("a.mp4", at=1, until=2)
    report = render(compile_project(p, tmp_path), tmp_path / "out.mp4", workers=1)
    assert (report.segments, report.rendered) == (2, 1)
    assert [frame for _, frame in read(tmp_path / "out.mp4")] == [*range(30), *range(30)]


def test_interrupted_render_resumes(tmp_path: Path, own_cache: Path) -> None:
    plan = montage(tmp_path)
    out = tmp_path / "out"

    def stop(done: int) -> None:
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        render(plan, out / "x.mp4", progress=stop, workers=1)
    assert not out.exists() or list(out.iterdir()) == []
    assert list(own_cache.rglob("*.part")) == []
    report = render(plan, out / "x.mp4", workers=1)
    assert report.rendered == report.segments - 1


def test_damaged_segment_is_removed(tmp_path: Path) -> None:
    plan = montage(tmp_path)
    render(plan, tmp_path / "a.mp4", workers=1)
    first, second = (job.path for job in jobs(plan, "default")[:2])
    data = first.read_bytes()
    make(tmp_path / "short.mp4", count=5)
    first.write_bytes((tmp_path / "short.mp4").read_bytes())
    with pytest.raises(CaiError) as caught:
        render(plan, tmp_path / "b.mp4", workers=1)
    assert caught.value.code == "E009"
    assert not (tmp_path / "b.mp4").exists()
    assert second.exists()
    assert render(plan, tmp_path / "b.mp4", workers=1).rendered == 1
    assert first.read_bytes() == data


def test_eviction_drops_the_least_recently_used(own_cache: Path) -> None:
    paths = [cache.entry("segments", f"{i}{i}", ".mp4") for i in range(4)]
    for age, path in enumerate(paths):
        path.parent.mkdir(parents=True)
        path.write_bytes(bytes(100))
        os.utime(path, (1000 + age, 1000 + age))
    assert cache.find(paths[0])  # used now, so it is the newest
    cache.evict(limit=200)
    assert [path.exists() for path in paths] == [True, False, False, True]


def die(segment: Segment, path: Path, mode: str) -> int:
    """Stands in for worker.run: the process vanishes, as when memory runs out."""
    os._exit(1)


def test_dead_worker_is_explained(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(worker, "run", die)
    with pytest.raises(CaiError) as caught:
        render(montage(tmp_path), tmp_path / "a.mp4", workers=2)
    assert caught.value.code == "E009"
    assert not (tmp_path / "a.mp4").exists()


def test_errors_survive_a_worker(tmp_path: Path) -> None:
    error = pickle.loads(pickle.dumps(CaiError("E001", "bad", fix="good", location="edit.py:3")))
    assert (error.code, error.message, error.fix, error.location) == (
        "E001",
        "bad",
        "good",
        "edit.py:3",
    )


@pytest.mark.parametrize("case", ["cover", "blur_fill", "alpha"])
def test_the_loop_does_not_allocate(tmp_path: Path, case: str) -> None:
    if case == "alpha":
        flat(tmp_path / "a.mkv", (200, 0, 0, 128), "bgra", 120)
    else:
        make(tmp_path / "a.mkv", count=120, size=(160, 96))
    p = Project(size=(480, 800))
    p.video("a.mkv", at=0, until=4).fit(case if case == "blur_fill" else "cover")
    with FrameRenderer(compile_project(p, tmp_path)) as renderer:
        for i in range(3):
            renderer.frame(i)
        tracemalloc.start()
        before = tracemalloc.get_traced_memory()[0]
        for i in range(3, 103):
            renderer.frame(i)
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
    assert peak - before < 480 * 800 // 4  # a sixteenth of one frame


@pytest.mark.parametrize("mode", ["draft", "default", "best"])
def test_encoding_is_repeatable(tmp_path: Path, mode: str) -> None:
    """x264 can differ between runs, depending on the CPU and on what was in memory before."""
    rng = np.random.default_rng(5)
    scene = np.zeros((320, 192, 4), np.uint8)
    scene[:, :, 3] = 255
    for _ in range(25):
        y, x, high, wide = (*rng.integers(0, 170, 2), *rng.integers(3, 20, 2))
        scene[y : y + high, x : x + wide, :3] = rng.integers(60, 255, 3)
    frames = [np.ascontiguousarray(scene[i : i + 160, i // 2 : i // 2 + 96]) for i in range(150)]
    seen = set()
    for attempt in range(8):
        dirt = [np.full(7919 * (i + attempt + 1), 37 * i % 256, np.uint8) for i in range(40)]
        del dirt
        with Encoder(tmp_path / "x.mp4", (96, 160), Fraction(30), mode) as encoder:
            for frame in frames:
                encoder.write(frame)
        seen.add((tmp_path / "x.mp4").read_bytes())
    assert len(seen) == 1
