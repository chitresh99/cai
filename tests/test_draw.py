"""Step 8: pictures made by code, moved, kept, cached and explained like any other layer."""

import tracemalloc
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import skia

from cai import CaiError, Project
from cai.compile import compile_project, load
from cai.engine.drawing import Frame
from cai.engine.render import FrameRenderer
from cai.engine.schedule import jobs, render
from cai.listing import listing
from cai.plan import DrawLayer, Plan
from tests.test_sound import ticks, write

SIZE = (108, 192)
ROOT = Path()
calls: list[int] = []


def square(canvas: skia.Canvas, frame: Frame, size: float = 40, color: str = "#FF0000") -> None:
    """A still square in the middle."""
    calls.append(1)
    x, y = frame.size[0] / 2, frame.size[1] / 2
    red, green, blue = (int(color[i : i + 2], 16) for i in (1, 3, 5))
    paint = skia.Paint(Color=skia.Color(red, green, blue))
    canvas.drawRect(skia.Rect.MakeXYWH(x - size / 2, y - size / 2, size, size), paint)


def slider(canvas: skia.Canvas, frame: Frame) -> None:
    x = frame.progress * frame.size[0]
    canvas.drawRect(skia.Rect.MakeXYWH(x - 2, 0, 4, 20), skia.Paint(Color=skia.ColorWHITE))


def project() -> Project:
    return Project(size=SIZE, fps=30)


def shown(plan: Plan, *frames: int, size: tuple[int, int] | None = None) -> list[np.ndarray]:
    with FrameRenderer(plan, size) as renderer:
        return [renderer.frame(i)[:, :, :3].copy() for i in frames]


def spots(image: np.ndarray) -> tuple[int, int, int, int]:
    rows, columns = np.nonzero(image.max(axis=2) > 100)
    return int(columns.min()), int(rows.min()), int(columns.max()) + 1, int(rows.max()) + 1


def test_a_function_draws_in_project_pixels() -> None:
    p = project()
    p.draw(square, at=0, until=1)
    plan = compile_project(p, ROOT)
    (whole,) = shown(plan, 3)
    assert spots(whole) == (34, 76, 74, 116) and tuple(whole[96, 54]) == (0, 0, 255)
    (half,) = shown(plan, 3, size=(54, 96))
    assert spots(half) == (17, 38, 37, 58)


def test_time_and_progress() -> None:
    p = project()
    p.draw(slider, at=0.5, until=1.5)
    p.draw("gradient", at=0, until=0.5, colors="#000000")
    plan = compile_project(p, ROOT)
    first, last = shown(plan, 15, 44)
    assert spots(first)[0] == 0 and spots(last)[2] == SIZE[0]


def test_parameters_take_keyframes_and_are_checked() -> None:
    p = project()
    p.draw(square, at=0, until=1, size=[(0, 20), (0.5, 60)])
    small, large = shown(compile_project(p, ROOT), 0, 20)
    assert spots(small)[2] - spots(small)[0] == 20 and spots(large)[2] - spots(large)[0] == 60
    mistakes: list[dict[str, Any]] = [{"siz": 3}, {"color": "red"}]
    for wrong in mistakes:
        with pytest.raises(CaiError) as caught:
            project().draw(square, at=0, until=1, **wrong)
        assert caught.value.code in ("E005", "E007") and caught.value.location


def test_it_moves_like_a_clip_and_a_draft_agrees() -> None:
    p = project()
    p.draw(square, at=0, until=1).move(x=[(0, -20), (0.5, 20)]).scale(0.5)
    plan = compile_project(p, ROOT)
    begin, end = shown(plan, 0, 20)
    assert spots(begin) == (24, 86, 44, 106) and spots(end) == (64, 86, 84, 106)
    (half,) = shown(plan, 20, size=(54, 96))
    assert np.abs(np.array(spots(half)) * 2 - spots(end)).max() <= 2


def test_a_still_picture_is_drawn_once_even_while_it_moves() -> None:
    p = project()
    p.draw(square, at=0, until=1).move(x=[(0, -20), (1, 20)])
    plan = compile_project(p, ROOT)
    calls.clear()
    shown(plan, *range(30))
    assert len(calls) == 1


def test_a_background_covers_the_frame() -> None:
    def layer(colors: str) -> DrawLayer:
        p = project()
        p.draw("gradient", at=0, until=1, colors=colors).shake(amount=10).rotate(5)
        found = compile_project(p, ROOT).layers[0]
        assert isinstance(found, DrawLayer)
        return found

    assert all(layer("#FF0000 #00FF00").hides(i) for i in range(30))
    assert not any(layer("#FF0000 #00FF0080").hides(i) for i in range(30))
    p = project()
    p.draw("gradient", at=0, until=1, colors="#FFFFFF").shake(amount=10).rotate(5)
    assert all(image.min() == 255 for image in shown(compile_project(p, ROOT), 0, 3, 9))


def test_what_cannot_reach_a_worker_is_refused() -> None:
    def inner(canvas: skia.Canvas, frame: Frame) -> None: ...

    for bad in (inner, lambda canvas, frame: None, print):
        with pytest.raises(CaiError) as caught:
            project().draw(bad, at=0, until=1)
        assert caught.value.code == "E007" and "effects.py" in caught.value.fix
    with pytest.raises(CaiError) as caught:
        project().draw("confeti", at=0, until=1)
    assert caught.value.fix == 'use "confetti"'


def failing(canvas: skia.Canvas, frame: Frame) -> None:
    raise ZeroDivisionError("nothing left")


def test_a_failure_says_where() -> None:
    p = project()
    p.draw(failing, at=0, until=1)
    with pytest.raises(CaiError) as caught:
        shown(compile_project(p, ROOT), 4)
    assert caught.value.code == "E010" and 'Drawing "failing"' in caught.value.message
    assert "nothing left" in caught.value.message and caught.value.location


EFFECTS = """
import skia

def bar(canvas, frame, tall: float = {tall}):
    box = skia.Rect.MakeWH(frame.size[0] * frame.progress, tall)
    canvas.drawRect(box, skia.Paint(Color=0xFFFFFFFF))

def dot(canvas, frame):
    canvas.drawCircle(50, 90, 9, skia.Paint(Color=0xFFFFFFFF))
"""
EDIT = """
from cai import Project
from {module} import bar, dot

def edit():
    p = Project(size=(108, 192), fps=30)
    p.draw("confetti", at=0, until=8)
    p.draw(bar, at=0, until=8)
    p.draw(dot, at=0, until=8)
    return p
"""


def test_own_drawings_reach_the_workers_and_the_cache(tmp_path: Path) -> None:
    import sys

    code, main = tmp_path / "own_drawings.py", tmp_path / "own_drawn_edit.py"
    code.write_text(EFFECTS.format(tall=20))
    main.write_text(EDIT.format(module="own_drawings"))
    plan = compile_project(load(main), tmp_path)
    one = render(plan, tmp_path / "one.mp4", workers=1)
    assert one.rendered == len(plan.segments) == 2
    first = (tmp_path / "one.mp4").read_bytes()
    from cai.engine import cache

    cache.clear()
    assert render(plan, tmp_path / "two.mp4", workers=2).workers == 2
    assert (tmp_path / "two.mp4").read_bytes() == first
    old = [job.path for job in jobs(plan, "default")]
    code.write_text(EFFECTS.format(tall=30))
    del sys.modules["own_drawings"]  # every command is a new process
    new = [job.path for job in jobs(compile_project(load(main), tmp_path), "default")]
    assert not set(old) & set(new)


def test_a_waveform_follows_its_file(tmp_path: Path) -> None:
    with pytest.raises(CaiError) as caught:
        p = project()
        p.draw("waveform", at=0, until=1)
        compile_project(p, tmp_path)
    assert "file=" in caught.value.fix and caught.value.location

    def key(times: list[float]) -> Path:
        write(tmp_path / "a.wav", ticks(times, 2))
        p = Project(size=(1080, 1920))
        p.draw("waveform", at=0, until=1, file="a.wav", band="all")
        plan = compile_project(p, tmp_path)
        (image,) = shown(plan, 15)
        columns = image.max(axis=2) > 200
        tall = columns.sum(axis=0)
        assert abs(int(tall.argmax()) - 540) < 40  # the tick at half a second is now
        return jobs(plan, "default")[0].path

    assert key([0.5]) != key([0.5, 1.5])


def test_a_counter_counts_and_does_not_tremble() -> None:
    p = Project(size=(1080, 1920))
    p.draw("counter", at=0, until=2, first=100, last=989, over=1)
    images = shown(compile_project(p, ROOT), *range(0, 50, 5))
    edges = np.array([spots(image) for image in images])
    assert np.ptp((edges[:, 0] + edges[:, 2]) / 2) < 30  # each digit stays in its own place
    assert np.array_equal(images[-1], images[-3]) and not np.array_equal(images[0], images[1])
    with pytest.raises(CaiError) as caught:
        p = project()
        p.draw("counter", at=0, until=1, font="No Such Font")
        compile_project(p, ROOT)
    assert caught.value.code == "E004" and caught.value.location


def test_drawing_allocates_no_frames() -> None:
    p = Project(size=(540, 960))
    p.draw("gradient", at=0, until=2, spin=30).drift()
    p.draw("confetti", at=0, until=2)
    with FrameRenderer(compile_project(p, ROOT)) as renderer:
        for i in range(60):
            renderer.frame(i)
        tracemalloc.start()
        try:
            before = tracemalloc.get_traced_memory()[0]
            for i in range(10, 50):
                renderer.frame(i)
            assert tracemalloc.get_traced_memory()[1] - before < 540 * 960
        finally:
            tracemalloc.stop()


def test_generators_are_listed() -> None:
    found = {item["name"]: item for item in listing("generators")["items"]["generators"]}
    named = "gradient mesh_gradient noise particles starfield grid_lines rays confetti paper blob"
    more = "waveform counter glint button ring_text world_map line_graph light_wall screen_wall"
    walls = "photo_wall photo_rush mark typed_wall arch nave_flight"
    assert set(found) == {*named.split(), *more.split(), *walls.split()}
    assert all(item["about"] and item["parameters"] for item in found.values())
