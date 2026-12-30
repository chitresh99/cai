"""Step 3: speed ramps show the right frame, and moves land where they should."""

import math
import random
import tracemalloc
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from cai import CaiError, Project, ease
from cai.compile import compile_project
from cai.ease import NAMES, Ease, curve
from cai.engine.schedule import jobs, render
from cai.engine.worker import FrameRenderer
from cai.plan import Plan, VideoLayer
from cai.project import VideoClip
from tests.clips import SIZE, flat, identify, make, read


def one(
    root: Path, name: str = "a.mp4", seconds: float = 1.0, start: float = 0
) -> tuple[Project, VideoClip]:
    p = Project(size=SIZE, background="#FF0000")
    return p, p.video(name, at=0, until=seconds, start=start)


def frames(p: Project, root: Path) -> list[int]:
    plan = compile_project(p, root)
    with FrameRenderer(plan) as renderer:
        return [identify(renderer.frame(i))[1] for i in range(plan.frames)]


def slow_integral(keys: list[tuple[float, float]], shape: Ease, until: float) -> float:
    """The area under a ramp, by brute force and sharing no code with cai."""
    steps = 20000
    total = 0.0
    for i in range(steps):
        t = (i + 0.5) * until / steps
        value = keys[0][1] if t < keys[0][0] else keys[-1][1]
        for (t0, v0), (t1, v1) in zip(keys, keys[1:], strict=False):
            if t0 <= t < t1:
                value = v0 + (v1 - v0) * shape((t - t0) / (t1 - t0))
        total += value * until / steps
    return total


@pytest.mark.parametrize("shape", ["linear", "in_out_cubic", "out_expo", "hold"])
def test_speed_ramp_shows_the_correct_frame_throughout(tmp_path: Path, shape: str) -> None:
    make(tmp_path / "a.mp4", count=200)
    keys = [(0.0, 2.5), (0.6, 0.3), (1.2, 0.3), (1.35, 2.0)]  # the ramp in the README
    p, clip = one(tmp_path, seconds=2.0, start=0.5)
    clip.speed(keys, ease=getattr(ease, shape))
    p2 = Project(size=SIZE)
    p2.layers = p.layers
    render(compile_project(p2, tmp_path), tmp_path / "out.mp4", workers=1)
    shown = [frame for _, frame in read(tmp_path / "out.mp4")]
    assert len(shown) == 60
    for i, frame in enumerate(shown):
        exact = (0.5 + slow_integral(keys, getattr(ease, shape), i / 30)) * 30
        near = abs(exact - round(exact)) < 0.02  # on the line between two frames
        assert frame in ({round(exact) - 1, round(exact)} if near else {math.floor(exact)})
    assert shown == sorted(shown)


def test_constant_speed(tmp_path: Path) -> None:
    make(tmp_path / "a.mp4", count=90)
    p, clip = one(tmp_path)
    clip.speed(2)
    assert frames(p, tmp_path) == list(range(0, 60, 2))
    clip.speed(0.5)
    assert frames(p, tmp_path) == [i // 2 for i in range(30)]


def test_reverse_freeze_and_stutter(tmp_path: Path) -> None:
    make(tmp_path / "a.mp4", count=60)
    p, clip = one(tmp_path)
    clip.reverse()
    assert frames(p, tmp_path) == list(range(29, -1, -1))

    p, clip = one(tmp_path)
    clip.freeze(at=0.2, hold=0.1)
    clip.freeze(at=0.5, hold=0.2)
    assert frames(p, tmp_path) == [*range(6), 6, 6, 6, *range(6, 12), *[12] * 6, *range(12, 21)]

    p, clip = one(tmp_path)
    clip.stutter(at=0.2, frames=3, repeats=3)
    assert frames(p, tmp_path) == [*range(6), *[6, 7, 8] * 3, *range(9, 24)]


def test_ramp_past_the_end_says_how_far(tmp_path: Path) -> None:
    make(tmp_path / "a.mp4")  # two seconds
    p, clip = one(tmp_path, seconds=1.5, start=0.5)
    clip.speed(2)
    with pytest.raises(CaiError) as caught:
        compile_project(p, tmp_path)
    assert caught.value.code == "E002"
    assert "1.500s past" in caught.value.message
    assert caught.value.fix == "until=0.766"  # 23 frames, the last at 1.967s
    clip.until = 0.766
    compile_project(p, tmp_path)


@pytest.mark.parametrize("name", NAMES)
def test_easings_start_and_land_exactly(name: str) -> None:
    shape = getattr(ease, name)
    assert shape(0) == pytest.approx(0, abs=1e-9)
    assert shape(1) == pytest.approx(1, abs=1e-9)
    steps = [shape(i / 1000) for i in range(1001)]
    if name != "hold":
        assert max(abs(a - b) for a, b in zip(steps, steps[1:], strict=False)) < 0.05
    if name.split("_")[-1] not in ("back", "elastic"):
        assert -1e-9 <= min(steps) and max(steps) <= 1 + 1e-9


def test_springs_and_beziers() -> None:
    assert ease.bezier(1 / 3, 1 / 3, 2 / 3, 2 / 3)(0.3) == pytest.approx(0.3, abs=1e-6)
    bouncy, stiff = ease.spring(170, 8), ease.spring(170, 60)
    assert max(bouncy(i / 100) for i in range(101)) > 1.2
    assert max(stiff(i / 100) for i in range(101)) <= 1 + 1e-9
    assert bouncy(0) == stiff(0) == 0
    assert bouncy(1) == stiff(1) == 1


def test_keyframes() -> None:
    made = curve("x", [(0.2, 1), (0.4, 3), (0.6, 5, ease.hold)])
    assert [made.at(t) for t in (0, 0.2, 0.3, 0.5, 0.6, 9)] == pytest.approx([1, 1, 2, 3, 5, 5])


def white(renderer: FrameRenderer, i: int) -> np.ndarray:
    return renderer.frame(i)[:, :, 0] > 250


def box(mask: np.ndarray) -> tuple[int, int, int, int]:
    rows, columns = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    return int(columns[0]), int(rows[0]), int(columns[-1]) + 1, int(rows[-1]) + 1


def test_placing(tmp_path: Path) -> None:
    flat(tmp_path / "w.mkv", (255, 255, 255), "bgr0", 60)
    width, height = SIZE

    def seen(set_up: object, frame: int = 0) -> tuple[int, int, int, int]:
        p, clip = one(tmp_path, "w.mkv")
        assert callable(set_up)
        set_up(clip)
        with FrameRenderer(compile_project(p, tmp_path)) as renderer:
            return box(white(renderer, frame))

    assert seen(lambda c: c.scale(0.5)) == (24, 40, 72, 120)
    assert seen(lambda c: c.scale(0.5).place("bottom_right")) == (48, 80, width, height)
    assert seen(lambda c: c.scale(0.5).place("top_left", dx=10, dy=4)) == (10, 4, 58, 84)
    assert seen(lambda c: c.move(x=[(0, -40), (0.5, 0)]), 0) == (0, 0, 56, height)
    assert seen(lambda c: c.move(x=[(0, -40), (0.5, 0)]), 15) == (0, 0, width, height)
    assert seen(lambda c: c.scale(0.5).rotate(90)) == (8, 56, 88, 104)


def test_turns_are_clockwise_and_fit_still_applies(tmp_path: Path) -> None:
    make(tmp_path / "a.mp4", size=(128, 128))
    p = Project(size=(128, 128))
    p.video("a.mp4", at=0, until=1).rotate(90)
    with FrameRenderer(compile_project(p, tmp_path)) as renderer:
        assert identify(np.rot90(renderer.frame(9))) == (1, 9)


def test_place_chooses_which_part_of_a_wide_clip_shows(tmp_path: Path) -> None:
    make(tmp_path / "wide.mp4", size=(384, 160))
    seen = []
    for anchor in ("left", "right"):
        p, clip = one(tmp_path, "wide.mp4")
        clip.place(anchor)
        with FrameRenderer(compile_project(p, tmp_path)) as renderer:
            seen.append(renderer.frame(9)[:, :, :3].copy())
    p = Project(size=(384, 160))
    p.video("wide.mp4", at=0, until=1)
    with FrameRenderer(compile_project(p, tmp_path)) as renderer:
        whole = renderer.frame(9)[:, :, :3].astype(int)
    assert abs(seen[0] - whole[:, :96]).max() <= 1
    assert abs(seen[1] - whole[:, -96:]).max() <= 1


def test_a_still_pose_matches_no_pose(tmp_path: Path) -> None:
    make(tmp_path / "a.mp4", size=(160, 200))
    images = []
    for posed in (False, True):
        p, clip = one(tmp_path)
        if posed:
            clip.scale(1)
        with FrameRenderer(compile_project(p, tmp_path)) as renderer:
            images.append(renderer.frame(9).astype(int))
    assert abs(images[0] - images[1]).mean() < 1.5


def busy(clip: VideoClip) -> None:
    """Every camera move at once."""
    clip.punch(at=0, amount=0.2).shake(at=0.1, amount=14, decay=0.5).drift(4).push(0.1)
    clip.pulse([0.3, 0.6, 9.0]).rotate([(0, -3), (1, 5)]).spin(at=0.6, duration=0.3)


@pytest.mark.parametrize("whip", [None, "left", "up"])
def test_moves_never_show_the_edge(tmp_path: Path, whip: str | None) -> None:
    flat(tmp_path / "w.mkv", (255, 255, 255), "bgr0", 60)
    p, clip = one(tmp_path, "w.mkv")
    busy(clip)
    if whip:
        clip.whip(whip, at=0.2)
    plan = compile_project(p, tmp_path)
    assert all(video(plan).covers)
    for size in (SIZE, (48, 80)):
        with FrameRenderer(plan, size) as renderer:
            assert all(white(renderer, i).all() for i in range(plan.frames))


def test_edges_can_be_shown(tmp_path: Path) -> None:
    flat(tmp_path / "w.mkv", (255, 255, 255), "bgr0", 60)
    p, clip = one(tmp_path, "w.mkv")
    clip.fit("cover", edges="show").rotate(20)
    plan = compile_project(p, tmp_path)
    assert not any(video(plan).covers)
    with FrameRenderer(plan) as renderer:
        assert renderer.frame(0)[0, 0].tolist() == [0, 0, 255, 255]


def test_moves_are_the_same_in_any_order(tmp_path: Path) -> None:
    make(tmp_path / "a.mp4", size=(160, 96))
    p, clip = one(tmp_path)
    busy(clip)
    clip.whip("right", at=0.4).motion_blur()
    card = p.video("a.mp4", at=0.2, until=0.9).scale(0.4).place("top_right").opacity(0.7)
    card.fit("contain").shake(at=0.3).spin(at=0.5)
    plan = compile_project(p, tmp_path)
    order = list(range(plan.frames))
    with FrameRenderer(plan) as renderer:
        forwards = [renderer.frame(i).tobytes() for i in order]
        for i in [*reversed(order), *random.Random(2).sample(order, len(order))]:
            assert renderer.frame(i).tobytes() == forwards[i]
    render(plan, tmp_path / "one.mp4", workers=1)
    one_worker = (tmp_path / "one.mp4").read_bytes()
    from cai.engine import cache

    cache.clear()
    render(plan, tmp_path / "two.mp4", workers=2)
    assert (tmp_path / "two.mp4").read_bytes() == one_worker


def video(plan: Plan, index: int = 0) -> VideoLayer:
    layer = plan.layers[index]
    assert isinstance(layer, VideoLayer)
    return layer


def zoom(plan: Plan, frame: int) -> float:
    layer = video(plan, -1)
    pose = layer.poses[frame - layer.first]
    return pose.samples[0][0]


def test_punch_peaks_on_its_frame_then_settles(tmp_path: Path) -> None:
    make(tmp_path / "a.mp4", count=90)
    p = Project(size=SIZE)
    p.video("a.mp4", at=0.5, until=2).punch(at=1.0, amount=0.2, decay=0.2)
    plan = compile_project(p, tmp_path)
    assert zoom(plan, 29) == pytest.approx(1)
    assert zoom(plan, 30) == pytest.approx(1.2)
    assert zoom(plan, 30) > zoom(plan, 32) > zoom(plan, 35) > 1
    assert zoom(plan, 36) == pytest.approx(1)


def test_draft_matches_the_final(tmp_path: Path) -> None:
    make(tmp_path / "a.mp4", size=(160, 96))
    p, clip = one(tmp_path)
    busy(clip)
    plan = compile_project(p, tmp_path)
    with FrameRenderer(plan) as full, FrameRenderer(plan, (48, 80)) as half:
        for i in (0, 4, 11, 21, 29):
            large = full.frame(i).astype(int)
            shrunk = (large[::2, ::2] + large[1::2, ::2] + large[::2, 1::2] + large[1::2, 1::2]) / 4
            assert abs(shrunk - half.frame(i)).mean() < 5


def test_blur_only_where_it_moves(tmp_path: Path) -> None:
    make(tmp_path / "a.mp4")
    p, clip = one(tmp_path)
    clip.fit("cover", edges="show").move(x=[(0.2, 0), (0.4, 60)]).motion_blur()
    layer = video(compile_project(p, tmp_path))
    blurred = [i for i, pose in enumerate(layer.poses) if len(pose.samples) > 1]
    assert blurred == list(range(6, 12))


def test_opacity(tmp_path: Path) -> None:
    flat(tmp_path / "w.mkv", (255, 255, 255), "bgr0", 60)
    p, clip = one(tmp_path, "w.mkv")
    clip.opacity([(0, 0), (0.4, 1)])
    plan = compile_project(p, tmp_path)
    assert plan.visible(0) == ()
    with FrameRenderer(plan) as renderer:
        levels = [int(renderer.frame(i)[80, 48, 0]) for i in (0, 6, 12)]
    assert levels == pytest.approx([0, 128, 255], abs=1)


@pytest.mark.parametrize("fit", ["contain", "blur_fill", "stretch"])
def test_other_fits_move_too(tmp_path: Path, fit: str) -> None:
    make(tmp_path / "wide.mp4", size=(160, 96))
    p, clip = one(tmp_path, "wide.mp4")
    clip.fit(fit).move(y=20)
    with FrameRenderer(compile_project(p, tmp_path)) as renderer:
        image = renderer.frame(9)
    if fit != "stretch":
        assert identify(image[51 + 20 : 51 + 20 + 58]) == (1, 9)
    red = image[-1, 0].tolist() == [0, 0, 255, 255]
    assert red == (fit == "contain")


def test_cache_follows_motion(tmp_path: Path) -> None:
    make(tmp_path / "a.mp4", count=200)

    def keys(amount: float = 0.1, seed: int = 0) -> list[str]:
        p = Project(size=SIZE, seed=seed)
        p.video("a.mp4", at=0, until=2).punch(at=1, amount=amount)
        p.video("a.mp4", at=2, until=4).shake(at=3)
        return [job.path.name for job in jobs(compile_project(p, tmp_path), "default")]

    base = keys()
    assert keys() == base
    assert [a == b for a, b in zip(base, keys(amount=0.2), strict=True)] == [False, True]
    assert [a == b for a, b in zip(base, keys(seed=1), strict=True)] == [True, False]


def test_moving_does_not_allocate(tmp_path: Path) -> None:
    make(tmp_path / "a.mkv", count=120, size=(160, 96))
    p = Project(size=(480, 800))
    clip = p.video("a.mkv", at=0, until=4)
    clip.drift().whip(at=0.5).spin(at=1, duration=1).shake(at=2, decay=2)
    card = p.video("a.mkv", at=0, until=4).scale(0.5).opacity(0.5).motion_blur()
    card.move(x=[(0, -200), (3, 200)]).spin(at=1.5, duration=1)
    with FrameRenderer(compile_project(p, tmp_path)) as renderer:
        for i in range(60):
            renderer.frame(i)
        tracemalloc.start()
        before = tracemalloc.get_traced_memory()[0]
        for i in range(10, 110):
            renderer.frame(i)
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
    assert peak - before < 480 * 800 // 4


def test_mistakes_are_explained(tmp_path: Path) -> None:
    p, clip = one(tmp_path)

    def fail(action: object) -> CaiError:
        assert callable(action)
        with pytest.raises(CaiError) as caught:
            action()
        assert caught.value.location and caught.value.location.startswith("test_motion.py")
        return caught.value

    assert fail(lambda: clip.whip("lft")).fix == 'use "left"'
    assert fail(lambda: ease.out_cubik).fix == 'use "out_cubic"'
    assert "outside layer" in fail(lambda: clip.punch(at=3)).message
    assert "out of order" in fail(lambda: clip.scale([(1, 1), (0.5, 2)])).message
    assert fail(lambda: clip.speed(-1)).code == "E007"
    assert fail(lambda: clip.opacity(2)).code == "E007"
    assert fail(lambda: clip.scale("big")).code == "E007"  # type: ignore[arg-type]


def test_exact_rates_keep_beats_on_frames(tmp_path: Path) -> None:
    fps = Fraction(30000, 1001)
    make(tmp_path / "a.mp4", count=200, fps=fps)
    p = Project(size=SIZE, fps=fps)
    beats = [i * 60 / 128 for i in range(12)]
    p.video("a.mp4", at=0, until=6).pulse(beats, amount=0.1)
    plan = compile_project(p, tmp_path)
    for beat in beats[1:]:
        frame = math.floor(beat * fps + 0.5)
        assert zoom(plan, frame) == pytest.approx(1.1)
        assert zoom(plan, frame - 1) < 1.01
