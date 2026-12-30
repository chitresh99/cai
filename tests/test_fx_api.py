"""How effects, looks and transitions are asked for, joined, cached and explained."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from cai import CaiError, Project, effect, transition
from cai.compile import compile_project, load
from cai.engine import render as engine
from cai.engine.render import FrameRenderer
from cai.engine.schedule import jobs, render
from cai.filters import BLENDS
from cai.listing import listing
from cai.plan import CutLayer, Plan
from tests.clips import SIZE, flat, identify, make, read
from tests.scene import film


@pytest.fixture
def clips(tmp_path: Path) -> Path:
    make(tmp_path / "a.mp4", 1)
    make(tmp_path / "b.mp4", 2)
    return tmp_path


def two(until: float = 1.0, start: float = 0.5) -> Project:
    p = Project(size=SIZE, fps=30)
    p.video("a.mp4", at=0, until=until, name="one")
    p.video("b.mp4", at=until, until=until + 1, start=start, name="two")
    return p


def shown(plan: Plan, *frames: int) -> list[np.ndarray]:
    with FrameRenderer(plan) as renderer:
        return [renderer.frame(i).copy() for i in frames]


def fails(code: str, action: object, *args: object, **more: object) -> CaiError:
    assert callable(action)
    with pytest.raises(CaiError) as caught:
        action(*args, **more)
    assert caught.value.code == code
    return caught.value


# Transitions


def test_footage_keeps_running_through_a_transition(clips: Path) -> None:
    p = two()
    p.cut(1.0, "wipe", duration=0.2)
    plan = compile_project(p, clips)
    cut = next(layer for layer in plan.layers if isinstance(layer, CutLayer))
    assert (cut.first, cut.end, plan.frames, plan.cuts()) == (27, 33, 60, [30])
    before, after = shown(plan, 26, 33)
    assert identify(before[:, :, ::-1][:, :, 1:]) == (1, 26)
    assert identify(after[:, :, ::-1][:, :, 1:]) == (2, 18)  # 15 frames in, and 3 more
    assert [cut.before.look(i)[0] for i in (27, 32)] == [27, 32]
    assert [cut.after.look(i)[0] for i in (27, 32)] == [12, 17]


def test_a_hard_cut_changes_nothing(clips: Path) -> None:
    p = two()
    plain = compile_project(p, clips)
    p.cut(1.0, "hard")
    assert compile_project(p, clips) == plain


@pytest.mark.parametrize("backwards", [False, True])
def test_missing_footage_before_a_cut(clips: Path, backwards: bool) -> None:
    p = two(start=0 if not backwards else 1.0)
    if backwards:
        p.layers[1].reverse()  # type: ignore[union-attr]
    p.cut(1.0, "dissolve", duration=0.4)
    error = fails("E003", compile_project, p, clips)
    assert ("0.167s more" if backwards else "0.200s more") in error.message
    assert '"two"' in error.message and error.location
    fix = float(error.fix.split("start=")[1].split()[0])
    p = two(start=fix)
    if backwards:
        p.layers[1].reverse()  # type: ignore[union-attr]
    p.cut(1.0, "dissolve", duration=0.4)
    compile_project(p, clips)  # the suggested fix works


def test_missing_footage_after_a_cut(clips: Path) -> None:
    p = two(until=1.95)
    p.cut(1.95, "dissolve", duration=0.4)
    error = fails("E003", compile_project, p, clips)
    assert "after it ends" in error.message
    p = two(until=1.95)
    p.cut(1.95, "dissolve", duration=float(error.fix.split("duration=")[1]))
    compile_project(p, clips)


def test_cut_needs_two_clips_that_meet(clips: Path) -> None:
    p = two()
    p.cut(0.9, "dissolve")
    assert "1.000" in fails("E007", compile_project, p, clips).fix
    p = two()
    p.cut(1.0, "dissolve")
    p.cut(1.0, "wipe")
    fails("E007", compile_project, p, clips)


def test_layers_above_a_transition_stay_on_top(clips: Path) -> None:
    p = two()
    p.text("X", at=0.5, until=1.5, font="Anton", size=120, color="#FF0000")
    p.cut(1.0, "dissolve", duration=0.2)
    middle = shown(compile_project(p, clips), 30)[0]
    assert (middle[:, :, 2].astype(int) - middle[:, :, 0] > 200).sum() > 200


# Blending


def test_blend_modes(tmp_path: Path) -> None:
    under, over = (200, 100, 40), (90, 180, 220)
    flat(tmp_path / "u.mkv", under, "bgr0", 5)
    flat(tmp_path / "o.mkv", over, "bgr0", 5)
    b, t = (np.array(color[::-1]) / 255 for color in (under, over))
    wanted = {
        "normal": t,
        "add": np.minimum(1, b + t),
        "screen": 1 - (1 - b) * (1 - t),
        "multiply": b * t,
        "overlay": np.where(b > 0.5, 1 - 2 * (1 - b) * (1 - t), 2 * b * t),
        "difference": np.abs(b - t),
        "darken": np.minimum(b, t),
        "lighten": np.maximum(b, t),
    }
    assert wanted.keys() == set(BLENDS) - {"contrast"}  # that one is in test_scenes.py
    for mode, color in wanted.items():
        for opacity in (1.0, 0.5):
            p = Project(size=SIZE, fps=30)
            p.video("u.mkv", at=0, until=0.1)
            p.video("o.mkv", at=0, until=0.1).blend(mode).opacity(opacity)
            pixel = shown(compile_project(p, tmp_path), 1)[0][50, 50]
            if mode in ("add", "difference", "lighten") and opacity < 1:
                continue  # these work on the light that is left, so they are not a plain mix
            expected = (b + (color - b) * opacity) * 255
            assert np.abs(pixel[:3] - expected).max() <= 3, (mode, opacity)
            assert pixel[3] == 255


# Colour


def test_colour_is_one_exact_lookup(tmp_path: Path) -> None:
    flat(tmp_path / "c.mkv", (200, 120, 60), "bgr0", 5)

    def color(change: str) -> np.ndarray:
        p = Project(size=SIZE, fps=30)
        clip = p.video("c.mkv", at=0, until=0.1)
        if change == "nothing":
            clip.grade().look("bleach", strength=0)
        elif change == "grey":
            clip.grade(saturation=0)
        elif change == "gain":
            clip.grade(gain=0.5)
        return shown(compile_project(p, tmp_path), 0)[0][9, 9, 2::-1].astype(int)

    plain = color("plain")
    assert np.abs(color("nothing") - plain).max() <= 1
    grey = color("grey")
    assert np.ptp(grey) <= 1 and abs(grey[0] - plain @ [0.2126, 0.7152, 0.0722]) <= 2
    assert np.abs(color("gain") - plain / 2).max() <= 1


def test_cube_files(tmp_path: Path) -> None:
    flat(tmp_path / "c.mkv", (200, 120, 60), "bgr0", 5)
    grid = [(r / 4, g / 4, b / 4) for b in range(5) for g in range(5) for r in range(5)]
    rows = "\n".join(f"{b} {g} {r}" for r, g, b in grid)  # swaps red and blue
    table = tmp_path / "swap.cube"
    table.write_text(f'TITLE "swap"\n# a comment\nLUT_3D_SIZE 5\n{rows}\n')
    p = Project(size=SIZE, fps=30)
    clip = p.video("c.mkv", at=0, until=0.1)
    plain = shown(compile_project(p, tmp_path), 0)[0][9, 9]
    clip.look("swap.cube")
    plan = compile_project(p, tmp_path)
    swapped = shown(plan, 0)[0][9, 9]
    assert np.abs(swapped[[2, 1, 0]].astype(int) - plain[:3]).max() <= 2
    old = [job.path for job in jobs(plan, "default")]
    table.write_text(table.read_text() + "\n")
    assert [job.path for job in jobs(compile_project(p, tmp_path), "default")] != old
    table.write_text("LUT_3D_SIZE 5\n0 0 0\n")
    fails("E001", shown, compile_project(p, tmp_path), 0)


# Whole-frame effects and timing


def test_adjust_changes_only_what_is_beneath_and_only_for_a_while(clips: Path) -> None:
    p = two()
    p.adjust(at=0.5, until=1.0).fx("invert")
    p.text("X", at=0, until=2, font="Anton", size=120, color="#FFFFFF")
    without = compile_project(two(), clips)
    changed = compile_project(p, clips)
    for frame, inverted in ((10, False), (20, True), (40, False)):
        a, b = shown(without, frame)[0][3, 3, :3], shown(changed, frame)[0][3, 3, :3]
        assert np.array_equal(b, 255 - a if inverted else a)
    middle = shown(changed, 20)[0]
    assert (middle[:, :, :3].min(axis=2) == 255).sum() > 300  # the text is above it


def test_effect_with_its_own_time(clips: Path) -> None:
    p = Project(size=SIZE, fps=30)
    p.video("a.mp4", at=0, until=1).fx("invert", at=0.5, until=0.8, amount=[(0, 1), (0.2, 0)])
    plain = compile_project(two(), clips)
    plan = compile_project(p, clips)
    a, b = shown(plain, 14, 15, 21), shown(plan, 14, 15, 21)
    assert np.array_equal(a[0], b[0]) and np.array_equal(255 - a[1][:, :, :3], b[1][:, :, :3])
    assert np.array_equal(a[2], b[2])


def test_whole_video_grain_is_above_everything(clips: Path) -> None:
    p = two()
    p.grain(0.5)
    p.vignette(0.9)
    p.text("X", at=0, until=2, z=99, size=100)
    plan = compile_project(p, clips)
    assert [layer.name for layer in plan.layers[-2:]] == ["grain", "vignette"]
    assert all(layer.end == plan.frames for layer in plan.layers[-2:])
    assert shown(plan, 5)[0][0, 0, :3].max() < 40


def test_workers_and_segments_agree(tmp_path: Path) -> None:
    """Effects that look back must not notice where the video was divided."""
    film(tmp_path / "day.mp4", frames=130)
    film(tmp_path / "night.mp4", night=True, frames=130)
    p = Project(size=(216, 384), fps=30)
    p.video("day.mp4", at=0, until=3).fx("trails").fx("echo").look("neon").fx("rgb_split")
    p.video("night.mp4", at=3, until=6, start=0.5).fx("slit_scan").fx("grain")
    p.cut(3, "glitch", duration=0.4)
    p.adjust(at=1, until=5).fx("frame_hold").fx("vhs")
    plan = compile_project(p, tmp_path)
    assert len(plan.segments) >= 2
    render(plan, tmp_path / "one.mp4", workers=1)
    from cai.engine import cache

    cache.clear()
    render(plan, tmp_path / "three.mp4", workers=3)
    assert (tmp_path / "one.mp4").read_bytes() == (tmp_path / "three.mp4").read_bytes()
    assert len(read(tmp_path / "one.mp4")) == 180


# Effects written for one edit

GHOST = '''
import cv2
from cai import effect

@effect(name="{name}", version=1)
def ghost(frame, ctx, shift: float = 12.0, mix: float = {mix}):
    """Offset copy of the frame, mixed over the original."""
    import numpy as np
    matrix = np.float32([[1, 0, shift], [0, 1, 0]])
    moved = cv2.warpAffine(
        frame, matrix, ctx.size, dst=ctx.scratch(), borderMode=cv2.BORDER_REFLECT
    )
    return cv2.addWeighted(frame, 1 - mix, moved, mix, 0, dst=ctx.out())
'''
EDIT = """
from cai import Project
import {module}

def edit():
    p = Project(size=(96, 160), fps=30)
    p.video("a.mp4", at=0, until=2).fx("{name}", shift=[(0, 0), (1, 20)])
    return p
"""


def test_own_effects_reach_the_workers_and_the_cache(clips: Path) -> None:
    code, main = clips / "own_effects.py", clips / "own_edit.py"
    code.write_text(GHOST.format(name="own_ghost", mix=0.4))
    main.write_text(EDIT.format(module="own_effects", name="own_ghost"))
    plan = compile_project(load(main), clips)
    report = render(plan, clips / "out.mp4", workers=2)
    assert report.rendered == len(plan.segments)
    old = [job.path for job in jobs(plan, "default")]
    code.write_text(GHOST.format(name="own_ghost", mix=0.5))
    new = [job.path for job in jobs(compile_project(load(main), clips), "default")]
    assert not set(old) & set(new)
    main.write_text(main.read_text() + "\n# a remark\n")
    assert new == [job.path for job in jobs(compile_project(load(main), clips), "default")]


@effect("broken_for_tests")
def broken(frame: np.ndarray, ctx: object, size: float = 3.0) -> np.ndarray:
    raise ZeroDivisionError("nothing left")


@effect("wrong_for_tests")
def wrong(frame: np.ndarray, ctx: object) -> np.ndarray:
    return frame[::2]


@transition("half_for_tests")
def half(before: np.ndarray, after: np.ndarray, ctx: object, t: float) -> np.ndarray:
    return before if t < 0.5 else after


def test_failures_say_what_failed(clips: Path) -> None:
    for name, words in (("broken_for_tests", "size=3.0"), ("wrong_for_tests", "instead of")):
        p = two()
        p.layers[1].fx(name)
        error = fails("E010", shown, compile_project(p, clips), 45)
        assert name in error.message and '"two" at frame 45' in error.message
        assert words in error.message and "cai look --at 1.500" in error.fix
        assert (error.location or "").startswith("test_fx_api.py")


def test_own_transition(clips: Path) -> None:
    p = two()
    p.cut(1.0, "half_for_tests", duration=0.2)
    frames = shown(compile_project(p, clips), 28, 32)
    assert [identify(frame[:, :, :3])[0] for frame in frames] == [1, 2]


def test_wrong_names_and_values(clips: Path) -> None:
    clip = two().layers[0]
    assert fails("E005", clip.fx, "glo").fix == 'use "glow"'
    assert "radius" in fails("E005", clip.fx, "glow", radus=3).fix
    assert fails("E005", clip.fx, "mirror", side="lft").fix == 'use "left"'
    assert fails("E005", clip.look, "bleech").fix == 'use "bleach"'
    assert "0 to 1" in fails("E007", clip.fx, "vignette", strength=2).fix
    fails("E007", clip.fx, "duotone", dark="blue")
    fails("E007", clip.fx, "blur", at=0.5, until=0.4)
    fails("E005", two().cut, 1.0, "wip")
    fails("E007", clip.grade, gamma=0)

    def inner(frame: np.ndarray, ctx: object) -> np.ndarray:
        return frame

    assert "another function" in fails("E007", effect("inner"), inner).message


def test_a_still_title_is_drawn_once(clips: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    p = two()
    p.text("X", at=0, until=2, size=100).fx("glow")
    plan = compile_project(p, clips)
    drawn: list[str] = []
    call = engine.call

    def counted(*given: Any, **more: Any) -> np.ndarray:
        drawn.append("glow")
        return call(*given, **more)

    monkeypatch.setattr(engine, "call", counted)
    alone = shown(plan, 40)[0]
    drawn.clear()
    assert np.array_equal(shown(plan, *range(30, 41))[-1], alone)
    assert len(drawn) == 1


def test_listing() -> None:
    found = listing(None)["items"]
    assert len(found["effects"]) >= 50 and len(found["transitions"]) >= 17
    assert "hard" in [item["name"] for item in found["transitions"]]
    assert "radius=30.0 (0 or more)" in listing("effect")["summary"]
    assert {"Anton", "JetBrains Mono"} <= {
        item["name"] for item in listing("fonts")["items"]["fonts"]
    }
    fails("E005", listing, "effcts")
