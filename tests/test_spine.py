"""Step 1: exact frames at every cut, from any source, in any order."""

import random
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import pytest

from cai import CaiError, Project
from cai.compile import compile_project, load
from cai.engine.schedule import render
from cai.engine.worker import FrameRenderer
from cai.plan import Plan
from cai.timing import to_frame
from tests.clips import SIZE, flat, identify, make, paint, read

RATES = [24, Fraction(30000, 1001), 30, 60]


def single(root: Path, name: str, seconds: float = 1.0, fps: int = 30, start: float = 0) -> Plan:
    p = Project(size=SIZE, fps=fps)
    p.video(name, at=0, until=seconds, start=start)
    return compile_project(p, root)


def shown(plan: Plan) -> list[int]:
    with FrameRenderer(plan) as renderer:
        return [identify(renderer.frame(i))[1] for i in range(plan.frames)]


@pytest.mark.parametrize("fps", RATES)
def test_three_clips_cut_on_exact_frames(tmp_path: Path, fps: Fraction | int) -> None:
    for clip in (1, 2, 3):
        make(tmp_path / f"{clip}.mp4", clip, count=90, fps=fps)
    # Times that fall between frames, so rounding has to agree on both sides of a cut.
    edges = [0, 0.4567, 1.0101, 1.5333]
    p = Project(size=SIZE, fps=fps)
    offset = 7
    for clip in (1, 2, 3):
        start = offset / Fraction(fps)
        p.video(f"{clip}.mp4", at=edges[clip - 1], until=edges[clip], start=float(start))
    plan = compile_project(p, tmp_path)
    render(plan, tmp_path / "out.mp4")

    cuts = [to_frame(edge, Fraction(fps)) for edge in edges]
    expected = [
        (clip, offset + i) for clip in (1, 2, 3) for i in range(cuts[clip] - cuts[clip - 1])
    ]
    assert read(tmp_path / "out.mp4") == expected
    assert plan.cuts() == cuts[1:-1]


def test_order_does_not_matter(tmp_path: Path) -> None:
    make(tmp_path / "a.mp4", 1)
    make(tmp_path / "b.mp4", 2, fps=24)
    p = Project(size=SIZE, fps=30)
    p.video("a.mp4", at=0, until=1)
    p.video("b.mp4", at=1, until=2, start=0.3)
    plan = compile_project(p, tmp_path)
    order = list(range(plan.frames))
    with FrameRenderer(plan) as renderer:
        forwards = [renderer.frame(i).tobytes() for i in order]
        shuffled = random.Random(1).sample(order, len(order))
        for i in [*reversed(order), *shuffled]:
            assert renderer.frame(i).tobytes() == forwards[i]
    for i in (0, 17, 29, 30, 59):
        with FrameRenderer(plan) as alone:
            assert alone.frame(i).tobytes() == forwards[i]


def test_forward_reading_does_not_seek(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from cai.media.decode import Reader

    make(tmp_path / "a.mp4")
    seeks: list[int] = []
    original = Reader._seek

    def counted(self: Reader, key: int, target: int) -> None:
        seeks.append(target)
        original(self, key, target)

    monkeypatch.setattr(Reader, "_seek", counted)
    assert shown(single(tmp_path, "a.mp4", 2.0)) == list(range(60))
    assert len(seeks) == 1


def test_frame_rates_convert_by_time(tmp_path: Path) -> None:
    make(tmp_path / "60.mp4", fps=60)
    make(tmp_path / "24.mp4", fps=24)
    assert shown(single(tmp_path, "60.mp4")) == [i * 2 for i in range(30)]
    assert shown(single(tmp_path, "24.mp4")) == [i * 24 // 30 for i in range(30)]


def test_variable_frame_rate(tmp_path: Path) -> None:
    rng = random.Random(3)
    times = [Fraction(0)]
    while len(times) < 60:
        times.append(times[-1] + Fraction(rng.randint(12, 70), 1000))
    make(tmp_path / "vfr.mp4", times=times)
    expected = [
        max(j for j, time in enumerate(times) if time <= Fraction(i, 30) + Fraction(1, 180000))
        for i in range(30)
    ]
    assert shown(single(tmp_path, "vfr.mp4")) == expected


def test_nonzero_start_time(tmp_path: Path) -> None:
    make(tmp_path / "late.ts", times=[Fraction(i, 30) + 5 for i in range(60)])
    assert shown(single(tmp_path, "late.ts", start=0.5)) == list(range(15, 45))


def test_millisecond_timestamps(tmp_path: Path) -> None:
    make(tmp_path / "a.mkv")
    assert shown(single(tmp_path, "a.mkv")) == list(range(30))


def test_odd_dimensions(tmp_path: Path) -> None:
    make(tmp_path / "odd.mkv", size=(97, 161), codec="ffv1", pix_fmt="yuv444p")
    assert shown(single(tmp_path, "odd.mkv")) == list(range(30))


@pytest.mark.parametrize(
    ("matrix", "turns"),
    [((0, 1, -1, 0), 3), ((-1, 0, 0, -1), 2), ((0, -1, 1, 0), 1)],
)
def test_rotation_metadata(tmp_path: Path, matrix: tuple[int, ...], turns: int) -> None:
    path = make(tmp_path / "phone.mp4")
    data = bytearray(path.read_bytes())
    at = data.index(b"tkhd") + 4 + 40  # the display matrix of a version 0 track header
    a, b, c, d = (n * 65536 for n in matrix)
    numbers = (a, b, 0, c, d, 0, 0, 0, 1 << 30)
    data[at : at + 36] = b"".join(n.to_bytes(4, "big", signed=True) for n in numbers)
    path.write_bytes(data)

    size = SIZE if turns == 2 else (SIZE[1], SIZE[0])
    p = Project(size=size)
    p.video("phone.mp4", at=0, until=1)
    with FrameRenderer(compile_project(p, tmp_path)) as renderer:
        image = renderer.frame(9)[:, :, :3].astype(int)
    upright = np.rot90(paint(1, 9), turns).astype(int)
    assert abs(image - upright).mean() < 6


def test_colour_survives_and_is_tagged(tmp_path: Path) -> None:
    colors = [(220, 40, 40), (40, 200, 60), (50, 60, 210), (128, 128, 128)]
    p = Project(size=SIZE)
    for i, color in enumerate(colors):
        flat(tmp_path / f"{i}.mkv", color, "bgr0", 6)
        p.video(f"{i}.mkv", at=i * 0.2, until=(i + 1) * 0.2)
    render(compile_project(p, tmp_path), tmp_path / "out.mp4", "best")

    again = Project(size=SIZE)
    again.video("out.mp4", at=0, until=0.8)
    plan = compile_project(again, tmp_path)
    with FrameRenderer(plan) as renderer:
        for i, color in enumerate(colors):
            pixel = renderer.frame(i * 6 + 3)[80, 48, 2::-1].astype(int)
            assert abs(pixel - color).max() <= 4
    with av.open(str(tmp_path / "out.mp4")) as container:
        context = container.streams.video[0].codec_context
        tags = (context.colorspace, context.color_primaries, context.color_trc)
        assert tags == (1, 1, 1)
        assert (context.color_range, context.profile, context.pix_fmt) == (1, "High", "yuv420p")


def test_gap_shows_background_and_layers_stack(tmp_path: Path) -> None:
    make(tmp_path / "a.mp4", 1)
    make(tmp_path / "b.mp4", 2)
    p = Project(size=SIZE, background="#204060")
    p.video("a.mp4", at=0.5, until=1.5, z=1)
    p.video("b.mp4", at=1.0, until=2.0)
    plan = compile_project(p, tmp_path)
    with FrameRenderer(plan) as renderer:
        assert renderer.frame(0)[5, 5].tolist() == [0x60, 0x40, 0x20, 255]
        assert identify(renderer.frame(40)) == (1, 25)
        assert identify(renderer.frame(45)) == (2, 15)
    assert plan.cuts() == [15, 45]  # the hidden start of b is not a cut
    assert [layer.name for layer in plan.visible(40)] == ["a"]


def test_fits(tmp_path: Path) -> None:
    make(tmp_path / "wide.mp4", size=(160, 96))
    corners = {}
    for mode in ("cover", "contain", "stretch", "blur_fill"):
        p = Project(size=SIZE, background="#0000FF")
        p.video("wide.mp4", at=0, until=1).fit(mode)
        with FrameRenderer(compile_project(p, tmp_path)) as renderer:
            image = renderer.frame(9)
            corners[mode] = image[2, 2].tolist()
            if mode == "stretch":
                assert identify(image) == (1, 9)
            if mode in ("contain", "blur_fill"):
                height = round(96 * 96 / 160)
                top = (160 - height) // 2
                assert identify(image[top : top + height]) == (1, 9)
    assert corners["contain"] == [255, 0, 0, 255]
    assert all(corners[mode] != [255, 0, 0, 255] for mode in ("cover", "stretch", "blur_fill"))


def test_transparent_source_is_blended(tmp_path: Path) -> None:
    flat(tmp_path / "half.mkv", (200, 0, 0, 128), "bgra", 30)
    p = Project(size=SIZE, background="#00FF00")
    p.video("half.mkv", at=0, until=0.5)
    with FrameRenderer(compile_project(p, tmp_path)) as renderer:
        pixel = renderer.frame(3)[80, 48].astype(int)
    assert abs(pixel - (0, 127, 100, 255)).max() <= 1


def test_errors_say_where_and_how_to_fix(tmp_path: Path) -> None:
    make(tmp_path / "a.mp4")  # two seconds long
    edit = tmp_path / "edit.py"

    def fail(body: str) -> CaiError:
        edit.write_text(
            "from cai import Project\n\ndef edit():\n    p = Project(size=(96, 160))\n"
            f"    {body}\n    return p\n"
        )
        with pytest.raises(CaiError) as caught:
            compile_project(load(edit), tmp_path)
        return caught.value

    late = fail('p.video("a.mp4", at=1, until=2.5, start=1)')
    assert (late.code, late.location) == ("E002", "edit.py:5")
    assert "0.500s past" in late.message
    assert late.fix == "start=0.500 or until=2.000"
    assert fail('p.video("b.mp4", at=0, until=1)').location == "edit.py:5"
    assert fail('p.video("a.mp4", at=0, until=1).fit("covr")').fix == 'use "cover"'
    assert fail('p.video("a.mp4", at=1, until=1)').code == "E007"
    broken = fail("p.vidoe()")
    assert (broken.code, broken.location) == ("E008", "edit.py:5")
