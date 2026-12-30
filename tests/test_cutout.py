"""Step 8: only the subject is kept, and finding it is done once for each source frame."""

from pathlib import Path

import numpy as np
import pytest

from cai import CaiError, Project, extras
from cai.check.pictures import miniature
from cai.compile import compile_project
from cai.engine import cutout
from cai.engine.render import FrameRenderer
from cai.engine.schedule import FINDING_MEMORY, _held, jobs, render
from cai.layer import VideoClip
from cai.plan import Plan, VideoLayer
from tests.clips import flat
from tests.scene import film

SIZE = (216, 384)
found: list[tuple[int, ...]] = []


def left_half(self: cutout.Cutouts, image: np.ndarray) -> np.ndarray:
    """Stands in for the model."""
    found.append(image.shape)
    mask = np.zeros((320, 320), np.uint8)
    mask[:, :160] = 255
    return mask


@pytest.fixture
def folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    found.clear()
    monkeypatch.setattr(cutout, "prepare", lambda *_: None)
    monkeypatch.setattr(cutout.Cutouts, "_find", left_half)
    film(tmp_path / "day.mp4", frames=30)
    flat(tmp_path / "blue.mkv", (0, 0, 255), "bgr0", 30)
    return tmp_path


def layered(folder: Path, cut: bool = True) -> Plan:
    p = Project(size=SIZE)
    p.video("blue.mkv", at=0, until=1)
    clip = p.video("day.mp4", at=0, until=1)
    if cut:
        clip.cutout()
    return compile_project(p, folder)


def test_what_is_beneath_shows_around_the_subject(folder: Path) -> None:
    plan, whole = layered(folder), layered(folder, cut=False)
    with FrameRenderer(plan) as renderer, FrameRenderer(whole) as other:
        image, full = renderer.frame(5)[:, :, :3].copy(), other.frame(5)[:, :, :3]
        assert np.abs(image[:, :100].astype(int) - full[:, :100]).max() <= 1
    assert (np.abs(image[:, 116:].astype(int) - (255, 0, 0)) <= 2).all()
    layer = plan.layers[1]
    assert isinstance(layer, VideoLayer) and not layer.hides(5)


def test_each_frame_is_looked_at_once(folder: Path) -> None:
    plan = layered(folder)
    miniature(plan)
    assert len(found) == 30 and set(found) == {(384, 216, 4)}  # at its full size
    render(plan, folder / "out.mp4", workers=1)
    with FrameRenderer(plan, (108, 192)) as renderer:
        renderer.frame(9)
    assert len(found) == 30


def test_the_cache_and_the_workers_know_about_it(folder: Path) -> None:
    plan, whole = layered(folder), layered(folder, cut=False)
    assert jobs(plan, "default")[0].path != jobs(whole, "default")[0].path
    assert _held(plan, "default") - _held(whole, "default") == FINDING_MEMORY


def test_moved_and_joined_by_a_transition(folder: Path) -> None:
    p = Project(size=SIZE)
    p.video("blue.mkv", at=0, until=0.8)
    p.video("day.mp4", at=0, until=0.4).cutout().move(x=[(0, 0), (0.3, 40)])
    p.video("day.mp4", at=0.4, until=0.8, start=0.2).cutout()
    p.cut(0.4, "dissolve", duration=0.2)
    with FrameRenderer(compile_project(p, folder)) as renderer:
        for i in (0, 8, 12, 20):
            image = renderer.frame(i)
            assert image[:, :, 3].min() == 255
            assert (np.abs(image[:, 170:, :3].astype(int) - (255, 0, 0)) <= 2).all()


def test_text_behind_a_clip_needs_no_second_clip(folder: Path) -> None:
    def shot(p: Project) -> VideoClip:
        clip = p.video("day.mp4", at=0, until=1).crop(x=0.1, w=0.8)
        return clip.push(0.3).fx("glow")

    p = Project(size=SIZE, seed=1)
    clip = shot(p)
    p.text("HI", at=0.4, until=0.7, font="Anton", size=150, color="#FF0000").behind(clip)
    q = Project(size=SIZE, seed=1)
    shot(q).name = clip.name
    q.text("HI", at=0.4, until=0.7, font="Anton", size=150, color="#FF0000")
    shot(q).cutout().name = clip.name + "2"
    plan, same = compile_project(p, folder), compile_project(q, folder)
    assert plan.cuts() == []
    with FrameRenderer(plan) as a, FrameRenderer(same) as b:
        assert np.array_equal(a.frame(15), b.frame(15))
        found.clear()
        a.frame(5)
        assert not found  # nothing is behind it yet, so nobody looks for the subject
    for wrong in (dict(at=1.0, until=1.5), dict(at=0.4, until=0.7, z=-1)):
        p = Project(size=SIZE)
        clip = shot(p)
        p.text("HI", **wrong).behind(clip)  # type: ignore[arg-type]
        with pytest.raises(CaiError) as caught:
            compile_project(p, folder)
        assert caught.value.code == "E007" and caught.value.location


def test_a_model_that_is_not_the_right_one_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CAI_MODELS", str(tmp_path / "models"))
    there = tmp_path / "there.onnx"
    there.write_bytes(b"something else")
    model = extras.Model("m.onnx", there.as_uri(), "0" * 64)
    with pytest.raises(CaiError) as caught:
        extras.fetch(model)
    assert caught.value.code == "E013" and not (tmp_path / "models" / "m.onnx").exists()
    import hashlib

    right = extras.Model("m.onnx", there.as_uri(), hashlib.sha256(b"something else").hexdigest())
    assert extras.fetch(right).read_bytes() == b"something else"
    there.unlink()
    assert extras.fetch(right).is_file()  # not fetched again
    missing = extras.Model("n.onnx", there.as_uri(), "0" * 64)
    with pytest.raises(CaiError) as caught:
        extras.fetch(missing)
    assert caught.value.code == "E013"


@pytest.mark.skipif(
    not (extras.models() / cutout.MODEL.name).is_file(), reason="the model has not been fetched"
)
def test_the_model_itself() -> None:
    pytest.importorskip("onnxruntime")
    import cv2

    image = np.full((640, 360, 4), (190, 200, 205, 255), np.uint8)
    cv2.circle(image, (180, 300), 90, (30, 40, 220, 255), -1, cv2.LINE_AA)
    one = cutout.Cutouts(threads=1)._find(image)
    assert one.shape == (320, 320) and one[150, 160] > 200 and one[20, 20] < 30
    assert np.array_equal(one, cutout.Cutouts(threads=4)._find(image))
