"""Step 9: still pictures, cropping, and sound and captions that follow a clip."""

import struct
from pathlib import Path

import cv2
import numpy as np
import pytest

from cai import CaiError, Project
from cai.check.timeline import enlarged
from cai.compile import compile_project
from cai.engine.render import FrameRenderer
from cai.engine.schedule import render
from tests.clips import make
from tests.test_sound import ticks, write

SIZE = (200, 300)


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    image = np.zeros((300, 200, 3), np.uint8)
    image[:150], image[150:] = (0, 0, 255), (255, 0, 0)  # red above blue
    for kind in ("png", "jpg", "webp"):
        cv2.imwrite(str(tmp_path / f"flag.{kind}"), image)
    clear = np.dstack([image, np.full((300, 200), 255, np.uint8)])
    clear[:, 100:, 3] = 0
    cv2.imwrite(str(tmp_path / "clear.png"), clear)
    return tmp_path


def frame(p: Project, index: int, folder: Path) -> np.ndarray:
    with FrameRenderer(compile_project(p, folder)) as renderer:
        return renderer.frame(index)[:, :, :3].astype(int).copy()


def close(pixel: np.ndarray, color: tuple[int, int, int]) -> bool:
    return bool(np.abs(pixel - color).max() < 12)


@pytest.mark.parametrize("name", ["flag.png", "flag.jpg", "flag.webp"])
def test_a_still_lasts_as_long_as_it_is_asked_to(folder: Path, name: str) -> None:
    p = Project(size=SIZE)
    p.image(name, at=0, until=20).push(0.2)
    image = frame(p, 590, folder)
    assert close(image[60, 100], (0, 0, 255)) and close(image[240, 100], (255, 0, 0))


def test_a_photo_taken_sideways_is_upright(folder: Path) -> None:
    plain = (folder / "flag.jpg").read_bytes()
    turn = b"Exif\0\0II*\0\x08\0\0\0\x01\0" + struct.pack("<HHIHH", 0x112, 3, 1, 6, 0) + b"\0" * 4
    header = b"\xff\xe1" + struct.pack(">H", len(turn) + 2) + turn
    (folder / "phone.jpg").write_bytes(plain[:2] + header + plain[2:])
    p = Project(size=(300, 200))
    p.image("phone.jpg", at=0, until=1)
    image = frame(p, 5, folder)  # a quarter turn clockwise puts what was on top at the right
    assert close(image[100, 250], (0, 0, 255)) and close(image[100, 50], (255, 0, 0))


def test_a_still_joins_and_layers_like_a_clip(folder: Path) -> None:
    make(folder / "a.mp4", 1, size=SIZE)
    p = Project(size=SIZE)
    p.video("a.mp4", at=0, until=1)
    p.image("flag.png", at=1, until=2)
    p.cut(1, "dissolve", duration=0.4)
    plan = compile_project(p, folder)
    assert plan.cuts() == [30] and render(plan, folder / "out.mp4", workers=1).segments == 2
    p = Project(size=SIZE, background="#00FF00")
    p.image("clear.png", at=0, until=1)
    image = frame(p, 3, folder)
    assert close(image[60, 40], (0, 0, 255)) and close(image[60, 160], (0, 255, 0))
    with pytest.raises(CaiError):
        p.image("flag.png", at=0, until=1).speed(2)


@pytest.mark.parametrize("move", [0.0, 0.2])
def test_only_the_cropped_part_is_used(folder: Path, move: float) -> None:
    p = Project(size=SIZE)
    clip = p.image("flag.png", at=0, until=1).crop(y=0.5, h=0.5)
    if move:
        clip.push(move)
    image = frame(p, 10, folder)
    assert close(image[5, 100], (255, 0, 0)) and close(image[295, 100], (255, 0, 0))
    (found,) = enlarged(compile_project(p, folder), {})
    assert "2.0 times" in found.message or "2.1 times" in found.message or "2.2" in found.message
    for wrong in ({"x": 0.5, "w": 0.6}, {"w": 0}, {"x": -0.1}):
        with pytest.raises(CaiError):
            clip.crop(**wrong)


def test_sound_and_words_follow_a_clip(folder: Path) -> None:
    make(folder / "a.mp4", 1, count=120)
    write(folder / "a.wav", ticks([0.5], 4))
    p = Project(size=SIZE)
    clip = p.video("a.mp4", at=1.0, until=2.0, start=0.5)
    sound = p.audio(clip, gain=-3)
    assert (sound.path, sound.at, sound.until, sound.start) == ("a.mp4", 1.0, 2.0, 0.5)
    words = [(0.0, 0.4, "before"), (0.75, 1.0, "during"), (1.6, 1.9, "after")]
    assert [(t.text, t.at) for t in p.captions(words, clip=clip)] == [("during", 1.25)]
    for wrong in (
        lambda: p.audio(clip, at=1),
        lambda: p.captions(words, clip=clip, start=1),
        lambda: p.audio(p.video("a.mp4", at=0, until=1).speed(2)),
        lambda: p.audio(p.image("flag.png", at=0, until=1)),
    ):
        with pytest.raises(CaiError) as caught:
            wrong()
        assert caught.value.code == "E007" and caught.value.location
