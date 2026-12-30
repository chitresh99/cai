"""The fast scenes: rushing columns, slices, piles, and words over them."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from cai import CaiError, Pic, Project
from cai.compile import compile_project
from cai.engine.render import FrameRenderer
from cai.project import asset_root
from tests.clips import make

SIZE = (320, 180)


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    (tmp_path / "many").mkdir()
    ramp = np.tile(np.linspace(0, 255, 160, dtype=np.uint8), (120, 1))
    for i in range(6):
        cv2.imwrite(str(tmp_path / "many" / f"{i}.png"), cv2.merge([np.roll(ramp, i * 20, 1)] * 3))
    make(tmp_path / "clip.mp4", 1)
    asset_root.set(tmp_path)
    return tmp_path


def frames(p: Project, folder: Path, *index: int) -> list[np.ndarray]:
    with FrameRenderer(compile_project(p, folder)) as renderer:
        return [renderer.frame(i)[:, :, :3].copy() for i in index]


@pytest.mark.parametrize("sideways", [False, True])
def test_rush(folder: Path, sideways: bool) -> None:
    p = Project(size=SIZE)
    p.rush(["many", Pic("clip.mp4", start=0.5)], 0, 1, 3, 2000, sideways, accent="#000000 #FF0000")
    early, late, last = frames(p, folder, 2, 28, 29)
    assert np.abs(early.astype(int) - late).mean() > 10  # it moves
    assert np.abs(late.astype(int) - last).mean() < 12  # and has braked
    red = (late[:, :, 2].astype(int) - late[:, :, 0]) > 60
    assert 0.02 < red.mean() < 0.6


def test_a_strip_is_made_once(folder: Path) -> None:
    p = Project(size=SIZE)
    first, again = (p.rush(["many"], i, i + 1).call.values["strip"] for i in range(2))
    assert first == again
    assert p.rush(["many"], 2, 3, tint="mono").call.values["strip"] != first


def test_slices_take_turns(folder: Path) -> None:
    p = Project(size=SIZE)
    made = p.slices(["many/0.png", "many/1.png"], [0, 0.2, 0.4], 0.6, ["pair", "band"])
    assert [(one.at, one.until) for one in made] == [(0, 0.2)] * 2 + [(0.2, 0.4)] + [(0.4, 0.6)] * 2
    band = frames(p, folder, 9)[0]
    assert band[:20].max() == 0  # nothing above it
    assert band[90].max() > 100
    kept = p.slices(["many/0.png"], [1, 1.2], 2, places=[(0, 0, 0.5, 1)], keep=True)
    assert [one.until for one in kept] == [2, 2]


def test_pile_must_fit(folder: Path) -> None:
    p = Project(size=SIZE)
    made = p.pile(["many/0.png"] * 4, 0, 1, every=0.1, back="many/1.png")
    assert [round(one.at, 3) for one in made] == [0, 0, 0.1, 0.2, 0.3]
    with pytest.raises(CaiError, match="do not fit"):
        p.pile(["many/0.png"] * 4, 0, 0.3, every=0.1)


def test_words(folder: Path) -> None:
    p = Project(size=SIZE)
    assert len(p.word("HI", 0, 1, 60, ghost=2)) == 2
    p.letters("GO", ["many"], 1, 2)
    streak, word, letters = frames(p, folder, 0, 20, 50)
    lit = [int((one.max(axis=2).max(axis=1) > 30).sum()) for one in (streak, word)]
    assert lit[0] > lit[1] * 1.3  # it lands as something taller
    assert letters[90].max() > 100
    assert letters[2].max() == 0  # nothing outside the letters


def test_mistakes_are_named(folder: Path) -> None:
    p = Project(size=SIZE)
    with pytest.raises(CaiError, match="Unknown layout 'pear'"):
        p.slices(["many/0.png"], [0], 1, ["pear"])
    with pytest.raises(CaiError, match="not in order"):
        p.slices(["many/0.png"], [0, 2], 1)
    with pytest.raises(CaiError, match="Unknown tint"):
        p.rush(["many"], 0, 1, accent="blod")
