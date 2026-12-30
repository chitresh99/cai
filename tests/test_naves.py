"""Gothic scenes and effects: arches, the flight through them, stained glass, one colour."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from cai import CaiError, Pic, Project
from cai.project import asset_root
from tests.test_rushes import frames

SIZE = (320, 180)


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    (tmp_path / "many").mkdir()
    for i, color in enumerate([(40, 40, 230), (230, 60, 40), (60, 200, 60)]):
        image = np.full((160, 120, 3), color, np.uint8)
        image[:, ::8] = 250  # something to see moving
        cv2.imwrite(str(tmp_path / "many" / f"{i}.png"), image)
    for name, color in (("red", (20, 20, 220)), ("blue", (220, 60, 20)), ("white", (240,) * 3)):
        cv2.imwrite(str(tmp_path / f"{name}.png"), np.full((180, 320, 3), color, np.uint8))
    asset_root.set(tmp_path)
    return tmp_path


def test_nave_flies_and_jumps(folder: Path) -> None:
    p = Project(size=SIZE)
    p.nave(["many"], 0, 1, travel=2)
    first, later = frames(p, folder, 0, 12)
    assert np.abs(first.astype(int) - later).mean() > 10
    q = Project(size=SIZE)
    q.nave(["many"], 0, 1, travel=2, jerk=1)
    before, after, late, last = frames(q, folder, 0, 3, 11, 13)
    assert np.abs(before.astype(int) - after).mean() > np.abs(late.astype(int) - last).mean()


def test_arches_have_a_point_and_stay(folder: Path) -> None:
    p = Project(size=SIZE)
    white = Pic("white.png", level=0)
    p.arches([white, white], [0, 0.5], 1, [(0, 0, 0.4, 1), (0.6, 0, 0.4, 1)], line=0)
    early, late = frames(p, folder, 12, 25)
    assert early[150, 64].min() > 200 and early[4, 4].max() < 20  # inside, and beside the point
    assert early[150, 256].max() < 20 and late[150, 256].min() > 200 and late[150, 64].min() > 200
    with pytest.raises(CaiError):
        p.arches(["white.png"], [0, 0.5], 1)


@pytest.mark.parametrize(("name", "kept"), [("red.png", True), ("blue.png", False)])
def test_only_one_color_is_kept(folder: Path, name: str, kept: bool) -> None:
    p = Project(size=SIZE)
    p.image(name, 0, 1).fx("only_color")
    pixel = frames(p, folder, 3)[0][90, 160].astype(int)
    assert (np.ptp(pixel) > 120) == kept


def test_glass_lights_up_evenly_from_the_middle(folder: Path) -> None:
    p = Project(size=SIZE)
    p.image("white.png", 0, 1).fx("vitrail", lit=[(0, 0.4), (0.8, 1)], colors="#FFFFFF")
    half, whole = (one.mean(2) for one in frames(p, folder, 0, 29))
    assert half[70:110, 130:190].mean() > 2 * half[:, :30].mean()
    left, right = whole[:, :160].mean(), whole[:, 160:].mean()
    assert abs(left - right) < 0.12 * whole.mean()
    assert whole.min() < 40 < 150 < whole.max()  # lead between bright panes
