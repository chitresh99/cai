"""The style of a film, and the scene of one person with everything changing behind them."""

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from cai import CaiError, Card, Flip, Pic, Project, Style, extras
from cai.compile import compile_project
from cai.engine import cutout
from cai.engine.render import FrameRenderer
from cai.plan import AdjustLayer, VideoLayer
from cai.registry import entries
from cai.style import SURFACES
from cai.styles import STYLES

SIZE = (320, 180)
GREY = (120, 120, 120)
STYLE = Style(
    dark="#101010",
    light="#F0F0F0",
    accent="#FF0000",
    flips=(Flip("#00FF00", "#0000FF #0000FF"), Flip("#0000FF")),
    level=0,
)


def middle(self: cutout.Cutouts, image: np.ndarray) -> np.ndarray:
    """Stands in for the model: a person who is the middle fifth of the frame."""
    mask = np.zeros((180, 320), np.uint8)
    mask[:, 128:192] = 255
    return mask


@pytest.fixture
def folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(cutout, "prepare", lambda *_: None)
    monkeypatch.setattr(cutout.Cutouts, "_person", middle)
    cv2.imwrite(str(tmp_path / "grey.png"), np.full((180, 320, 3), GREY, np.uint8))
    cv2.imwrite(str(tmp_path / "white.png"), np.full((180, 320, 3), 255, np.uint8))
    return tmp_path


def frames(p: Project, folder: Path, *index: int) -> list[np.ndarray]:
    with FrameRenderer(compile_project(p, folder)) as renderer:
        return [renderer.frame(i)[:, :, :3].astype(int).copy() for i in index]


def near(pixel: np.ndarray, color: tuple[int, int, int]) -> bool:
    return bool(np.abs(pixel - color).max() < 8)


def test_a_flip_changes_the_person_and_the_space_and_then_ends(folder: Path) -> None:
    p = Project(size=SIZE, style=STYLE)
    p.performer("grey.png", 0, 1, flips=[0.2, 0.6], hold=0.1, hit=0, push=0)
    before, first, between, second = frames(p, folder, 3, 7, 12, 19)
    for image in (before, between):
        assert near(image[90, 160], GREY) and near(image[90, 20], GREY)
    assert near(first[90, 160], (255, 0, 0)) and near(first[90, 20], (0, 255, 0))
    assert near(second[90, 160], GREY) and near(second[90, 20], (255, 0, 0))


def test_words_are_behind_the_person_and_can_be_read_on_a_flip(folder: Path) -> None:
    p = Project(size=SIZE, style=STYLE)
    said = [(0.0, "HHHH"), (0.5, "")]
    p.performer("grey.png", 0, 1, back="#101010", words=said, flips=[0.2], hit=0, push=0)
    plain, turned, silent = frames(p, folder, 1, 7, 20)
    assert near(plain[90, 160], GREY) and near(turned[90, 160], (255, 0, 0))
    assert (plain[:, :128].min(axis=2) > 225).any()  # light letters on dark
    letters = turned[:, :128].reshape(-1, 3)
    assert (np.abs(letters - (16, 16, 16)).max(axis=1) < 8).any()  # and dark ones on green
    assert silent[:, :120].max() < 24


def test_copies_stand_at_each_side_and_later(folder: Path) -> None:
    p = Project(size=SIZE, style=STYLE)
    made = p.performer("grey.png", 0, 1, back="#000000", copies=1, spread=0.3, hit=0, push=0)
    (image,) = frames(p, folder, 3)
    assert all(near(image[90, x], GREY) for x in (160, 64, 256))
    assert all(near(image[90, x], (0, 0, 0)) for x in (112, 208, 5))
    assert len(made) == 4


@pytest.mark.parametrize(
    "wrong",
    [
        {"flips": [2.0]},
        {"words": [(0.5, "B"), (0.1, "A")]},
        {"copies": 1.5},
        {"hold": 0},
    ],
)
def test_a_scene_that_makes_no_sense_is_refused(folder: Path, wrong: dict[str, object]) -> None:
    with pytest.raises(CaiError):
        Project(size=SIZE).performer("grey.png", 0, 1, **{"flips": [0.2], **wrong})  # type: ignore[arg-type]


def test_a_style_reaches_every_scene() -> None:
    p = Project(size=SIZE, style=STYLE)
    assert p.text("A", 0, 1).color == (240, 240, 240, 255)
    assert p.page(["A"], [0], 1)[1].color == (16, 16, 16, 255)  # type: ignore[union-attr]
    letters = p.poster([(1.0, Card("A", back="#101010"))], 0, 1)
    assert letters[1].color == (240, 240, 240, 255)  # type: ignore[union-attr]
    assert Project(size=SIZE).text("A", 0, 1).color == (255, 255, 255, 255)
    assert Project(style="beat-cuts").style == "beat-cuts" and Project().style is None
    assert Project(style=Style(follows="slow")).style == "slow"
    assert len(Style().turns()) == 3


def test_the_light_and_texture_lie_over_the_whole_film(folder: Path) -> None:
    style = Style(level=0, look="soft_bw", vignette=0.5, texture="white.png", wear=0.5)
    p = Project(size=SIZE, style=style)
    p.image("grey.png", 0, 1)
    plan = compile_project(p, folder)
    texture, *light = plan.layers[1:]
    assert isinstance(texture, VideoLayer) and texture.blend == "screen"
    assert len(light) == 2 and all(isinstance(layer, AdjustLayer) for layer in light)
    assert {(layer.first, layer.end) for layer in plan.layers} == {(0, 30)}
    assert plan.cuts() == []
    plain = Project(size=SIZE, style=Style(level=0, texture="white.png", wear=0.5))
    plain.image("grey.png", 0, 1)
    assert near(frames(plain, folder, 3)[0][90, 160], (187, 187, 187))


@pytest.mark.parametrize(
    "wrong",
    [{"accent": "red"}, {"grain": 2}, {"look": "nope"}, {"wear": 0.5}, {"flips": ("#FFFFFF",)}],
)
def test_a_style_that_makes_no_sense_is_refused(wrong: dict[str, object]) -> None:
    with pytest.raises(CaiError):
        Style(**wrong)  # type: ignore[arg-type]


def test_frames_jump_and_the_earlier_ones_can_stay(folder: Path) -> None:
    places = [(0.0, 0.0, 0.25, 0.25), (0.75, 0.75, 0.25, 0.25)]
    for keep, first in ((0, GREY), (1, (255, 255, 255))):
        p = Project(size=SIZE, style=STYLE)
        p.frames("grey.png", ["white.png"], [0, 0.5], 1, places, keep, soft=0, dim=0, hit=0)
        before, after = frames(p, folder, 3, 20)
        assert near(before[20, 40], (255, 255, 255)) and near(before[160, 300], GREY)
        assert near(after[160, 300], (255, 255, 255)) and near(after[20, 40], first)


def test_rows_reach_both_edges_and_only_some_are_filled(folder: Path) -> None:
    p = Project(size=SIZE, style=STYLE)
    p.rows("WHO", 0, 1, count=3, solid=(1,), speed=100)
    for image in frames(p, folder, 0, 29):
        red = (image[:, :, 2] > 200) & (image[:, :, 1] < 60)
        assert red[60:120, :60].any() and red[60:120, 260:].any()
        assert not red[:50].any() and not red[130:].any()
        assert (image[:50].min(axis=2) > 100).mean() < 0.3  # outlines, not letters


def test_bars_snap_shut_and_open(folder: Path) -> None:
    p = Project(size=SIZE, style=STYLE)
    p.image("grey.png", 0, 1)
    p.bars(0, 1, [(0.3, 0.5), (0.6, 0.0)], height=0.1, slam=0.05)
    first, shut, wide = frames(p, folder, 2, 14, 27)
    assert first[8, 160].max() == 0 and first[172, 160].max() == 0 and near(first[30, 160], GREY)
    assert shut.max() == 0 and near(wide[4, 160], GREY)
    with pytest.raises(CaiError):
        p.bars(0, 1, [(0.5, 0.7)])


def test_a_still_face_is_pinned_beside_its_copies(folder: Path) -> None:
    p = Project(size=SIZE, style=STYLE)
    face = Pic("grey.png", circle=(0.5, 0.5, 0.1), cut="anything", level=0)
    made = p.performer(face, 0, 1, back="#000000", copies=1, spread=0.25, radius=20)
    pins = sorted(one.pinned.to[0] for one in made if getattr(one, "pinned", None))  # type: ignore[union-attr]
    assert pins == [0.25, 0.5, 0.75]
    with pytest.raises(CaiError):
        Pic("grey.png", cut="cat")


def test_every_named_style_uses_what_exists() -> None:
    for name, entry in STYLES.items():
        assert Style.named(name) == entry.style
        assert set(entry.effects) <= set(entries("effect"))
        assert set(entry.cuts) <= {"hard", *entries("transition")}
        assert Path(entry.style.surface_file()).is_file()
        assert f"`{entry.style.accent}`" in Path("docs/styles.md").read_text()
    assert all(Path(Style().surface_file(name)).is_file() for name in SURFACES)
    assert Style.named("blood", grain=0.3).grain == 0.3
    for bad in ({"surface": "rusty"}, {"letters": "stell"}, {"shadow": 2}):
        with pytest.raises(CaiError):
            Style(**bad)  # type: ignore[arg-type]
    with pytest.raises(CaiError):
        Style.named("bloody")


def test_a_surface_takes_the_colour_it_is_given(folder: Path) -> None:
    p = Project(size=SIZE, style=STYLE)
    p.surface("#D8120C", 0, 0.5, "rust")
    p.surface("#D8120C", 0.5, 1)  # the style has none, so it is flat
    real, flat = frames(p, folder, 3, 20)
    middle = np.median(real[60:120, 110:210].reshape(-1, 3), axis=0)
    assert np.abs(middle - (12, 18, 216)).max() < 40 and real[:, :, 2].std() > 15
    assert near(flat[90, 160], (12, 18, 216)) and flat[:, :, 2].std() < 3


def test_materials_change_letters_and_leave_the_rest(folder: Path) -> None:
    def shown(effect: str, **how: Any) -> np.ndarray:
        p = Project(size=SIZE)
        p.text("HI", 0, 1, font="Anton", size=110, color="#FF0000").fx(effect, **how)
        return frames(p, folder, 20)[0]

    plain = shown("worn", amount=0)
    inside = plain[:, :, 2] > 200
    feet = np.flatnonzero(inside.any(axis=1)).max()
    metal = shown("steel")
    assert metal[inside].std() > 30 and np.ptp(metal[inside].mean(axis=0)) < 40  # grey, not flat
    assert metal[~cv2.dilate(inside.astype(np.uint8), np.ones((5, 5))).astype(bool)].max() < 8
    worn = shown("worn", amount=0.5)[:, :, 2] > 128
    assert 0.3 < worn[inside].mean() < 0.7
    wet = shown("drip", length=60, width=12)
    assert wet[feet + 8 :, :, 2].max() > 150 and wet[feet + 8 :, :, 0].max() < 90
    assert shown("drip", amount=0)[feet + 8 :].max() < 8
    deep = shown("extrude", depth=60, color="#00FF00")
    assert (deep[:, :, 1] > 60).sum() > 100 and np.abs(deep[inside] - plain[inside]).mean() < 8


def test_only_the_largest_part_is_kept() -> None:
    mask = np.zeros((100, 200), np.uint8)
    mask[10:90, 20:60] = 255
    mask[40:50, 150:160] = 255
    kept, box = cutout._largest(mask)
    assert box == (20, 10, 40, 80) and kept[45, 155] == 0 and kept[50, 40] == 255
    empty, nothing = cutout._largest(mask * 0)
    assert nothing is None and not empty.any()


@pytest.mark.skipif(
    not (extras.models() / cutout.PERSON.name).is_file(), reason="the model has not been fetched"
)
def test_the_model_for_people_itself() -> None:
    pytest.importorskip("onnxruntime")
    empty = np.full((360, 640, 4), (190, 200, 205, 255), np.uint8)
    finder = cutout.Cutouts(threads=2)
    mask = finder._person(empty)
    assert mask.shape == (360, 640) and mask.dtype == np.uint8 and mask.mean() < 60
    assert Pic("a.jpg", crop=(0, 0, 0.5, 0.5)).crop
