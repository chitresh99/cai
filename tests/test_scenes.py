"""Windows, points of interest, pins, masks and levels, and the scenes made of them."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from cai import CaiError, Card, Pic, Project
from cai.compile import compile_project
from cai.engine import render as engine
from cai.engine.render import FrameRenderer
from cai.engine.schedule import jobs, render
from cai.media.probe import probe
from tests.clips import make
from tests.test_sound import ticks, write

SIZE = (320, 180)
RED, GREEN, BLUE = (0, 0, 255), (0, 255, 0), (255, 0, 0)


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    for name, color in (("red", RED), ("green", GREEN), ("blue", BLUE)):
        cv2.imwrite(str(tmp_path / f"{name}.png"), np.full((180, 320, 3), color, np.uint8))
    halves = np.zeros((180, 960, 3), np.uint8)
    halves[:, :480], halves[:, 480:] = RED, BLUE
    cv2.imwrite(str(tmp_path / "halves.png"), halves)
    for name, middle, radius in (("one", (200, 200), 40), ("two", (700, 300), 90)):
        image = np.full((600, 1000, 3), 60, np.uint8)
        cv2.circle(image, middle, radius, (255, 255, 255), -1)
        cv2.imwrite(str(tmp_path / f"{name}.png"), image)
    return tmp_path


def project() -> Project:
    return Project(size=SIZE, fps=30)


def frames(p: Project, folder: Path, *index: int) -> list[np.ndarray]:
    with FrameRenderer(compile_project(p, folder)) as renderer:
        return [renderer.frame(i)[:, :, :3].astype(int).copy() for i in index]


def near(pixel: np.ndarray, color: tuple[int, int, int]) -> bool:
    return bool(np.abs(pixel - color).max() < 14)


def plain(name: str) -> Pic:
    return Pic(f"{name}.png", level=0)


@pytest.mark.parametrize("share", [0.5, 1 / 3, 0.377])
def test_windows_that_meet_leave_no_gap(folder: Path, share: float) -> None:
    p = project()
    p.image("red.png", at=0, until=1).window(w=share).push(0.2)
    p.image("green.png", at=0, until=1).window(x=share, w=1 - share).shake(amount=9)
    for image in frames(p, folder, 0, 7, 29):
        edge = round(share * SIZE[0])
        assert near(image[90, edge - 2], RED) and near(image[90, edge + 1], GREEN)
        assert (image.max(axis=2) > 240).all()


def test_a_window_with_an_edge_on_the_frame_is_still_a_window(folder: Path) -> None:
    p = project()
    p.image("red.png", at=0, until=1)
    p.image("green.png", at=0, until=1).window(x=0.6, w=0.4)
    (image,) = frames(p, folder, 3)
    assert near(image[90, 100], RED) and near(image[90, 300], GREEN)


def test_a_slanted_window_and_a_draft(folder: Path) -> None:
    p = project()
    p.image("green.png", at=0, until=1).window(x=0.25, w=0.5, slant=30)
    plan = compile_project(p, folder)
    with FrameRenderer(plan) as whole, FrameRenderer(plan, (160, 90)) as half:
        large = whole.frame(2)[:, :, 1].copy()
        small = half.frame(2)[:, :, 1].copy()
    assert abs(int(np.argmax(large[1] > 128)) - 110) <= 2
    assert abs(int(np.argmax(large[-2] > 128)) - 50) <= 2
    assert abs(int(np.argmax(small[1] > 128)) - 55) <= 2


def test_a_window_moves_and_the_picture_never_shows_its_edge(folder: Path) -> None:
    p = project()
    clip = p.image("green.png", at=0, until=1).window(x=[(0, -0.5), (0.5, 0.25)], w=0.5)
    clip.move(y=[(0, -400), (1, 400)])
    first, last = frames(p, folder, 0, 20)
    assert first.max() == 0
    assert (last[:, 82:238, 1] > 240).all() and last[:, :78].max() == 0


def test_focus_keeps_a_point_in_view(folder: Path) -> None:
    for x, color in ((0.1, RED), (0.9, BLUE)):
        p = project()
        p.image("halves.png", at=0, until=1).focus(x=x)
        (image,) = frames(p, folder, 0)
        assert near(image[90, 5], color) and near(image[90, 314], color)


def test_pins_put_shapes_in_the_same_place(folder: Path) -> None:
    p = project()
    one = Pic("one.png", circle=(0.2, 1 / 3, 0.04), level=0)
    two = Pic("two.png", circle=(0.7, 0.5, 0.09), level=0)
    p.match([one, two], [0, 0.5], until=1, radius=50, push=0)
    plan = compile_project(p, folder)
    assert plan.cuts() == [15]
    for image in frames(p, folder, 4, 20):
        rows, columns = np.nonzero(image[:, :, 0] > 200)
        assert abs(columns.mean() - 160) < 2 and abs(rows.mean() - 90) < 2
        assert abs(np.ptp(columns) - 100) < 6
        assert image.min() > 40  # it reaches every edge


def test_a_mask_shows_a_picture_inside_letters(folder: Path) -> None:
    for invert in (False, True):
        p = project()
        p.image("blue.png", at=0, until=1)
        word = p.text("I", at=0, until=0.5, font="Anton", size=300)
        p.image("red.png", at=0, until=1).mask(word, invert=invert)
        during, after = frames(p, folder, 5, 20)
        inside, outside = (BLUE, RED) if invert else (RED, BLUE)
        assert near(during[90, 160], inside) and near(during[90, 10], outside)
        assert near(after[90, 160], outside)  # the mask is over
    with pytest.raises(CaiError):
        p.image("red.png", at=0, until=1).mask(p.image("blue.png", at=0, until=1))


def test_a_mask_is_part_of_what_the_cache_knows(folder: Path) -> None:
    def key(word: str) -> Path:
        p = project()
        p.image("red.png", at=0, until=1).mask(p.text(word, at=0, until=1))
        return jobs(compile_project(p, folder), "default")[0].path

    assert key("A") == key("A") != key("B")


def test_level_brings_pictures_together(folder: Path) -> None:
    ramp = np.linspace(0, 1, 320)[None, :, None] ** 1.5
    for name, low, high in (("dark", 5, 60), ("pale", 150, 250)):
        image = np.broadcast_to(low + ramp * (high - low), (180, 320, 3)).astype(np.uint8)
        cv2.imwrite(str(folder / f"{name}.png"), image)
    means: list[float] = []
    for name in ("dark", "pale"):
        p = project()
        p.image(f"{name}.png", at=0, until=1).level()
        (image,) = frames(p, folder, 0)
        means.append(float(image.mean()))
    assert abs(means[0] - means[1]) < 25


def test_contrast_is_black_on_white_and_white_on_black(folder: Path) -> None:
    for back, expected in (("#FFFFFF", 0), ("#000000", 255)):
        p = project()
        p.solid(back, 0, 1)
        p.text("I", at=0, until=1, font="Anton", size=200, color="#777777").blend("contrast")
        (image,) = frames(p, folder, 3)
        assert abs(int(image[90, 160, 0]) - expected) < 3


def every_scene(p: Project) -> None:
    red, green, blue = plain("red"), plain("green"), plain("blue")
    p.shot(red, 0, 0.5)
    p.split([red, green, blue], 0.5, 1.0, slant=10)
    p.strips([[red, green], [red, blue]], [1.0, 1.3], 2.0)
    p.kaleido(green, 2.0, 2.4)
    p.lines(Pic("one.png"), 2.4, 2.8)
    p.collage([(0, 0, 0.5, 0.5, red), (0.5, 0.5, 0.5, 0.5, "#00FF00")], 2.8, 3.4)
    p.shot(blue, 3.4, 3.8)
    p.poster([(0.4, Card("1–0", "small", "foot")), (0.6, green)], 3.5, 4.2)
    p.page(["ONE", "TWO"], [4.2, 4.5], 4.8, pic=red)
    p.wall("one.png, two.png", 4.8, 5.6, land=0.5, across=15)
    p.mark("26", 0, 4.0)


def test_scenes_look_the_same_in_any_order(folder: Path) -> None:
    p = project()
    every_scene(p)
    plan = compile_project(p, folder)
    with FrameRenderer(plan) as renderer:
        forwards = [renderer.frame(i).copy() for i in range(plan.frames)]
    with FrameRenderer(plan) as renderer:
        for i in reversed(range(0, plan.frames, 5)):
            assert np.array_equal(renderer.frame(i), forwards[i]), f"frame {i}"
    split, poster = forwards[27], forwards[120]
    assert near(split[90, 20, :3].astype(int), RED) and near(split[90, 300, :3].astype(int), BLUE)
    assert near(poster[90, 300, :3].astype(int), GREEN)
    assert near(poster[165, 60, :3].astype(int), (235, 241, 244))


def test_mistakes_in_scenes_say_what_to_do(folder: Path) -> None:
    p = project()
    for wrong in (
        lambda: p.split(["red.png"], 0, 1, edges=[0.5]),
        lambda: p.match(["red.png"], [0], 1),
        lambda: p.strips([["red.png"]], [0, 1], 2),
        lambda: p.poster([(0.5, "red.png")], 0, 1),
        lambda: p.page("ONE", [0], 1),
        lambda: Pic("red.png", tint="blod"),
        lambda: p.text("I", at=0, until=1).window(w=0.5),
        lambda: p.image("red.png", at=0, until=1).pin(0, 0.5, 0.1),
    ):
        with pytest.raises(CaiError) as caught:
            wrong()
        assert caught.value.fix


def test_photographs_are_let_go(folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(engine, "_OPEN", 3 * 320 * 180 * 4)
    p = project()
    for i in range(12):
        cv2.imwrite(str(folder / f"p{i}.png"), np.full((180, 320, 3), i * 20, np.uint8))
        p.image(f"p{i}.png", at=i * 0.1, until=(i + 1) * 0.1)
    with FrameRenderer(compile_project(p, folder)) as renderer:
        for i in range(36):
            renderer.frame(i)
            assert len(renderer._readers) <= 3
        assert renderer.frame(0)[90, 160, 0] == 0  # and opened again when they are needed


def test_a_part_is_rendered_with_its_own_sound(folder: Path) -> None:
    import av

    make(folder / "a.mp4", 1, count=120, size=SIZE)
    write(folder / "a.wav", ticks([0.5, 2.0], 4))
    p = project()
    p.video("a.mp4", at=0, until=4)
    p.audio("a.wav")
    out = folder / "part.mp4"
    render(compile_project(p, folder), out, workers=1, span=(45, 75))
    assert len(probe(out).pts) == 30
    with av.open(str(out)) as container:
        sound = np.concatenate([f.to_ndarray() for f in container.decode(audio=0)], axis=1)
    loudest = int(np.abs(sound[0]).argmax()) / 48000
    assert abs(loudest - 0.5) < 0.06
