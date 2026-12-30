"""Every effect, look, transition and generator: the same in any order, unchanged, and cheap."""

import os
import tracemalloc
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from cai import Project
from cai.compile import compile_project
from cai.engine.render import FrameRenderer
from cai.looks.names import LOOKS
from cai.plan import Plan
from cai.registry import entries
from tests.scene import SIZE, film, picture, project
from tests.test_sound import ticks, write

STILLS = Path(__file__).parent / "stills"
EVERY = [
    *(("effect", name) for name in entries("effect")),
    *(("title", name) for name in entries("effect")),
    *(("look", name) for name in LOOKS),
    *(("transition", name) for name in entries("transition")),
    *(("generator", name) for name in entries("generator")),
]
NEEDED = {
    "waveform": {"file": "click.wav"},
    "button": {"click": 0.4},
    "screen_wall": {"files": "day.mp4, night.mp4", "zoom": 0.6},
    "photo_wall": {"files": "photos", "land": 0.8, "across": 21, "upright": True},
    "photo_rush": {"strip": "photos/0.png", "travel": 900},
    "nave_flight": {"strip": "photos/0.png"},
    "world_map": {"places": "-80.6 28.6 Florida; -5.5 42.4 Spain", "x": -40, "size": 60},
}
# These draw something new at another size, so a draft only has to look alike.
ROUGH = {
    "grain",
    "dust",
    "scratches",
    "dither",
    "ascii",
    "halftone",
    "vhs",
    "pixel_sort",
    "crt",
    "noise_displace",
    "xerox",
    "smoulder",
}


@pytest.fixture(scope="module")
def folder(tmp_path_factory: pytest.TempPathFactory) -> Path:
    made = tmp_path_factory.mktemp("scene")
    film(made / "day.mp4")
    film(made / "night.mp4", night=True)
    (made / "photos").mkdir()
    for i in range(5):
        cv2.imwrite(str(made / "photos" / f"{i}.png"), picture(i * 9, night=i % 2 == 1))
    write(made / "click.wav", ticks([0.25 + i * 0.5 for i in range(4)], 2.5))
    return made


def edit(kind: str, name: str) -> Project:
    p = project()
    if kind == "transition":
        p.video("day.mp4", at=0, until=0.5, start=0.2)
        p.video("night.mp4", at=0.5, until=1.0, start=0.4)
        p.cut(0.5, name, duration=0.4)
        return p
    clip = p.video("day.mp4", at=0, until=1, start=0.1)
    if kind == "generator":
        more: dict[str, Any] = NEEDED.get(name, {})
        p.draw(name, at=0, until=1, **more)
        return p
    if kind == "look":
        clip.look(name)
    elif kind == "effect":
        clip.fx(name)
    else:
        title = p.text("Go", at=0, until=1, font="Anton", size=600, color="#FFE600")
        title.move(x=[(0, -120), (1, 120)]).fx(name)
    return p


def planned(folder: Path, kind: str, name: str) -> Plan:
    return compile_project(edit(kind, name), folder)


@pytest.mark.parametrize(("kind", "name"), EVERY)
def test_order_does_not_matter(folder: Path, kind: str, name: str) -> None:
    plan = planned(folder, kind, name)
    wanted = [0, 1, 9, 10, 11, 12, 15, 16, 20, 21, 29]
    with FrameRenderer(plan, SIZE) as renderer:
        forwards = {i: renderer.frame(i).copy() for i in range(plan.frames)}
    with FrameRenderer(plan, SIZE) as renderer:
        for i in reversed(wanted):
            assert np.array_equal(renderer.frame(i), forwards[i]), f"frame {i} backwards"
    with FrameRenderer(plan, SIZE) as renderer:
        assert np.array_equal(renderer.frame(16), forwards[16]), "frame 16 alone"
    assert all(frame[:, :, 3].min() == 255 for frame in forwards.values()), "a hole in the video"


@pytest.mark.parametrize(("kind", "name"), EVERY)
def test_still(folder: Path, kind: str, name: str) -> None:
    """Compare with a kept still. CAI_UPDATE_STILLS=1 writes new ones: look at them."""
    moments = (11, 15, 18) if kind == "transition" else (3, 16)
    with FrameRenderer(planned(folder, kind, name), SIZE) as renderer:
        found = np.hstack([renderer.frame(i)[:, :, :3].copy() for i in moments])
    found = np.asarray(cv2.resize(found, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA))
    path = STILLS / kind / f"{name}.jpg"
    if os.environ.get("CAI_UPDATE_STILLS"):
        path.parent.mkdir(parents=True, exist_ok=True)
        full_color = cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444
        cv2.imwrite(str(path), found, [cv2.IMWRITE_JPEG_QUALITY, 92, *full_color])
    kept = cv2.imread(str(path))
    assert kept is not None, f"there is no still at {path}"
    difference = np.abs(cv2.blur(found, (3, 3)).astype(int) - cv2.blur(kept, (3, 3)))
    assert difference.mean() < 2.5 and np.percentile(difference, 99) < 24


@pytest.mark.parametrize(("kind", "name"), EVERY)
def test_draft_matches_the_final(folder: Path, kind: str, name: str) -> None:
    plan = planned(folder, kind, name)
    # Patterns of small dots need enough pixels to exist at half size.
    size = plan.size if name in {"halftone", "dither", "ascii", "line_screen"} else SIZE
    half = size[0] // 2, size[1] // 2
    with FrameRenderer(plan, size) as renderer, FrameRenderer(plan, half) as draft:
        whole = cv2.resize(renderer.frame(16), (54, 96), interpolation=cv2.INTER_AREA)
        small = cv2.resize(draft.frame(16), (54, 96), interpolation=cv2.INTER_AREA)
    difference = np.abs(whole.astype(int) - small).mean()
    assert difference < (12 if name in ROUGH else 6)


@pytest.mark.parametrize(("kind", "name"), EVERY)
def test_no_frames_are_allocated(folder: Path, kind: str, name: str) -> None:
    plan = planned(folder, kind, name)
    with FrameRenderer(plan, SIZE) as renderer:
        for i in range(plan.frames):  # buffers are made the first time they are needed
            renderer.frame(i)
        renderer.frame(9)
        tracemalloc.start()
        try:
            before = tracemalloc.get_traced_memory()[0]
            for i in range(10, 22):
                renderer.frame(i)
            peak = tracemalloc.get_traced_memory()[1] - before
        finally:
            tracemalloc.stop()
    # Smooth noise is made on a grid of about a megabyte that does not grow with the frame.
    limit = 1 << 20 if name in {"light_leak", "film_burn"} else 0
    assert peak < SIZE[0] * SIZE[1] * 4 + limit
