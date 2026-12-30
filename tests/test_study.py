"""Step 7: generated videos with known cuts, tempo, moves and text are measured correctly."""

import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from cai import CaiError, Project
from cai.compile import compile_project
from cai.engine.schedule import render
from cai.study.folder import compare_with, study
from cai.study.traits import common, compare
from tests.clips import flat
from tests.scene import film
from tests.test_sound import ticks, write

BEAT = 0.5
BEATS = [0.25 + i * BEAT for i in range(16)]


@pytest.fixture(scope="module")
def media(tmp_path_factory: pytest.TempPathFactory) -> Path:
    folder = tmp_path_factory.mktemp("media")
    film(folder / "day.mp4", frames=150)
    film(folder / "night.mp4", night=True, frames=150)
    write(folder / "click.wav", ticks(BEATS, 8.5))
    return folder


def montage(
    media: Path,
    out: Path,
    every: int,
    look: str,
    word: str,
    seconds: float = 6.0,
    moves: bool = True,
) -> list[float]:
    """Cuts on every few beats, a punch on each, and a caption low in the frame."""
    p = Project(size=(270, 480), fps=30)
    p.audio("click.wav", until=seconds)
    cuts = [0.0, *[beat for beat in BEATS[1::every] if beat < seconds - 0.4], seconds]
    for i, (at, until) in enumerate(zip(cuts, cuts[1:], strict=False)):
        clip = p.video(("day.mp4", "night.mp4")[i % 2], at=at, until=until, start=i % 3 * 0.5)
        clip.look(look)
        if moves:
            clip.punch(amount=0.25)
    if word:
        p.text(word, at=0, until=seconds, size=44).stroke("#000000", 5).move(y=110)
    render(compile_project(p, media), out)
    return cuts[1:-1]


@pytest.fixture(scope="module")
def style(media: Path, tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """Three videos that share all but their pace and words."""
    os.environ["CAI_CACHE"] = str(tmp_path_factory.mktemp("cache"))
    folder = tmp_path_factory.mktemp("references") / "beat-cuts"
    folder.mkdir()
    cuts = {
        "one.mp4": montage(media, folder / "one.mp4", 2, "high_contrast_bw", "HOLD ON"),
        "two.mp4": montage(media, folder / "two.mp4", 2, "high_contrast_bw", "LET GO"),
        "three.mp4": montage(media, folder / "three.mp4", 2, "high_contrast_bw", "RUN AWAY", 5.0),
    }
    (folder / "notes.md").write_text("love the punches\n")
    return {"folder": folder, "cuts": cuts, "result": study(folder)}


def test_each_video_is_measured(style: dict[str, Any]) -> None:
    for name, cuts in style["cuts"].items():
        found = style["result"]["files"][name]
        times = [cut["time"] for cut in found["cuts"]]
        assert times == pytest.approx(cuts, abs=0.018), name
        assert {cut["kind"] for cut in found["cuts"]} == {"hard"}
        assert found["beats"]["bpm"] == pytest.approx(120, abs=0.5)
        assert found["beats"]["cuts_on_beat"] == 1
        punches = [mark["time"] for mark in found["motion"]["marks"] if mark["kind"] == "punch"]
        assert punches == pytest.approx([0, *cuts], abs=0.05), name
        assert found["aspect"] == "9:16" and found["fps"] == 30
        assert found["color"]["closest_look"] == "high_contrast_bw"
        assert found["color"]["saturation"] < 0.02
        text = found["text"]
        assert text["share"] > 0.85
        assert text["middle"] == pytest.approx(0.5 + 110 / 480, abs=0.03)
        assert found["black"] == [] and found["flashes"] == []


def test_what_they_share(style: dict[str, Any]) -> None:
    found = style["result"]["common"]
    shared = found["shared"]
    assert {"cuts_on_beat", "bpm", "punches", "saturation", "look", "aspect"} <= set(shared)
    assert {"text_middle", "text_share", "transitions"} <= set(shared)
    assert shared["look"] == {"value": "high_contrast_bw"}
    assert shared["bpm"]["mean"] == pytest.approx(120, abs=0.5)
    saved = json.loads((style["folder"] / "study" / "common.json").read_text())
    assert saved == found


def test_what_differs(style: dict[str, Any]) -> None:
    files = style["result"]["files"]
    odd = json.loads(json.dumps(files["one.mp4"]))
    odd["pacing"]["average_shot"] *= 3
    odd["color"]["closest_look"] = "neon"
    found = common({"one.mp4": files["one.mp4"], "odd.mp4": odd})
    assert {"average_shot", "look"} <= set(found["differs"])
    assert found["differs"]["look"] == {"one.mp4": "high_contrast_bw", "odd.mp4": "neon"}


def test_images(style: dict[str, Any]) -> None:
    folder = style["folder"] / "study" / "one.mp4"
    names = {str(path.relative_to(folder)) for path in folder.rglob("*.png")}
    assert {"overview.png", "timeline.png", "text/text.png"} <= names
    assert sum(name.startswith("moments/") for name in names) == 10


def test_only_new_files_are_studied(style: dict[str, Any], media: Path) -> None:
    folder: Path = style["folder"]
    result = folder / "study" / "one.mp4" / "study.json"
    before = result.stat().st_mtime_ns
    assert study(folder)["style"]["state"] == "missing"
    time.sleep(0.02)
    (folder / "STYLE.md").write_text("# Beat cuts\n")
    assert study(folder)["style"]["state"] == "current"
    montage(media, folder / "zfour.mp4", 4, "neon", "")
    again = study(folder)
    assert again["style"]["state"] == "out of date"
    assert "look" in again["common"]["differs"] and "text_middle" in again["common"]["differs"]
    assert again["notes"] == "love the punches"
    assert result.stat().st_mtime_ns == before
    (folder / "zfour.mp4").unlink()
    os.utime(folder / "STYLE.md")
    assert study(folder)["style"]["state"] == "out of date"  # one that is gone counts too
    time.sleep(0.02)
    os.utime(folder / "STYLE.md")
    assert study(folder)["style"]["state"] == "current"


def test_compare(style: dict[str, Any], media: Path, tmp_path: Path, monkeypatch: Any) -> None:
    monkeypatch.setenv("CAI_REFERENCES", str(style["folder"].parent))
    out = tmp_path / "out"
    out.mkdir()
    montage(media, out / "good.mp4", 2, "high_contrast_bw", "STAY UP")
    montage(media, out / "bad.mp4", 6, "neon", "", moves=False)
    good = compare_with(out / "good.mp4", "beat-cuts")
    assert [row["label"] for row in good["rows"] if not row["fits"]] == []
    assert Path(good["sheet"]).exists()
    bad = {row["trait"]: row for row in compare_with(out / "bad.mp4", "beat-cuts")["rows"]}
    assert bad["average_shot"]["verdict"] == "too slow"
    assert bad["punches"]["verdict"] == "too few"
    assert bad["saturation"]["verdict"] == "too vivid"
    assert bad["text_share"]["verdict"] == "too little"
    assert not bad["look"]["fits"] and bad["cuts_on_beat"]["fits"]

    # The style can come from the edit, or from the project's own references.
    with pytest.raises(CaiError, match="no style"):
        compare_with(out / "good.mp4", None)
    (tmp_path / "good.py").write_text(
        "from cai import Project\ndef edit():\n    return Project(style='beat-cuts')\n"
    )
    assert compare_with(out / "good.mp4", None)["style"] == "beat-cuts"
    with pytest.raises(CaiError) as wrong:
        compare_with(out / "good.mp4", "beat-cut")
    assert wrong.value.code == "E005" and 'use "beat-cuts"' in wrong.value.fix


def test_moves_transitions_flashes_and_freezes(media: Path, tmp_path: Path) -> None:
    p = Project(size=(270, 480), fps=30, seed=3)
    p.video("day.mp4", at=0, until=1.5, start=0.3).shake(at=0.7, amount=14, decay=0.8)
    p.video("night.mp4", at=1.5, until=3, start=0.5)
    p.cut(1.5, "dissolve", duration=0.5)
    p.video("day.mp4", at=3, until=4.5, start=1).fx("flash", at=3.7, until=4.4, decay=0.3)
    p.video("night.mp4", at=4.7, until=6.5, start=1).freeze(at=5.5, hold=0.6)
    render(compile_project(p, media), tmp_path / "a.mp4")
    found = study(tmp_path / "a.mp4")["files"]["a.mp4"]
    kinds = {round(cut["time"], 1): cut["kind"] for cut in found["cuts"]}
    assert kinds.get(1.5) == "soft" and kinds.get(3.0) == "hard"
    assert found["flashes"] == pytest.approx([3.7], abs=0.05)
    assert found["black"] == [pytest.approx([4.5, 4.7], abs=0.02)]
    assert found["freezes"] == [pytest.approx([5.5, 6.1], abs=0.07)]
    shakes = [mark["time"] for mark in found["motion"]["marks"] if mark["kind"] == "shake"]
    assert shakes and all(0.6 < at < 1.3 for at in shakes)


def test_a_flash_is_not_a_cut(media: Path, tmp_path: Path) -> None:
    p = Project(size=(270, 480), fps=30)
    p.video("day.mp4", at=0, until=4).fx("flash", at=2, until=3, decay=0.1)
    render(compile_project(p, media), tmp_path / "a.mp4")
    found = study(tmp_path / "a.mp4")["files"]["a.mp4"]
    assert found["cuts"] == [] and len(found["flashes"]) == 1
    assert found["pacing"]["shots"] == 1 and found["beats"] is None


def test_still_video_images_and_sounds(media: Path, tmp_path: Path) -> None:
    flat(tmp_path / "red.mkv", (200, 20, 20), "yuv444p", 40)
    write(tmp_path / "song.wav", ticks(BEATS, 8.5))
    import cv2

    cv2.imwrite(str(tmp_path / "poster.png"), np.full((400, 300, 3), (180, 40, 30), np.uint8))
    files = study(tmp_path)["files"]
    assert files["red.mkv"]["motion"]["direction"] == "still"
    assert files["red.mkv"]["color"]["palette"][0]["share"] == 1
    assert files["song.wav"]["bpm"] == pytest.approx(120, abs=0.5)
    assert files["poster.png"]["color"]["palette"][0]["color"] == "#1E28B4"
    rows = compare(files["red.mkv"], [files["red.mkv"]])
    assert rows and all(row["fits"] for row in rows)


def test_nothing_to_study(tmp_path: Path) -> None:
    with pytest.raises(CaiError) as error:
        study(tmp_path)
    assert error.value.code == "E001"
