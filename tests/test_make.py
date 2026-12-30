"""What cai makes or finds by itself: music, a voice, boxes that follow, and typed captions."""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import av
import numpy as np
import pytest
from av.video.frame import VideoFrame
from av.video.stream import VideoStream

from cai import CaiError, Project
from cai.audio import voice
from cai.audio.decode import RATE, read
from cai.audio.music import chord, compose, sections
from cai.compile import compile_project
from cai.engine.render import FrameRenderer
from cai.plan import DrawLayer, TextLayer
from cai.text.captions import Word

ROOT = Path()


def test_music_is_the_same_twice_and_silent_where_asked() -> None:
    parts = sections("pulse:2 silence:1 drop:2")
    one, two = (compose(parts, 240, "Am F", "four") for _ in range(2))
    assert np.array_equal(one, two) and one.shape == (2, round(5 * 0.25 * RATE))
    quiet = one[:, round(0.5 * RATE) : round(0.75 * RATE)]
    drop = one[:, round(0.75 * RATE) : round(1.0 * RATE)]
    assert np.abs(quiet).max() < 0.02 and np.abs(drop).max() > 0.5
    assert np.abs(one).max() < 1


@pytest.mark.parametrize("drums", ["four", "breaks", "half"])
def test_every_section_makes_sound(drums: str) -> None:
    for name in ("drone", "calm", "pulse", "groove", "build", "drop", "end"):
        made = compose([(name, 4)], 200, "Am", drums)
        assert np.isfinite(made).all() and np.sqrt((made**2).mean()) > 0.02, name


def test_sections_and_beats_are_known() -> None:
    p = Project()
    song = p.music("build:4 drop:8 silence:1 drop:3", bpm=120, at=1.0)
    assert song.section("drop") == 3.0 and song.section("drop", 1) == 7.5
    assert song.beats()[:3] == (1.0, 1.5, 2.0) and len(song.beats()) == 17
    assert song.downbeats()[1] == 3.0
    assert read(Path(song.path)).shape[1] == 8 * RATE


def test_chords() -> None:
    bass, notes = chord("Am")
    assert bass == pytest.approx(55) and notes[0] == pytest.approx(220)
    assert len(chord("Bb7")[1]) == 4


@pytest.mark.parametrize("wrong", ["", "dorp:4", "drop", "drop:0"])
def test_music_explains_mistakes(wrong: str) -> None:
    with pytest.raises(CaiError) as caught:
        Project().music(wrong)
    assert caught.value.fix and caught.value.location
    with pytest.raises(CaiError):
        Project().music("drop:1", chords="H")


def moving(path: Path) -> None:
    """A chequered square that goes right by 4 pixels a frame."""
    square = np.random.default_rng(1).integers(40, 255, (10, 10, 1)).repeat(3, 2)
    square = square.repeat(6, 0).repeat(6, 1).astype(np.uint8)
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264", rate=30, options={"crf": "8"})
        assert isinstance(stream, VideoStream)
        context = stream.codec_context
        context.width, context.height, context.pix_fmt = 400, 200, "yuv420p"
        for i in range(30):
            image = np.full((200, 400, 3), 20, np.uint8)
            image[70:130, 40 + 4 * i : 100 + 4 * i] = square
            container.mux(stream.encode(VideoFrame.from_ndarray(image, format="bgr24")))
        container.mux(stream.encode(None))


def placed(p: Project, root: Path) -> list[list[list[float]]]:
    layer = compile_project(p, root).layers[-1]
    assert isinstance(layer, DrawLayer)
    return json.loads(str(dict(layer.painter.settings)["found"]))


def test_a_box_follows_what_was_marked_through_the_moves(tmp_path: Path) -> None:
    moving(tmp_path / "a.mp4")
    mark = (0.1, 0.35, 0.15, 0.3)

    p = Project(size=(800, 400))
    clip = p.video("a.mp4", at=0, until=0.9)
    p.boxes(clip, mark, label="it")
    found = placed(p, tmp_path)
    assert found[0][0][1:] == pytest.approx([80, 140, 120, 120], abs=2)
    assert found[20][0][1:] == pytest.approx([80 + 160, 140, 120, 120], abs=8)
    clip.move(x=50).fit("cover", edges="show")  # after the boxes were asked for
    assert placed(p, tmp_path)[20][0][1] == pytest.approx(80 + 160 + 50, abs=8)

    p = Project(size=(800, 400))
    part = p.video("a.mp4", at=0, until=0.9).crop(w=0.5, h=0.5, y=0.25)
    p.boxes(part, mark)
    assert placed(p, tmp_path)[0][0][1:] == pytest.approx([160, 80, 240, 240], abs=4)


def test_boxes_explain_mistakes(tmp_path: Path) -> None:
    moving(tmp_path / "a.mp4")
    p = Project(size=(800, 400))
    clip = p.video("a.mp4", at=0.2, until=0.9)
    mistakes: list[dict[str, Any]] = [{"find": "cats"}, {"find": (1, 2)}, {"until": 3}]
    for wrong in [*mistakes, {"most": 0}, {"colour": "red"}]:
        with pytest.raises(CaiError):
            p.boxes(clip, **wrong)
    p.boxes(clip, z=-1)
    with pytest.raises(CaiError) as caught:
        compile_project(p, tmp_path)
    assert "after the clip" in caught.value.fix


def test_typed_captions_write_themselves() -> None:
    said = [(0.0, 0.4, "one"), (0.9, 1.4, "two"), (1.5, 1.9, "three")]
    p = Project()
    (line,) = p.captions(said, "typed", size=80)
    assert line.text == "one two three"
    plan = compile_project(p, ROOT)
    assert isinstance(plan.layers[0], TextLayer)

    def lit(index: int) -> tuple[int, int, int]:
        with FrameRenderer(plan) as renderer:
            image = renderer.frame(index)[:, :, :3].min(axis=2) > 200
        columns = np.flatnonzero(image.any(axis=0))
        return int(image.sum()), int(columns[0]), int(columns[-1])

    alone, block, both = lit(10), lit(25), lit(32)
    assert block[0] > both[0] > alone[0]  # the block is more white than the word it becomes
    for _, left, right in (alone, block, both):
        assert left + right == pytest.approx(1080, abs=14)  # always in the middle


def test_a_line_is_read_once_and_keeps_its_words(monkeypatch: pytest.MonkeyPatch) -> None:
    read_out: list[str] = []

    class Reader:
        def get_voices(self) -> list[str]:
            return ["af_heart", "zf_other"]

        def create(self, text: str, voice: str, speed: float, lang: str) -> tuple[np.ndarray, int]:
            read_out.append(lang)
            wave = np.zeros(24000, np.float32)
            wave[6000:18000] = 0.5 * np.sin(np.arange(12000) * 0.05)
            return wave, 24000

    monkeypatch.setattr(voice, "package", lambda *_: SimpleNamespace())
    monkeypatch.setattr(voice, "version", lambda _: "1")
    monkeypatch.setattr(voice, "_load", lambda _: Reader())
    p = Project()
    line = p.say("It was 2026.", at=1.0)
    p.say("It was 2026.", at=3.0)
    assert read_out == ["en-us"] and 0.5 < line.length < 0.65
    with pytest.raises(CaiError) as caught:
        p.say("no", at=0, voice="af_hart")
    assert caught.value.fix == 'use "af_heart"'
    from cai.audio import speech

    heard = [Word(0.1, 0.2, "it"), Word(0.2, 0.5, "was")]
    monkeypatch.setattr(speech, "transcribe", lambda *_: heard)
    assert [word.text for word in line.words] == ["It", "was", "2026."]
    assert line.words[0].start == 0.1 and line.words[-1].end == pytest.approx(0.5)
