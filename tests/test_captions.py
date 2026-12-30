"""Step 8: captions follow the voice, and transcripts are made once."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from cai import CaiError, Project
from cai.audio import speech
from cai.compile import compile_project
from cai.engine.render import FrameRenderer
from cai.plan import TextLayer
from cai.text.captions import Word, group, read_srt
from cai.text.names import CAPTIONS
from tests.test_sound import ticks, write

ROOT = Path()
SAID = [
    (0.0, 0.3, "Never"),
    (0.3, 0.6, "look"),
    (0.6, 1.0, "back."),
    (1.1, 1.4, "Keep"),
    (1.4, 1.8, "going"),
    (3.0, 3.4, "now"),
]


def frame(p: Project, index: int) -> np.ndarray:
    with FrameRenderer(compile_project(p, ROOT)) as renderer:
        return renderer.frame(index)[:, :, :3].copy()


def near(image: np.ndarray, color: tuple[int, int, int]) -> int:
    return int((np.abs(image.astype(int) - color).max(axis=2) < 12).sum())


def texts(clips: list) -> list[str]:  # type: ignore[type-arg]
    return [clip.text for clip in clips]


def test_phrases_end_at_sentences_pauses_and_length() -> None:
    def phrases(most: int) -> list[str]:
        words = [Word(*word) for word in SAID]
        return [" ".join(word.text for word in part) for part in group(words, most)]

    assert phrases(5) == ["Never look back.", "Keep going", "now"]
    assert phrases(2) == ["Never look", "back.", "Keep going", "now"]


def test_a_phrase_stays_until_the_next_or_a_pause() -> None:
    clips = Project().captions(SAID)
    assert [(clip.at, round(clip.until, 3)) for clip in clips] == [(0, 1.1), (1.1, 2.05), (3, 3.65)]


def test_the_word_being_said_stands_out() -> None:
    def lit(style: str, index: int) -> int:
        p = Project()
        p.captions(SAID, style, highlight="#00FF00")
        return near(frame(p, index), (0, 255, 0))

    assert lit("pop", 3) > 500 and lit("box", 3) > 500
    assert lit("karaoke", 3) < lit("karaoke", 12) < lit("karaoke", 25)
    assert lit("minimal", 3) == 0


def test_a_word_that_jumps_does_not_touch_the_others() -> None:
    p = Project()
    p.captions(
        [(0, 0.4, "roller"), (0.4, 1.0, "coasterish"), (1.0, 1.3, "of")], highlight="#00FF00"
    )
    layer = compile_project(p, ROOT).layers[0]
    assert isinstance(layer, TextLayer)

    def gap(index: int) -> int:
        image = frame(p, index)
        said = np.flatnonzero(
            (np.abs(image.astype(int) - (0, 255, 0)).max(axis=2) < 12).any(axis=0)
        )
        others = np.flatnonzero((image.min(axis=2) > 240).any(axis=0))
        return min(said[0] - others[others < said[0]][-1], others[others > said[-1]][0] - said[-1])

    assert gap(12) >= gap(28) - 3  # as it jumps, and at rest


@pytest.mark.parametrize("style", CAPTIONS)
def test_every_style_is_inside_the_safe_area(style: str) -> None:
    p = Project()
    p.captions([(0, 1, "extraordinarily"), (1, 2, "unquestionable")], style)
    image = frame(p, 40)
    rows, columns = np.nonzero(image.max(axis=2) > 100)
    assert columns.min() >= 1080 * 0.05 and columns.max() <= 1080 * 0.95
    assert 1920 * 0.14 < rows.min() and rows.max() <= 1920 * 0.8


def test_times_follow_the_sound() -> None:
    p = Project()
    clips = p.captions(SAID, max_words=1, at=2.0, start=1.0, until=4.2)
    # A word that has ended by the start is left out, and so is one after the end.
    assert texts(clips) == ["Keep", "going", "now"]
    assert [round(clip.at, 3) for clip in clips] == [2.1, 2.4, 4.0]
    assert clips[-1].until == 4.2
    with pytest.raises(CaiError):
        p.captions(SAID, at=0, start=50)


def test_words_faster_than_frames_are_all_seen() -> None:
    quick = [(0.5, 0.5, "a"), (0.5, 0.5, "b"), (0.5, 0.51, "c")]
    clips = Project(fps=30).captions(quick, "single_word")
    p = Project(fps=30)
    p.captions(quick, "single_word")
    layers = compile_project(p, ROOT).layers
    assert texts(clips) == ["a", "b", "c"]
    assert [layer.first for layer in layers] == [15, 16, 17]


SRT = """\ufeff1\r
00:00:01,000 --> 00:00:02,500\r
<i>Hello</i> there,\r
2026\r
\r
2\r
00:01:02,250 --> 00:01:03,000 position:50%\r
{\\an8}bye\r
"""


def test_srt(tmp_path: Path) -> None:
    path = tmp_path / "talk.srt"
    path.write_bytes(SRT.replace(" position:50%", "").encode())
    first, second = read_srt(path)
    assert [word.text for word in first] == ["Hello", "there,", "2026"]
    assert first[0].start == 1 and first[-1].end == pytest.approx(2.5)
    assert second == [Word(62.25, 63.0, "bye")]
    # Words of two subtitles are never in one phrase.
    path.write_text(
        "1\n00:00:00,000 --> 00:00:01,000\none\n\n2\n00:00:01,000 --> 00:00:02,000\ntwo"
    )
    assert texts(Project().captions(str(path), "minimal")) == ["one", "two"]
    path.write_text("nothing")
    with pytest.raises(CaiError):
        read_srt(path)


def test_mistakes_are_explained() -> None:
    p = Project()
    for given, more, code in (
        (SAID, {"style": "popp"}, "E005"),
        ([(1, 0, "x")], {}, "E007"),
        ([("x", 0, 1)], {}, "E007"),
        ([], {}, "E007"),
        (SAID, {"max_words": 0}, "E007"),
        (SAID, {"style": "single_word", "max_words": 3}, "E007"),
        (SAID, {"highlight": "yellow"}, "E007"),
    ):
        with pytest.raises(CaiError) as caught:
            p.captions(given, **more)  # type: ignore[arg-type]
        assert caught.value.code == code and caught.value.fix and caught.value.location
    p.captions(SAID)[0].animate("slam")
    with pytest.raises(CaiError) as caught:
        compile_project(p, ROOT)
    assert "minimal" in caught.value.fix


def test_hindi() -> None:
    p = Project()
    p.captions([(0, 1, "हिन्दी"), (1, 2, "श्री")], font="Baloo 2")
    layer = compile_project(p, ROOT).layers[0]
    assert isinstance(layer, TextLayer)
    p = Project()
    p.captions([(0, 1, "हिन्दी")])
    with pytest.raises(CaiError) as caught:
        compile_project(p, ROOT)
    assert caught.value.code == "E004" and "Baloo 2" in caught.value.fix


# Transcripts. The model itself is replaced, so that nothing has to be downloaded.


class Heard:
    loaded = 0

    def __init__(self, name: str, **options: object) -> None:
        Heard.loaded += 1

    def transcribe(self, sound: np.ndarray, **options: object) -> tuple[list[object], None]:
        assert sound.ndim == 1 and sound.dtype == np.float32
        assert abs(sound.size / 16000 - 2) < 0.05  # it listens at 16 kHz
        words = [
            SimpleNamespace(start=0.1, end=0.5, word=" Hello"),
            SimpleNamespace(start=0.5, end=0.5, word=" "),
        ]
        return [SimpleNamespace(words=words), SimpleNamespace(words=None)], None


@pytest.fixture
def heard(monkeypatch: pytest.MonkeyPatch) -> None:
    Heard.loaded = 0
    monkeypatch.setattr(speech, "package", lambda *_: SimpleNamespace(WhisperModel=Heard))
    monkeypatch.setattr(speech, "version", lambda _: "test")


def test_a_file_is_transcribed_once(heard: None, tmp_path: Path) -> None:
    path = write(tmp_path / "a.wav", ticks([0.5], 2))
    p = Project()
    words = p.transcribe(str(path))
    assert words == [Word(0.1, 0.5, "Hello")] == p.transcribe(str(path))
    assert Heard.loaded == 1
    p.transcribe(str(path), language="en")
    assert Heard.loaded == 2
    words[0] = Word(0.1, 0.5, "Hullo")  # a correction does not change what was heard
    assert p.transcribe(str(path))[0].text == "Hello"
    with pytest.raises(CaiError) as caught:
        p.transcribe(str(path), model="smal")
    assert caught.value.fix == 'use "small"'


def test_a_missing_extra_says_how_to_get_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import sys

    monkeypatch.setitem(sys.modules, "faster_whisper", None)
    path = write(tmp_path / "a.wav", ticks([0.5], 2))
    with pytest.raises(CaiError) as caught:
        Project().transcribe(str(path))
    assert caught.value.code == "E013" and "--extra speech" in caught.value.fix
