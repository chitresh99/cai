"""Step 7: one broken edit for each code, and the fix it suggests is one that works."""

import json
import re
import subprocess
import sys
from collections.abc import Callable
from fractions import Fraction
from pathlib import Path

import av
import cv2
import numpy as np
import pytest
from av.video.frame import VideoFrame

from cai.audio.decode import RATE
from cai.check.edit import check_edit
from cai.check.faces import face_finder, faces
from cai.check.finding import Finding
from cai.check.flashes import cells, find
from cai.check.pictures import miniature
from cai.check.video import check_video
from cai.compile import compile_project, load
from cai.engine.render import FrameRenderer
from cai.engine.schedule import render
from cai.text.captions import Word
from tests.clips import make, video_stream
from tests.scene import film
from tests.test_sound import ticks, write

HEAD = "from cai import Project, effect\nimport itertools, random\n"
EFFECTS = """
calls = itertools.count()

@effect("{name}")
def wobble(img, ctx, amount: float = 1.0):
    out = ctx.out()
    out[:] = img
    {body}
    return out
"""


@pytest.fixture(scope="module")
def media(tmp_path_factory: pytest.TempPathFactory) -> Path:
    folder = tmp_path_factory.mktemp("media")
    film(folder / "day.mp4", frames=90)
    film(folder / "night.mp4", night=True, frames=90)
    make(folder / "small.mp4", 1, 60)
    write(folder / "click.wav", ticks([0.25 + i * 0.5 for i in range(16)], 8.5))
    return folder


Check = Callable[..., list[Finding]]


@pytest.fixture
def check(media: Path, tmp_path: Path) -> Check:
    for file in media.iterdir():
        (tmp_path / file.name).symlink_to(file)

    def run(*lines: str, size: str = '"reel"', more: str = "", head: str = "") -> list[Finding]:
        body = "\n    ".join(lines)
        path = tmp_path / "edit.py"
        path.write_text(
            f"{HEAD}{head}\ndef edit():\n    p = Project({size}{more})\n    {body}\n    return p\n"
        )
        return check_edit(path)

    return run


def codes(found: list[Finding]) -> list[str]:
    return [one.code for one in found if one.code != "W106"]  # the test clips are all small


def only(found: list[Finding], code: str) -> Finding:
    assert codes(found) == [code], "\n".join(map(str, found))
    return next(one for one in found if one.code == code)


def number(text: str, name: str) -> str:
    found = re.search(rf"{name}=(-?[\d.]+\d)", text)
    assert found, text
    return found[1]


DAY = 'p.video("day.mp4", at=0, until=2)'


def test_a_sound_edit_has_no_findings(check: Check) -> None:
    title = 'p.text("HELLO", at=0.2, until=1.8, size=200).stroke("#000000", 10).animate("pop")'
    assert codes(check(DAY, title)) == []


# Errors. Each is found by itself, and its fix is applied.


def test_e001_missing_file(check: Check) -> None:
    found = only(check('p.video("dya.mp4", at=0, until=2)'), "E001")
    assert "day.mp4" in found.fix and found.location == "edit.py:6"
    assert codes(check(DAY)) == []


def test_e002_too_long(check: Check) -> None:
    found = only(check('p.video("day.mp4", at=0, until=2, start=1.5)'), "E002")
    start, until = number(found.fix, "start"), number(found.fix, "until")
    assert codes(check(f'p.video("day.mp4", at=0, until=2, start={start})')) == []
    assert codes(check(f'p.video("day.mp4", at=0, until={until}, start=1.5)')) == []


def test_e003_no_footage_for_a_transition(check: Check) -> None:
    def edit(start: str) -> list[Finding]:
        return check(
            'p.video("day.mp4", at=0, until=1)',
            f'p.video("night.mp4", at=1, until=2, start={start})',
            'p.cut(1, "dissolve", duration=0.4)',
        )

    found = only(edit("0"), "E003")
    assert codes(edit(number(found.fix, "start"))) == []


def test_e004_missing_glyphs_and_font(check: Check) -> None:
    def edit(font: str) -> list[Finding]:
        return check(DAY, f'p.text("घर", at=0, until=2, font="{font}").stroke("#000000", 10)')

    found = only(edit("Anton"), "E004")
    suggested = re.search(r'"([^"]+)"', found.fix)
    assert suggested, found.fix
    assert codes(edit(suggested[1])) == []
    assert only(edit("No Such Font"), "E004").fix


def test_e005_unknown_name(check: Check) -> None:
    found = only(check(f'{DAY}.fx("gloww")'), "E005")
    assert found.fix == 'use "glow"'
    assert codes(check(f'{DAY}.fx("glow")')) == []


@pytest.mark.parametrize(
    ("body", "good"),
    [
        ("out[:, :, 0] = random.randrange(256)", "out[:, :, 0] = int(ctx.rng.integers(256))"),
        ("out[:, :, 0] = next(calls) % 256", "out[:, :, 0] = ctx.index % 256"),
    ],
)
def test_e006_unsteady_effect(check: Check, body: str, good: str, request: object) -> None:
    name = f"wobble_{abs(hash(body)) % 10000}"
    head = EFFECTS.format(name=name, body=body)
    found = only(check(f'{DAY}.fx("{name}")', head=head), "E006")
    assert found.layer == "day" and name in found.message and "ctx.rng" in found.fix
    # Built-in effects around it are not blamed, and nor is one that keeps to the rules.
    fixed = EFFECTS.format(name=f"{name}_good", body=good)
    assert codes(check(f'{DAY}.fx("grain").fx("{name}_good")', head=fixed)) == []


def test_e006_unsteady_drawing(check: Check) -> None:
    def edit(number: str) -> list[Finding]:
        head = f"""
def dots(canvas, frame):
    import skia
    x = {number}
    canvas.drawCircle(x * 1080, 900, 200, skia.Paint(Color=skia.ColorRED))
"""
        return check(DAY, "p.draw(dots, at=0, until=2)", head=head)

    found = only(edit("random.random()"), "E006")
    assert "frame.rng" in found.fix and '"dots"' in found.message
    assert codes(edit("float(frame.rng.random())")) == []


def test_e007_invalid_value(check: Check) -> None:
    found = only(check('p.video("day.mp4", at=2, until=1)'), "E007")
    assert "later than 2.000" in found.fix


def test_e008_edit_that_does_not_load(tmp_path: Path) -> None:
    path = tmp_path / "edit.py"
    path.write_text("def edit():\n    return 1 / 0\n")
    found = check_edit(path)
    assert codes(found) == ["E008"] and found[0].location == "edit.py:2"


def test_e010_effect_that_fails(check: Check) -> None:
    head = EFFECTS.format(name="wobble_bad", body="out[5000, 5000] = 0")
    found = only(check(f'{DAY}.fx("wobble_bad")', head=head), "E010")
    assert "IndexError" in found.message


# Warnings.


def test_w101_gap(check: Check) -> None:
    def edit(until: str) -> list[Finding]:
        return check(
            f'p.video("day.mp4", at=0, until={until})', 'p.video("night.mp4", at=1, until=2)'
        )

    found = only(edit("0.967"), "W101")
    assert found.time == pytest.approx(29 / 30) and "1 frame)" in found.message
    assert codes(edit(number(found.fix, "until"))) == []
    late = only(check('p.video("day.mp4", at=0.5, until=2)'), "W101")
    assert "at 0.000" in late.fix


def test_w102_outside_the_safe_area(check: Check) -> None:
    def edit(place: str, more: str = "") -> list[Finding]:
        title = f'p.text("HELLO", at=0, until=2, size=200).stroke("#000000", 10){place}'
        return check(DAY, title, more=more)

    found = only(edit('.place("bottom")'), "W102")
    shift = re.search(r"add (-?\d+) to dy", found.fix)
    assert shift, found.fix
    assert codes(edit(f'.place("bottom", dy={shift[1]})')) == []
    assert codes(edit('.place("bottom")', ", safe_area=(0, 0, 0)")) == []
    wide = only(edit(".fit(width=1070)"), "W102")
    assert codes(edit(f".fit(width={re.search(r'width=(\d+)', wide.fix)[1]})")) == []  # type: ignore[index]
    # Text that only flies through the edge is not out of place.
    assert codes(edit('.animate("slam")')) == []


def test_w103_too_short_to_read(check: Check) -> None:
    def edit(until: str) -> list[Finding]:
        title = f'p.text("NEVER LOOK BACK", at=1, until={until}, size=100)'
        return check(DAY, f'{title}.stroke("#000000", 8)')

    found = only(edit("1.2"), "W103")
    assert codes(edit(number(found.fix, "until"))) == []


def test_w104_low_contrast(check: Check) -> None:
    def edit(more: str = "", color: str = "#101418") -> list[Finding]:
        title = f'p.text("HELLO", at=0, until=2, size=220, color="{color}"){more}'
        return check('p.video("night.mp4", at=0, until=2).grade(exposure=-2)', title)

    found = only(edit(), "W104")
    stroke = re.search(r"\.stroke\(.*?\)", found.fix)
    assert stroke, found.fix
    assert codes(edit(stroke[0])) == []
    assert codes(edit(color="#FFFFFF")) == []
    assert codes(edit('.box("#FFFFFF")')) == []


def test_w105_beside_the_beat(check: Check) -> None:
    def edit(cut: str) -> list[Finding]:
        return check(
            'song = p.audio("click.wav")',
            "beats = song.beats()",
            f'p.video("day.mp4", at=0, until={cut})',
            f'p.video("night.mp4", at={cut}, until=2.75)',
        )

    found = only(edit("1.18"), "W105")  # the beat is at 1.25
    assert "2 frames before beat 2" in found.message and found.layer == "night"
    assert "at=beats()[2]" in found.fix and 'end "day" there too' in found.fix
    assert codes(edit("beats[2]")) == []
    assert codes(edit("1.5")) == []  # between two beats, on purpose


def test_w105_is_not_for_speech(check: Check, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("cai.audio.speech.transcribe", lambda *_: [])
    shots = (
        'p.audio("click.wav")',
        'p.video("day.mp4", at=0, until=1.18, name="day")',
        'p.video("night.mp4", at=1.18, until=2, name="night")',
    )
    assert "W105" in codes(check(*shots))
    assert "W105" not in codes(check('p.transcribe("click.wav")', *shots))


def test_w106_enlarged(check: Check, tmp_path: Path) -> None:
    found = [one for one in check('p.video("small.mp4", at=0, until=2)') if one.code == "W106"]
    assert len(found) == 1 and "96x160" in found[0].message and "12.0 times" in found[0].message
    size = re.search(r"(\d+)x(\d+), or", found[0].fix)
    assert size
    make(tmp_path / "large.mp4", 1, 60, size=(int(size[1]), int(size[2])))
    assert check('p.video("large.mp4", at=0, until=2)') == []


WORDS = [Word(0.2, 0.6, "never"), Word(0.6, 1.1, "look"), Word(1.5, 1.9, "back")]


def test_w107_cut_in_a_word(check: Check, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("cai.audio.speech.transcribe", lambda *_: list(WORDS))

    def edit(*pieces: str) -> list[Finding]:
        return check(DAY, 'p.transcribe("click.wav")', *pieces)

    late = only(edit('p.audio("click.wav", until=0.8)'), "W107")
    assert '"look"' in late.message
    until = number(late.fix, "until")
    assert until == "1.100" and codes(edit(f'p.audio("click.wav", until={until})')) == []
    early = only(edit('p.audio("click.wav", at=0.5, start=0.4, until=1.3)'), "W107")
    start = number(early.fix, "start")
    assert start == "0.200"
    assert codes(edit(f'p.audio("click.wav", at=0.5, start={start}, until=1.5)')) == []
    # Two pieces that follow on, and a file that nobody transcribed, are left alone.
    whole = 'p.audio("click.wav", until=0.8)', 'p.audio("click.wav", at=0.8, start=0.8)'
    assert codes(edit(*whole)) == []
    assert codes(check(DAY, 'p.audio("click.wav", until=0.8)')) == []


def portrait(size: tuple[int, int] = (540, 960)) -> np.ndarray:
    """A face drawn well enough for the detector, so that no photograph is needed."""
    image = np.full((size[1], size[0], 3), (150, 140, 130), np.uint8)
    x, y, r = size[0] / 2, size[1] * 0.375, size[0] / 5.4

    def oval(dx: float, dy: float, wide: float, tall: float, color: tuple[int, ...]) -> None:
        middle = int(x + dx * r), int(y + dy * r)
        radii = max(1, int(wide * r)), max(1, int(tall * r))
        cv2.ellipse(image, middle, radii, 0, 0, 360, color, -1, cv2.LINE_AA)

    oval(0, -0.25, 1.02, 1.2, (30, 40, 60))
    oval(0, 1.3, 0.4, 0.5, (120, 150, 200))
    oval(0, 0, 0.85, 1.12, (140, 175, 225))
    for side in (-1, 1):
        oval(side * 0.36, -0.38, 0.2, 0.05, (30, 45, 70))
        oval(side * 0.36, -0.15, 0.17, 0.09, (245, 245, 245))
        oval(side * 0.36, -0.15, 0.08, 0.085, (40, 50, 70))
        oval(side * 0.1, 0.3, 0.05, 0.035, (90, 120, 170))
    oval(0, 0.12, 0.07, 0.22, (120, 155, 210))
    oval(0, 0.6, 0.32, 0.09, (80, 80, 190))
    oval(0, 0.6, 0.26, 0.02, (40, 40, 110))
    return np.asarray(cv2.GaussianBlur(image, (0, 0), r / 45), np.uint8)


def test_faces_are_found() -> None:
    boxes = faces(face_finder((540, 960)), portrait())
    assert len(boxes) == 1
    left, top, right, bottom = boxes[0]
    assert left < 270 < right and top < 360 < bottom
    assert faces(face_finder((540, 960)), np.full((960, 540, 3), 90, np.uint8)) == []


def test_w109_text_on_a_face(check: Check, tmp_path: Path) -> None:
    encode(tmp_path / "me.mp4", [portrait()] * 45)

    def edit(dy: str, more: str = "") -> list[Finding]:
        title = f'p.text("LOOK", at=0, until=1.5, size=200){more}.stroke("#000000", 10)'
        return check('p.video("me.mp4", at=0, until=1.5)', f'{title}.place("center", dy={dy})')

    found = only(edit("-240"), "W109")
    shift = re.search(r"add (-?\d+) to dy", found.fix)
    assert shift, found.fix
    assert codes(edit(str(-240 + int(shift[1])))) == []


def test_w109_is_said_once_for_captions(check: Check, tmp_path: Path) -> None:
    encode(tmp_path / "me.mp4", [portrait()] * 45)
    found = check(
        'p.video("me.mp4", at=0, until=1.5)',
        'words = [(0, 0.5, "one."), (0.5, 1, "two."), (1, 1.5, "three.")]',
        "for line in p.captions(words, until=1.5):",
        '    line.place("center", dy=-240)',
    )
    assert "2 more captions the same" in only(found, "W109").message


def test_w108_flashes(check: Check) -> None:
    def edit(fx: str) -> list[Finding]:
        return check(f'p.video("day.mp4", at=0, until=2){fx}')

    found = only(edit('.fx("strobe", rate=10)'), "W108")
    assert '"strobe"' in found.fix and found.location == "edit.py:6"
    assert codes(edit('.fx("strobe", rate=2)')) == []
    assert codes(edit("")) == []


def test_counting_flashes() -> None:
    def square(per_second: float, seconds: float, high: int = 255, part: float = 1) -> np.ndarray:
        frames = np.zeros((round(seconds * 30), 32, 18, 3), np.uint8)
        for i in range(len(frames)):
            if i * per_second / 30 % 1 >= 0.5:
                frames[i, : round(32 * part)] = high
        return frames

    assert find(square(3, 3), 30) == []
    assert [one.flashes for one in find(square(5, 3), 30)] == [5]
    assert find(square(5, 3, high=60), 30) == []  # too faint
    assert find(square(5, 3, part=0.2), 30) == []  # too small
    red = square(5, 3) * np.array([0, 0, 1], np.uint8)
    assert find(red, 30)
    assert find(np.full((90, 32, 18, 3), 200, np.uint8), 30) == []


def test_miniature_is_the_same_film(media: Path, tmp_path: Path) -> None:
    """The quick way of drawing every frame shows what the real one does."""
    path = tmp_path / "edit.py"
    path.write_text(
        f"{HEAD}\ndef edit():\n    p = Project(size=(432, 768), seed=2)\n"
        f'    a = p.video("{media}/day.mp4", at=0, until=1).punch().shake()\n'
        f'    a.fx("trails")\n'
        f'    p.video("{media}/night.mp4", at=1, until=2, start=0.5).rotate(9).look("neon")\n'
        f'    p.cut(1, "whip")\n    p.text("HI", at=0.5, until=2, size=300)\n    return p\n'
    )
    plan = compile_project(load(path), tmp_path)
    small = miniature(plan).astype(int)
    assert len(small) == plan.frames == 60
    with FrameRenderer(plan) as renderer:
        for i in (0, 7, 15, 28, 30, 33, 59):
            assert np.abs(small[i] - cells(renderer.frame(i))).mean() < 6, i
    assert np.array_equal(miniature(plan), small)  # and from the cache


# Finished videos.


def encode(path: Path, images: list[np.ndarray], times: list[int] | None = None) -> Path:
    with av.open(str(path), "w") as container:
        height, width = images[0].shape[:2]
        stream = video_stream(container, "libx264", Fraction(30), (width, height), "yuv420p")
        for i, image in enumerate(images):
            frame = VideoFrame.from_ndarray(image, format="bgr24")
            frame.pts = times[i] if times else i
            frame.time_base = Fraction(1, 30)
            container.mux(stream.encode(frame))
        container.mux(stream.encode(None))
    return path


def noise(count: int) -> list[np.ndarray]:
    scene = cv2.resize(np.random.default_rng(1).integers(60, 200, (12, 9, 3), np.uint8), (144, 400))
    return [scene[i * 2 : i * 2 + 192].copy() for i in range(count)]


def test_a_rendered_video_is_clean(media: Path, tmp_path: Path) -> None:
    path = tmp_path / "edit.py"
    path.write_text(
        f"{HEAD}\ndef edit():\n    p = Project(size=(216, 384))\n"
        f'    p.audio("{media}/click.wav", until=2)\n'
        f'    p.video("{media}/day.mp4", at=0, until=2)\n    return p\n'
    )
    out = tmp_path / "out.mp4"
    render(compile_project(load(path), tmp_path), out)
    found, facts = check_video(out)
    assert codes([one for one in found if one.code != "W113"]) == []  # clicks are not loud
    assert facts["frames"] == 60 and facts["fps"] == 30 and facts["size"] == (216, 384)
    assert facts["audio_duration"] == pytest.approx(2, abs=0.03)


def test_faults_in_a_finished_video(tmp_path: Path) -> None:
    images = noise(90)
    for i in range(20, 24):
        images[i][:] = 0
    for i in range(50, 70):
        images[i][:] = images[50]
    found, _ = check_video(encode(tmp_path / "a.mp4", images))
    by_code = {one.code: one for one in found}
    assert set(by_code) == {"W110", "W111", "W115"}
    assert by_code["W110"].time == pytest.approx(20 / 30)
    assert by_code["W111"].time == pytest.approx(50 / 30, abs=0.04)

    images = noise(90)
    for i in range(30, 60):
        images[i][:] = 255 if i // 3 % 2 else 5
    found, _ = check_video(encode(tmp_path / "b.mp4", images))
    assert "W108" in [one.code for one in found]

    late = [i + (i >= 40) * 2 for i in range(90)]
    found, _ = check_video(encode(tmp_path / "c.mp4", noise(90), late))
    assert "E012" in [one.code for one in found]

    whole = encode(tmp_path / "d.mp4", noise(90)).read_bytes()
    (tmp_path / "e.mp4").write_bytes(whole[: len(whole) // 2])
    found, _ = check_video(tmp_path / "e.mp4")
    assert found[0].code in ("E001", "E011")


def test_sound_of_a_finished_video(media: Path, tmp_path: Path) -> None:
    loud = np.sign(np.sin(np.arange(RATE * 3) / RATE * 2 * np.pi * 440)).astype(np.float32)
    write(tmp_path / "loud.wav", loud[None])
    out = tmp_path / "out.mkv"
    with (
        av.open(str(media / "day.mp4")) as picture,
        av.open(str(tmp_path / "loud.wav")) as sound,
        av.open(str(out), "w") as container,
    ):
        streams = [
            container.add_stream_from_template(picture.streams.video[0]),
            container.add_stream_from_template(sound.streams.audio[0]),
        ]
        for source, stream in zip((picture, sound), streams, strict=True):
            for packet in source.demux():
                if (
                    packet.dts is not None
                    and packet.pts is not None
                    and float(packet.pts * packet.time_base) < 2
                ):
                    packet.stream = stream
                    container.mux(packet)
    found, facts = check_video(out)
    assert {"W113", "W114"} <= {one.code for one in found}
    assert 0 < facts["true_peak"] < 6
    assert facts["loudness"] > -6


def test_command(media: Path, tmp_path: Path) -> None:
    path = tmp_path / "edit.py"

    def run(line: str) -> tuple[int, dict[str, object]]:
        path.write_text(f"{HEAD}\ndef edit():\n    p = Project()\n    {line}\n    return p\n")
        command = [sys.executable, "-c", "from cai.cli import main; main()", "check", str(path)]
        done = subprocess.run([*command, "--json"], capture_output=True, text=True, check=False)
        return done.returncode, json.loads(done.stdout)

    code, result = run(f'p.video("{media}/day.mp4", at=0.5, until=2)')
    assert code == 0 and result["warnings"] == 2 and result["errors"] == 0
    code, result = run('p.video("nothing.mp4", at=0, until=2)')
    assert code == 1 and result["errors"] == 1
