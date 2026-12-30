"""Step 5: text is shaped correctly, moves without coming apart, and is drawn once."""

import tracemalloc
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from cai import CaiError, Project, ease
from cai.compile import compile_project
from cai.engine.composite import _bounds
from cai.engine.schedule import render
from cai.engine.worker import FrameRenderer
from cai.plan import Plan, Sprite, TextLayer
from cai.text import split
from cai.text.animate import LOOKS, REST
from cai.text.build import _Builder
from cai.text.clip import TextClip
from cai.text.fonts import BUNDLED, measure, resolve
from cai.text.names import ANIMATIONS
from cai.text.raster import raster
from tests.clips import flat, make

SIZE = (480, 200)
HINDI = "हिन्दी क्षत्रिय श्री"
ROOT = Path()


def project(size: tuple[int, int] = SIZE, **options: int) -> Project:
    return Project(size=size, **options)  # type: ignore[arg-type]


def title(
    text: str = "WAIT FOR IT", until: float = 2, **options: object
) -> tuple[Project, TextClip]:
    p = project()
    settings = {"font": "Anton", "size": 70, **options}
    return p, p.text(text, at=0, until=until, **settings)  # type: ignore[arg-type]


def layer_of(plan: Plan) -> TextLayer:
    layer = plan.layers[-1]
    assert isinstance(layer, TextLayer)
    return layer


def frame(p: Project, index: int, root: Path = ROOT) -> np.ndarray:
    with FrameRenderer(compile_project(p, root)) as renderer:
        return renderer.frame(index)[:, :, :3].copy()


def ink(image: np.ndarray) -> tuple[int, int, int, int]:
    """Left, top, right and bottom of what is not black."""
    rows, columns = np.nonzero(image.max(axis=2) > 40)
    return int(columns.min()), int(rows.min()), int(columns.max()) + 1, int(rows.max()) + 1


# Scripts.


def test_letters_are_what_a_reader_sees() -> None:
    assert split.clusters("हिन्दी") == ["हि", "न्दी"]
    assert split.clusters("क्षत्रिय") == ["क्ष", "त्रि", "य"]
    assert split.clusters("श्री") == ["श्री"]
    assert split.clusters("e\u0301a") == ["e\u0301", "a"]
    assert split.clusters("WAIT") == list("WAIT")
    assert split.joined("مرحبا") and not split.joined("हिन्दी")
    assert split.visual_order("مرحبا بالعالم 2026 ok") == [3, 2, 1, 0]
    assert split.visual_order("say مرحبا بالعالم now") == [0, 2, 1, 3]


@pytest.mark.parametrize("family", ["Baloo 2", "Anek Devanagari"])
def test_devanagari_is_shaped(family: str) -> None:
    font = resolve(family, 100, None, None, ROOT)

    def drawn(text: str) -> np.ndarray:
        made = raster(Sprite(font, text, 100, 0, (255, 255, 255, 255), "fill"), 1)
        assert made
        return made.image[:, :, 3]

    # Conjuncts are one shape, narrower than their letters side by side.
    assert measure("क्ष", font, 100) < 0.8 * (measure("क", font, 100) + measure("ष", font, 100))
    assert measure("श्री", font, 100) < 0.8 * sum(measure(c, font, 100) for c in ("श", "री"))
    # The short i is typed after its letter and drawn before it: क ends the word either way.
    plain, vowel = drawn("क"), drawn("कि")
    foot = plain.shape[0] // 2  # below the headline, where the vowel sign's arc cannot reach
    tail = vowel[-foot:, -plain.shape[1] :]
    head = vowel[-foot:, : plain.shape[1]]
    apart = [np.abs(part.astype(int) - plain[-foot:]).mean() for part in (tail, head)]
    assert apart[0] < 20 and apart[1] > 3 * apart[0]
    # Words come apart into clusters whose widths add up to the word.
    for word in ("हिन्दी", "क्षत्रिय", "ज्ञान"):
        parts = sum(measure(cluster, font, 100) for cluster in split.clusters(word))
        assert parts == pytest.approx(measure(word, font, 100), abs=0.1)


@pytest.mark.parametrize("by", ["block", "word", "char"])
@pytest.mark.parametrize(
    ("text", "font"),
    [
        ("WAVE To AV", "Anton"),
        ("Two lines\nof Type", "Playfair Display"),
        (HINDI, "Baloo 2"),
        (HINDI, "Anek Devanagari"),
        ("مرحبا بالعالم 2026 ok", "DejaVu Sans"),
        ("say مرحبا بالعالم now", "DejaVu Sans"),
        ("שלום עולם", "DejaVu Sans"),
    ],
)
def test_pieces_land_exactly_where_the_whole_line_is(text: str, font: str, by: str) -> None:
    """Otherwise the text would jump when its animation ends."""
    p = project()
    try:
        clip = p.text(text, at=0, until=1, font=font, size=44)
        plan = compile_project(p, ROOT)
    except CaiError as error:
        if error.code == "E004" and font not in BUNDLED:
            pytest.skip(f"{font} is not installed")
        raise
    builder = _Builder(clip, (0, 30), Fraction(30), 0, ROOT)
    count = builder._units(0, by)[-1].order + 1
    stamps = builder._stamps(0, by, [REST] * count, 0)
    layer = replace(layer_of(plan), sprites=tuple(builder.sprites), stamps=(stamps,) * 30)
    with FrameRenderer(plan) as whole, FrameRenderer(replace(plan, layers=(layer,))) as apart:
        one, other = whole.frame(0).astype(int), apart.frame(0).astype(int)
    drawn = max(1, (one > 128).sum())
    assert np.abs(one - other).sum() / 255 / drawn < 0.05


# Layout.


def test_text_is_centred_on_its_capitals() -> None:
    left, top, right, bottom = ink(frame(title("HOH")[0], 5))
    assert abs((left + right) / 2 - 240) <= 1
    assert abs((top + bottom) / 2 - 100) <= 1.5


def test_placing_wrapping_and_aligning() -> None:
    p, clip = title("one two three four", size=40)
    clip.wrap(width=170, align="left", leading=1.0).place("top_left", dx=10, dy=12)
    left, top, right, bottom = ink(frame(p, 0))
    assert 9 <= left <= 13 and 5 <= top <= 14
    assert right <= 10 + 170
    assert bottom > 12 + 40 * 1.5  # more than one line


def test_fit_uses_the_largest_size() -> None:
    for lines in (1, 2, 3):
        p, clip = title("the quick brown fox jumps")
        clip.fit(width=400, max_lines=lines)
        builder = _Builder(clip, (0, 30), Fraction(30), 0, ROOT)
        block = builder.blocks[0]
        assert len(block.lines) == lines
        assert 395 <= block.width <= 400
        assert abs(np.ptp(ink(frame(p, 0))[::2]) - 400) < 12


@pytest.mark.parametrize("font", ["Anton", "Inter", "JetBrains Mono", "Baloo 2"])
def test_fit_works_for_any_single_word(font: str) -> None:
    for word in ("WHAT", "GOES", "UP", "COMES", "I", "extraordinary"):
        for width in (333, 860, 900):
            p, clip = title(word, font=font)
            clip.fit(width=width)
            block = _Builder(clip, (0, 30), Fraction(30), 0, ROOT).blocks[0]
            assert len(block.lines) == 1
            assert width - 4 <= block.width <= width + 2


def test_tracking_is_even_and_adds_nothing_at_the_ends() -> None:
    widths = []
    for amount in (0, 0.2):
        p, clip = title("HHHH", size=60)
        clip.tracking(amount)
        left, _, right, _ = ink(frame(p, 0))
        assert abs((left + right) / 2 - 240) <= 1
        widths.append(right - left)
    assert widths[1] - widths[0] == pytest.approx(3 * 0.2 * 60, abs=2)


def test_box_covers_every_letter() -> None:
    p, clip = title("gypsy Ä", font="Playfair Display", color="#FF0000")
    clip.box("#00FF00", pad=(20, 10))
    image = frame(p, 0)
    green = image[:, :, 1] > 200
    rows, columns = np.nonzero(green)
    red = (image[:, :, 2] > 128) & ~green
    inside_rows, inside_columns = np.nonzero(red)
    assert rows.min() <= inside_rows.min() - 8 and rows.max() >= inside_rows.max() + 8
    assert columns.min() <= inside_columns.min() - 16


def test_variable_fonts_move_along_their_axes() -> None:
    p, clip = title("HEAVY", font="Archivo", weight=[(0, 100), (1, 900)], width=[(0, 62), (1, 125)])
    plan = compile_project(p, ROOT)
    with FrameRenderer(plan) as renderer:
        amounts = [int((renderer.frame(i)[:, :, 0] > 128).sum()) for i in (0, 10, 20, 30)]
    assert amounts == sorted(amounts) and amounts[-1] > 2 * amounts[0]


# Drawing.


def test_text_at_rest_is_as_sharp_as_skia_draws_it() -> None:
    p, _ = title("SHARP")
    plan = compile_project(p, ROOT)
    layer = layer_of(plan)
    drawn = raster(layer.sprites[0], 1)
    assert drawn
    image = frame(p, 3)
    left, top, right, bottom = _box_of(layer, drawn.image, drawn.x, drawn.y)
    assert (image[top:bottom, left:right] == drawn.image[:, :, :3]).all()


def _box_of(layer: TextLayer, image: np.ndarray, x: int, y: int) -> tuple[int, int, int, int]:
    a, _, c, _, _, f = layer.poses[0].samples[0]
    _, _, across, _, _, down = layer.stamps[0][0].matrix
    left, top = round(a * across + c) + x, round(down + f) + y
    whole = np.array([[1.0, 0, left], [0, 1.0, top]])
    assert _bounds(image, [whole], 9999, 9999)
    return left, top, left + image.shape[1], top + image.shape[0]


def test_strokes_stay_behind_neighbouring_letters() -> None:
    p, clip = title("MMMM", size=80, color="#FFFFFF")
    before = (frame(p, 0) > 250).all(axis=2)
    clip.stroke("#FF0000", 12)
    after = frame(p, 0)
    assert (after[before] > 250).all()
    left, _, right, _ = ink(after)
    columns = np.nonzero(before)[1]
    assert left == pytest.approx(columns.min() - 12, abs=2)
    assert right == pytest.approx(columns.max() + 13, abs=2)


def test_shadow_is_soft_and_offset() -> None:
    p = project()
    p.background = "#FFFFFF"
    p.text("I", at=0, until=1, font="Anton", size=90, color="#FFFFFF").shadow(30, 0, 6, "#000000")
    dark = 255 - frame(p, 0).astype(int)[:, :, 0]
    columns = np.nonzero(dark > 128)[1]
    assert abs(columns.mean() - 270) < 2
    assert 20 < np.count_nonzero((dark > 10) & (dark < 245))


def test_opacity_and_camera_moves_apply_to_text() -> None:
    p, clip = title("MOVE", size=50)
    clip.opacity(0.5).move(x=[(0, 0), (1, 90)]).scale([(0, 1), (1, 2)], ease=ease.linear)
    start, later = frame(p, 0), frame(p, 30)
    assert start.max() == pytest.approx(128, abs=2)
    a, b = ink(start), ink(later)
    assert (b[2] - b[0]) == pytest.approx(2 * (a[2] - a[0]), abs=4)
    assert (b[0] + b[2]) / 2 - (a[0] + a[2]) / 2 == pytest.approx(90, abs=2)
    p, clip = title("MOVE", size=50)
    clip.whip("left")
    assert max(len(pose.samples) for pose in layer_of(compile_project(p, ROOT)).poses) > 4


# Animations.


def test_every_animation_is_known() -> None:
    assert LOOKS.keys() == ANIMATIONS.keys()


@pytest.mark.parametrize("name", ANIMATIONS)
@pytest.mark.parametrize("by", ["block", "word", "char"])
def test_animations(name: str, by: str) -> None:
    p, clip = title(until=2)
    still = frame(p, 30)
    clip.animate(name, by=by).stroke("#0000FF", 4).shadow()
    clip.exit(name, by=by)
    plan = compile_project(p, ROOT)
    order = list(range(plan.frames))
    with FrameRenderer(plan) as renderer:
        forwards = [renderer.frame(i).copy() for i in order]
    with FrameRenderer(plan) as renderer:
        backwards = [renderer.frame(i).copy() for i in reversed(order)][::-1]
    assert all((a == b).all() for a, b in zip(forwards, backwards, strict=True))
    starts = 0 if name != "glitch_in" else 4  # it flickers
    assert any(image[:, :, :3].max() > 0 for image in forwards[: starts + 1])
    first = forwards[0][:, :, :3].astype(int)
    assert np.abs(first - forwards[30][:, :, :3]).sum() > 0 or name == "type"
    if name != "wave":
        white = (still > 250).all(axis=2)
        assert (forwards[30][:, :, :3][white] > 245).all()  # settled in place
    assert name == "type" or (forwards[-1] != forwards[30]).any()  # on its way out


def test_an_exit_carries_on_in_the_same_direction() -> None:
    p, clip = title("X", size=40)
    clip.animate("drop").exit("drop")
    plan = compile_project(p, ROOT)
    with FrameRenderer(plan) as renderer:
        tops = [ink(renderer.frame(i)[:, :, :3])[1] for i in (3, 30, 50)]
    assert tops[0] < tops[1] < tops[2]


def test_text_starts_and_ends_on_exact_frames() -> None:
    p = project()
    p.text("A", at=0, until=0.5, font="Anton", name="a")
    p.text("B", at=0.5, until=1.0, font="Anton", name="b").animate("rise")
    plan = compile_project(p, ROOT)
    assert plan.frames == 30
    assert [[layer.name for layer in plan.visible(i)] for i in (0, 14, 15, 29)] == [
        ["a"],
        ["a"],
        ["b"],
        ["b"],
    ]
    assert plan.cuts() == []  # titles are not cuts


# The engine.


def test_changing_a_title_renders_only_where_it_shows(tmp_path: Path) -> None:
    make(tmp_path / "a.mp4", 1, 400, size=(96, 160))

    def build(word: str, size: int = 30) -> Plan:
        p = project((96, 160))
        for i in range(4):
            p.video("a.mp4", at=i * 2, until=i * 2 + 2, start=i)
        p.text(word, at=2.5, until=3.5, font="Anton", size=size, name="t").animate("pop")
        return compile_project(p, tmp_path)

    out = tmp_path / "out.mp4"
    assert render(build("ONE"), out, workers=1).rendered == 4
    assert render(build("ONE"), out, workers=1).rendered == 0
    assert render(build("TWO"), out, workers=1).rendered == 1
    assert render(build("TWO", 31), out, workers=1).rendered == 1


def test_workers_agree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    files = []
    for workers in (1, 3):
        monkeypatch.setenv("CAI_CACHE", str(tmp_path / f"cache-{workers}"))
        p = project((96, 160))
        p.text("one two", at=0, until=6, font="Anton", size=30).animate("scramble").exit(
            "glitch_in"
        )
        p.text(HINDI, at=1, until=5, font="Baloo 2", size=14).place("bottom", dy=-20).shake()
        out = tmp_path / f"{workers}.mp4"
        render(compile_project(p, tmp_path), out, workers=workers)
        files.append(out.read_bytes())
    assert files[0] == files[1]


def test_drawing_text_does_not_allocate(tmp_path: Path) -> None:
    flat(tmp_path / "a.mkv", (90, 20, 20), "bgr0", 200)
    p = project((1080, 1920))
    clip = p.text("MOVING TITLE", at=0, until=6, font="Anton", size=200)
    clip.stroke().shadow().move(x=[(0, -90), (6, 90)]).rotate([(0, -4), (6, 4)])
    with FrameRenderer(compile_project(p, tmp_path)) as renderer:
        for i in range(20):
            renderer.frame(i)
        tracemalloc.start()
        for i in range(20, 120):
            renderer.frame(i)
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
    assert peak < 1024 * 1024


# Fonts.


def test_bundled_fonts_are_complete() -> None:
    folder = Path(resolve("Anton", 10, None, None, ROOT).path).parent
    assert len(BUNDLED) == 12
    for family, file in BUNDLED.items():
        font = resolve(family.upper().replace(" ", ""), 50, None, None, ROOT)
        assert font.family == family
        assert "Open Font License" in (folder / file.replace(".ttf", "-OFL.txt")).read_text()
    hindi = [f for f in BUNDLED if _can_write(f, "हिन्दी")]
    assert sorted(hindi) == ["Anek Devanagari", "Baloo 2"]


def _can_write(family: str, text: str) -> bool:
    p = project()
    p.text(text, at=0, until=1, font=family)
    try:
        compile_project(p, ROOT)
    except CaiError as error:
        assert error.code == "E004"
        return False
    return True


def test_a_font_file_beside_the_edit(tmp_path: Path) -> None:
    source = resolve("Bebas Neue", 10, None, None, ROOT).path
    (tmp_path / "mine.ttf").write_bytes(Path(source).read_bytes())
    p, _ = title(font="mine.ttf")
    assert frame(p, 0, tmp_path).max() == 255


@pytest.mark.parametrize(
    ("text", "options", "code", "message", "fix"),
    [
        ("A", {"font": "Antn"}, "E004", 'no font named "Antn"', '"Anton"'),
        ("A", {"font": "none.ttf"}, "E004", "no font file", "check the path"),
        ("रुको", {"font": "Anton"}, "E004", "no glyph", '"Anek Devanagari" or "Baloo 2"'),
        ("A", {"font": "Anton", "weight": 800}, "E007", "only one weight", "leave weight out"),
        ("A", {"font": "Inter", "weight": 950}, "E007", "no weight of 950", "100 to 900"),
    ],
)
def test_font_mistakes(
    text: str, options: dict[str, object], code: str, message: str, fix: str
) -> None:
    p, _ = title(text, 2, **options)
    with pytest.raises(CaiError) as caught:
        compile_project(p, ROOT)
    assert caught.value.code == code
    assert message in caught.value.message and fix in caught.value.fix
    assert caught.value.location and caught.value.location.startswith("test_text.py")


def test_other_mistakes() -> None:
    def fail(change: object, text: str = "WAIT FOR IT", **options: str) -> CaiError:
        assert callable(change)
        with pytest.raises(CaiError) as caught:
            p, clip = title(text, 2, **options)
            change(clip)
            compile_project(p, ROOT)
        assert caught.value.location and caught.value.location.startswith("test_text.py")
        return caught.value

    assert fail(lambda t: t.animate("slma")).fix == 'use "slam"'
    assert fail(lambda t: t.animate("slam", by="words")).fix == 'use "word"'
    assert fail(lambda t: None, color="red").fix == 'use "#RRGGBB" or "#RRGGBBAA"'
    assert "nothing to write" in fail(lambda t: None, text=" ").message
    assert "joined letters" in fail(lambda t: t.tracking(0.1), HINDI, font="Baloo 2").message
    slow = fail(lambda t: t.animate("rise", by="char", stagger=0.5))
    assert "on screen for 2.00s" in slow.message
    wide = fail(lambda t: t.wrap(width=60))
    assert wide.code == "E007" and "WAIT" in wide.message
    size = int(wide.fix.split("size=")[1].split(",")[0])
    p, clip = title(size=size)
    clip.wrap(width=60)
    compile_project(p, ROOT)  # the suggested fix works
