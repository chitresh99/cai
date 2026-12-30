"""Films made by commands: the same as those made in Python, and safe from mistakes."""

import json
import shlex
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from cai import Pic, Project, ease
from cai.compile import compile_project
from cai.errors import CaiError
from cai_cli import commands, shapes
from cai_cli.build import Built, load
from cai_cli.film import read
from cai_cli.values import Reader, shifted


@pytest.fixture(autouse=True)
def own_cache(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CAI_CACHE", str(tmp_path_factory.mktemp("cache")))


@pytest.fixture
def film(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    commands.new(["mine", "--size", "320,180", "--bpm", "120", "--accent", "FF0000"])
    monkeypatch.chdir(tmp_path / "mine")
    for i in range(4):
        image = np.full((180, 320, 3), 40 + 50 * i, np.uint8)
        cv2.imwrite(f"assets/{i}.png", image)
    return tmp_path / "mine" / "film.json"


def run(line: str) -> commands.Result:
    name, *words = shlex.split(line)
    if name in commands.CHANGES:
        return commands.change(name, words, None)
    return {"undo": commands.back, "show": commands.show}[name](words, None)


def script(tmp: Path, text: str) -> commands.Result:
    path = tmp / "script.txt"
    path.write_text(text)
    return commands.do([str(path)], None)


def test_the_same_as_python(film: Path) -> None:
    script(
        film.parent,
        """
        # a comment
        pic one assets/1.png --focus 0.5,0.3 --tint "@dark @accent"
        add shot one --at 0b --for 2b --push 0.1
          + fx blur --radius 0:0 0.5:8:out_expo --at 1b
          + scale 0:1 0.4:1.2
        add frames assets/0.png "assets/*.png" --times 2b..4b/1b --until 4b
        add text "HI THERE" --at 0 --until 1 --size 40 --color @accent + place bottom --dy -20
        on frames1.0 grade --exposure -1
        add cut 1 whip --duration 0.2
        """,
    )
    from cai.style import Style

    style = Style(accent="#FF0000")
    p = Project(size=(320, 180), style=style)
    pic = Pic("assets/1.png", focus=(0.5, 0.3), tint=f"{style.dark} #FF0000")
    shot = p.shot(pic, 0, 1, push=0.1)
    shot.fx("blur", at=0.5, radius=[(0, 0), (0.5, 8, ease.out_expo)])
    shot.scale([(0, 1), (0.4, 1.2)])
    every = [f"assets/{i}.png" for i in range(4)]
    p.frames("assets/0.png", every, [1, 1.5], 2)[0].grade(exposure=-1)
    p.text("HI THERE", 0, 1, size=40, color="#FF0000", name="text1").place("bottom", dy=-20)
    p.cut(1, "whip", duration=0.2)

    made, wanted = (compile_project(one, film.parent) for one in (load(film), p))
    assert made.frames == wanted.frames
    for index in range(0, made.frames, 5):
        shown = [[layer.look(index) for layer in one.visible(index)] for one in (made, wanted)]
        assert shown[0] == shown[1]
        effects = [
            [fx.at(index) for layer in one.visible(index) for fx in layer.fx if fx.active(index)]
            for one in (made, wanted)
        ]
        assert effects[0] == effects[1]


def test_a_script_makes_the_same_film(film: Path, tmp_path: Path) -> None:
    run("add shot assets/1.png --at 0b --for 2b + fx glow + punch --amount 0.3 --at +0.1")
    run("add frames assets/0.png assets/1.png assets/2.png --times 2b 3b --until 4b")
    run("on frames1.1 opacity 0.5")
    run('add word "I CAN\'T" --at 0 --until 1')
    text = commands.show(["--script"], None)["summary"]
    first = read(film)
    film.unlink()
    commands.new([str(film.parent)])
    script(tmp_path, text)
    assert read(film).text() == first.text()


def test_mistakes_change_nothing(film: Path) -> None:
    run("add shot assets/1.png --at 0 --until 1")
    before = film.read_text()
    for line, code, said in (
        ("add shoot assets/1.png --at 0 --until 1", "E005", "shoot"),
        ("add shot assets/9.png --at 0 --until 1", "E001", "9.png"),
        ("add shot assets/1.png --at 0", "E007", "--until"),
        ("add shot assets/1.png --at 2 --until 1", "E007", "ends at"),
        ("add shot assets/1.png --at 0 --until 1 --hitt 2", "E005", "hitt"),
        ("add shot assets/1.png --at soon --until 1", "E007", "soon"),
        ("fx shot1 blurr", "E005", "blurr"),
        ("on shot9 punch", "E005", "shot9"),
        ("on shot1 tracking 0.1", "E007", "does not suit"),
        ("set shot1 3 --at 1", "E016", "no change 3"),
        ("remove shot2", "E005", "shot2"),
        ("move shot1", "E016", "where"),
    ):  # fmt: skip
        with pytest.raises(CaiError) as error:
            run(line)
        assert error.value.code == code, line
        assert said in str(error.value), line
        assert film.read_text() == before
    with pytest.raises(CaiError) as error:
        script(film.parent, "add solid 00FF00 --at 0 --until 1\nadd shot nope.png --at 0 --for 1b")
    assert "film.json#shot2" in str(error.value)
    with pytest.raises(CaiError) as error:
        script(film.parent, "add solid 00FF00 --at 0 --until 1\nad shot")
    assert error.value.location == "line 2"
    assert film.read_text() == before


def test_set_move_remove_undo(film: Path) -> None:
    run("add shot assets/1.png --at 2b --for 1b + punch --at 2b + fx blur --at +0.1 --radius 3")
    run("add slices assets/1.png assets/2.png --times 3b..5b/0.5b --until 5b --id cuts")
    run("move shot1 cuts --by 1b")
    film_ = read(film)
    assert film_.items[0].args["at"] == ["3b"]
    assert [step.args.get("at") for step in film_.items[0].then] == [["3b"], ["+0.1"]]
    assert film_.items[1].args["times"] == ["4b..6b/0.5b"]
    run("move cuts --to 0b")
    assert read(film).items[1].args == {
        "pics": ["assets/1.png", "assets/2.png"],
        "times": ["0..2b/0.5b"],
        "until": ["2b"],
    }
    run("move cuts --before shot1")
    assert [one.id for one in read(film).items] == ["cuts", "shot1"]
    run("set shot1 1 --amount 0.4")
    run("set shot1 --push 0.2 --until 5b")  # until takes the place of for
    item = read(film).item("shot1")
    assert item.then[0].args["amount"] == ["0.4"]
    assert "for" not in item.args
    run("remove shot1 2")
    assert [step.do for step in read(film).item("shot1").then] == ["punch"]
    run("set shot1 --unset push")
    run("remove cuts")
    for _ in range(2):
        run("undo")
    assert read(film).item("shot1").args["push"] == ["0.2"]
    assert read(film).item("cuts")


def test_a_layer_seen_through_another(film: Path) -> None:
    script(
        film.parent,
        """
        add solid FFFFFF --at 0 --until 1 --id sheet + mask title
        add text GO --at 0 --until 1 --id title
        """,
    )
    built = Built(read(film))
    assert built.made["sheet"][0].shape[0] is built.made["title"][0]


def test_every_kind_and_change_can_be_shown() -> None:
    assert {"shot", "rush", "text", "music", "cut"} <= set(shapes.kinds())
    assert {"fx", "punch", "mask", "duck", "tracking"} <= set(shapes.steps())
    assert "photo_rush" in commands.help_(["photo_rush"])["summary"]
    for name in ("film", "pic", *shapes.kinds(), *shapes.steps(), "woodcut", "whip"):
        assert name in commands.help_([name])["summary"]


def test_values() -> None:
    reader = Reader(Path(), fps=30, bpm=150, offset=0.5)
    assert reader.seconds("at", "2b", on_timeline=True) == pytest.approx(1.3)
    assert reader.seconds("for", "2b+3f-0.1") == pytest.approx(0.8)
    times = shapes.pick("kind", "slices").options[1]
    assert reader.read("times", times.type, ["0b..2b/1b"]) == [0.5, 0.9]
    with pytest.raises(CaiError, match="no beat"):
        Reader(Path()).seconds("at", "2b")
    assert shifted("6b+3f", "1b") == "7b+3f"
    assert shifted("1b,0.16", "0.5") == "1b+0.5,0.16"
    assert shifted("HELLO, YOU", "1b") == "HELLO, YOU"


def test_the_command(film: Path) -> None:
    def cai(*words: str, text: str = "") -> subprocess.CompletedProcess[str]:
        code = "from cai_cli.main import main; main()"
        command = [sys.executable, "-c", code, *words]
        return subprocess.run(command, input=text, capture_output=True, text=True, check=False)

    done = cai("do", "--json", text="add shot assets/1.png --at 0 --until 1\n")
    assert json.loads(done.stdout)["changed"] == ["shot1"], done.stderr
    looked = cai("look", "--at", "0.5", "--json")
    assert Path(json.loads(looked.stdout)["images"][0]).is_file()
    made = json.loads(cai("render", "--draft", "--json").stdout)
    assert made["frames"] == 30
    assert Path(made["output"]).name == "film-draft.mp4"
    wrong = cai("add", "shot", "--json")
    assert wrong.returncode == 1
    assert json.loads(wrong.stdout)["error"]["code"] == "E007"
    assert "cai do" in cai("guide").stdout
    assert cai("nonsense").returncode == 2
    checked = json.loads(cai("check", "--json").stdout)
    assert "findings" in checked
