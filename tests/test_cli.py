"""The command line contract: exit codes, one JSON object, readable sheets."""

import json
import subprocess
import sys
from pathlib import Path

import cv2
import pytest

from tests.clips import make, read


def cai(*args: str | Path) -> subprocess.CompletedProcess[str]:
    command = [sys.executable, "-c", "from cai.cli import main; main()", *map(str, args)]
    return subprocess.run(command, capture_output=True, text=True, check=False)


def shape(path: str) -> tuple[int, ...]:
    image = cv2.imread(path)
    assert image is not None
    return image.shape


@pytest.fixture
def edit(tmp_path: Path) -> Path:
    make(tmp_path / "a.mp4", 1)
    make(tmp_path / "b.mp4", 2)
    path = tmp_path / "edit.py"
    path.write_text(
        "from cai import Project\n\n\ndef edit():\n    p = Project(size=(96, 160))\n"
        '    p.video("a.mp4", at=0, until=1)\n    p.video("b.mp4", at=1, until=2)\n    return p\n'
    )
    return path


def test_render(edit: Path) -> None:
    done = cai("render", edit, "--json")
    assert done.returncode == 0, done.stderr
    result = json.loads(done.stdout)
    assert result["frames"] == 60
    assert read(Path(result["output"]))[29:31] == [(1, 29), (2, 0)]
    draft = json.loads(cai("render", edit, "--draft", "--json").stdout)
    assert draft["size"] == [48, 80]


def test_look(edit: Path) -> None:
    cuts = json.loads(cai("look", edit, "--cuts", "--json").stdout)
    assert cuts["frames"] == [29, 30]
    still = json.loads(cai("look", edit, "--at", "1.0", "--json").stdout)
    assert shape(still["images"][0]) == (160, 96, 3)
    strip = json.loads(cai("look", edit, "--strip", "0.5", "2.0", "--json").stdout)
    assert strip["frames"] == list(range(15, 60))
    assert len(strip["images"]) == 2
    for image in strip["images"]:
        assert max(shape(image)) <= 1600


def test_exit_codes(edit: Path) -> None:
    assert cai("render").returncode == 2
    wrong = cai("look", edit, "--at", "9", "--json")
    assert wrong.returncode == 1
    assert json.loads(wrong.stdout)["error"]["code"] == "E007"


def test_import_stays_light() -> None:
    code = (
        "import sys, cai, cai.cli, cai.project, cai.compile;"
        "print([m for m in ('av', 'cv2', 'skia', 'numpy') if m in sys.modules])"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert done.stdout.strip() == "[]"


def test_explain_and_cache(edit: Path, own_cache: Path) -> None:
    before = json.loads(cai("explain", edit, "--json").stdout)
    assert [segment["cached"] for segment in before["segments"]] == [False, False]
    assert before["segments"][1]["layers"] == ["b"]
    cai("render", edit)
    assert json.loads(cai("explain", edit, "--json").stdout)["cost"] == 0
    keep = own_cache / "not-ours.txt"
    keep.write_text("x")
    assert json.loads(cai("cache", "--json").stdout)["entries"] == 4
    assert json.loads(cai("cache", "--clear", "--json").stdout)["entries"] == 0
    assert keep.exists()
