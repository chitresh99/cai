"""The preview window: what it is told, what it serves, and that Stop stops."""

import json
import threading
import urllib.error
import urllib.request
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

from cai.cli import main
from cai.preview import live, server
from tests.clips import make


@pytest.fixture
def edit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("CAI_CACHE", str(tmp_path / "cache"))
    make(tmp_path / "a.mp4", 1)
    path = tmp_path / "edit.py"
    path.write_text(
        "from cai import Project\n\n\ndef edit():\n    p = Project(size=(96, 160))\n"
        '    p.video("a.mp4", at=0, until=2)\n    return p\n'
    )
    return path


@pytest.fixture
def window(edit: Path) -> Iterator[str]:
    made = server.start()
    threading.Thread(target=made.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{made.server_address[1]}"
    made.shutdown()
    made.server_close()


def run(monkeypatch: pytest.MonkeyPatch, *args: str | Path) -> int:
    monkeypatch.setattr("sys.argv", ["cai", *map(str, args)])
    with pytest.raises(SystemExit) as ended:
        main()
    return int(ended.value.code or 0)


def ask(
    address: str, data: bytes | None = None, **headers: str
) -> tuple[int, bytes, dict[str, str]]:
    named = {name.replace("_", "-"): value for name, value in headers.items()}
    try:
        with urllib.request.urlopen(urllib.request.Request(address, data, named)) as answer:
            return answer.status, answer.read(), dict(answer.headers)
    except urllib.error.HTTPError as error:
        return error.code, b"", {}


def test_a_render_is_shown(edit: Path, window: str, monkeypatch: pytest.MonkeyPatch) -> None:
    assert run(monkeypatch, "render", edit, "--workers", "1") == 0
    state = json.loads(ask(f"{window}/state")[1])
    job = state["jobs"][0]
    assert (job["state"], job["what"], job["name"]) == ("done", "render", "edit.py")
    assert job["frames"] == [0, 10, 20, 30, 40, 50]
    code, picture, _ = ask(f"{window}/frame/{job['id']}/20")
    assert code == 200
    assert picture[:2] == b"\xff\xd8"
    assert job["video"]
    whole = (edit.parent / "out" / "edit.mp4").read_bytes()
    assert ask(f"{window}/video/{job['id']}")[1] == whole
    code, part, headers = ask(f"{window}/video/{job['id']}", Range="bytes=10-19")
    assert (code, part) == (206, whole[10:20])
    assert headers["Content-Range"] == f"bytes 10-19/{len(whole)}"

    # Again, from the cache. The first video has been replaced, so only the second is offered.
    assert run(monkeypatch, "render", edit, "--workers", "1") == 0
    newer, older = json.loads(ask(f"{window}/state")[1])["jobs"]
    assert newer["frames"]
    assert (newer["video"], older["video"]) == (True, False)
    assert run(monkeypatch, "look", edit, "--at", "1.0") == 0
    assert json.loads(ask(f"{window}/state")[1])["jobs"][0]["frames"] == [30]


def test_nothing_is_kept_without_a_window(edit: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert run(monkeypatch, "render", edit, "--workers", "1") == 0
    assert not (live.root() / "jobs").exists()


@pytest.mark.parametrize("workers", ["1", "2"])
def test_stop(
    edit: Path,
    window: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    workers: str,
) -> None:
    if workers == "1":  # in the middle of a part
        shown = live.show

        def press(index: int, image: np.ndarray, always: bool = False) -> None:
            shown(index, image, always)
            if index == 20:
                assert ask(f"{window}/stop", b"too dark", X_Cai="preview")[0] == 200

        monkeypatch.setattr(live, "show", press)
    else:  # before it starts
        assert ask(f"{window}/stop", b"too dark", X_Cai="preview")[0] == 200
    assert run(monkeypatch, "render", edit, "--workers", workers) == 1
    said = capsys.readouterr().err
    assert "E014" in said
    assert '"too dark"' in said
    assert not (edit.parent / "out" / "edit.mp4").exists()
    state = json.loads(ask(f"{window}/state")[1])
    assert state["stop"]["note"] == "too dark"
    if workers == "1":
        assert state["jobs"][0]["state"] == "stopped"
    for command in ("look", "check"):  # nothing else runs either
        more = ("--at", "1") if command == "look" else ()
        assert run(monkeypatch, command, edit, *more) == 1

    monkeypatch.undo()
    monkeypatch.setenv("CAI_CACHE", str(edit.parent / "cache"))
    assert ask(f"{window}/resume", b"", X_Cai="preview")[0] == 200
    assert run(monkeypatch, "render", edit, "--workers", workers) == 0


def test_other_pages_are_refused(edit: Path, window: str) -> None:
    assert ask(f"{window}/state", Host="evil.example")[0] == 403
    assert ask(f"{window}/stop", b"x")[0] == 403
    assert live.stopped() is None
    assert ask(f"{window}/frame/../../window.json")[0] == 404
