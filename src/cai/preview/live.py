"""What the preview window shows, as files: the jobs, their frames, and whether to stop.

Commands write here only while a window is open. A stop is obeyed whether one is open or not.
"""

import json
import os
import shutil
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np

from cai.errors import CaiError
from cai.files import complete

KEPT = 8  # jobs
BEAT = 5  # seconds between signs of life from the window
WIDE = 800  # pixels, of a frame in the window
PER_SECOND = 3  # frames shown for each second of film
MOST = 300  # frames shown for one job
_JOB, _STEP = "CAI_PREVIEW_JOB", "CAI_PREVIEW_STEP"  # how worker processes learn of the job


def root() -> Path:
    from cai.engine import cache

    return cache.root() / "preview"


def window() -> dict[str, Any] | None:
    """The address of the open window, if there is one."""
    path = root() / "window.json"
    try:
        if time.time() - path.stat().st_mtime > 3 * BEAT:
            return None
    except OSError:
        return None
    return read(path)


def read(path: Path) -> dict[str, Any] | None:
    try:
        return dict(json.loads(path.read_text()))
    except (OSError, ValueError):
        return None


def write(path: Path, value: dict[str, Any]) -> None:
    with complete(path) as partial:
        partial.write_text(json.dumps(value))


# Stopping.


def stop(note: str = "") -> None:
    write(root() / "stop.json", {"note": note.strip()[:2000], "at": time.time()})


def resume() -> None:
    (root() / "stop.json").unlink(missing_ok=True)


def stopped() -> dict[str, Any] | None:
    path = root() / "stop.json"
    return (read(path) or {"note": ""}) if path.exists() else None


def halt() -> None:
    """Raise if the user has pressed Stop. Runs before every frame."""
    said = stopped()
    if said is None:
        return
    note = f' They wrote: "{said["note"]}"' if said.get("note") else ""
    raise CaiError(
        "E014",
        f"The user pressed Stop in the preview window.{note}",
        fix="do no more work, and ask the user what to change; cai runs again once they press "
        "Carry on, or tell you to run cai preview --resume",
    )


# Jobs.


@contextmanager
def job(what: str, file: Path) -> Iterator[None]:
    """Everything a command does, for the window. Does nothing when none is open."""
    halt()
    if window() is None:
        yield
        return
    folder = root() / "jobs" / f"{time.time_ns()}"
    (folder / "frames").mkdir(parents=True)
    for old in sorted((root() / "jobs").iterdir())[:-KEPT]:
        shutil.rmtree(old, ignore_errors=True)
    state = {"what": what, "file": str(file.resolve()), "began": time.time(), "state": "running"}
    write(folder / "job.json", state)
    os.environ[_JOB] = str(folder)
    ended = {"state": "done"}
    try:
        yield
    except CaiError as error:
        ended = {"state": "stopped" if error.code == "E014" else "failed", "error": str(error)}
        raise
    except BaseException as error:
        ended = {"state": "failed", "error": repr(error)}
        raise
    finally:
        note(**ended, ended=time.time())
        os.environ.pop(_JOB, None)
        os.environ.pop(_STEP, None)


def note(**values: Any) -> None:
    """Add to what is known about the job."""
    folder = os.environ.get(_JOB)
    if folder:
        path = Path(folder) / "job.json"
        write(path, {**(read(path) or {}), **values})


def begin(first: int, end: int, fps: float) -> None:
    """A render of some frames starts."""
    step = max(1, round(fps / PER_SECOND), -(-(end - first) // MOST))
    os.environ[_STEP] = str(step)
    note(first=first, end=end, fps=fps, step=step)


def show(index: int, image: np.ndarray, always: bool = False) -> None:
    """Put a finished frame in the window, or every few of a render."""
    folder = os.environ.get(_JOB)
    if not folder or not (always or index % int(os.environ.get(_STEP, "1")) == 0):
        return
    import cv2

    height, width = image.shape[:2]
    small = image[:, :, :3]
    if width > WIDE:
        size = WIDE, max(1, round(height * WIDE / width))
        small = cv2.resize(small, size, interpolation=cv2.INTER_AREA)
    data = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 82])[1]
    with complete(Path(folder) / "frames" / f"{index}.jpg") as partial:
        partial.write_bytes(data.tobytes())


def ready(path: Path, first: int) -> None:
    """A part that was rendered before. Its first frame stands for it."""
    if not os.environ.get(_JOB):
        return
    import av

    with av.open(str(path)) as film:
        for frame in film.decode(video=0):
            show(first, frame.to_ndarray(format="bgr24"), always=True)
            break
