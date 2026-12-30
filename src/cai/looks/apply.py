"""Run any chain of looks, tables and grades as a single table lookup."""

from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np

from cai.engine.arena import Arena
from cai.looks.colors import Step, run, separable

_CELLS = 33  # points along red and green. Blue has all 256 values
_STEP = (_CELLS - 1) / 255
_ROWS = 48  # done in strips that fit the processor's cache


def apply_colors(image: np.ndarray, steps: Sequence[Step], out: np.ndarray, arena: Arena) -> None:
    """Change the colours of an image that has no premultiplied transparency."""
    steps = tuple(steps)
    if separable(steps):
        table = arena.keep(("curve", steps), lambda: _curve(steps))
        cv2.LUT(image, table, dst=out)
        return
    table = arena.keep(("cube", steps), lambda: _cube(steps))
    height, width = image.shape[:2]
    planes = [arena.borrow(_ROWS, width) for _ in range(3)]
    across, down = (arena.borrow(_ROWS, width, kind=np.float32) for _ in range(2))
    for top in range(0, height, _ROWS):
        part = image[top : top + _ROWS]
        rows = len(part)
        blue, green, red = (plane[:rows] for plane in planes)
        x, y = across[:rows], down[:rows]
        for channel, plane in enumerate((blue, green, red)):
            cv2.extractChannel(part, channel, plane)
        # The table is 256 squares, one for each blue, stacked in a column. So where a colour
        # sits in it is a linear function, and one resample blends its neighbours.
        cv2.addWeighted(red, _STEP, red, 0, 0, dst=x, dtype=cv2.CV_32F)
        cv2.addWeighted(green, _STEP, blue, _CELLS, 0, dst=y, dtype=cv2.CV_32F)
        cv2.remap(table, x, y, cv2.INTER_LINEAR, dst=out[top : top + rows])
    for array in (*planes, across, down):
        arena.give_back(array)


def _bytes(colors: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(colors * 255), 0, 255).astype(np.uint8)


def _cube(steps: tuple[Step, ...]) -> np.ndarray:
    grid = np.linspace(0, 1, _CELLS, dtype=np.float32)
    colors = np.empty((256, _CELLS, _CELLS, 3), np.float32)
    colors[..., 0] = grid  # red across
    colors[..., 1] = grid[:, None]  # green down
    colors[..., 2] = np.linspace(0, 1, 256, dtype=np.float32)[:, None, None]
    done = _bytes(run(steps, colors)).reshape(256 * _CELLS, _CELLS, 3)
    table = np.full((256 * _CELLS, _CELLS, 4), 255, np.uint8)
    table[:, :, :3] = done[:, :, ::-1]
    return table


def _curve(steps: tuple[Step, ...]) -> np.ndarray:
    ramp = np.linspace(0, 1, 256, dtype=np.float32)
    colors = np.repeat(ramp[:, None], 3, axis=1)
    table = np.empty((1, 256, 4), np.uint8)
    table[0, :, :3] = _bytes(run(steps, colors))[:, ::-1]
    table[0, :, 3] = np.arange(256)
    return table


def read_cube(path: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The table of a .cube file, blue first, with the lowest and highest input."""
    from cai.errors import CaiError

    size, flat, low, high = 0, False, [0.0] * 3, [1.0] * 3
    rows: list[list[float]] = []
    try:
        for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
            words = line.split("#")[0].split()
            if not words or words[0] == "TITLE":
                continue
            if words[0] in ("LUT_3D_SIZE", "LUT_1D_SIZE"):
                size, flat = int(words[1]), words[0] == "LUT_1D_SIZE"
            elif words[0] == "DOMAIN_MIN":
                low = [float(word) for word in words[1:4]]
            elif words[0] == "DOMAIN_MAX":
                high = [float(word) for word in words[1:4]]
            elif words[0][0] in "-+.0123456789":
                rows.append([float(word) for word in words[:3]])
        table = np.array(rows, np.float32)
        table = table.reshape((size, 3) if flat else (size, size, size, 3))
        if size < 2:
            raise ValueError("it has no size")
    except (ValueError, IndexError) as error:
        raise CaiError(
            "E001", f"{path} is not a table cai can read: {error}.", fix="export it as .cube again"
        ) from error
    return table, np.array(low, np.float32), np.array(high, np.float32)
