"""Draw every style of the catalogue into docs/styles/*.jpg. Run it from the project folder."""

import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from cai.styles import STYLES

HERE = Path(__file__).parent


def board(name: str) -> np.ndarray:
    look = HERE / "out" / name
    command = [str(Path(sys.executable).parent / "cai"), "look", str(HERE / "edit.py")]
    command += ["--at", "0.6", "1.6", "2.6", "3.6", "--out", str(look)]
    subprocess.run(command, env={**os.environ, "STYLE": name}, check=True, capture_output=True)
    shots = [cv2.imread(str(one)) for one in sorted(look.glob("frame-*.png"))]
    row = np.hstack([cv2.resize(one, (480, 270), interpolation=cv2.INTER_AREA) for one in shots])
    bar = np.zeros((54, row.shape[1], 3), np.uint8)
    for i, color in enumerate(STYLES[name].style.palette()):
        wide = row.shape[1] // 5
        blue, green, red = (int(color[at : at + 2], 16) for at in (5, 3, 1))
        bar[:, i * wide : (i + 1) * wide] = blue, green, red
        ink = (0, 0, 0) if 0.114 * blue + 0.587 * green + 0.299 * red > 110 else (255, 255, 255)
        text = f"{name.upper()}   {color}" if i == 0 else color
        cv2.putText(bar, text, (i * wide + 14, 35), 0, 0.7, ink, 2, cv2.LINE_AA)
    return np.vstack([row, bar])


if __name__ == "__main__":
    with ThreadPoolExecutor(3) as pool:
        boards = list(pool.map(board, STYLES))
    for i in range(0, len(boards), 4):
        cv2.imwrite(str(HERE / f"{i // 4 + 1}.jpg"), np.vstack(boards[i : i + 4]), [1, 88])
