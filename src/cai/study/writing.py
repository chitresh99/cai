"""Find where text probably is. It reads nothing: it looks for rows of letter-like shapes."""

from dataclasses import dataclass

import cv2
import numpy as np

_LEVELS = (50, 90, 130, 170, 210)


@dataclass(frozen=True)
class Line:
    """A row of shapes, as shares of the frame."""

    left: float
    top: float
    right: float
    bottom: float
    ink: bytes  # what the row looks like, very small, to tell when it changes


def lines(image: np.ndarray) -> list[Line]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    slope = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    rows: list[tuple[int, int, int, int, int]] = []
    for level in _LEVELS:
        for bright in (True, False):
            mask = (gray > level if bright else gray <= level).astype(np.uint8)
            rows += _rows(mask, gray, slope)
    # The same text is found at several levels. Keep the reading with the most letters.
    kept: list[tuple[int, int, int, int, int]] = []
    for row in sorted(rows, key=lambda one: -one[4]):
        if all(_overlap(row, other) < 0.3 for other in kept):
            kept.append(row)
    return [
        Line(
            left / width,
            top / height,
            right / width,
            bottom / height,
            _ink(gray[top:bottom, left:right]),
        )
        for left, top, right, bottom, _ in sorted(kept, key=lambda one: one[1])
    ]


def _ink(part: np.ndarray) -> bytes:
    small = cv2.resize(part, (24, 6), interpolation=cv2.INTER_AREA).astype(np.float32)
    small -= small.mean()
    return np.clip(small / max(float(small.std()), 1) * 40, -127, 127).astype(np.int8).tobytes()


def alike(one: Line, other: Line) -> bool:
    """Whether two rows are the same text in about the same place."""
    a, b = (np.frombuffer(line.ink, np.int8).astype(np.float32) for line in (one, other))
    close = abs((one.top + one.bottom) - (other.top + other.bottom)) < 0.1
    return close and float(a @ b) / max(float(np.linalg.norm(a) * np.linalg.norm(b)), 1) > 0.6


def _overlap(one: tuple[int, ...], other: tuple[int, ...]) -> float:
    across = min(one[2], other[2]) - max(one[0], other[0])
    down = min(one[3], other[3]) - max(one[1], other[1])
    if across <= 0 or down <= 0:
        return 0.0
    areas = [(box[2] - box[0]) * (box[3] - box[1]) for box in (one, other)]
    return across * down / min(areas)


def _rows(
    mask: np.ndarray, gray: np.ndarray, slope: np.ndarray
) -> list[tuple[int, int, int, int, int]]:
    height, width = mask.shape
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    x, y, w, h, area = (stats[:, i] for i in range(5))
    fine = (
        (h >= 0.018 * height) & (h <= 0.35 * height) & (w <= 0.5 * width) & (w <= 3 * h)
        & (w >= 0.06 * h) & (area >= 0.18 * w * h) & (area <= 0.97 * w * h)
        & (x > 1) & (y > 1) & (x + w < width - 1) & (y + h < height - 1)
    )  # fmt: skip
    fine[0] = False
    letters: list[tuple[int, int, int, int]] = []
    for i in np.flatnonzero(fine):
        part = np.s_[y[i] : y[i] + h[i], x[i] : x[i] + w[i]]
        shape = (labels[part] == i).astype(np.uint8)
        inner = cv2.erode(shape, np.ones((3, 3), np.uint8), borderValue=0)
        rim = (shape > 0) & (inner == 0)
        # Letters are one flat colour with a sharp edge all the way round.
        solid = gray[part][inner > 0] if inner.any() else gray[part][shape > 0]
        if solid.std() < 20 and np.percentile(slope[part][rim], 30) > 45:
            letters.append((int(x[i]), int(y[i]), int(x[i] + w[i]), int(y[i] + h[i])))
    letters.sort()
    rows: list[list[tuple[int, int, int, int]]] = []
    for letter in letters:
        tall = letter[3] - letter[1]
        for row in rows:
            last = row[-1]
            size = last[3] - last[1]
            level = min(last[3], letter[3]) - max(last[1], letter[1])
            near = letter[0] - last[2] < 0.9 * max(size, tall)
            if near and level > 0.6 * min(size, tall) and max(size, tall) < 1.7 * min(size, tall):
                row.append(letter)
                break
        else:
            rows.append([letter])
    return [
        (
            row[0][0],
            min(b[1] for b in row),
            max(b[2] for b in row),
            max(b[3] for b in row),
            len(row),
        )
        for row in rows
        if len(row) >= 3
    ]
