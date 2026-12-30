"""W109: text over somebody's face. The model that finds faces comes with cai."""

from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from cai.check.finding import Finding
from cai.engine.render import FrameRenderer
from cai.plan import CutLayer, Layer, Plan, TextLayer, VideoLayer
from cai.text.clip import TextClip
from cai.timing import to_seconds

_MODEL = Path(__file__).with_name("yunet.onnx")
_SHORT = 360  # pixels on the shorter side of the frames that are searched
_SURE = 0.8
_COVERED = 0.06  # of the face
_CHANGED = 24  # levels, beyond what a soft shadow does

Box = tuple[int, int, int, int]


def covered(plan: Plan, clips: dict[str, TextClip]) -> list[Finding]:
    """Look at the middle of each text, with and without it.

    Comparing the two means that text behind a cutout, or nearly clear, is not blamed.
    """
    texts = [
        layer
        for layer in plan.layers
        if isinstance(layer, TextLayer) and any(_meets(layer, other) for other in plan.layers)
    ]
    if not texts:
        return []
    scale = min(1.0, _SHORT / min(plan.size))
    size = round(plan.size[0] * scale / 2) * 2, round(plan.size[1] * scale / 2) * 2
    bare = replace(plan, layers=tuple(x for x in plan.layers if not isinstance(x, TextLayer)))
    finder = face_finder(size)
    found: list[Finding] = []
    with FrameRenderer(plan, size) as whole, FrameRenderer(bare, size) as without:
        for layer in sorted(texts, key=lambda one: one.first):
            index = (layer.first + layer.end) // 2
            behind = without.frame(index)
            boxes = faces(finder, behind)
            if not boxes:
                continue
            image = whole.frame(index)
            change = cv2.absdiff(image, behind)[:, :, :3].max(axis=2) > _CHANGED
            others = [one for one in plan.visible(index) if isinstance(one, TextLayer)]
            if len(others) > 1:  # only this one's share, by where its letters are
                change &= whole.alone(layer, index)[:, :, 3] > 0
            share, box = max((_share(change, box), box) for box in boxes)
            if share < _COVERED:
                continue
            clip = clips[layer.name]
            found.append(
                Finding(
                    "W109",
                    f"The text covers {share:.0%} of a face.",
                    _fix(change, box, size, plan),
                    clip.location,
                    layer.name,
                    to_seconds(index, plan.fps),
                )
            )
    return found


def face_finder(size: tuple[int, int]) -> cv2.FaceDetectorYN:
    log = cv2.utils.logging
    level = log.getLogLevel()
    log.setLogLevel(log.LOG_LEVEL_ERROR)  # it warns about a choice that OpenCV itself makes
    try:
        return cv2.FaceDetectorYN.create(str(_MODEL), "", size, _SURE)
    finally:
        log.setLogLevel(level)


def _meets(text: TextLayer, other: Layer) -> bool:
    return isinstance(other, (VideoLayer, CutLayer)) and (
        other.first < text.end and text.first < other.end
    )


def faces(finder: cv2.FaceDetectorYN, image: np.ndarray) -> list[Box]:
    """Left, top, right and bottom of every face, inside the picture."""
    _, rows = finder.detect(np.ascontiguousarray(image[:, :, :3]))
    found: list[Box] = []
    for row in rows if rows is not None else ():
        x, y, width, height = (round(float(value)) for value in row[:4])
        left, top = max(0, x), max(0, y)
        right, bottom = min(image.shape[1], x + width), min(image.shape[0], y + height)
        if right - left > 8 and bottom - top > 8:  # smaller ones are part of a crowd
            found.append((left, top, right, bottom))
    return found


def _share(change: np.ndarray, box: Box) -> float:
    left, top, right, bottom = box
    return float(change[top:bottom, left:right].mean())


def _fix(change: np.ndarray, box: Box, size: tuple[int, int], plan: Plan) -> str:
    """The shortest way up or down that clears the face."""
    rows = np.flatnonzero(change.any(axis=1))
    grow = plan.size[1] / size[1]
    room = 0.02 * plan.size[1]
    up = (int(rows[-1]) - box[1]) * grow + room
    down = (box[3] - int(rows[0])) * grow + room
    fits_up, fits_down = rows[0] * grow >= up, (size[1] - rows[-1]) * grow >= down
    if fits_down and (down <= up or not fits_up):
        return f"add {round(down)} to dy in place(), or put it behind with cutout()"
    if fits_up:
        return f"add {-round(up)} to dy in place(), or put it behind with cutout()"
    return "make it smaller and place it beside the face, or put it behind with cutout()"
