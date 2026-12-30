"""Follow faces, or one thing marked by hand, through footage."""

import hashlib
import json
from collections.abc import Sequence
from itertools import pairwise
from pathlib import Path

import cv2
import numpy as np

from cai.engine import cache
from cai.files import complete
from cai.media.decode import Reader
from cai.plan import Source

Box = tuple[float, float, float, float]  # left, top, width and height
Track = dict[int, Box]  # by frame of the source
Find = str | tuple[float, float, float, float]

_SIDE, _LAP = 960, 120  # tiles that small faces are looked for in
_GAP = 6  # frames a face can be lost for
_SURE = 0.7


def tracks(
    source: Source, first: int, last: int, find: Find, small: bool, begin: int
) -> list[Track]:
    """Everything found from frame `first` to `last`, in pixels of the source. Cached.

    `find` is "faces", or the box, in shares of the picture, of a thing on frame `begin`.
    """
    here = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    key = cache.key_of(source.identity, first, last, find, small, begin, here)
    entry = cache.entry("tracks", key, ".json")
    if cache.find(entry):
        kept = json.loads(entry.read_text())
        return [{int(frame): tuple(box) for frame, box in one.items()} for one in kept]
    reader = Reader(source)
    try:
        if isinstance(find, str):
            made = _linked([_faces(reader.read(i), small) for i in range(first, last + 1)], first)
        else:
            made = [_followed(reader, source, find, first, last, begin)]
    finally:
        reader.close()
    with complete(entry) as partial:
        partial.write_text(json.dumps(made))
    return made


def _faces(image: np.ndarray, small: bool) -> list[Box]:
    from cai.check.faces import face_finder

    picture = np.ascontiguousarray(image[:, :, :3])
    height, width = picture.shape[:2]
    zoom = min(2.0, 3840 / max(width, height)) if small else min(1.0, 1280 / max(width, height))
    picture = cv2.resize(picture, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_AREA)
    high, wide = picture.shape[:2]
    step = _SIDE - _LAP
    tile = (_SIDE, _SIDE) if small else (wide, high)
    corners = [(0, 0)]
    if small:
        rows, columns = range(0, max(1, high - _LAP), step), range(0, max(1, wide - _LAP), step)
        corners = [(top, left) for top in rows for left in columns]
    finder = face_finder(tile)
    finder.setScoreThreshold(0.5 if small else _SURE)
    boxes: list[Box] = []
    scores: list[float] = []
    for top, left in corners:
        part = picture[top : top + tile[1], left : left + tile[0]]
        padded = np.zeros((tile[1], tile[0], 3), np.uint8)
        padded[: part.shape[0], : part.shape[1]] = part
        found = finder.detect(padded)[1]
        for row in found if found is not None else ():
            x, y, w, h = (float(value) / zoom for value in row[:4])
            boxes.append((x + left / zoom, y + top / zoom, w, h))
            scores.append(float(row[14]))
    return [boxes[i] for i in cv2.dnn.NMSBoxes(boxes, scores, 0.1, 0.2)] if boxes else []


def _near(one: Box, other: Box) -> bool:
    across = one[0] + one[2] / 2 - other[0] - other[2] / 2
    down = one[1] + one[3] / 2 - other[1] - other[3] / 2
    return bool(np.hypot(across, down) < 0.7 * max(one[2], other[2]))


def _linked(frames: Sequence[Sequence[Box]], first: int) -> list[Track]:
    """Join what was found on each frame, fill short gaps, and leave out what is only a flicker."""
    made: list[Track] = []
    for i, boxes in enumerate(frames, first):
        for box in boxes:
            for one in made:
                last = max(one)
                if last < i <= last + _GAP and _near(one[last], box):
                    one[i] = box
                    break
            else:
                made.append({i: box})
    return [_steady(one) for one in made if len(one) >= min(5, len(frames))]


def _steady(track: Track) -> Track:
    known = sorted(track)
    times = np.arange(known[0], known[-1] + 1)
    values = np.stack([np.interp(times, known, [track[t][k] for t in known]) for k in range(4)])
    if times.size > 5:
        padded = np.pad(values, ((0, 0), (3, 3)), mode="reflect", reflect_type="odd")
        values = np.stack([np.convolve(row, np.ones(7) / 7, "valid") for row in padded])
    return {int(t): _box(values[:, n]) for n, t in enumerate(times)}


def _box(values: np.ndarray) -> Box:
    x, y, w, h = (round(float(value), 1) for value in values)
    return x, y, w, h


def _followed(
    reader: Reader, source: Source, find: tuple[float, ...], first: int, last: int, begin: int
) -> Track:
    """The marked box, moved and grown as what is in it moves and grows."""
    start = np.array(find) * (source.width, source.height, source.width, source.height)
    track = {begin: _box(start)}
    for way in (range(begin, last + 1), range(begin, first - 1, -1)):
        box = start.copy()
        for here, there in pairwise(way):
            before = cv2.cvtColor(reader.read(here), cv2.COLOR_BGRA2GRAY)
            after = cv2.cvtColor(reader.read(there), cv2.COLOR_BGRA2GRAY)
            box = _moved(before, after, box)
            track[there] = _box(box)
    return track if len(track) < 6 else _steady(track)


def _moved(before: np.ndarray, after: np.ndarray, box: np.ndarray) -> np.ndarray:
    mask = np.zeros_like(before)
    left, top = (max(0, round(value)) for value in box[:2])
    mask[top : round(box[1] + box[3]), left : round(box[0] + box[2])] = 255
    old = cv2.goodFeaturesToTrack(before, 120, 0.01, 4, mask=mask)
    if old is None or len(old) < 4:
        return box
    new, found, _ = cv2.calcOpticalFlowPyrLK(before, after, old, np.empty(0), winSize=(25, 25))
    good = found.ravel() == 1
    a, b = old.reshape(-1, 2)[good], new.reshape(-1, 2)[good]
    if len(a) < 4:
        return box
    middle_a, middle_b = np.median(a, axis=0), np.median(b, axis=0)
    spread = np.median(np.hypot(*(a - middle_a).T))
    grow = float(np.median(np.hypot(*(b - middle_b).T)) / spread) if spread > 1 else 1.0
    grow = min(1.1, max(0.9, grow))
    corner = middle_b + (box[:2] - middle_a) * grow
    return np.array([*corner, *(box[2:] * grow)])
