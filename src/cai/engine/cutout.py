"""Find the subject of a source frame, and keep only that. Every mask is made once."""

import os
import sys
from collections import OrderedDict
from typing import Any

import cv2
import numpy as np

from cai.engine import cache
from cai.engine.pool import FramePool
from cai.extras import Model, fetch, package
from cai.files import complete
from cai.media.decode import Reader
from cai.plan import Source

MODEL = Model(
    "u2netp.onnx",
    "https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2netp.onnx",
    "309c8469258dda742793dce0ebea8e6dd393174f89934733ecc8b14c76f4ddd8",
)
PERSON = Model(
    "modnet.onnx",
    "https://huggingface.co/Xenova/modnet/resolve/fa2fa546052fba4c08921230a26cc69a333fca12/onnx/model.onnx",
    "07c308cf0fc7e6e8b2065a12ed7fc07e1de8febb7dc7839d7b7f15dd66584df9",
)
MODELS = {"anything": MODEL, "person": PERSON}
_SIDE = 320  # the model's own size
_SHORT = 512  # the shorter side of what the model for people is given
_WIDE = 960  # the longer side of the masks it makes
_ROOM = 1.35  # how much more than the person the second look takes in
_KEPT = 64  # masks held in memory, 100 KB each
_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_SPREAD = np.array([0.229, 0.224, 0.225], np.float32)
_EMPTY, _FULL = 0.1, 0.9  # the model is never quite sure, which would leave a haze


def prepare(model: Model = MODEL) -> None:
    """Fail now, not in a worker, if the extra or its model is missing."""
    package("onnxruntime", "cutout")
    fetch(model)


class Cutouts:
    def __init__(self, threads: int = 0) -> None:
        self._threads = threads
        self._sessions: dict[str, Any] = {}
        self._masks: OrderedDict[tuple[str, int, str], np.ndarray] = OrderedDict()
        self._readers: dict[str, Reader] = {}

    def apply(
        self,
        image: np.ndarray,
        source: Source,
        index: int,
        whole: np.ndarray | None,
        pool: FramePool,
        model: str = MODEL.sha256,
    ) -> np.ndarray:
        """`image` with only its subject. `whole` is the frame at full size, if it is at hand."""
        height, width = image.shape[:2]
        mask = pool.get("cutout-mask", height, width)
        cv2.resize(
            self._mask(source, index, whole, model),
            (width, height),
            dst=mask,
            interpolation=cv2.INTER_CUBIC,
        )
        four = pool.get("cutout-four", height, width, 4)
        cv2.merge([mask] * 4, four)
        return cv2.multiply(image, four, dst=pool.get("cutout", height, width, 4), scale=1 / 255)

    def _mask(self, source: Source, index: int, whole: np.ndarray | None, model: str) -> np.ndarray:
        key = source.identity, index, model
        if key in self._masks:
            self._masks.move_to_end(key)
            return self._masks[key]
        entry = cache.entry("masks", cache.key_of(*key, _EMPTY, _FULL), ".png")
        kept = cv2.imread(str(entry), cv2.IMREAD_GRAYSCALE) if cache.find(entry) else None
        if kept is None:
            find = self._person if model == PERSON.sha256 else self._find
            kept = find(self._read(source, index) if whole is None else whole)
            done, data = cv2.imencode(".png", kept)
            assert done
            with complete(entry) as partial:
                partial.write_bytes(data.tobytes())
        self._masks[key] = np.asarray(kept, np.uint8)
        if len(self._masks) > _KEPT:
            self._masks.popitem(last=False)
        return self._masks[key]

    def _read(self, source: Source, index: int) -> np.ndarray:
        if source.path not in self._readers:
            self._readers[source.path] = Reader(source, self._threads)
        return self._readers[source.path].read(index)

    def _find(self, image: np.ndarray) -> np.ndarray:
        session = self._open(MODEL)
        small = cv2.resize(image, (_SIDE, _SIDE), interpolation=cv2.INTER_AREA)
        colors = small[:, :, 2::-1].astype(np.float32)
        colors = (colors / max(1.0, float(colors.max())) - _MEAN) / _SPREAD
        given = {session.get_inputs()[0].name: colors.transpose(2, 0, 1)[None]}
        first = session.get_outputs()[0].name  # the others are coarser drafts of it
        found = session.run([first], given)[0][0, 0]
        return np.rint(np.clip((found - _EMPTY) / (_FULL - _EMPTY), 0, 1) * 255).astype(np.uint8)

    def _person(self, image: np.ndarray) -> np.ndarray:
        """Look for a person in the whole frame, then once more closely where they are."""
        high, wide = image.shape[:2]
        scale = min(1.0, _WIDE / max(high, wide))
        size = max(1, round(wide * scale)), max(1, round(high * scale))
        first, box = _largest(cv2.resize(self._matte(image), size))
        if box is None:
            return first
        x, y, w, h = (value / scale for value in box)
        half = max(w, h) * _ROOM / 2
        left, right = (round(min(max(x + w / 2 + way * half, 0), wide)) for way in (-1, 1))
        top, bottom = (round(min(max(y + h / 2 + way * half, 0), high)) for way in (-1, 1))
        if (
            min(right - left, bottom - top) < 32
            or (right - left) * (bottom - top) > high * wide * 0.8
        ):
            return first
        whole = np.zeros((high, wide), np.uint8)
        close = self._matte(image[top:bottom, left:right])
        whole[top:bottom, left:right] = cv2.resize(close, (right - left, bottom - top))
        return _largest(cv2.resize(whole, size, interpolation=cv2.INTER_AREA))[0]

    def _matte(self, image: np.ndarray) -> np.ndarray:
        session = self._open(PERSON)
        high, wide = image.shape[:2]
        scale = _SHORT / min(high, wide)
        size = [min(1536, max(32, round(side * scale / 32) * 32)) for side in (wide, high)]
        small = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        colors = small[:, :, 2::-1].astype(np.float32) / 127.5 - 1
        given = {session.get_inputs()[0].name: colors.transpose(2, 0, 1)[None]}
        found = session.run(None, given)[0][0, 0]
        return np.rint(np.clip((found - _EMPTY) / (_FULL - _EMPTY), 0, 1) * 255).astype(np.uint8)

    def _open(self, model: Model) -> Any:
        if model.name not in self._sessions:
            self._sessions[model.name] = _session(self._threads, model)
        return self._sessions[model.name]

    def close(self) -> None:
        for reader in self._readers.values():
            reader.close()
        self._readers.clear()


def _largest(mask: np.ndarray) -> tuple[np.ndarray, tuple[int, int, int, int] | None]:
    """A mask with only its largest part, and the box around that: left, top, width, height."""
    count, parts, sizes, _ = cv2.connectedComponentsWithStats((mask > 90).astype(np.uint8))
    if count < 2:
        return np.zeros_like(mask), None
    best = 1 + int(sizes[1:, cv2.CC_STAT_AREA].argmax())
    near = cv2.dilate((parts == best).astype(np.uint8), np.ones((9, 9), np.uint8))  # its soft edge
    left, top, wide, high = (int(value) for value in sizes[best, :4])
    return mask * near, (left, top, wide, high)


def _session(threads: int, model: Model) -> Any:
    runtime: Any = package("onnxruntime", "cutout")
    if threads != 1:  # workers already show how far they are
        print("Finding the subject, about 0.3s a frame, once for each frame", file=sys.stderr)
    options = runtime.SessionOptions()
    options.intra_op_num_threads = threads or min(4, os.cpu_count() or 1)  # more is no faster
    options.inter_op_num_threads = 1
    options.enable_cpu_mem_arena = False  # it never gives memory back
    options.log_severity_level = 3
    return runtime.InferenceSession(str(fetch(model)), options, providers=["CPUExecutionProvider"])
