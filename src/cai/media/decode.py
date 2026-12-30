"""A reader that returns the exact frame asked for, in any order."""

from bisect import bisect_right
from collections.abc import Iterator

import av
import cv2
import numpy as np
from av.error import FFmpegError
from av.video.frame import VideoFrame
from av.video.reformatter import ColorRange, Colorspace, VideoReformatter

from cai.engine.pool import FramePool
from cai.errors import CaiError
from cai.plan import Source

TURNS = {
    90: cv2.ROTATE_90_COUNTERCLOCKWISE,
    180: cv2.ROTATE_180,
    270: cv2.ROTATE_90_CLOCKWISE,
}
_FAR = 1 << 30
_MOST = 3  # decoders open on one source, for one that is on screen several times
_UNSPECIFIED = 2  # AVCOL_SPC_UNSPECIFIED


class Reader:
    """Keeps one decoder open and reads forward, seeking only when that is shorter."""

    def __init__(
        self, source: Source, threads: int = 0, size: tuple[int, int] | None = None
    ) -> None:
        self.source = source
        self._size = size  # to shrink to, upright
        if size and source.rotation in (90, 270):
            self._size = size[1], size[0]
        self._container = av.open(source.path)
        self._stream = self._container.streams.video[0]
        self._stream.codec_context.thread_type = "AUTO"
        self._stream.codec_context.thread_count = threads  # 0 means one per core
        self._reformatter = VideoReformatter()
        self._pool = FramePool()
        self._frames: Iterator[VideoFrame] = iter(())
        self._current: VideoFrame | None = None  # latest frame at or before the last target
        self._next: VideoFrame | None = None  # decoded, but later than the last target
        self._shown: tuple[int, np.ndarray] | None = None

    def distance(self, index: int) -> int:
        """Frames to decode before `index` is reached, or a large number if it must seek."""
        if self._shown is None:
            return _FAR
        ahead = index - self._shown[0]
        return ahead if 0 <= ahead < 64 else _FAR

    def close(self) -> None:
        self._container.close()

    def read(self, index: int) -> np.ndarray:
        """Frame `index` as upright, premultiplied BGRA. The caller must not modify it."""
        if self._shown is None or self._shown[0] != index:
            try:
                frame = self._find(self.source.pts[index])
            except FFmpegError as error:
                raise self._broken(index, str(error)) from error
            if frame is None:
                raise self._broken(index, "nothing decodes there")
            self._shown = (index, self._convert(frame))
        return self._shown[1]

    def _broken(self, index: int, reason: str) -> CaiError:
        seconds = float((self.source.pts[index] - self.source.pts[0]) * self.source.time_base)
        return CaiError(
            "E001",
            f"{self.source.path} cannot be decoded at {seconds:.3f}s: {reason}.",
            fix="export the file again, or use a part of it that plays",
        )

    def _find(self, target: int) -> VideoFrame | None:
        if len(self.source.pts) == 1:  # a picture file cannot be searched, only read
            return self._current or next(self._container.decode(self._stream), None)
        keys = self.source.keyframes
        key = max(0, bisect_right(keys, target) - 1)
        here = self._current.pts if self._current else None
        if here is None or here > target or key > bisect_right(keys, here):
            self._seek(key, target)  # behind us, or past the next keyframe
        while True:
            if self._next is None:
                self._next = next(self._frames, None)
            if self._next is None or _pts(self._next) > target:
                return self._current
            self._current, self._next = self._next, None

    def _seek(self, key: int, target: int) -> None:
        # Some containers seek by decode time and can land late, so step back until early enough.
        for candidate in range(key, -1, -1):
            self._container.seek(self.source.keyframes[candidate], stream=self._stream)
            self._current = None
            self._frames = self._container.decode(self._stream)
            self._next = next(self._frames, None)
            if self._next is not None and _pts(self._next) <= target:
                return

    def _convert(self, frame: VideoFrame) -> np.ndarray:
        image = to_rgb(self._reformatter, frame, "bgra", self._size)
        height, width = image.shape[:2]
        if not self.source.opaque:
            alpha = cv2.extractChannel(image, 3, self._pool.get("alpha", height, width))
            factor = self._pool.get("factor", height, width, 4)
            cv2.cvtColor(alpha, cv2.COLOR_GRAY2BGRA, dst=factor)  # its own alpha becomes 255
            premultiplied = self._pool.get("premultiplied", height, width, 4)
            cv2.multiply(image, factor, dst=premultiplied, scale=1 / 255)
            image = premultiplied
        if self.source.rotation:
            sides = (height, width) if self.source.rotation == 180 else (width, height)
            turned = self._pool.get("turned", *sides, 4)
            cv2.rotate(image, TURNS[self.source.rotation], dst=turned)
            image = turned
        return image


def to_rgb(
    reformatter: VideoReformatter,
    frame: VideoFrame,
    layout: str,
    size: tuple[int, int] | None = None,
) -> np.ndarray:
    """A frame as RGB in some order of channels, and shrunk to `size` when that is given."""
    space = frame.colorspace
    if space == _UNSPECIFIED:
        hd = max(frame.width, frame.height) >= 1280 or min(frame.width, frame.height) >= 720
        space = Colorspace.ITU709 if hd else Colorspace.ITU601
    full = frame.color_range == ColorRange.JPEG or frame.format.name.startswith("yuvj")
    width, height = size or (None, None)
    converted = reformatter.reformat(
        frame,
        width=width,
        height=height,
        format=layout,
        src_colorspace=int(space),
        src_color_range=int(ColorRange.JPEG if full else ColorRange.MPEG),
        dst_color_range=int(ColorRange.JPEG),
        interpolation="AREA" if size else None,
    )
    return np.asarray(converted.to_ndarray(copy=False), np.uint8)


def _pts(frame: VideoFrame) -> int:
    if frame.pts is None:
        raise CaiError("E001", "A decoded frame has no timestamp.", fix="export the file again")
    return frame.pts


class Readers:
    """The decoders of one source. Each follows its own place in the footage."""

    def __init__(self, source: Source, threads: int = 0) -> None:
        self._source, self._threads = source, threads
        self._open: list[Reader] = []  # least recently used first

    def read(self, index: int) -> np.ndarray:
        best = min(self._open, key=lambda reader: reader.distance(index), default=None)
        if best is None or (best.distance(index) == _FAR and len(self._open) < _MOST):
            best = Reader(self._source, self._threads)
        elif best.distance(index) == _FAR:
            best = self._open[0]
        if best in self._open:
            self._open.remove(best)
        self._open.append(best)
        return best.read(index)

    def close(self) -> None:
        for reader in self._open:
            reader.close()
        self._open.clear()
