"""Encodes one segment."""

from contextlib import AbstractContextManager
from fractions import Fraction
from pathlib import Path
from types import TracebackType
from typing import Self

import av
import cv2
import numpy as np
from av.video.frame import VideoFrame
from av.video.reformatter import ColorPrimaries, ColorRange, Colorspace, ColorTrc, VideoReformatter

from cai.files import complete
from cai.media.presets import PRESETS

_AVX_512F = 13  # CV_CPU_AVX_512F, which OpenCV does not name in Python


class Encoder:
    """Writes BGRA frames to H.264. The file appears only once it is complete."""

    def __init__(self, path: Path, size: tuple[int, int], fps: Fraction, mode: str) -> None:
        self._size = size
        self._fps = fps
        self._options = dict(PRESETS[mode])
        if cv2.checkHardwareSupport(_AVX_512F):
            # x264's AVX-512 code does not always give the same packets for the same frames.
            more = self._options.get("x264-params")
            self._options["x264-params"] = f"{more}:asm=avx2" if more else "asm=avx2"
        self._file: AbstractContextManager[Path] = complete(path)
        self._reformatter = VideoReformatter()
        self._count = 0

    def write(self, image: np.ndarray) -> None:
        frame = self._reformatter.reformat(
            VideoFrame.from_numpy_buffer(image, format="bgra"),
            format="yuv420p",
            src_color_range=int(ColorRange.JPEG),
            dst_colorspace=int(Colorspace.ITU709),
            dst_color_range=int(ColorRange.MPEG),
            dst_color_trc=ColorTrc.BT709,
            dst_color_primaries=ColorPrimaries.BT709,
        )
        frame.pts = self._count
        frame.time_base = 1 / self._fps
        self._count += 1
        self._container.mux(self._stream.encode(frame))

    def __enter__(self) -> Self:
        self._container = av.open(str(self._file.__enter__()), "w", format="mp4")
        self._stream = self._container.add_stream("libx264", rate=self._fps, options=self._options)
        context = self._stream.codec_context
        context.width, context.height = self._size
        context.pix_fmt = "yuv420p"
        context.time_base = 1 / self._fps
        context.colorspace = Colorspace.ITU709
        context.color_range = ColorRange.MPEG
        context.color_primaries = ColorPrimaries.BT709
        context.color_trc = ColorTrc.BT709
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        try:
            if kind is None:
                self._container.mux(self._stream.encode(None))
            self._container.close()
        except BaseException as failure:
            self._file.__exit__(type(failure), failure, failure.__traceback__)
            raise
        self._file.__exit__(kind, error, trace)
