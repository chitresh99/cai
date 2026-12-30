"""Makes small clips whose pixels say which clip and which frame they are."""

from fractions import Fraction
from pathlib import Path

import av
import numpy as np
from av.container import OutputContainer
from av.video.frame import VideoFrame
from av.video.stream import VideoStream

SIZE = (96, 160)
_GRID = 4  # 4 x 4 blocks: 6 bits of clip id, then 10 bits of frame number


def paint(clip: int, frame: int, size: tuple[int, int] = SIZE) -> np.ndarray:
    value = clip << 10 | frame
    bits = np.array([value >> i & 1 for i in range(16)], np.uint8).reshape(_GRID, _GRID)
    rows = np.arange(size[1]) * _GRID // size[1]
    columns = np.arange(size[0]) * _GRID // size[0]
    gray = np.where(bits[rows][:, columns] == 1, 220, 30).astype(np.uint8)
    return np.dstack([gray, gray, gray])


def identify(image: np.ndarray) -> tuple[int, int]:
    """Clip id and frame number, read from the middle of each block."""
    height, width = image.shape[:2]
    value = 0
    for i in range(16):
        row, column = divmod(i, _GRID)
        y = (2 * row + 1) * height // (2 * _GRID)
        x = (2 * column + 1) * width // (2 * _GRID)
        value |= int(image[y - 2 : y + 3, x - 2 : x + 3, :3].mean() > 125) << i
    return value >> 10, value & 1023


def video_stream(
    container: OutputContainer, codec: str, fps: Fraction, size: tuple[int, int], pix_fmt: str
) -> VideoStream:
    stream = container.add_stream(codec, rate=fps)
    assert isinstance(stream, VideoStream)
    context = stream.codec_context
    context.width, context.height = size
    context.pix_fmt = pix_fmt
    return stream


def flat(path: Path, color: tuple[int, ...], pix_fmt: str, count: int) -> None:
    """Write a lossless clip of one colour, given in RGB or RGBA."""
    array_format = "rgba" if len(color) == 4 else "rgb24"
    image = np.full((SIZE[1], SIZE[0], len(color)), color, np.uint8)
    with av.open(str(path), "w") as container:
        stream = video_stream(container, "ffv1", Fraction(30), SIZE, pix_fmt)
        for _ in range(count):
            container.mux(stream.encode(VideoFrame.from_ndarray(image, format=array_format)))
        container.mux(stream.encode(None))


def make(
    path: Path,
    clip: int = 1,
    count: int = 60,
    fps: Fraction | int = 30,
    *,
    size: tuple[int, int] = SIZE,
    codec: str = "libx264",
    pix_fmt: str = "yuv420p",
    gop: int = 12,
    times: list[Fraction] | None = None,
) -> Path:
    """Write a clip. `times` gives each frame its own timestamp in seconds."""
    with av.open(str(path), "w") as container:
        stream = video_stream(container, codec, Fraction(fps), size, pix_fmt)
        stream.codec_context.gop_size = gop
        base = Fraction(1, 90000) if times else 1 / Fraction(fps)
        stream.codec_context.time_base = base
        for i in range(count):
            frame = VideoFrame.from_ndarray(paint(clip, i, size), format="rgb24")
            frame.pts = round(times[i] / base) if times else i
            frame.time_base = base
            container.mux(stream.encode(frame))
        container.mux(stream.encode(None))
    return path


def read(path: Path) -> list[tuple[int, int]]:
    """Identify every frame in a file, in order."""
    with av.open(str(path)) as container:
        return [identify(frame.to_ndarray(format="rgb24")) for frame in container.decode(video=0)]
