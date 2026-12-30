"""Read a video once, and keep a few numbers for every frame."""

from collections.abc import Container, Iterator
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

import av
import cv2
import numpy as np
from av.error import FFmpegError
from av.video.frame import VideoFrame
from av.video.reformatter import VideoReformatter

from cai.errors import CaiError
from cai.media.decode import TURNS, to_rgb
from cai.study.writing import Line, lines

SHORT = 180  # pixels on the shorter side of the pictures that are measured
_FLOW = 112  # the same for movement
_FINE = 360  # and for finding text
_THUMB = 16
_TEXT_RATE = 8  # looks for text each second
_HDR = (16, 18)


@dataclass
class Scan:
    size: tuple[int, int]  # upright
    fps: float
    hdr: bool
    times: np.ndarray  # seconds from the first frame
    thumbs: np.ndarray  # a tiny picture of each frame, BGR
    hists: np.ndarray  # the square root of the share of each colour
    light: np.ndarray  # brightness: 2nd percentile, mean, 98th percentile
    same: np.ndarray  # mean difference from the frame before, out of 255
    moves: np.ndarray  # from the frame before: right, down, log of zoom, turn, mean speed
    grain: float
    text: list[tuple[int, list[Line]]] = field(default_factory=list)  # by frame


@dataclass(frozen=True)
class Picture:
    index: int
    time: float
    image: np.ndarray  # upright BGR
    frame: VideoFrame


def pictures(path: Path, short: int, wanted: Container[int] | None = None) -> Iterator[Picture]:
    """Frames in order, shrunk so that the shorter side is at most `short`.

    All of them, or only those in `wanted`.
    """
    reformatter = VideoReformatter()
    try:
        with av.open(str(path)) as container:
            if not container.streams.video:
                raise _unreadable(path, "it has no video track")
            stream = container.streams.video[0]
            stream.codec_context.thread_type = "AUTO"
            base = Fraction(str(stream.time_base))
            first: int | None = None
            for index, frame in enumerate(container.decode(stream)):
                first = frame.pts or 0 if first is None else first
                if wanted is not None and index not in wanted:
                    continue
                time = float(((frame.pts or 0) - first) * base)
                yield Picture(index, time, upright(reformatter, frame, short), frame)
    except FFmpegError as error:
        raise _unreadable(path, str(error)) from error


def upright(reformatter: VideoReformatter, frame: VideoFrame, short: int) -> np.ndarray:
    scale = min(1.0, short / min(frame.width, frame.height))
    size = max(2, round(frame.width * scale)), max(2, round(frame.height * scale))
    image = to_rgb(reformatter, frame, "bgr24", size)
    turn = TURNS.get(frame.rotation % 360)
    return image.copy() if turn is None else np.asarray(cv2.rotate(image, turn), np.uint8)


def _unreadable(path: Path, reason: str) -> CaiError:
    return CaiError(
        "E001", f"{path.name} cannot be read as video: {reason}.", fix="check that the file plays"
    )


def scan(path: Path) -> Scan:
    times: list[float] = []
    thumbs: list[np.ndarray] = []
    hists: list[np.ndarray] = []
    light: list[tuple[float, float, float]] = []
    same: list[float] = [0.0]
    moves: list[tuple[float, ...]] = [(0.0,) * 5]
    noise: list[float] = []
    text: list[tuple[int, list[Line]]] = []
    size, hdr = (0, 0), False
    flow = cv2.DISOpticalFlow.create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)
    fine = VideoReformatter()
    before: np.ndarray | None = None
    small_before: np.ndarray | None = None
    next_text = 0.0
    for picture in pictures(path, SHORT):
        image, frame = picture.image, picture.frame
        if not times:
            size = frame.width, frame.height
            if frame.rotation % 180:
                size = size[1], size[0]
            hdr = int(frame.color_trc) in _HDR
        times.append(picture.time)
        thumbs.append(cv2.resize(image, (_THUMB, _THUMB), interpolation=cv2.INTER_AREA))
        counts = cv2.calcHist([image], [0, 1, 2], None, [8, 8, 8], [0, 256] * 3).ravel()
        hists.append(np.sqrt(counts / counts.sum()).astype(np.float32))
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        low, high = np.percentile(gray, (2, 98))
        light.append((float(low), float(gray.mean()), float(high)))
        scale = _FLOW / min(gray.shape)
        shape = round(gray.shape[1] * scale), round(gray.shape[0] * scale)
        small = cv2.resize(gray, shape, interpolation=cv2.INTER_AREA)
        if before is not None and small_before is not None:
            same.append(cv2.norm(image, before, cv2.NORM_L1) / image.size)
            still = same[-1] < 0.05  # a repeated frame
            moves.append((0.0,) * 5 if still else _movement(flow, small_before, small))
        before, small_before = image, small
        if picture.time >= next_text - 1e-6:
            text.append((picture.index, lines(upright(fine, frame, _FINE))))
            next_text = picture.time + 1 / _TEXT_RATE
        if picture.index % 25 == 12:
            noise += _noise(frame)
    if not times:
        raise _unreadable(path, "no frame decodes")
    gap = (times[-1] - times[0]) / (len(times) - 1) if len(times) > 1 else 1 / 30
    return Scan(
        size=size,
        fps=1 / max(gap, 1e-3),
        hdr=hdr,
        times=np.array(times),
        thumbs=np.stack(thumbs),
        hists=np.stack(hists),
        light=np.array(light),
        same=np.array(same),
        moves=np.array(moves),
        grain=float(np.median(noise)) if noise else 0.0,
        text=text,
    )


def _movement(flow: cv2.DISOpticalFlow, one: np.ndarray, other: np.ndarray) -> tuple[float, ...]:
    """How the whole picture moved, in widths, and the mean speed of its parts, in diagonals."""
    field_ = np.asarray(flow.calc(one, other, None))  # type: ignore[call-overload]
    height, width = one.shape
    speed = float(np.hypot(field_[..., 0], field_[..., 1]).mean()) / float(np.hypot(width, height))
    ys, xs = np.mgrid[4 : height - 4 : 9, 4 : width - 4 : 9]
    start = np.stack([xs.ravel(), ys.ravel()], axis=1).astype(np.float32)
    end = start + field_[ys.ravel(), xs.ravel()]
    # Flat parts of a picture have no movement that can be seen, so they do not get a say.
    detail = cv2.morphologyEx(one, cv2.MORPH_GRADIENT, np.ones((5, 5), np.uint8))
    kept = detail[ys.ravel(), xs.ravel()] > 10
    if kept.sum() < 8:
        return 0.0, 0.0, 0.0, 0.0, speed
    matrix, _ = cv2.estimateAffinePartial2D(start[kept], end[kept], ransacReprojThreshold=1.0)
    if matrix is None:
        return 0.0, 0.0, 0.0, 0.0, speed
    zoom = float(np.hypot(matrix[0, 0], matrix[1, 0]))
    turn = float(np.degrees(np.arctan2(matrix[1, 0], matrix[0, 0])))
    middle = np.array([width / 2, height / 2])
    shift = matrix[:, :2] @ middle + matrix[:, 2] - middle
    return (
        float(shift[0]) / width, float(shift[1]) / width, float(np.log(max(zoom, 1e-3))), turn,
        speed,
    )  # fmt: skip


def _noise(frame: VideoFrame) -> list[float]:
    """Grain in the flattest parts of a full-size frame, as a standard deviation out of 255."""
    if frame.format.name not in ("yuv420p", "yuvj420p", "nv12", "yuv422p", "yuv444p"):
        return []
    plane = frame.planes[0]
    luma = np.frombuffer(plane, np.uint8).reshape(-1, plane.line_size)[
        : frame.height, : frame.width
    ]
    found: list[tuple[float, float]] = []
    for y in range(0, frame.height - 64, max(64, frame.height // 8)):
        for x in range(0, frame.width - 64, max(64, frame.width // 6)):
            part = luma[y : y + 64, x : x + 64]
            mean = float(part.mean())
            if 25 < mean < 225:  # there is no grain left where it is clipped
                kernel = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
                edges = cv2.filter2D(part, cv2.CV_32F, kernel)
                sigma = float(np.abs(edges[1:-1, 1:-1]).mean()) * np.sqrt(np.pi / 2) / 6
                found.append((float(cv2.GaussianBlur(part, (0, 0), 3).std()), sigma))
    found.sort()
    return [sigma for _, sigma in found[: max(1, len(found) // 4)]]
