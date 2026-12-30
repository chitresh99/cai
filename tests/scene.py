"""A small moving picture with sky, light, detail and strong colour, to try effects on."""

from pathlib import Path

import av
import cv2
import numpy as np
from av.video.frame import VideoFrame
from av.video.stream import VideoStream

from cai import Project

SIZE = (216, 384)  # a quarter of the project, so that effects have their usual proportions


def picture(index: int, night: bool) -> np.ndarray:
    width, height = SIZE
    down = np.linspace(0, 1, height)[:, None, None]
    top, bottom = ((60, 20, 10), (90, 30, 120)) if night else ((200, 130, 60), (150, 200, 240))
    image = np.repeat(np.array(top) * (1 - down) + np.array(bottom) * down, width, axis=1)
    image = np.ascontiguousarray(image.astype(np.uint8))
    cv2.circle(image, (150 - index * 2, 90), 26, (235, 250, 255), -1, cv2.LINE_AA)
    for i in range(6):
        left = i * 40 - index % 40
        tall = 60 + i * 37 % 90
        shade = (40 + 12 * i, 40, 30 + 25 * (i % 3))
        cv2.rectangle(image, (left, height - tall), (left + 34, height), shade, -1)
        for row in range(height - tall + 8, height - 6, 14):
            cv2.rectangle(image, (left + 6, row), (left + 12, row + 6), (90, 220, 255), -1)
    cv2.putText(image, "cai", (20, 230), 0, 2.0, (40, 40, 230), 7, cv2.LINE_AA)
    return image


def film(path: Path, night: bool = False, frames: int = 40) -> None:
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264", rate=30, options={"crf": "8", "g": "12"})
        assert isinstance(stream, VideoStream)
        context = stream.codec_context
        context.width, context.height, context.pix_fmt = *SIZE, "yuv420p"
        for i in range(frames):
            frame = VideoFrame.from_ndarray(picture(i, night), format="bgr24")
            container.mux(stream.encode(frame))
        container.mux(stream.encode())


def project() -> Project:
    return Project(size=(864, 1536), fps=30, seed=5)
