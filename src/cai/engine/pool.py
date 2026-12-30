"""Frame memory. Every buffer is made once and handed out again by name."""

import numpy as np


class FramePool:
    """Reused arrays. Contents are whatever was left there, so overwrite all of it."""

    def __init__(self) -> None:
        self._buffers: dict[tuple[str, type, tuple[int, ...]], np.ndarray] = {}

    def get(self, name: str, *shape: int, kind: type = np.uint8) -> np.ndarray:
        key = (name, kind, shape)
        if key not in self._buffers:
            self._buffers[key] = np.empty(shape, kind)
        return self._buffers[key]
