"""A still picture in the sizes and colours it is shown in, each of them made once."""

import cv2
import numpy as np

from cai.engine.arena import Arena
from cai.looks.apply import apply_colors
from cai.plan import Steps


class Still:
    """Smaller copies are each half the one before. Only a copy that is used is coloured."""

    def __init__(self, image: np.ndarray, colors: Steps, arena: Arena) -> None:
        self._sizes = [image]
        self._colors, self._arena = colors, arena
        self._done: dict[int, np.ndarray] = {}

    def at(self, level: int) -> np.ndarray:
        while len(self._sizes) <= level:
            last = self._sizes[-1]
            size = last.shape[1] // 2, last.shape[0] // 2
            self._sizes.append(np.asarray(cv2.resize(last, size, interpolation=cv2.INTER_AREA)))
        if not self._colors:
            return self._sizes[level]
        if level not in self._done:
            plain = np.ascontiguousarray(self._sizes[level])
            self._done[level] = np.empty_like(plain)
            apply_colors(plain, self._colors, self._done[level], self._arena)
        return self._done[level]
