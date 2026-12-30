"""What an effect is given besides the frame."""

import hashlib
from collections.abc import Callable, Hashable
from fractions import Fraction

import numpy as np

from cai.engine.arena import Arena


class Context:
    """The moment being drawn, and memory to draw it in."""

    def __init__(
        self,
        arena: Arena,
        size: tuple[int, int],
        scale: float,
        fps: Fraction,
        index: int,
        count: int,
        seed: str,
        opaque: bool,
        past: Callable[[int], np.ndarray] | None = None,
    ) -> None:
        self.size = size  # width and height of the frame, in its own pixels
        self.scale = scale  # frame pixels for each pixel of the project
        self.fps = float(fps)
        self.timeless = True  # until the effect asks what time it is
        self._moment = index  # below zero while a transition shows a clip before it starts
        self._count = count
        self.opaque = opaque  # whether the frame has no transparency
        self._arena, self._seed, self._past = arena, seed, past
        self._borrowed: list[np.ndarray] = []

    @property
    def index(self) -> int:
        """Frames since the effect began."""
        self.timeless = False
        return max(0, self._moment)

    @property
    def time(self) -> float:
        """Seconds since the effect began."""
        return self.index / self.fps

    @property
    def progress(self) -> float:
        """0 to 1 over the effect."""
        return min(1.0, self.index / max(1, self._count - 1))

    @property
    def step(self) -> float:
        """How much `progress` grows from one frame to the next."""
        return 1 / max(1, self._count - 1)

    def out(self) -> np.ndarray:
        """A frame to write the result to."""
        return self.scratch()

    def scratch(self, channels: int = 4, divide: int = 1, kind: type = np.uint8) -> np.ndarray:
        """Working memory, smaller by `divide`. One channel gives a two-dimensional array."""
        width, height = (max(1, side // divide) for side in self.size)
        shape = (height, width) if channels == 1 else (height, width, channels)
        made = self._arena.borrow(*shape, kind=kind)
        self._borrowed.append(made)
        return made

    def keep[T](self, key: Hashable, make: Callable[[], T]) -> T:
        """A table or texture made once. It may depend only on `key` and the frame size."""
        return self._arena.keep((make.__module__, key, self.size), make)

    def past(self, age: int) -> np.ndarray:
        """The frame `age` frames ago. Before the layer began, its first frame."""
        self.timeless = False
        if self._past is None:
            raise ValueError('this effect asks for earlier frames, so it needs "history="')
        return self._past(age)

    @property
    def rng(self) -> np.random.Generator:
        """The same numbers whenever this frame is drawn."""
        self.timeless = False
        return self._generator(f"frame/{self._moment}")

    def steady(self, rate: float) -> np.random.Generator:
        """Like `rng`, but it changes only `rate` times a second."""
        return self._generator(f"step/{int(self.time * rate + 1e-6)}")

    def fixed(self, label: object) -> np.random.Generator:
        """Numbers that stay the same for the whole effect."""
        return self._generator(f"fixed/{label}")

    def _generator(self, label: str) -> np.random.Generator:
        digest = hashlib.sha256(f"{self._seed}/{label}".encode()).digest()
        return np.random.Generator(np.random.PCG64(int.from_bytes(digest[:8], "big")))

    def finish(self, result: object) -> None:
        """Give back all working memory except the result."""
        for array in self._borrowed:
            if array is not result:
                self._arena.give_back(array)
        self._borrowed.clear()
