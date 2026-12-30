"""Camera moves: punch, shake, drift, push, pulse, spin and whip.

Each gives an offset, a zoom and a turn for any moment, so nothing depends on earlier frames.
"""

import math
import random
from dataclasses import dataclass, field
from functools import lru_cache
from typing import NamedTuple

from cai.ease import in_out_cubic, out_cubic

DIRECTIONS = {"left": (-1, 0), "right": (1, 0), "up": (0, -1), "down": (0, 1)}


class Offset(NamedTuple):
    x: float = 0.0
    y: float = 0.0
    zoom: float = 1.0
    angle: float = 0.0  # degrees, clockwise


STILL = Offset()


@dataclass(frozen=True, slots=True)
class Punch:
    at: float
    amount: float
    decay: float

    def offset(self, time: float) -> Offset:
        """`time` is measured from `at`."""
        if not 0 <= time < self.decay:
            return STILL
        return Offset(zoom=1 + self.amount * (1 - time / self.decay) ** 3)


@dataclass(frozen=True, slots=True)
class Shake:
    at: float
    amount: float  # pixels
    decay: float
    seed: str = field(kw_only=True)

    def offset(self, time: float) -> Offset:
        if not 0 <= time < self.decay:
            return STILL
        size = self.amount * (1 - time / self.decay) ** 2
        x, y, turn = _wander(self.seed, time * 12)
        return Offset(size * x, size * y, 1.0, size * turn / 40)


@dataclass(frozen=True, slots=True)
class Drift:
    at: float
    amount: float  # pixels
    seed: str = field(kw_only=True)

    def offset(self, time: float) -> Offset:
        x, y, turn = _wander(self.seed, time * 0.7)
        return Offset(self.amount * x, self.amount * y, 1.0, self.amount * turn / 40)


@dataclass(frozen=True, slots=True)
class Push:
    at: float
    amount: float
    length: float

    def offset(self, time: float) -> Offset:
        progress = min(1.0, max(0.0, time / self.length))
        if self.amount < 0:  # pull back, ending at the normal size
            return Offset(zoom=1 - self.amount * (1 - progress))
        return Offset(zoom=1 + self.amount * progress)


@dataclass(frozen=True, slots=True)
class Spin:
    at: float
    degrees: float
    duration: float

    def offset(self, time: float) -> Offset:
        if not 0 <= time < self.duration:
            return STILL
        return Offset(angle=self.degrees * (in_out_cubic(time / self.duration) - 1))


@dataclass(frozen=True, slots=True)
class Whip:
    at: float
    direction: str
    duration: float

    def travel(self, time: float) -> tuple[float, float]:
        """Offset in frame widths and heights. Two mirrored frames, so it starts where it ends."""
        if not 0 <= time < self.duration:
            return 0.0, 0.0
        left = 2 * (1 - out_cubic(time / self.duration))
        x, y = DIRECTIONS[self.direction]
        return -x * left, -y * left


Move = Punch | Shake | Drift | Push | Spin


def _wander(seed: str, position: float) -> tuple[float, float, float]:
    # The axes turn at different moments. Together they would only trace a line.
    return (
        noise(f"{seed}/x", position),
        noise(f"{seed}/y", position + 0.5),
        noise(f"{seed}/turn", position + 0.25),
    )


def noise(seed: str, position: float) -> float:
    """Smooth random movement between -1 and 1."""
    cell = math.floor(position)
    u = position - cell
    blend = u * u * u * (u * (6 * u - 15) + 10)
    before, after = _random(seed, cell), _random(seed, cell + 1)
    return before + (after - before) * blend


@lru_cache(maxsize=65536)
def _random(seed: str, cell: int) -> float:
    # Neighbours point opposite ways and never near zero, so a shake always moves.
    size = random.Random(f"{seed}/{cell}").uniform(0.5, 1.0)
    flip = random.Random(seed).choice((-1, 1))
    return size * flip * (-1 if cell % 2 else 1)
