"""Text animations. Each says how one unit looks, given how far it has arrived."""

import math
import random
from collections.abc import Callable
from dataclasses import dataclass

from cai import ease


@dataclass(frozen=True)
class Look:
    """How a unit differs from its place at rest. Distances are in text sizes."""

    x: float = 0
    y: float = 0
    wide: float = 1
    tall: float = 1
    opacity: float = 1
    blur: float = 0
    fill: float = 1  # below 1, an outline shows instead
    split: float = 0  # distance between the colours
    scrambled: bool = False
    color: tuple[int, int, int, int] | None = None  # instead of its own, as BGRA


@dataclass(frozen=True)
class Unit:
    """What an animation may depend on besides progress."""

    order: int
    frame: int  # since the layer began
    fps: float
    seed: str

    def random(self, label: str) -> random.Random:
        """The same for two frames at 30 fps, so that jumps can be seen."""
        step = int(self.frame / self.fps * 15)
        return random.Random(f"{self.seed}/{label}/{self.order}/{step}")


REST = Look()


def fade(t: float, unit: Unit) -> Look:
    return Look(opacity=t)


def rise(t: float, unit: Unit) -> Look:
    return Look(y=0.7 * (1 - ease.out_expo(t)), opacity=min(1, 2.5 * t))


def drop(t: float, unit: Unit) -> Look:
    return Look(y=-1.1 * (1 - ease.out_bounce(t)), opacity=min(1, 4 * t))


def slam(t: float, unit: Unit) -> Look:
    if t < 0.6:  # falling towards the screen, then a small squash as it lands
        size = 2.6 - 1.6 * (t / 0.6) ** 2
    else:
        size = 1 - 0.07 * math.sin(math.pi * (t - 0.6) / 0.4)
    return Look(wide=size, tall=size, opacity=min(1, 3 * t))


def pop(t: float, unit: Unit) -> Look:
    size = max(0.02, ease.out_back(t))
    return Look(wide=size, tall=size, opacity=min(1, 5 * t))


def slide(t: float, unit: Unit) -> Look:
    return Look(x=-1.5 * (1 - ease.out_expo(t)), opacity=min(1, 2.5 * t))


def type_(t: float, unit: Unit) -> Look:
    return REST


def scramble(t: float, unit: Unit) -> Look:
    return Look(scrambled=t < 1)


def flip(t: float, unit: Unit) -> Look:
    return Look(tall=max(0.02, math.sin(math.pi / 2 * ease.out_cubic(t))), opacity=min(1, 4 * t))


def stretch(t: float, unit: Unit) -> Look:
    left = 1 - ease.out_expo(t)
    return Look(wide=1 - 0.35 * left, tall=1 + 2.2 * left, opacity=min(1, 4 * t))


def blur_in(t: float, unit: Unit) -> Look:
    left = 1 - ease.out_cubic(t)
    return Look(wide=1 + 0.1 * left, tall=1 + 0.1 * left, opacity=min(1, 1.6 * t), blur=0.22 * left)


def wave(t: float, unit: Unit) -> Look:
    turn = 1.1 * unit.frame / unit.fps - 0.08 * unit.order
    return Look(y=0.12 * math.sin(2 * math.pi * turn), opacity=t)


def outline_fill(t: float, unit: Unit) -> Look:
    return Look(opacity=min(1, 4 * t), fill=min(1, max(0, (t - 0.45) / 0.55)))


def glitch_in(t: float, unit: Unit) -> Look:
    if t >= 1:
        return REST
    chance = unit.random("glitch")
    left = 1 - t
    return Look(
        x=chance.uniform(-0.35, 0.35) * left,
        y=chance.uniform(-0.08, 0.08) * left,
        wide=1 + chance.uniform(-0.15, 0.3) * left,
        opacity=0.0 if chance.random() < 0.25 * left else 1.0,
        split=(0.04 + 0.12 * chance.random()) * left,
    )


def glide(t: float, unit: Unit) -> Look:
    left = (1 - t) ** 3
    return Look(x=0.5 * left, opacity=min(1, 1.6 * t), blur=0.14 * left)


LOOKS: dict[str, Callable[[float, Unit], Look]] = {
    "fade": fade,
    "rise": rise,
    "drop": drop,
    "slam": slam,
    "pop": pop,
    "slide": slide,
    "type": type_,
    "scramble": scramble,
    "flip": flip,
    "stretch": stretch,
    "blur_in": blur_in,
    "wave": wave,
    "outline_fill": outline_fill,
    "glitch_in": glitch_in,
    "glide": glide,
}
