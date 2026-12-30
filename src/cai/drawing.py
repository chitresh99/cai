"""A layer drawn by code. It only records what the edit asked for."""

from collections.abc import Mapping, Sequence
from typing import Any

from cai.checks import color
from cai.filters import FxCall
from cai.layer import Layer
from cai.plan import Layer as Compiled
from cai.plan import Source
from cai.registry import Entry, settle


class DrawClip(Layer):
    """A picture the size of the frame, drawn by a generator or by a function of the edit's."""

    def __init__(
        self, entry: Entry, at: float, until: float, z: float, name: str, given: Mapping[str, Any]
    ) -> None:
        super().__init__(at, until, z, name)
        values = settle(entry, given, self.at, self.until)
        self.call = FxCall(
            entry.name, entry, self.at, self.until, True, True, values, self.location
        )
        # A picture that fills the frame has to go on filling it when it moves, as a clip does.
        self.solid = entry.opaque and not any(_see_through(value) for value in values.values())
        self.edges = "cover" if self.solid else "show"

    def follow(
        self,
        layers: Sequence[Compiled],
        sources: Sequence[Source],
        size: tuple[int, int],
        first: int,
    ) -> None:
        """Called when all that lies beneath is known, for drawings that depend on it."""


def _see_through(value: object) -> bool:
    if not isinstance(value, str) or not value.startswith("#"):
        return False
    return any(color("colors", one)[3] < 255 for one in value.replace(",", " ").split())
