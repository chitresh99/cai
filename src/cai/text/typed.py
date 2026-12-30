"""Where everything goes in a caption that is written as it is said."""

from collections.abc import Sequence
from typing import NamedTuple

from cai.text.layout import Piece

TYPED_LEAD = 0.13  # seconds that the block is there before its word
PLATE = (14, 6, 5, 160)  # BGRA, dark enough to read white on a crowd

Bar = tuple[float, float, int, int]  # left, top, width and height


class TypedLine(NamedTuple):
    said: list[int]  # which words can be read
    shift: float  # keeps the line in the middle as it grows
    plate: Bar
    corners: list[Bar]
    block: list[Bar]  # one, or none


def typed(
    units: Sequence[Piece],
    wide: Sequence[float],
    starts: Sequence[int],
    now: int,
    lead: int,
    size: float,
) -> list[TypedLine]:
    """Each line that has a word or the block, `now` being a frame, like `starts`."""
    lines: list[TypedLine] = []
    for y in dict.fromkeys(unit.y for unit in units):
        orders = [order for order, unit in enumerate(units) if unit.y == y]
        said = [order for order in orders if starts[order] <= now]
        shown = [order for order in orders if starts[order] <= now + lead]
        if not shown:
            continue

        def end(order: int) -> float:
            return units[order].pivot[0] + wide[order] / 2

        left = units[orders[0]].pivot[0] - wide[orders[0]] / 2
        shift = (end(orders[-1]) - end(shown[-1])) / 2
        middle = units[orders[0]].pivot[1]
        x, across = left + shift, end(shown[-1]) - left
        pad, tall = 0.4 * size, 0.8 * size
        plate = x - pad, middle - tall, round(across + 2 * pad), round(2 * tall)
        thick, reach = max(2, round(0.04 * size)), round(0.28 * size)
        corners: list[Bar] = []
        for right in (False, True):
            for low in (False, True):
                a = plate[0] + (plate[2] if right else 0)
                b = plate[1] + (plate[3] if low else 0)
                corners.append(
                    (a - (reach if right else 0), b - (thick if low else 0), reach, thick)
                )
                corners.append(
                    (a - (thick if right else 0), b - (reach if low else 0), thick, reach)
                )
        block: list[Bar] = []
        if len(shown) > len(said):
            order = shown[-1]
            high = round(1.05 * size)
            start = units[order].pivot[0] - wide[order] / 2 + shift
            block.append((start, middle - high / 2, max(2, round(wide[order])), high))
        lines.append(TypedLine(said, shift, plate, corners, block))
    return lines
