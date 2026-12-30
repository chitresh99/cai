"""Likely camera moves inside each shot, from how the whole picture moved."""

import numpy as np

from cai.study.scan import Scan
from cai.study.shots import Cut

Mark = tuple[str, float, float]  # what, when in seconds, and how strong


def shots(scan: Scan, cuts: list[Cut]) -> list[tuple[int, int]]:
    edges = [0, *(cut.frame for cut in cuts), len(scan.times)]
    return [(a, b) for a, b in zip(edges, edges[1:], strict=False) if b > a]


def speeds(scan: Scan, cuts: list[Cut]) -> np.ndarray:
    """How fast the picture moves on each frame, in frame diagonals a second.

    Across a cut there is no movement to measure, so those frames are not numbers.
    """
    found = scan.moves[:, 4] * scan.fps
    found[0] = np.nan
    for cut in cuts:
        found[max(0, cut.first + 1) : cut.end + 1] = np.nan
    return found


def direction(scan: Scan, cuts: list[Cut]) -> str:
    """The way the picture mostly moves, or "mixed"."""
    keep = ~np.isnan(speeds(scan, cuts))
    moves = scan.moves[keep][:, :2]
    if not len(moves) or np.abs(moves).mean() < 1e-4:
        return "still"
    x, y = moves.mean(axis=0) / np.abs(moves).mean()
    if max(abs(x), abs(y)) < 0.5:
        return "mixed"
    if abs(x) > abs(y):
        return "right" if x > 0 else "left"
    return "down" if y > 0 else "up"


def marks(scan: Scan, cuts: list[Cut]) -> list[Mark]:
    found: list[Mark] = []
    for number, (first, end) in enumerate(shots(scan, cuts)):
        if number:  # skip what is still part of the transition
            first = max(first, cuts[number - 1].end if cuts[number - 1].kind == "soft" else first)
        if number < len(cuts) and cuts[number].kind == "soft":
            end = min(end, cuts[number].first + 1)
        if end - first >= 5:
            found += _punches(scan, first, end)
            found += _whips(scan, first, end)
            found += _shakes(scan, first, end)
            if not any(kind != "speed_ramp" and at >= scan.times[first] for kind, at, _ in found):
                found += _ramp(scan, first, end)  # other moves change the pace as well
    return sorted(found, key=lambda mark: mark[1])


def _punches(scan: Scan, first: int, end: int) -> list[Mark]:
    """A zoom that jumps in and settles back, quickly at first."""
    zoom = scan.moves[first:end, 2].copy()
    zoom[0] = 0  # across the cut
    reach = max(5, round(scan.fps * 0.3))
    found: list[Mark] = []
    i = 0
    while i < len(zoom) - 3:
        settle = zoom[i + 1 : i + 1 + reach]
        back = -float(settle.sum())
        early = -float(settle[: max(2, len(settle) // 3)].sum())
        falls = np.mean(settle[: len(settle) // 2 + 1] < 0.0005) > 0.7
        starts = i == 0 or zoom[i] > 0.02
        if starts and back > 0.035 and early > 0.45 * back and falls:
            found.append(("punch", float(scan.times[first + i]), round(np.expm1(back), 3)))
            i += len(settle)
        else:
            i += 1
    return found


def _whips(scan: Scan, first: int, end: int) -> list[Mark]:
    """Two frames or more that rush the same way."""
    across = scan.moves[first + 1 : end, :2]
    pace = np.hypot(across[:, 0], across[:, 1])
    found: list[Mark] = []
    i = 0
    while i < len(across) - 1:
        j = i
        while j < len(across) and pace[j] > 0.05 and across[i] @ across[j] > 0:
            j += 1
        if j - i >= 2:
            strength = float(np.hypot(*across[i:j].sum(axis=0)))
            found.append(("whip", float(scan.times[first + 1 + i]), round(strength, 3)))
        i = max(j, i + 1)
    return found


def _shakes(scan: Scan, first: int, end: int) -> list[Mark]:
    """Quick movement back and forth that gets nowhere."""
    across = scan.moves[first + 1 : end, :2]
    reach = max(6, round(scan.fps * 0.3))
    found: list[Mark] = []
    i = 0
    while i + reach // 2 < len(across):
        part = across[i : i + reach]
        paths = np.abs(part).sum(axis=0)
        axis = int(np.argmax(paths))
        path, net = float(paths[axis]), abs(float(part[:, axis].sum()))
        large = part[np.abs(part[:, axis]) > 0.002][:, axis]
        turns = int(np.sum(np.diff(np.sign(large)) != 0))
        if path > 0.03 and path > 2.5 * net and turns >= 3:
            found.append(("shake", float(scan.times[first + 1 + i]), round(path / len(part), 4)))
            i += reach
        else:
            i += 1
    return found


def _ramp(scan: Scan, first: int, end: int) -> list[Mark]:
    """Movement that ends up several times faster or slower than it began."""
    first += round(scan.fps * 0.2)  # past anything that arrives with the cut
    pace = scan.moves[first + 1 : end, 4] * scan.fps
    pace = pace[pace > 0]  # slowed footage repeats frames
    if len(pace) < scan.fps * 0.4:
        return []
    parts = [float(np.median(part)) for part in np.array_split(pace, 4)]
    low, high = min(parts), max(parts)
    if high < 0.15 or high < 3 * max(low, 1e-3):
        return []
    return [("speed_ramp", float(scan.times[first]), round(high / max(low, 0.01), 1))]
