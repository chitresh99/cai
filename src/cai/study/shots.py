"""Cuts, transitions, flashes, black frames and freezes, from a scan."""

from dataclasses import dataclass

import numpy as np

from cai.study.scan import Scan

_BLACK = 18


@dataclass(frozen=True)
class Cut:
    frame: int  # the first frame of the new shot, or the middle of a gradual change
    kind: str  # hard, flash or soft
    first: int  # the change begins after this frame
    end: int  # and is over by this one


def far(scan: Scan, a: np.ndarray | int, b: np.ndarray | int) -> np.ndarray:
    """How different frames are: their colours, and where those are. About 0 to 1.5."""
    colors = 1 - np.sum(scan.hists[a] * scan.hists[b], axis=-1)
    one, other = scan.thumbs[a].astype(np.int16), scan.thumbs[b].astype(np.int16)
    places = np.abs(one - other).mean(axis=(-1, -2, -3)) / 255
    return colors * 0.6 + places * 2


def find_cuts(scan: Scan) -> list[Cut]:
    count = len(scan.times)
    if count < 3:
        return []
    steps = np.zeros(count)
    steps[1:] = far(scan, np.arange(count - 1), np.arange(1, count))
    reach = max(3, round(scan.fps * 0.2))
    cuts: list[Cut] = []
    for i in range(3, count - 2):
        near = np.r_[steps[max(1, i - reach) : i], steps[i + 1 : i + 1 + reach]]
        usual = float(np.median(near)) if near.size else 0.0
        if steps[i] < 0.16 or steps[i] < 3 * usual or steps[i] < near.max(initial=0) * 0.999:
            continue
        # After a flash the picture before it comes back. After a cut it does not.
        later = np.arange(i, min(count, i + reach + 2))
        back = far(scan, np.full(len(later), i - 1), later)
        if len(later) > 2 and back[1:].min() < 0.4 * steps[i] and back[1:].min() < 0.14:
            continue
        cuts.append(_describe(scan, steps, i, usual, reach))
    cuts = _joined(scan, cuts)
    return sorted(cuts + _soft(scan, cuts), key=lambda cut: cut.frame)


def _joined(scan: Scan, cuts: list[Cut]) -> list[Cut]:
    """A burst of light between two shots starts and ends suddenly, but is one transition."""
    mean = scan.light[:, 1]
    made: list[Cut] = []
    for cut in cuts:
        last = made[-1] if made else None
        if last and cut.frame - last.frame <= scan.fps * 0.4:
            sides = max(mean[max(0, last.first - 1)], mean[min(cut.end + 1, len(mean) - 1)])
            if mean[last.frame : cut.frame].mean() > sides + 45:
                made[-1] = Cut((last.frame + cut.frame) // 2, "flash", last.first, cut.end)
                continue
        made.append(cut)
    return made


def _describe(scan: Scan, steps: np.ndarray, i: int, usual: float, reach: int) -> Cut:
    """How long the change around a cut goes on."""
    limit = max(0.05, 3 * usual, 0.12 * steps[i])
    first, end = i, i
    while first > 1 and i - first < reach and steps[first - 1] > limit:
        first -= 1
    while end + 1 < len(steps) and end - i < reach and steps[end + 1] > limit:
        end += 1
    if end - first < 3:
        return Cut(i, "hard", i - 1, i)
    bright = scan.light[first : end + 1, 1].max()
    around = max(scan.light[first - 1, 1], scan.light[min(end + 1, len(steps) - 1), 1])
    return Cut(i, "flash" if bright > around + 50 else "soft", first - 1, end)


def _soft(scan: Scan, hard: list[Cut]) -> list[Cut]:
    """Dissolves and the like: a change too slow to be seen from one frame to the next."""
    count = len(scan.times)
    half = max(3, round(scan.fps * 0.25))
    if count < 6 * half:
        return []
    middle = np.arange(half, count - half)
    across = np.zeros(count)
    across[middle] = far(scan, middle - half, middle + half)
    found: list[Cut] = []
    taken = [cut.frame for cut in hard]
    for i in np.argsort(-across):
        if across[i] < 0.2:
            break
        if any(abs(int(i) - other) <= 2 * half for other in taken):
            continue
        before, after = int(i) - 2 * half, int(i) + 2 * half
        if before < half or after >= count - half:
            continue
        # Movement goes on before and after. A transition has calm on both sides.
        if max(across[before - 1], across[after + 1]) > 0.4 * across[i]:
            continue
        if far(scan, before, after) < 0.5 * across[i]:
            continue  # the picture came back, so it was a flash or something passing
        taken.append(int(i))
        found.append(Cut(int(i), "soft", int(i) - half, int(i) + half))
    return found


def flash_frames(scan: Scan, cuts: list[Cut]) -> list[int]:
    """Frames where the picture jumps much brighter and falls back."""
    mean = scan.light[:, 1]
    reach = max(3, round(scan.fps * 0.3))
    found: list[int] = []
    for i in range(len(mean)):
        after = mean[i + 1 : i + 1 + reach]
        before = mean[max(0, i - 2) : i]
        cut = any(cut.first < i <= cut.frame + 1 for cut in cuts if cut.kind != "soft") or i == 0
        rises = cut or (before.size and mean[i] > before.min() + 45)
        falls = after.size and mean[i] > after.min() + 45 and mean[i] >= after.max(initial=0)
        if rises and falls and mean[i] > 120 and (not found or i - found[-1] > reach):
            found.append(i)
    return found


def runs(flags: np.ndarray, shortest: int) -> list[tuple[int, int]]:
    """Stretches of set flags, as first and one past the last."""
    edges = np.flatnonzero(np.diff(np.r_[False, flags, False].astype(np.int8)))
    pairs = zip(edges[::2], edges[1::2], strict=True)
    return [(int(a), int(b)) for a, b in pairs if b - a >= shortest]


def black(scan: Scan) -> list[tuple[int, int]]:
    return runs(scan.light[:, 2] <= _BLACK, 1)


def freezes(scan: Scan) -> list[tuple[int, int]]:
    still = (scan.same < 0.1) & (scan.light[:, 2] > _BLACK)
    still[0] = False
    return runs(still, max(4, round(scan.fps * 0.2)))
