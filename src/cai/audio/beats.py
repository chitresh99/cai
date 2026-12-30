"""Find onsets, tempo, beats and energy. Results are cached for each file."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from cai.audio.decode import RATE, read
from cai.audio.names import BANDS
from cai.engine import cache
from cai.files import complete

HOP = 240  # 5 ms
STEP = HOP / RATE
_SIZE = 1024
_LEVEL_EVERY = 2  # level curves need only 10 ms steps


@dataclass(frozen=True, slots=True)
class Analysis:
    """Everything known about a track. Times are seconds from the start of the file."""

    duration: float
    bpm: float
    confidence: float  # 0 to 1. Below 0.6 the beats should not be trusted
    beats: list[float]
    downbeats: list[float]
    onsets: list[tuple[float, float]]  # time and strength, where 1 is a strong hit
    levels: dict[str, list[float]]  # 0 to 1 every `level_step` seconds, for each band
    level_step: float = STEP * _LEVEL_EVERY


def analyse(path: Path) -> Analysis:
    key = cache.key_of(cache.identify(path), cache.code_version("audio"))
    entry = cache.entry("beats", key, ".json")
    if cache.find(entry):
        return Analysis(**json.loads(entry.read_text()))
    found = study(read(path))
    with complete(entry) as partial:
        partial.write_text(json.dumps(asdict(found)))
    return found


def study(sound: np.ndarray) -> Analysis:
    mono = sound.mean(axis=0)
    flux, low, levels = _spectrum(mono)
    onsets = _onsets(flux)
    # Busy music hits as hard between beats as on them. The bass tells the two apart.
    beats, bpm, confidence = _beats(flux + 0.5 * low)
    return Analysis(
        duration=mono.size / RATE,
        bpm=round(bpm, 3),
        confidence=round(confidence, 3),
        beats=[round(float(t), 5) for t in beats],
        downbeats=[round(float(t), 5) for t in _downbeats(beats, low)],
        onsets=onsets,
        levels=levels,
    )


def _spectrum(mono: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict[str, list[float]]]:
    """Rises in energy over time, in all bands and in the bass, and the level of each band."""
    pitch = np.fft.rfftfreq(_SIZE, 1 / RATE)
    edges = np.concatenate([[30, 90], np.geomspace(180, 16000, 22)])
    bins = np.searchsorted(pitch, edges)
    window = np.hanning(_SIZE + 1)[:-1].astype(np.float32)
    padded = np.pad(mono, (_SIZE // 2, _SIZE))
    count = mono.size // HOP + 1
    frames = np.lib.stride_tricks.sliding_window_view(padded, _SIZE)[::HOP][:count]
    bands = np.empty((count, len(edges) - 1), np.float32)
    level = {name: np.empty(count, np.float32) for name in BANDS}
    limits = {name: np.searchsorted(pitch, pair) for name, pair in BANDS.items()}
    for first in range(0, count, 2000):  # in parts, so a long song does not fill memory
        part = np.abs(np.fft.rfft(frames[first : first + 2000] * window)) ** 2
        bands[first : first + 2000] = np.add.reduceat(part, bins, axis=1)[:, :-1]
        for name, (a, b) in limits.items():
            level[name][first : first + 2000] = part[:, max(a, 1) : b].sum(axis=1)

    loud = np.log10(1 + bands / max(float(bands.max()), 1e-12) * 1e5)
    rise = np.zeros_like(loud)
    rise[2:] = np.maximum(0, loud[2:] - loud[:-2])
    flux = rise.mean(axis=1)
    return flux, rise[:, :3].mean(axis=1), {name: _level(power) for name, power in level.items()}


def _level(power: np.ndarray) -> list[float]:
    """A smooth 0 to 1 envelope that rises at once and falls over about 0.15 seconds."""
    size = np.sqrt(power)
    size = size / max(float(np.percentile(size, 98)), 1e-9)
    if power.max() < 1e-6:
        return [0.0] * len(size[::_LEVEL_EVERY])
    out: list[float] = []
    held = 0.0
    for value in np.maximum.reduceat(size, np.arange(0, size.size, _LEVEL_EVERY)):
        held = max(min(1.0, float(value)), held * 0.935)
        out.append(round(held, 3))
    return out


def _smooth(values: np.ndarray, seconds: float) -> np.ndarray:
    size = 2 * round(seconds / STEP / 2) + 1
    return np.convolve(np.pad(values, size // 2, mode="edge"), np.ones(size) / size, mode="valid")


def _peak_time(flux: np.ndarray, i: int) -> float:
    """The moment of a peak, between steps. The rise is measured over two steps, so centre it."""
    before, here, after = flux[i - 1], flux[i], flux[i + 1]
    bend = before - 2 * here + after
    shift = 0.5 * (before - after) / bend if bend < 0 else 0.0
    return float((i - 1 + shift) * STEP) + _LATE


_LATE = 0.006  # a rise is seen before its onset; measured on generated drums and clicks


def _onsets(flux: np.ndarray) -> list[tuple[float, float]]:
    if flux.max() < 1e-4:
        return []
    above = flux - 1.5 * _smooth(flux, 0.4)
    reach = round(0.03 / STEP)
    padded = np.pad(flux, reach)
    highest = np.lib.stride_tricks.sliding_window_view(padded, 2 * reach + 1).max(axis=1)
    peaks = np.flatnonzero((flux == highest) & (above > 0.1 * flux.max()))
    peaks = peaks[(peaks > 0) & (peaks < flux.size - 1)]
    if not peaks.size:
        return []
    strong = np.percentile(flux[peaks], 80)
    return [
        (round(max(0.0, _peak_time(flux, int(i))), 5), round(float(flux[i] / strong), 3))
        for i in peaks
    ]


def _beats(flux: np.ndarray) -> tuple[np.ndarray, float, float]:
    clean = np.maximum(0, flux - _smooth(flux, 0.5))
    if clean.max() < 1e-4 or clean.size * STEP < 2:
        return np.array([]), 0.0, 0.0
    clean = clean / clean.std()
    period = _period(clean)
    marks = _track(clean, period)
    padded = np.pad(flux, 1)
    times = np.array([_peak_time(padded, _nearest(clean, int(m)) + 1) - STEP for m in marks])
    times, period = _straighten(times, period * STEP)
    times = times[(times >= -0.005) & (times < flux.size * STEP)]
    return np.maximum(times, 0), 60 / period, _confidence(clean, times, period)


def _nearest(clean: np.ndarray, mark: int) -> int:
    first = max(0, mark - 6)
    part = clean[first : mark + 7]
    return first + int(part.argmax()) if part.max() > 0 else mark


def _period(clean: np.ndarray) -> float:
    """The most likely beat length in steps, preferring tempos near 120."""
    size = 1 << int(np.ceil(np.log2(2 * clean.size)))
    wide = np.convolve(clean, np.hanning(9), mode="same")
    match = np.fft.irfft(np.abs(np.fft.rfft(wide, size)) ** 2)[: clean.size]
    lags = np.arange(round(60 / 200 / STEP), min(round(60 / 55 / STEP), clean.size // 2))
    score = np.zeros(lags.size)
    for multiple, weight in ((1, 1.0), (2, 0.6), (4, 0.4)):  # a real beat also fits longer spans
        reach = lags * multiple
        inside = reach < match.size
        score[inside] += weight * match[reach[inside]] / (1 - reach[inside] / clean.size)
    tempo = 60 / (lags * STEP)
    score *= np.exp(-0.5 * (np.log2(tempo / 120) / 0.9) ** 2)
    return float(lags[score.argmax()])


def _track(clean: np.ndarray, period: float) -> np.ndarray:
    """Dynamic programming: the chain of strong moments spaced most like the period."""
    gaps = np.arange(round(period / 2), round(period * 2) + 1)
    cost = -100 * np.log(gaps / period) ** 2
    near = np.convolve(clean, np.hanning(7), mode="same")
    total = near.copy()
    previous = np.full(clean.size, -1)
    for i in range(gaps[0], clean.size):
        options = i - gaps
        usable = options >= 0
        scores = total[options[usable]] + cost[usable]
        best = int(scores.argmax())
        if scores[best] > 0:
            total[i] += scores[best]
            previous[i] = options[usable][best]
    last = total.size - round(period) + int(total[-round(period) :].argmax())
    marks = [last]
    while previous[marks[-1]] >= 0:
        marks.append(int(previous[marks[-1]]))
    return np.array(marks[::-1])


def _straighten(times: np.ndarray, period: float) -> tuple[np.ndarray, float]:
    """Most music keeps an exact tempo. When this does, use the exact grid it follows."""
    if times.size < 8:
        return times, period
    gap = float(np.median(np.diff(times)))
    numbers = np.concatenate([[0], np.cumsum(np.maximum(1, np.round(np.diff(times) / gap)))])
    keep = np.ones(times.size, bool)
    slope, start = gap, times[0]
    error = np.zeros(times.size)
    for _ in range(5):
        slope, start = np.polyfit(numbers[keep], times[keep], 1)
        error = np.abs(times - (start + slope * numbers))
        keep = error <= max(0.01, 2 * float(np.median(error)))
    if float(np.median(error)) > 0.012 or keep.mean() < 0.6:
        return times, gap
    first = -int((start + 0.005) // slope)
    return start + slope * np.arange(first, int(numbers[-1]) + 2), float(slope)


def _confidence(clean: np.ndarray, times: np.ndarray, period: float) -> float:
    """How far onsets favour the beats over the moments between them."""

    def strength(moments: np.ndarray) -> np.ndarray:
        middle = np.round(moments / STEP).astype(int)
        spots = middle[:, None] + np.arange(-3, 6)
        return clean[np.clip(spots, 0, clean.size - 1)].max(axis=1)

    if times.size < 4:
        return 0.0
    on = strength(times)
    off = np.concatenate([strength(times + period * part) for part in (0.3, 0.4, 0.6, 0.7)])
    present = float((on > 1).mean())
    contrast = float((on.mean() - off.mean()) / max(on.mean() + off.mean(), 1e-9))
    return float(np.clip(contrast * 1.25, 0, 1) * np.clip(present * 1.2, 0, 1))


def _downbeats(beats: np.ndarray, low: np.ndarray) -> np.ndarray:
    """Every fourth beat, choosing the set with the most bass arriving on it."""
    if beats.size < 4:
        return beats[:1]
    spots = np.round(beats / STEP).astype(int)[:, None] + np.arange(-3, 6)
    weight = low[np.clip(spots, 0, low.size - 1)].max(axis=1)
    phase = max(range(4), key=lambda k: float(weight[k::4].mean()))
    return beats[phase::4]
