"""Sound effects made from code. Each is always the same, sample for sample."""

from collections.abc import Callable
from functools import lru_cache

import numpy as np

from cai.audio.decode import RATE
from cai.audio.names import SOUNDS


def _time(seconds: float) -> np.ndarray:
    return np.arange(round(seconds * RATE)) / RATE


def _noise(count: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal((2, count))


def _tone(frequency: np.ndarray) -> np.ndarray:
    """A sine whose pitch follows `frequency`, sample by sample."""
    return np.sin(2 * np.pi * np.cumsum(frequency) / RATE)


def _sweep(
    noise: np.ndarray, centre: Callable[[np.ndarray], np.ndarray], width: float
) -> np.ndarray:
    """Noise through a band that moves. `centre` maps progress 0 to 1 onto hertz."""
    size, hop = 1024, 256
    count = noise.shape[1]
    padded = np.pad(noise, ((0, 0), (size, size)))
    window = np.hanning(size + 1)[:-1]
    pitch = np.maximum(np.fft.rfftfreq(size, 1 / RATE), 1)
    starts = np.arange(0, padded.shape[1] - size, hop)
    middles = centre(np.clip((starts - size / 2) / count, 0, 1))
    out = np.zeros_like(padded)
    for start, middle in zip(starts, middles, strict=True):
        shape = np.exp(-0.5 * (np.log2(pitch / middle) / width) ** 2)
        part = np.fft.irfft(np.fft.rfft(padded[:, start : start + size] * window) * shape, size)
        out[:, start : start + size] += part * window
    return out[:, size:-size]


def _whoosh(seconds: float) -> np.ndarray:
    u = _time(seconds) / seconds
    swell = np.where(u < 0.6, (u / 0.6) ** 2.5, ((1 - u) / 0.4) ** 2)
    air = _sweep(_noise(u.size, 1), lambda p: 300 + 2600 * np.sin(np.pi * p**0.8) ** 2, 0.8)
    pan = np.stack([np.cos(u * np.pi / 2), np.sin(u * np.pi / 2)]) * 0.6 + 0.4
    return air * swell * pan


def _impact(seconds: float) -> np.ndarray:
    t = _time(seconds)
    body = _tone(45 + 110 * np.exp(-t * 30)) * np.exp(-t * 5 / seconds)
    hit = _sweep(_noise(t.size, 2), lambda p: 1800 * np.exp(-p * 5) + 120, 1.2)
    hit *= np.exp(-t * 14 / seconds) / np.abs(hit).max()
    return np.tanh(1.6 * (body + 0.7 * hit))


def _riser(seconds: float) -> np.ndarray:
    u = _time(seconds) / seconds
    air = _sweep(_noise(u.size, 3), lambda p: 250 * 2 ** (5 * p), 0.7)
    air /= np.abs(air).max()
    pitch = 110 * 2 ** (3 * u**1.5)
    tone = sum(_tone(pitch * n) / n for n in (1, 2, 3))
    cut = np.minimum(1, (1 - u) * seconds / 0.01)
    return (air + 0.25 * tone) * u**2 * cut


def _sub_drop(seconds: float) -> np.ndarray:
    t = _time(seconds)
    low = _tone(32 + 60 * np.exp(-t * 3 / seconds))
    return (
        np.tanh(1.5 * low) * np.minimum(1, t / 0.005) * (1 - t / seconds) ** 1.5 * np.ones((2, 1))
    )


def _click(seconds: float) -> np.ndarray:
    t = _time(seconds)
    return np.cos(2 * np.pi * 2400 * t) * np.exp(-t * 900) * np.ones((2, 1))


def _glitch(seconds: float) -> np.ndarray:
    t = _time(seconds)
    rng = np.random.default_rng(5)
    out = np.zeros((2, t.size))
    first = 0
    while first < t.size:
        last = min(t.size, first + int(rng.uniform(0.008, 0.04) * RATE))
        kind = rng.integers(3)
        if kind == 0:
            square = np.sign(np.sin(2 * np.pi * rng.uniform(120, 2400) * t[first:last]))
            out[:, first:last] = square * 0.5
        elif kind == 1:
            step = int(rng.integers(8, 40))
            held = np.repeat(rng.uniform(-1, 1, (2, (last - first) // step + 1)), step, axis=1)
            out[:, first:last] = held[:, : last - first]
        first = last
    return out


def _shutter(seconds: float) -> np.ndarray:
    t = _time(seconds)
    out = np.zeros((2, t.size))
    for start, size, seed in ((0.0, 1.0, 6), (0.45 * seconds, 0.7, 7)):
        since = t - start
        burst = np.where(since >= 0, np.exp(-np.maximum(since, 0) * 220), 0) * size
        out += _sweep(_noise(t.size, seed), lambda p: np.full_like(p, 3200), 0.9) * burst
    return out


def _tape_stop(seconds: float) -> np.ndarray:
    u = _time(seconds) / seconds
    pitch = 220 * (1 - u) ** 1.6 + 8
    tone = sum(_tone(pitch * n) / n for n in (1, 1.5, 2, 3))
    return tone * (1 - u) ** 0.7 * np.minimum(1, u * seconds / 0.005) * np.ones((2, 1))


_MAKERS = {
    "whoosh": _whoosh,
    "impact": _impact,
    "riser": _riser,
    "sub_drop": _sub_drop,
    "click": _click,
    "glitch": _glitch,
    "shutter": _shutter,
    "tape_stop": _tape_stop,
}
assert _MAKERS.keys() == SOUNDS.keys()


@lru_cache(maxsize=64)
def make(name: str, seconds: float) -> tuple[np.ndarray, int]:
    """The sound with its highest peak at half scale, and the index of its loudest point."""
    sound = _MAKERS[name](seconds).astype(np.float32)
    sound *= 0.5 / np.abs(sound).max()
    sound.setflags(write=False)
    if name in ("click", "impact", "shutter"):  # these start with the hit
        return sound, int(np.abs(sound).max(axis=0)[: RATE // 50].argmax())
    power = np.convolve((sound**2).sum(axis=0), np.ones(961) / 961, mode="same")
    return sound, int(power.argmax())
