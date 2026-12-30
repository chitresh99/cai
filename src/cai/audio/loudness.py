"""Loudness as ITU-R BS.1770 defines it, and a limiter that keeps true peaks in check."""

import cv2
import numpy as np

from cai.audio.decode import RATE

_BLOCK = 1 << 17
_TAIL = 1 << 14  # longer than the filters ring
_HOP = RATE // 1000  # the limiter works in steps of a millisecond
_REACH = 5


def measure(sound: np.ndarray) -> float:
    """Integrated loudness in LUFS, or minus infinity for silence."""
    weighted = _weight(sound)
    step = RATE // 10
    count = max(4, -(-weighted.shape[1] // step))
    power = np.zeros(count)
    for i in range(count):
        part = weighted[:, i * step : (i + 1) * step]
        power[i] = float(np.sum(part.astype(np.float64) ** 2)) / step
    blocks = np.convolve(power, np.ones(4) / 4, mode="valid")  # 400 ms, three quarters shared
    loud = blocks[blocks > 10 ** ((-70 + 0.691) / 10)]
    if not loud.size:
        return -np.inf
    loud = loud[loud > loud.mean() / 10]
    return float(-0.691 + 10 * np.log10(loud.mean()))


def _weight(sound: np.ndarray) -> np.ndarray:
    """The K-weighting curve, applied as a spectrum, block by block."""
    size = _BLOCK + _TAIL
    z = np.exp(-2j * np.pi * np.arange(size // 2 + 1) / size)
    shelf = (1.53512485958697 - 2.69169618940638 * z + 1.19839281085285 * z**2) / (
        1 - 1.69065929318241 * z + 0.73248077421585 * z**2
    )
    low = (1 - 2 * z + z**2) / (1 - 1.99004745483398 * z + 0.99007225036621 * z**2)
    curve = (shelf * low).astype(np.complex64)
    out = np.zeros((2, sound.shape[1] + size), np.float32)
    for first in range(0, sound.shape[1], _BLOCK):
        spectrum = np.fft.rfft(sound[:, first : first + _BLOCK], size)
        out[:, first : first + size] += np.fft.irfft(spectrum * curve, size)
    return out[:, : sound.shape[1]]


def _peaks(sound: np.ndarray) -> np.ndarray:
    """The true peak in each millisecond, found between samples as well as on them."""
    count = -(-sound.shape[1] // _HOP)
    highest = np.zeros(count, np.float32)
    taps = np.arange(-12, 12)
    for channel in sound:
        for quarter in range(4):
            values = channel
            if quarter:
                position = taps + quarter / 4
                kernel = np.sinc(position) * np.cos(np.pi * position / 25) ** 2
                row = np.ascontiguousarray(channel)[None]
                values = cv2.filter2D(
                    row, -1, kernel.astype(np.float32)[None], borderType=cv2.BORDER_CONSTANT
                )[0]
            padded = np.zeros(count * _HOP, np.float32)
            padded[: values.size] = np.abs(values)
            np.maximum(highest, padded.reshape(count, _HOP).max(axis=1), out=highest)
    return highest


def true_peak(sound: np.ndarray) -> float:
    """In dBTP."""
    return float(20 * np.log10(max(1e-9, float(_peaks(sound).max(initial=0)))))


def _limit(sound: np.ndarray, ceiling: float) -> np.ndarray:
    """Turn down around peaks, starting just before them, so nothing passes the ceiling."""
    needed = np.minimum(1, ceiling / np.maximum(_peaks(sound), 1e-9))
    if needed.min() >= 1:
        return sound
    padded = np.pad(needed, 2 * _REACH, mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, 2 * _REACH + 1)
    # Averaging fewer steps than the minimum covers keeps every peak under the ceiling.
    lowest = windows.min(axis=1)
    kernel = np.ones(2 * _REACH - 1) / (2 * _REACH - 1)
    smooth = np.convolve(lowest, kernel, mode="same")[_REACH:-_REACH]
    middles = (np.arange(smooth.size) + 0.5) * _HOP
    gain = np.interp(np.arange(sound.shape[1]), middles, smooth)
    return sound * gain.astype(np.float32)


def normalise(sound: np.ndarray, target: float, peak: float = -1.0) -> np.ndarray:
    """Bring a mix to `target` LUFS with no true peak above `peak` dBTP."""
    ceiling = 10 ** ((peak - 0.1) / 20)  # a little room for the encoder
    for round_ in range(3):  # limiting lowers the loudness, so it can take a few rounds
        loudness = measure(sound)
        if not np.isfinite(loudness):
            return sound
        change = min(30.0, target - loudness)
        if round_ and abs(change) <= 0.05:
            break
        louder = sound * np.float32(10 ** (change / 20))
        sound = _limit(louder, ceiling)
        if sound is louder and change < 30:  # nothing was limited, so the target is met exactly
            break
    return sound
