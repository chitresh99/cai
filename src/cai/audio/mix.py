"""Place every sound to the sample, mix, set the loudness and encode."""

from pathlib import Path

import av
import numpy as np
from av.audio.frame import AudioFrame

from cai.audio.decode import RATE, read
from cai.audio.loudness import normalise
from cai.audio.synth import make
from cai.engine import cache
from cai.files import complete
from cai.plan import Plan, Sound

_FRAME = 1024  # samples in an AAC frame
_STEP = RATE // 100


def track(plan: Plan, span: tuple[int, int] | None = None) -> Path:
    """The finished sound of a plan, or of some of its frames, as an M4A file in the cache."""
    seconds = plan.frames / plan.fps
    key = cache.key_of(cache.code_version("audio"), plan.sounds, seconds, plan.loudness, span)
    path = cache.entry("audio", key, ".m4a")
    if not cache.find(path):
        whole = normalise(mix(plan), plan.loudness)  # as loud as it is in the whole video
        if span:
            first, end = (round(frame / plan.fps * RATE) for frame in span)
            whole = whole[:, first:end]
        _encode(whole, path)
    return path


def mix(plan: Plan) -> np.ndarray:
    """The sum of all sounds, before loudness."""
    length = round(plan.frames / plan.fps * RATE)
    parts = [_place(sound, length) for sound in plan.sounds]
    out = np.zeros((2, length), np.float32)
    for sound, part in zip(plan.sounds, parts, strict=True):
        if part is None:
            continue
        first, samples = part
        gain = np.float32(10 ** (sound.gain / 20)) * _fades(sound, first, samples.shape[1])
        for other, amount in sound.ducks:
            gain = gain * _duck(parts[other], amount, length)[first : first + samples.shape[1]]
        out[:, first : first + samples.shape[1]] += samples * gain
    return out


def _place(sound: Sound, length: int) -> tuple[int, np.ndarray] | None:
    """Where the sound begins in the mix, and its samples. None when none of it is heard."""
    if sound.effect:
        samples, peak = make(sound.effect, sound.length)
        first = round(sound.at * RATE) - (peak if sound.anchor == "peak" else 0)
    else:
        skip = round(sound.start * RATE)
        samples = read(Path(sound.path), sound.start + sound.length)
        samples = samples[:, skip : skip + round(sound.length * RATE)]
        first = round(sound.at * RATE)
    if first < 0:
        samples, first = samples[:, -first:], 0
    samples = samples[:, : max(0, length - first)]
    return (first, samples) if samples.shape[1] else None


def _fades(sound: Sound, first: int, count: int) -> np.ndarray:
    gain = np.ones(count, np.float32)
    for seconds, backwards in ((sound.fade_in, False), (sound.fade_out, True)):
        size = min(count, round(seconds * RATE))
        if size:
            ramp = np.sin(np.linspace(0, np.pi / 2, size, dtype=np.float32)) ** 2
            if backwards:
                gain[count - size :] *= ramp[::-1]
            else:
                gain[:size] *= ramp
    return gain


def _duck(voice: tuple[int, np.ndarray] | None, amount: float, length: int) -> np.ndarray:
    """A gain that drops to `amount` dB while the other sound can be heard."""
    if voice is None:
        return np.ones(length, np.float32)
    first, samples = voice
    count = length // _STEP + 1
    padded = np.zeros(count * _STEP, np.float32)
    padded[first : first + samples.shape[1]] = np.abs(samples).max(axis=0)
    loud = padded.reshape(count, _STEP).max(axis=1)
    speaking = (loud > max(0.003, 0.06 * float(loud.max()))).astype(np.float32)
    # Bridge the gaps between words, then ease in before the voice and out after it.
    window = np.lib.stride_tricks.sliding_window_view(np.pad(speaking, (30, 15)), 46)
    held = window.max(axis=1)
    eased = np.convolve(np.pad(held, 10, mode="edge"), np.hanning(23)[1:-1] / 11, mode="valid")
    gain = 10 ** (amount * np.clip(eased, 0, 1) / 20)
    return np.interp(np.arange(length) / _STEP, np.arange(count) + 0.5, gain).astype(np.float32)


def _encode(sound: np.ndarray, path: Path) -> None:
    with complete(path) as partial, av.open(str(partial), "w", format="mp4") as container:
        stream = container.add_stream("aac", rate=RATE, layout="stereo")
        stream.codec_context.bit_rate = 256_000
        for first in range(0, sound.shape[1], _FRAME):
            part = np.ascontiguousarray(sound[:, first : first + _FRAME])
            frame = AudioFrame.from_ndarray(part, format="fltp", layout="stereo")
            frame.sample_rate = RATE
            frame.pts = first
            container.mux(stream.encode(frame))
        container.mux(stream.encode(None))
