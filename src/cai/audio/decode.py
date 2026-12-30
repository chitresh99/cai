"""Read any file's sound as 48 kHz stereo floats, on the same clock as its picture."""

from collections.abc import Iterator
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
from av.audio.frame import AudioFrame
from av.audio.resampler import AudioResampler
from av.error import FFmpegError

from cai.errors import CaiError

RATE = 48000
_GAP = 0.02  # seconds of missing sound worth filling, more than timestamp rounding explains


def duration(path: Path) -> float:
    """Seconds of sound in a file."""
    try:
        with av.open(str(path)) as container:
            if not container.streams.audio:
                raise _unreadable(path, "it has no audio track")
            stream = container.streams.audio[0]
            if stream.duration and stream.time_base:
                return float(stream.duration * Fraction(str(stream.time_base)))
            if container.duration:
                return container.duration / 1_000_000
    except FFmpegError as error:
        raise _unreadable(path, str(error)) from error
    return read(path).shape[1] / RATE


def read(path: Path, seconds: float | None = None) -> np.ndarray:
    """Two rows of samples. Zero is the first video frame, or the first sound without video."""
    try:
        with av.open(str(path)) as container:
            if not container.streams.audio:
                raise _unreadable(path, "it has no audio track")
            zero = _first_picture(container.streams.video) if container.streams.video else None
            pieces = list(_pieces(container.decode(audio=0), zero, seconds))
    except FFmpegError as error:
        raise _unreadable(path, str(error)) from error
    if not pieces:
        raise _unreadable(path, "its audio track is empty")
    rate = pieces[0][1]
    return resample(np.concatenate([samples for samples, _ in pieces], axis=1), RATE, rate)


def _first_picture(streams: tuple[av.VideoStream, ...]) -> float | None:
    stream = streams[0]
    if stream.start_time is None or stream.time_base is None:
        return None
    return float(stream.start_time * Fraction(str(stream.time_base)))


def _pieces(
    frames: Iterator[AudioFrame], zero: float | None, seconds: float | None
) -> Iterator[tuple[np.ndarray, int]]:
    """Samples at the file's own rate, with silence where the file has gaps."""
    plain: AudioResampler | None = None
    done = 0
    for frame in frames:
        rate = frame.sample_rate
        if plain is None:
            layout = "mono" if frame.layout.nb_channels == 1 else "stereo"
            plain = AudioResampler(format="fltp", layout=layout, rate=rate)
        start = frame.time
        if zero is None:
            zero = start or 0.0
        for part in plain.resample(frame):
            samples = np.asarray(part.to_ndarray(), np.float32)
            if start is not None:
                missing = round((start - zero) * rate) - done
                if missing > _GAP * rate or (done == 0 and missing > 0):
                    yield np.zeros((2, missing), np.float32), rate
                    done += missing
                elif missing < -_GAP * rate or (done == 0 and missing < 0):
                    samples = samples[:, -missing:]
                start = None  # only the first part of a frame carries its time
            done += samples.shape[1]
            yield np.broadcast_to(samples, (2, samples.shape[1])), rate
        if seconds is not None and done > (seconds + 0.1) * rate:
            return


def resample(samples: np.ndarray, wanted: int, rate: int = RATE) -> np.ndarray:
    """Two rows of samples at another rate."""
    if rate == wanted:
        return samples
    resampler = AudioResampler(format="fltp", layout="stereo", rate=wanted)
    out: list[np.ndarray] = []
    for first in range(0, samples.shape[1], rate):
        part = np.ascontiguousarray(samples[:, first : first + rate])
        frame = AudioFrame.from_ndarray(part, format="fltp", layout="stereo")
        frame.sample_rate = rate
        frame.pts = first
        out += [piece.to_ndarray() for piece in resampler.resample(frame)]
    out += [piece.to_ndarray() for piece in resampler.resample(None)]
    return np.concatenate(out, axis=1).astype(np.float32)


def _unreadable(path: Path, reason: str) -> CaiError:
    return CaiError(
        "E001",
        f"{path.name} cannot be read as audio: {reason}.",
        fix="check that the file plays with sound, or export it again as WAV or MP3",
    )
