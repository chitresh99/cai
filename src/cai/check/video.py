"""Inspect a finished video: that it plays, and that nothing in it is off."""

from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

import av
import cv2
import numpy as np
from av.error import FFmpegError
from av.video.reformatter import VideoReformatter

from cai.check.finding import Finding
from cai.check.flashes import SAFE, cells, find
from cai.media.decode import to_rgb
from cai.media.files import require

_BLACK = 16  # the brightest a black frame gets, out of 255
_STILL = 0.5  # seconds without any change
_SAME = 0.35  # mean difference between two frames that look the same
_TAGS = {"colour space": 1, "transfer": 1, "primaries": 1}  # all of them BT.709


@dataclass
class _Pictures:
    times: list[Fraction]
    size: tuple[int, int]
    codec: str
    fps: Fraction
    tags: dict[str, int]
    small: np.ndarray
    peaks: list[int]  # the brightest value of each frame
    changes: list[float]  # from the frame before
    broken: str | None


def check_video(path: Path) -> tuple[list[Finding], dict[str, Any]]:
    """What is wrong, and the facts measured on the way."""
    require(path)
    try:
        seen = _decode(path)
    except FFmpegError as error:
        return [_unreadable(path, str(error))], {}
    if seen is None:
        return [_unreadable(path, "it has no video that decodes")], {}
    fps = float(seen.fps)
    length = float(seen.times[-1] - seen.times[0] + 1 / seen.fps)
    facts: dict[str, Any] = {
        "size": seen.size,
        "fps": round(fps, 3),
        "frames": len(seen.times),
        "duration": round(length, 3),
        "video_codec": seen.codec,
    }
    found: list[Finding] = []
    if seen.broken:
        found.append(
            Finding("E011", f"Decoding stops early: {seen.broken}.", "render the video again")
        )
    found += _timestamps(seen)
    found += _black(seen, fps) + _frozen(seen, fps)
    for one in find(seen.small, fps):
        found.append(
            Finding(
                "W108",
                f"{one.flashes} flashes in one second, between {one.first / fps:.3f}s and "
                f"{one.end / fps:.3f}s. More than {SAFE} can cause seizures in people with "
                "photosensitive epilepsy.",
                "run cai check on the edit, which names the likely cause",
                time=one.first / fps,
            )
        )
    wrong = [name for name, value in _TAGS.items() if seen.tags[name] != value]
    if wrong:
        found.append(
            Finding(
                "W115",
                f"The file is not marked as BT.709 ({', '.join(wrong)}), so players may change "
                "its colours.",
                "export it with cai render",
            )
        )
    found += _sound(path, length, facts)
    return sorted(found, key=lambda one: (not one.error, one.time or 0, one.code)), facts


def _unreadable(path: Path, reason: str) -> Finding:
    return Finding("E001", f"{path.name} cannot be read: {reason}.", "render the video again")


def _decode(path: Path) -> _Pictures | None:
    reformatter = VideoReformatter()
    times: list[Fraction] = []
    small: list[np.ndarray] = []
    peaks: list[int] = []
    changes: list[float] = []
    previous: np.ndarray | None = None
    broken = None
    tags: dict[str, int] = {}
    with av.open(str(path)) as container:
        if not container.streams.video:
            return None
        stream = container.streams.video[0]
        stream.codec_context.thread_type = "AUTO"
        size = stream.codec_context.width, stream.codec_context.height
        fps = Fraction(str(stream.average_rate or stream.guessed_rate or 30))
        base = Fraction(str(stream.time_base))
        shrunk = _shrunk(size, 160)
        expected = stream.frames
        try:
            for frame in container.decode(stream):
                if not times:
                    tags = {
                        "colour space": int(frame.colorspace),
                        "transfer": int(frame.color_trc),
                        "primaries": int(frame.color_primaries),
                    }
                times.append((frame.pts or 0) * base)
                image = to_rgb(reformatter, frame, "bgr24", shrunk)
                small.append(cells(image))
                peaks.append(int(np.percentile(image, 99.5)))
                if previous is not None:
                    changes.append(cv2.norm(image, previous, cv2.NORM_L1) / image.size)
                previous = image.copy()
        except FFmpegError as error:
            broken = str(error)
    if not times:
        return None
    if broken is None and expected and len(times) < expected:
        broken = f"{expected - len(times)} of {expected} frames are missing"
    codec = stream.codec_context.name
    return _Pictures(times, size, codec, fps, tags, np.stack(small), peaks, changes, broken)


def _shrunk(size: tuple[int, int], short: int) -> tuple[int, int]:
    scale = min(1.0, short / min(size))
    return max(2, round(size[0] * scale)), max(2, round(size[1] * scale))


def _timestamps(seen: _Pictures) -> list[Finding]:
    """E012: frames that are not evenly spaced."""
    gap = 1 / seen.fps
    for i, (one, other) in enumerate(zip(seen.times, seen.times[1:], strict=False)):
        if abs((other - one) - gap) > gap / 4:
            return [
                Finding(
                    "E012",
                    f"Frame {i + 1} comes {float(other - one) * 1000:.1f} ms after the one before "
                    f"it, instead of {float(gap) * 1000:.1f} ms, so playback will stutter.",
                    "render the video again at a constant frame rate",
                    time=float(one - seen.times[0]),
                )
            ]
    return []


def _runs(flags: list[bool]) -> list[tuple[int, int]]:
    runs: list[tuple[int, int]] = []
    for i, flag in enumerate(flags):
        if flag and runs and runs[-1][1] == i:
            runs[-1] = runs[-1][0], i + 1
        elif flag:
            runs.append((i, i + 1))
    return runs


def _listed(runs: list[tuple[int, int]], fps: float) -> str:
    shown = [f"{a / fps:.3f}s ({(b - a) / fps:.2f}s long)" for a, b in runs[:6]]
    return ", ".join(shown) + (f" and {len(runs) - 6} more" if len(runs) > 6 else "")


def _black(seen: _Pictures, fps: float) -> list[Finding]:
    """W110. Fading out to black at the end is normal."""
    runs = _runs([peak <= _BLACK for peak in seen.peaks])
    if len(runs) == 1 and runs[0] == (0, len(seen.peaks)):
        return [Finding("W110", "Every frame is black.", "look at the edit with cai look", time=0)]
    runs = [run for run in runs if run[1] < len(seen.peaks)]
    if not runs:
        return []
    message = f"Black frames at {_listed(runs, fps)}."
    fix = "close the gap in the edit, unless the pause is intended"
    return [Finding("W110", message, fix, time=runs[0][0] / fps)]


def _frozen(seen: _Pictures, fps: float) -> list[Finding]:
    """W111. Black frames are reported as black."""
    still = [
        change < _SAME and peak > _BLACK
        for change, peak in zip(seen.changes, seen.peaks[1:], strict=True)
    ]
    runs = [run for run in _runs(still) if (run[1] - run[0]) / fps >= _STILL]
    if not runs:
        return []
    message = f"The picture stands still at {_listed(runs, fps)}."
    fix = "add movement such as push(), unless the freeze is intended"
    return [Finding("W111", message, fix, time=runs[0][0] / fps)]


def _sound(path: Path, length: float, facts: dict[str, Any]) -> list[Finding]:
    """W112 to W114: length, loudness and peaks."""
    from cai.audio.decode import RATE, read
    from cai.audio.loudness import measure, true_peak

    with av.open(str(path)) as container:
        if not container.streams.audio:
            facts["audio_codec"] = None
            return []
        facts["audio_codec"] = container.streams.audio[0].codec_context.name
    sound = read(path)
    seconds = sound.shape[1] / RATE
    loudness = measure(sound)
    peak = true_peak(sound)
    facts["audio_duration"] = round(seconds, 3)
    facts["loudness"] = round(loudness, 1) if np.isfinite(loudness) else None
    facts["true_peak"] = round(peak, 1)
    found: list[Finding] = []
    if abs(seconds - length) > 0.1:  # an encoder rounds up to whole blocks of about 21 ms
        found.append(
            Finding(
                "W112",
                f"The sound lasts {seconds:.2f}s and the picture {length:.2f}s.",
                "give the audio the same until as the last clip",
            )
        )
    if not np.isfinite(loudness):
        found.append(Finding("W113", "The sound is silent.", "check gain= and start="))
    elif not -16 <= loudness <= -12:
        found.append(
            Finding(
                "W113",
                f"The loudness is {loudness:.1f} LUFS. Online video is usually about -14.",
                "Project(loudness=-14)",
            )
        )
    if peak > 0:
        found.append(
            Finding(
                "W114",
                f"The sound peaks at {peak:+.1f} dB, which will distort on some devices.",
                "render it with cai, which keeps peaks under -1 dB",
            )
        )
    return found
