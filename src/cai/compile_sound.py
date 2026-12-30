"""Resolve the sounds of a project."""

from fractions import Fraction
from pathlib import Path

from cai.errors import CaiError
from cai.plan import Sound
from cai.project import Project
from cai.sound import AudioClip, Effect


def compile_sounds(project: Project, root: Path, end: Fraction) -> tuple[Sound, ...]:
    """Sounds in the order they were added. Anything past the end of the video is cut."""
    order = {id(sound): i for i, sound in enumerate(project.sounds)}
    return tuple(
        _effect(sound) if isinstance(sound, Effect) else _file(sound, root, float(end), order)
        for sound in project.sounds
    )


def _effect(sound: Effect) -> Sound:
    return Sound(
        path="",
        identity="",
        effect=sound.name,
        anchor=sound.anchor,
        at=sound.at,
        start=0,
        length=sound.duration,
        gain=sound.gain,
        fade_in=0,
        fade_out=0,
        ducks=(),
    )


def _file(clip: AudioClip, root: Path, end: float, order: dict[int, int]) -> Sound:
    from cai.engine import cache
    from cai.media.files import require

    path = (root / clip.path).resolve()
    try:
        require(path)
        identity = cache.identify(path)
        available = _duration(path, identity) - clip.start
    except CaiError as error:
        error.location = clip.location
        raise
    wanted = available if clip.until is None else clip.until - clip.at
    if available <= 0 or wanted > available + 0.05:
        short = clip.start + max(wanted, 0) - (available + clip.start)
        fix = f"until={clip.at + available:.3f}, or leave until out" if available > 0 else "start=0"
        raise CaiError(
            "E002",
            f"The audio runs {max(short, -available):.3f}s past the end of {path.name}, "
            f"which is {available + clip.start:.3f}s long.",
            fix=fix,
            location=clip.location,
        )
    return Sound(
        path=str(path),
        identity=identity,
        effect="",
        anchor="start",
        at=clip.at,
        start=clip.start,
        # Ending with the video matters to the fade out, which has to finish by then.
        length=max(0.0, min(wanted, available, end - clip.at)),
        gain=clip.gain,
        fade_in=clip.fade_in,
        fade_out=clip.fade_out,
        ducks=tuple((order[id(other)], amount) for other, amount in clip.ducks),
    )


def _duration(path: Path, identity: str) -> float:
    from cai.engine import cache
    from cai.files import complete

    entry = cache.entry("probe", cache.key_of(identity, cache.code_version("audio")), ".txt")
    if cache.find(entry):
        return float(entry.read_text())
    from cai.audio.decode import duration

    seconds = duration(path)
    with complete(entry) as partial:
        partial.write_text(repr(seconds))
    return seconds
