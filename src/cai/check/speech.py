"""W107: sound that is cut in the middle of a word."""

from cai.audio.names import WORD_EDGE
from cai.check.finding import Finding
from cai.plan import Plan
from cai.project import Project
from cai.sound import AudioClip
from cai.text.captions import Word
from cai.timing import to_seconds


def cut_words(plan: Plan, project: Project) -> list[Finding]:
    """Every file the edit has transcribed, wherever it starts or stops being heard."""
    clips = [sound for sound in project.sounds if isinstance(sound, AudioClip)]
    end = to_seconds(plan.frames, plan.fps)
    spans = [(clip, clip.at, min(clip.until or end, end)) for clip in clips]
    found: list[Finding] = []
    for clip, at, until in spans:
        words = project.transcripts.get(clip._file)
        if not words or until <= at:
            continue
        first, last = clip.start, clip.start + until - at
        same = [other for other in spans if other[0] is not clip and other[0]._file == clip._file]
        # Two pieces that follow on, in the video as in the recording, are not a cut.
        before = any(
            abs(stop - at) < 1e-3 and abs(other.start + stop - begin - first) < 1e-3
            for other, begin, stop in same
        )
        after = any(
            abs(begin - until) < 1e-3 and abs(other.start - last) < 1e-3 for other, begin, _ in same
        )
        word = None if before else _within(words, first)
        if word:
            found.append(
                Finding(
                    "W107",
                    f'The sound starts in the middle of "{word.text}".',
                    f"start={word.start:.3f}, or {word.end:.3f} to leave the word out; "
                    "give its picture the same start",
                    clip.location,
                    time=at,
                )
            )
        word = None if after else _within(words, last)
        if word:
            whole, without = at + word.end - first, at + word.start - first
            other = f", or {without:.3f} to leave the word out" if without > at else ""
            found.append(
                Finding(
                    "W107",
                    f'The sound stops in the middle of "{word.text}".',
                    f"until={whole:.3f}{other}; end its picture there too",
                    clip.location,
                    time=until,
                )
            )
    return found


def _within(words: list[Word], time: float) -> Word | None:
    inside = (w for w in words if w.start + WORD_EDGE < time < w.end - WORD_EDGE)
    return next(inside, None)
