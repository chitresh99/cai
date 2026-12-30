"""Sounds in an edit, and the beats and levels that can be read from them."""

from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Self, SupportsIndex, overload

from cai.audio.names import BANDS
from cai.checks import invalid, length, number
from cai.ease import Signal
from cai.errors import CaiError, caller_location, unknown_name

if TYPE_CHECKING:
    from cai.audio.beats import Analysis
    from cai.text.captions import Word


class Beats(tuple[float, ...]):
    """Times on the output timeline. Asking for one that does not exist explains itself."""

    __slots__ = ()

    @overload
    def __getitem__(self, key: SupportsIndex) -> float: ...
    @overload
    def __getitem__(self, key: slice) -> "Beats": ...
    def __getitem__(self, key: SupportsIndex | slice) -> "float | Beats":
        if isinstance(key, slice):
            return Beats(tuple.__getitem__(self, key))
        try:
            return tuple.__getitem__(self, key)
        except IndexError:
            last = f"the last is [{len(self) - 1}] at {self[-1]:.3f}s" if self else "there are none"
            raise invalid(
                f"There is no [{key}] here; {last}.",
                "use fewer, start the audio earlier, or set the grid with beats(bpm=...)",
            ) from None


class AudioClip:
    """Sound from a file. A video's own sound is added the same way, with the video's path."""

    def __init__(
        self, path: str, at: float, until: float | None, start: float, gain: float, root: Path
    ) -> None:
        self.path = path
        self.at = number("at", at, low=0)
        self.until = None if until is None else number("until", until, low=0)
        if self.until is not None and self.until <= self.at:
            raise invalid(
                f"The audio ends at {self.until:.3f}s, but starts at {self.at:.3f}s.",
                f"until must be later than {self.at:.3f}",
            )
        self.start = number("start", start, low=0)
        self.gain = number("gain", gain)
        self.fade_in = self.fade_out = 0.0
        self.ducks: list[tuple[AudioClip | Effect, float]] = []
        self.marks: dict[str, Beats] = {}  # times the edit has asked for, by how it asked
        self.location = caller_location()
        self._file = (root / path).resolve()

    def fade(self, in_: float = 0, out: float = 0) -> Self:
        """Seconds to fade in from the start, and out to where the sound or the video ends."""
        self.fade_in, self.fade_out = number("in_", in_, low=0), number("out", out, low=0)
        return self

    def duck(self, under: "AudioClip | Effect", amount: float = -10) -> Self:
        """Turn down by `amount` dB while another sound can be heard."""
        if under is self or not isinstance(under, (AudioClip, Effect)):
            raise invalid("duck() needs another sound.", "song.duck(under=voice, amount=-10)")
        if number("amount", amount) > 0:
            raise invalid(f"duck amount is {amount}.", "use a negative number of dB, such as -10")
        self.ducks.append((under, float(amount)))
        return self

    def beats(self, bpm: float | None = None, offset: float = 0) -> Beats:
        """Beat times. The first is at or after the start of the clip.

        When the tempo cannot be found, give it, with the time of any beat in the file as `offset`.
        """
        if bpm is None:
            return self._mark("beats()", self._analysis().beats)
        gap = 60 / number("bpm", bpm, low=0, above=True)
        length = self._analysis().duration
        first = -int(number("offset", offset) // gap)
        count = int((length - offset) / gap) + 1
        given = f"beats(bpm={bpm:g}" + (f", offset={offset:g})" if offset else ")")
        return self._mark(given, (offset + gap * i for i in range(first, count)))

    def downbeats(self) -> Beats:
        """The first beat of each bar, for music in four."""
        return self._mark("downbeats()", self._analysis().downbeats)

    def hits(self, min_gap: float = 0.12, strength: float = 0.5) -> Beats:
        """Strong onsets. Of those closer than `min_gap`, the strongest is kept."""
        kept: list[float] = []
        onsets = [(time, size) for time, size in self._analysis().onsets if size >= strength]
        for time, _ in sorted(onsets, key=lambda item: -item[1]):
            if all(abs(time - other) >= min_gap for other in kept):
                kept.append(time)
        return self._mark("hits()", sorted(kept))

    def level(self, band: str = "all") -> Signal:
        """Loudness over time from 0 to 1: all, bass, mid or high."""
        if band not in BANDS:
            raise unknown_name("band", band, BANDS)
        found = self._analysis()
        until = float("inf") if self.until is None else self.until
        return Signal(self.at - self.start, found.level_step, found.levels[band], self.at, until)

    def _mark(self, asked: str, times: Iterable[float]) -> Beats:
        self.marks[asked] = self._timeline(times)
        return self.marks[asked]

    def _timeline(self, times: Iterable[float]) -> Beats:
        until = float("inf") if self.until is None else self.until
        moved = [self.at + time - self.start for time in times if time >= self.start - 0.001]
        return Beats(time for time in moved if time < until)

    def _analysis(self) -> "Analysis":
        from cai.audio.beats import analyse
        from cai.media.files import require

        try:
            return analyse(require(self._file))
        except CaiError as error:
            error.location = self.location
            raise


class Effect:
    """A built-in sound."""

    def __init__(self, name: str, at: float, anchor: str, gain: float, duration: float) -> None:
        self.name = name
        self.at = number("at", at, low=0)
        self.anchor = anchor
        self.gain = number("gain", gain)
        self.duration = duration
        self.location = caller_location()


class Music(AudioClip):
    """A track that cai made, so its beats and sections are known and not measured."""

    def __init__(
        self,
        text: str,
        bpm: float,
        chords: str,
        drums: str,
        at: float,
        gain: float,
    ) -> None:
        from cai.audio.decode import RATE
        from cai.audio.files import save
        from cai.audio.music import compose, sections
        from cai.engine import cache

        self.bpm = number("bpm", bpm)
        if not 40 <= self.bpm <= 240:
            raise invalid(f"bpm is {bpm}.", "use 40 to 240")
        self.parts = sections(text)
        key = cache.key_of(self.parts, self.bpm, chords, drums, cache.code_version("audio"))
        path = cache.entry("music", key, ".wav")
        if not cache.find(path):
            save(compose(self.parts, self.bpm, chords, drums), RATE, path)
        super().__init__(str(path), at, None, 0, gain, Path())
        self.length = sum(beats for _, beats in self.parts) * 60 / self.bpm

    def beats(self, bpm: float | None = None, offset: float = 0) -> Beats:
        """Every beat. The last is where the music ends."""
        if bpm is not None or offset:
            raise invalid("The beats of this music are known.", "song.beats()")
        return self._every(1, "beats()")

    def downbeats(self) -> Beats:
        """The first beat of each bar of four."""
        return self._every(4, "downbeats()")

    def section(self, name: str, which: int = 0) -> float:
        """When a section starts. `which` picks one of several with the same name."""
        starts: list[float] = []
        done = 0
        for part, beats in self.parts:
            if part == name:
                starts.append(self.at + done * 60 / self.bpm)
            done += beats
        if not starts:
            raise unknown_name("section", name, [part for part, _ in self.parts])
        if not -len(starts) <= which < len(starts):
            raise invalid(f"There is no {name}[{which}]; it has {len(starts)}.", "use a lower one")
        return starts[which]

    def _every(self, step: int, asked: str) -> Beats:
        count = sum(beats for _, beats in self.parts)
        return self._mark(asked, (i * 60 / self.bpm for i in range(0, count + 1, step)))


class Speech(AudioClip):
    """A line read by a voice."""

    def __init__(self, text: str, voice: str, speed: float, at: float, gain: float) -> None:
        from cai.audio.decode import duration
        from cai.audio.voice import speak

        if not isinstance(text, str) or not text.strip():
            raise invalid(f"There is nothing to say in {text!r}.", "pass some text")
        path = speak(text, voice, length("speed", speed))
        super().__init__(str(path), at, None, 0, gain, Path())
        self.text, self.voice = text, voice
        self.length = duration(path)

    @property
    def words(self) -> "list[Word]":
        """Its words as written, each with the time it is said, for p.captions().

        They start at 0, so give the captions the same `at`. This needs the speech extra.
        """
        from cai.audio.speech import transcribe
        from cai.audio.voice import LANGUAGES
        from cai.text.captions import Word, spread

        written = self.text.split()
        heard = transcribe(Path(self.path), LANGUAGES[self.voice[0]][1])
        if len(heard) == len(written):
            return [
                Word(one.start, one.end, text) for one, text in zip(heard, written, strict=True)
            ]
        # Numbers and names are heard differently, so share the time out instead.
        begin, end = (heard[0].start, heard[-1].end) if heard else (0.0, self.length)
        return spread(begin, end, self.text)
