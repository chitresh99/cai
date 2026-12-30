"""The Project. It only records what the edit asked for."""

import math
import re
from collections.abc import Callable, Iterable
from contextvars import ContextVar
from fractions import Fraction
from pathlib import Path
from typing import Any

from cai.audio.names import SOUNDS
from cai.checks import invalid, length, number
from cai.drawing import DrawClip
from cai.ease import Signal, Value
from cai.errors import caller_location, unknown_name
from cai.filters import Adjustment, CutCall
from cai.layer import ImageClip, VideoClip
from cai.naves import Naves
from cai.registry import drawing, find, settle
from cai.rushes import Rushes
from cai.scenes import Scenes
from cai.sound import AudioClip, Effect, Music, Speech
from cai.style import Style
from cai.text.captions import Word, captions
from cai.text.clip import TextClip
from cai.timing import FRAME_RATES

# The folder asset paths start from while an edit is running, needed to read beats.
asset_root: ContextVar[Path | None] = ContextVar("asset_root", default=None)

_HOURS = 1e6  # seconds, longer than any video

SIZES = {
    "reel": (1080, 1920),
    "square": (1080, 1080),
    "portrait": (1080, 1350),
    "wide": (1920, 1080),
}


class Project(Scenes, Rushes, Naves):
    """One video: its format and its layers."""

    def __init__(
        self,
        size: tuple[int, int] | str = "reel",
        fps: int | Fraction = 30,
        background: str = "#000000",
        seed: int = 0,
        loudness: float = -14,
        safe_area: tuple[float, float, float] | None = None,
        style: str | Style | None = None,
    ) -> None:
        if isinstance(size, str):
            if size not in SIZES:
                raise unknown_name("size", size, SIZES)
            size = SIZES[size]
        width, height = size
        if any(not isinstance(n, int) or n < 2 or n % 2 for n in (width, height)):
            raise invalid(
                f"Size {width}x{height} cannot be encoded.",
                "use an even, whole number of pixels for both sides",
            )
        # A Fraction is taken as given. A float such as 29.97 is never exact.
        if not (fps in FRAME_RATES or (isinstance(fps, Fraction) and fps > 0)):
            raise invalid(
                f"Frame rate {fps!r} is not supported.",
                f"use one of {', '.join(map(str, FRAME_RATES))}, "
                "or an exact rate such as Fraction(30000, 1001)",
            )
        if not re.fullmatch(r"#[0-9a-fA-F]{6}", background):
            raise invalid(f"Background {background!r} is not a colour.", 'use "#RRGGBB"')
        self.size = (width, height)
        self.fps = Fraction(fps)
        self.background = background
        self.seed = seed
        self.loudness = number("loudness", loudness)
        if not -40 <= self.loudness <= -5:
            raise invalid(f"Loudness is {loudness} LUFS.", "use -40 to -5, usually -14")
        self.safe_area = _safe_area(safe_area, height > width)
        self.design = style if isinstance(style, Style) else Style()
        self._designed = isinstance(style, Style)
        named = style.follows or None if isinstance(style, Style) else style
        self.style = None if named is None else str(named)  # the reference it is compared with
        self.layers: list[VideoClip | TextClip | DrawClip | Adjustment] = []
        self.whole: list[Adjustment] = []  # these last as long as the video
        self.transitions: list[CutCall] = []
        self.sounds: list[AudioClip | Effect] = []
        self.transcripts: dict[Path, list[Word]] = {}
        self.design.finish(self)

    def video(
        self,
        path: str,
        at: float,
        until: float,
        start: float = 0,
        *,
        z: float = 0,
        name: str | None = None,
    ) -> VideoClip:
        """Add a clip. `start` is the position inside the source."""
        clip = VideoClip(str(path), at, until, start, z, self._name(name, _stem(path)))
        self.layers.append(clip)
        return clip

    def image(
        self, path: str, at: float, until: float, *, z: float = 0, name: str | None = None
    ) -> ImageClip:
        """Add a still picture. It takes the same methods as a clip."""
        clip = ImageClip(str(path), at, until, z, self._name(name, _stem(path)))
        self.layers.append(clip)
        return clip

    def text(
        self,
        text: str,
        at: float,
        until: float,
        *,
        font: str | None = None,
        size: float = 120,
        color: str | None = None,
        weight: Value | None = None,
        width: Value | None = None,
        z: float = 0,
        name: str | None = None,
    ) -> TextClip:
        """Add text. `weight` and `width` are axes of variable fonts, as numbers or keyframes.

        Without a font or a colour it has those of the project's style.
        """
        font = self.design.font if font is None else font
        if color is None:
            color = self.design.light if self._designed else "#FFFFFF"
        label = " ".join(str(text).split())[:24] or "text"
        clip = TextClip(text, at, until, font, size, color, z, self._name(name, label))
        clip.axes(weight, width)
        self.layers.append(clip)
        return clip

    def draw(
        self,
        what: str | Callable[..., Any],
        at: float,
        until: float,
        *,
        z: float = 0,
        name: str | None = None,
        **values: Any,
    ) -> DrawClip:
        """Add a picture made by code: a built-in generator by name, or a function of your own.

        The function is given a Skia canvas in project pixels, the frame, and `values`.
        """
        entry = find("generator", what) if isinstance(what, str) else drawing(what)
        clip = DrawClip(entry, at, until, z, self._name(name, entry.name), values)
        self.layers.append(clip)
        return clip

    def boxes(
        self,
        clip: VideoClip,
        find: str | tuple[float, float, float, float] = "faces",
        label: str = "",
        *,
        at: float | None = None,
        until: float | None = None,
        most: int = 30,
        small: bool = False,
        z: float = 0,
        name: str | None = None,
        **values: Any,
    ) -> DrawClip:
        """Boxes that follow every face in a clip, or one thing you mark, wherever the clip goes.

        To follow a thing, give its box where the boxes begin, as shares of the source:
        (left, top, width, height). A # in the label is a number, counted from the left.
        `small` looks for the faces of a crowd, and is slower.
        """
        from cai.boxes import BoxClip

        named = self._name(name, "boxes")
        made = BoxClip(clip, find, most, small, (at, until), z, named, {"label": label, **values})
        self.layers.append(made)
        return made

    def transcribe(
        self, path: str, language: str | None = None, model: str = "small"
    ) -> list[Word]:
        """The words spoken in a file, each with its start and end. Needs the speech extra.

        It is a plain list, so a word that was misheard can be replaced before it is used.
        """
        from cai.audio.speech import transcribe

        file = ((asset_root.get() or Path.cwd()) / path).resolve()
        self.transcripts[file] = transcribe(file, language, model)
        return list(self.transcripts[file])

    def captions(
        self,
        words: str | Iterable[tuple[float, float, str]],
        style: str = "pop",
        max_words: int | None = None,
        highlight: str | None = None,
        *,
        clip: VideoClip | None = None,
        at: float = 0,
        start: float = 0,
        until: float | None = None,
        font: str | None = None,
        size: float | None = None,
        color: str = "#FFFFFF",
        z: float = 0,
        name: str = "caption",
    ) -> list[TextClip]:
        """Add words as they are spoken, from a transcript, an .srt file or a list.

        For words from the file of a clip, pass `clip`. For those of other sound, give `at` and
        `start` the values it has. The text layers are returned, so that all of them can be placed
        or outlined: `for line in captions: line.place("center")`.
        """
        if clip:
            if at or start or until is not None:
                raise invalid(
                    "The words of a clip have its times.", "leave out at, start and until"
                )
            at, until, start = _times(clip)
        if font is None and self._designed:
            font = self.design.font
        root = asset_root.get() or Path.cwd()
        look = style, max_words, highlight, font, size, color
        made: list[TextClip] = []
        for line in captions(words, look, (at, start, until), self, root):
            line.name, line.z = self._name(None, name), z
            self.layers.append(line)
            made.append(line)
        return made

    def adjust(
        self, at: float, until: float, *, z: float = 0, name: str | None = None
    ) -> Adjustment:
        """Put effects, looks or grading on everything beneath, for a while."""
        layer = Adjustment(at, until, z, self._name(name, "adjust"))
        self.layers.append(layer)
        return layer

    def grain(self, amount: Value | Signal = 0.08) -> None:
        """Film grain over the whole video."""
        self._over_all("grain").fx("grain", amount=amount)

    def vignette(self, strength: Value | Signal = 0.3) -> None:
        """Darker corners over the whole video."""
        self._over_all("vignette").fx("vignette", strength=strength)

    def _over_all(self, name: str = "style") -> Adjustment:
        # Its end is set when the edit is compiled and the length is known.
        self.whole.append(Adjustment(0, _HOURS, math.inf, self._name(None, name)))
        return self.whole[-1]

    def cut(self, time: float, name: str, duration: float = 0.3, **values: Any) -> None:
        """Join the clip that ends at `time` to the one that starts there with a transition."""
        time, duration = number("time", time, low=0), length("duration", duration)
        entry = None if name == "hard" else find("transition", name)
        settled = settle(entry, values, time - duration / 2, time + duration / 2) if entry else {}
        self.transitions.append(CutCall(time, duration, entry, settled, caller_location()))

    def _name(self, name: str | None, default: str) -> str:
        """The name given, or one made from the content that no other layer has."""
        taken = {layer.name for layer in [*self.layers, *self.whole]}
        if name is None:
            name, copy = default, 2
            while name in taken:
                name, copy = f"{default}-{copy}", copy + 1
        elif name in taken:
            raise invalid(f'Two layers are named "{name}".', "give each layer its own name")
        return name

    def audio(
        self,
        path: str | VideoClip,
        at: float = 0,
        until: float | None = None,
        start: float = 0,
        gain: float = 0,
    ) -> AudioClip:
        """Add sound from an audio or video file, or the sound of a clip. `gain` is in dB."""
        if isinstance(path, VideoClip):
            if at or start or until is not None:
                raise invalid("The sound of a clip has its times.", "p.audio(clip), and no times")
            at, until, start = _times(path)
            path = path.path
        root = asset_root.get() or Path.cwd()
        clip = AudioClip(str(path), at, until, start, gain, root)
        self.sounds.append(clip)
        return clip

    def music(
        self,
        sections: str,
        bpm: float = 120,
        chords: str = "Am F C G",
        drums: str = "four",
        at: float = 0,
        gain: float = 0,
    ) -> Music:
        """Add music made from code, as in "drone:8 build:8 drop:32 end:8", in beats.

        Cut to `song.beats()` and `song.section("drop")`, which are exact.
        """
        made = Music(sections, bpm, chords, drums, at, gain)
        self.sounds.append(made)
        return made

    def say(
        self, text: str, at: float, voice: str = "af_heart", speed: float = 1.0, gain: float = 0
    ) -> Speech:
        """Add a line read by a voice made on this machine. Needs the voice extra."""
        made = Speech(text, voice, speed, at, gain)
        self.sounds.append(made)
        return made

    def sfx(
        self,
        name: str,
        at: float,
        anchor: str = "peak",
        gain: float = 0,
        duration: float | None = None,
    ) -> Effect:
        """Add a built-in sound. By default its loudest point lands on `at`."""
        if name not in SOUNDS:
            raise unknown_name("sound", name, SOUNDS)
        if anchor not in ("peak", "start"):
            raise unknown_name("anchor", anchor, ("peak", "start"))
        seconds = length("duration", SOUNDS[name] if duration is None else duration)
        if not 0.01 <= seconds <= 30:
            raise invalid(f"duration is {seconds}.", "use 0.01 to 30 seconds")
        effect = Effect(name, at, anchor, gain, seconds)
        self.sounds.append(effect)
        return effect


def _stem(path: str) -> str:
    return str(path).replace("\\", "/").rsplit("/", 1)[-1].rsplit(".", 1)[0]


def _times(clip: VideoClip) -> tuple[float, float, float]:
    """When a clip is on screen and where it starts, if its sound can run alongside."""
    if isinstance(clip, ImageClip):
        raise invalid(f'"{clip.name}" is a still picture, and has no sound.', "use its video")
    if "speed" in clip.curves or clip.backwards or clip.breaks:
        raise invalid(
            f'"{clip.name}" does not play at its own speed, so sound would drift from it.',
            "add the sound by its path, with times of its own",
        )
    return clip.at, clip.until, clip.start


def _safe_area(given: tuple[float, float, float] | None, upright: bool) -> tuple[float, ...]:
    """Shares of the frame at the top, the bottom and each side that text should stay out of."""
    if given is None:  # phone apps put their controls over upright video
        return (0.14, 0.20, 0.06) if upright else (0.05, 0.05, 0.05)
    if not isinstance(given, tuple) or len(given) != 3:
        raise invalid(f"safe_area is {given!r}.", "use (top, bottom, sides), such as (0.1, 0.1, 0)")
    shares = tuple(number("safe_area", share, low=0) for share in given)
    if shares[0] + shares[1] >= 1 or shares[2] >= 0.5:
        raise invalid("The safe area leaves no room.", "use smaller shares, such as 0.1")
    return shares
