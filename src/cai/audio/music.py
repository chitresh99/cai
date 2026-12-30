"""Music made from code, section by section. The same words always make the same track."""

import re
from collections.abc import Callable
from functools import lru_cache

import numpy as np

from cai.audio.decode import RATE
from cai.audio.names import DRUMS, SECTIONS
from cai.checks import invalid
from cai.errors import unknown_name

_NOTES = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
_CHORD = re.compile(r"([A-G])([#b]?)(m?)(7?)")
_STEPS = {  # sixteenths of a beat pattern that is two bars of two beats: kicks, then claps
    "four": ((0, 4, 8, 12), (4, 12)),
    "breaks": ((0, 6, 10), (4, 12, 15)),
    "half": ((0, 3, 10), (8,)),
}
assert _STEPS.keys() == set(DRUMS)


def sections(text: str) -> list[tuple[str, int]]:
    """ "drone:8 build:8 drop:32" as names and lengths in beats."""
    found: list[tuple[str, int]] = []
    for part in str(text).split():
        name, _, beats = part.partition(":")
        if name not in SECTIONS:
            raise unknown_name("section", name, SECTIONS)
        if not beats.isdigit() or int(beats) < 1:
            raise invalid(f"{part!r} has no length.", f"{name}:8, in beats")
        found.append((name, int(beats)))
    if not found:
        raise invalid("The music has no sections.", 'p.music("build:8 drop:16")')
    return found


def chord(text: str) -> tuple[float, tuple[float, ...]]:
    """The pitch of its bass, and of its notes around the middle of the keyboard."""
    found = _CHORD.fullmatch(text)
    if not found:
        raise invalid(f"{text!r} is not a chord.", 'chords="Am F C G"')
    root = _NOTES[found[1]] + {"#": 1, "b": -1, "": 0}[found[2]]
    steps = [0, 3 if found[3] else 4, 7, *((10,) if found[4] else ())]
    notes = [57 + (root + step - 57) % 12 for step in steps]
    return _hertz(33 + (root - 33) % 12), tuple(_hertz(note) for note in sorted(notes))


def _hertz(note: int) -> float:
    return 440.0 * 2 ** ((note - 69) / 12)


def _time(seconds: float) -> np.ndarray:
    return np.arange(max(1, round(seconds * RATE))) / RATE


def _noise(count: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal(count)


def _filtered(sound: np.ndarray, low: float | None = None, high: float | None = None) -> np.ndarray:
    """What lies above `low` and below `high` hertz, with 12 dB an octave on either side."""
    count = sound.shape[-1]
    size = 1 << (count + RATE // 20).bit_length()
    s = 1j * np.fft.rfftfreq(size, 1 / RATE)
    shape = np.ones(s.size, complex)
    if low:
        at = s / low
        shape *= at * at / (1 + 2**0.5 * at + at * at)
    if high:
        at = s / high
        shape /= 1 + 2**0.5 * at + at * at
    return np.fft.irfft(np.fft.rfft(sound, size) * shape, size)[..., :count]


def _swell(time: np.ndarray, attack: float, hold: float, release: float) -> np.ndarray:
    return np.clip(time / attack, 0, 1) * np.clip((hold + release - time) / release, 0, 1) ** 2


@lru_cache(256)
def _saw(pitch: float, seconds: float, bright: float) -> np.ndarray:
    """A saw with nothing above `bright` hertz, so that it never folds back as noise."""
    time = _time(seconds)
    most = max(1, min(48, int(bright / pitch)))
    turn = 2 * np.pi * pitch * time + pitch
    return np.sum([np.sin(k * turn) / k for k in range(1, most + 1)], axis=0)


@lru_cache(8)
def _drum(name: str) -> np.ndarray:
    if name == "kick":
        x = _time(0.4)
        body = np.sin(2 * np.pi * (47 * x + 6 * (1 - np.exp(-x * 38)))) * np.exp(-x * 8)
        return body + _filtered(_noise(x.size, 1), 2000) * np.exp(-x * 300) * 0.25
    if name == "clap":
        x = _time(0.32)
        bursts = sum(np.exp(-np.abs(x - late) * 500) for late in (0.0, 0.011, 0.023))
        return _filtered(_noise(x.size, 2), 900, 7500) * (np.exp(-x * 23) + bursts)
    x = _time(0.1 if name == "hat" else 0.3)
    fall = 60 if name == "hat" else 14
    return _filtered(_noise(x.size, 3), 7500) * np.exp(-x * fall) * 1.6


class _Song:
    """Four stereo tracks, so that all but the drums can make room for each kick."""

    def __init__(self, seconds: float, beat: float) -> None:
        self.beat, self.count = beat, round(seconds * RATE)
        self.drums, self.bass, self.keys, self.air = (
            np.zeros((2, self.count + 6 * RATE)) for _ in range(4)
        )
        self.kicks: list[float] = []

    def add(
        self, track: np.ndarray, at: float, sound: np.ndarray, gain: float, pan: float = 0
    ) -> None:
        first = round(at * RATE)
        part = sound[: max(0, track.shape[1] - first)]
        track[0, first : first + part.size] += part * (gain * min(1, 1 - pan))
        track[1, first : first + part.size] += part * (gain * min(1, 1 + pan))

    def kick(self, at: float, gain: float) -> None:
        self.add(self.drums, at, _drum("kick"), gain)
        self.kicks.append(at)

    def low(self, at: float, length: float, pitch: float, gain: float, bright: float) -> None:
        time = _time(length + 0.05)
        tone = 1.1 * np.sin(2 * np.pi * pitch * time)
        tone += 0.35 * _saw(pitch * 2, length + 0.05, bright)[: time.size]
        self.add(self.bass, at, np.tanh(1.4 * tone) * _swell(time, 0.006, length, 0.05), gain)

    def pluck(self, at: float, pitch: float, gain: float, pan: float, long: float = 0.5) -> None:
        time = _time(long * 2)
        tone = np.sum(
            [
                np.sin(2 * np.pi * pitch * k * time) * np.exp(-time * (4 + 5 * k) / long) / k
                for k in (1, 2, 3, 5)
            ],
            axis=0,
        )
        self.add(self.keys, at, tone * np.clip(time / 0.002, 0, 1), 0.3 * gain, pan)

    def chord(
        self, at: float, length: float, notes: tuple[float, ...], gain: float, bright: float
    ) -> None:
        """Short ones are stabs and long ones are pads."""
        slow = length > 3 * self.beat
        attack, release = (0.25, 1.0) if slow else (0.004, 0.2)
        shape = _swell(_time(length + release), attack, length, release)
        for note in notes:
            for off, pan in ((-0.008, -0.8), (-0.003, 0.5), (0.003, -0.5), (0.008, 0.8)):
                tone = _saw(note * (1 + off), length + release, bright)
                self.add(self.keys, at, tone * shape, gain * (0.05 if slow else 0.1), pan)

    def hit(self, at: float, gain: float) -> None:
        time = _time(4)
        boom = np.sin(2 * np.pi * (34 * time + 9 * (1 - np.exp(-time * 9))))
        self.add(self.drums, at, np.tanh(1.6 * boom * np.exp(-time * 1.4)), 0.95 * gain)
        for seed, pan in ((4, -1), (5, 1)):
            crash = _filtered(_noise(time.size, seed), 1500) * np.exp(-time * 2.2)
            self.add(self.air, at, crash, 0.3 * gain, pan)

    def rise(self, at: float, length: float, gain: float) -> None:
        share = _time(length) / length
        noise = _noise(share.size, 6)
        dull, sharp = _filtered(noise, 300, 1500), _filtered(noise, 2500)
        sweep = 0.25 * np.sin(2 * np.pi * np.cumsum(110 * 2 ** (3 * share)) / RATE)
        mixed = dull * (1 - share) + 0.8 * sharp * share + sweep
        self.add(self.air, at, mixed * share**2.4, gain)

    def finish(self, quiet: list[tuple[float, float]]) -> np.ndarray:
        room_time = _time(2.2)
        shape = np.exp(-room_time * 3)
        sent = 0.6 * self.keys + 0.3 * self.air + 0.05 * self.drums
        size = 1 << (sent.shape[1] + room_time.size).bit_length()
        wet = np.empty_like(sent)
        for side in (0, 1):
            room = _filtered(_noise(room_time.size, 7 + side) * shape, 250, 7000)
            room /= np.sqrt((room**2).sum())
            made = np.fft.irfft(np.fft.rfft(sent[side], size) * np.fft.rfft(room, size), size)
            wet[side] = made[: sent.shape[1]]
        duck = np.ones(sent.shape[1])
        since = _time(0.3)
        dip = 1 - 0.75 * np.exp(-since * 11) * np.clip(since / 0.004, 0, 1)
        for at in self.kicks:
            first = round(at * RATE)
            part = duck[first : first + dip.size]
            np.minimum(part, dip[: part.size], out=part)
        out = 0.8 * self.drums + 0.35 * self.air
        out += (0.62 * self.bass + 0.55 * self.keys + 0.5 * wet) * duck
        for begin, end in quiet:  # nothing rings on into a silence
            first, last = round(begin * RATE), round(end * RATE)
            fall = min(first, round(0.03 * RATE))
            out[:, first - fall : first] *= np.linspace(1, 0, fall)
            out[:, first:last] = 0
        out = _filtered(out, 28)[:, : self.count]
        loud = np.percentile(np.abs(out), 99.8)
        out = np.tanh(0.95 * out / loud) if loud else out
        ending = min(self.count, round(self.beat * RATE))
        out[:, -ending:] *= np.linspace(1, 0, ending) ** 2
        return (0.89 * out).astype(np.float32)


def compose(parts: list[tuple[str, int]], bpm: float, chords: str, drums: str) -> np.ndarray:
    """The whole track in stereo. A chord lasts four beats."""
    if drums not in _STEPS:
        raise unknown_name("drums", drums, _STEPS)
    beat = 60 / bpm
    harmony = [chord(one) for one in chords.split()]
    if not harmony:
        raise invalid("The music has no chords.", 'chords="Am F C G"')
    song = _Song(sum(beats for _, beats in parts) * beat, beat)
    quiet: list[tuple[float, float]] = []
    begin = 0
    for name, beats in parts:
        at = begin * beat
        if name == "silence":
            quiet.append((at, at + beats * beat))
        else:
            _PARTS[name](song, at, beats, harmony, drums)
        begin += beats
    return song.finish(quiet)


Harmony = list[tuple[float, tuple[float, ...]]]


def _now(harmony: Harmony, beat: int) -> tuple[float, tuple[float, ...]]:
    return harmony[beat // 4 % len(harmony)]


def _pads(song: _Song, at: float, beats: int, harmony: Harmony, gain: float, bright: float) -> None:
    for n in range(0, beats, 4):
        length = min(4, beats - n) * song.beat
        song.chord(at + n * song.beat, length, _now(harmony, n)[1], gain, bright)


def _drone(song: _Song, at: float, beats: int, harmony: Harmony, drums: str) -> None:
    time = _time(beats * song.beat)
    root = harmony[0][0]
    tone = sum(np.sin(2 * np.pi * root * k * time + k) for k in (1, 1.005, 1.5, 2.004))
    song.add(song.air, at, tone * _swell(time, 0.8, time[-1] - 0.4, 0.4), 0.09)
    for i in range(beats):
        song.add(song.air, at + i * song.beat, _drum("hat"), 0.9 - 0.4 * (i % 2), 0.3 * (-1) ** i)


def _calm(song: _Song, at: float, beats: int, harmony: Harmony, drums: str) -> None:
    _pads(song, at, beats, harmony, 0.9, 1400)
    for i in range(beats * 2):
        notes = _now(harmony, i // 2)[1]
        pitch = 2 * notes[i * 2 % len(notes)]
        song.pluck(at + i * song.beat / 2, pitch, 0.5, 0.4 * (-1) ** i, 1.0)


def _beat(
    song: _Song, at: float, beats: int, harmony: Harmony, drums: str, power: float, grow: float
) -> None:
    """Drums, bass and hats. `power` is 0 to 1, and `grow` is added to it by the end."""
    kicks, claps = _STEPS[drums]
    step = song.beat / 4
    for i in range(beats * 4):
        now, strong = at + i * step, power + grow * i / (beats * 4)
        root = _now(harmony, i // 4)[0]
        if i % 16 in kicks:
            song.kick(now, 0.65 + 0.4 * strong)
        elif i % 4 or drums != "four":
            up = 2 if i % 7 == 0 else 1
            song.low(now, step * 0.85, root * up, 0.3 + 0.2 * strong, 300 + 1200 * strong)
        if i % 16 in claps and strong > 0.35:
            song.add(song.drums, now, _drum("clap"), 0.36 * strong)
        loud = (0.5, 0.25, 0.75, 0.35)[i % 4] * (0.4 + 0.6 * strong)
        song.add(song.air, now, _drum("hat"), loud, 0.4 * (-1) ** i)
        if i % 4 == 2 and strong > 0.7:
            song.add(song.drums, now, _drum("open"), 0.3 * strong)


def _pulse(song: _Song, at: float, beats: int, harmony: Harmony, drums: str) -> None:
    _beat(song, at, beats, harmony, drums, 0.2, 0.1)
    _pads(song, at, beats, harmony, 0.5, 1400)
    for i in range(beats * 2):
        notes = _now(harmony, i // 2)[1]
        song.pluck(at + i * song.beat / 2, notes[i % len(notes)], 0.35, 0.5 * (-1) ** i)


def _groove(song: _Song, at: float, beats: int, harmony: Harmony, drums: str) -> None:
    _beat(song, at, beats, harmony, drums, 0.6, 0.0)
    for i in range(0, beats, 2):
        song.chord(at + i * song.beat, 0.6 * song.beat, _now(harmony, i)[1], 0.6, 3200)


def _build(song: _Song, at: float, beats: int, harmony: Harmony, drums: str) -> None:
    _beat(song, at, beats, harmony, drums, 0.25, 0.4)
    _pads(song, at, beats, harmony, 0.7, 2600)
    song.rise(at, beats * song.beat, 0.55)
    last = min(4, beats)
    for i in range(last * 4):  # a roll that hurries
        if i % 2 == 0 or i >= last * 2:
            when = at + (beats - last + i / 4) * song.beat
            song.add(song.drums, when, _drum("clap"), 0.06 + 0.2 * i / (last * 4))


def _drop(song: _Song, at: float, beats: int, harmony: Harmony, drums: str) -> None:
    song.hit(at, 1.2)
    _beat(song, at, beats, harmony, drums, 1.0, 0.0)
    _pads(song, at, beats, harmony, 0.6, 5000)
    for i in range(beats * 4):
        notes = _now(harmony, i // 4)[1]
        now = at + i * song.beat / 4
        if i % 8 in (0, 3, 6):
            song.chord(now, 0.4 * song.beat, notes, 0.9, 9000)
        if i % 2 == 0:
            pitch = 2 * notes[(i // 2 * 2 + i // 8) % len(notes)]
            song.pluck(now, pitch, 0.5, 0.35 * (-1) ** (i // 2), 0.6)


def _end(song: _Song, at: float, beats: int, harmony: Harmony, drums: str) -> None:
    root, notes = harmony[0]
    song.hit(at, 1.1)
    song.chord(at, beats * song.beat, notes, 1.1, 5000)
    song.low(at, min(4, beats) * song.beat, root, 0.45, 300)
    for i in range(min(6, beats)):
        song.pluck(
            at + i * song.beat, 2 * notes[-i % len(notes)], 0.6 - 0.08 * i, 0.4 * (-1) ** i, 1.4
        )


_PARTS: dict[str, Callable[[_Song, float, int, Harmony, str], None]] = {
    "drone": _drone,
    "calm": _calm,
    "pulse": _pulse,
    "groove": _groove,
    "build": _build,
    "drop": _drop,
    "end": _end,
}
assert {*_PARTS, "silence"} == set(SECTIONS)
