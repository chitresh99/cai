"""Step 4: sound lands on the sample it should, and beats land where they were put."""

import tracemalloc
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import pytest
from av.audio.frame import AudioFrame
from av.audio.stream import AudioStream

from cai import CaiError, Project
from cai.audio.beats import study
from cai.audio.decode import RATE, duration, read
from cai.audio.loudness import measure, normalise, true_peak
from cai.audio.mix import mix
from cai.audio.names import SOUNDS
from cai.audio.synth import make as make_sound
from cai.compile import compile_project
from cai.engine.schedule import render
from cai.layer import VideoClip
from cai.plan import Plan, VideoLayer
from cai.project import asset_root
from tests.clips import SIZE, flat, make

RNG = np.random.default_rng(4)


@pytest.fixture(autouse=True)
def in_folder(tmp_path: Path) -> object:
    token = asset_root.set(tmp_path)
    yield
    asset_root.reset(token)


def write(
    path: Path, sound: np.ndarray, rate: int = RATE, codec: str = "pcm_s16le", start: int = 0
) -> Path:
    """One row is written as mono, two as stereo."""
    layout = "stereo" if sound.shape[0] == 2 else "mono"
    with av.open(str(path), "w") as container:
        stream = container.add_stream(codec, rate=rate, layout=layout)
        assert isinstance(stream, AudioStream)
        for first in range(0, sound.shape[1], 1024):
            part = np.ascontiguousarray(sound[:, first : first + 1024], np.float32)
            frame = AudioFrame.from_ndarray(part, format="fltp", layout=layout)
            frame.sample_rate = rate
            frame.pts = first + start
            container.mux(stream.encode(frame))
        container.mux(stream.encode(None))
    return path


def tick(rate: int = RATE) -> np.ndarray:
    t = np.arange(rate // 50) / rate
    return (np.cos(2 * np.pi * 1500 * t) * np.exp(-t * 400)).astype(np.float32)


def ticks(times: list[float], seconds: float, rate: int = RATE) -> np.ndarray:
    out = np.zeros((1, round(seconds * rate)), np.float32)
    for time in times:
        first = round(time * rate)
        part = tick(rate)[: out.shape[1] - first]
        out[0, first : first + part.size] += part * 0.8
    return out


def starts(sound: np.ndarray, gap: float = 0.2) -> list[float]:
    """When each separate sound begins, in seconds."""
    loud = np.abs(sound).max(axis=0)
    spots = np.flatnonzero(loud > 0.4 * loud.max()) / RATE
    return [float(t) for i, t in enumerate(spots) if i == 0 or t - spots[i - 1] > gap]


def silent(root: Path, seconds: float = 2.0, **options: float) -> Project:
    if not (root / "black.mkv").exists():
        flat(root / "black.mkv", (0, 0, 0), "bgr0", 300)
    p = Project(size=SIZE, **options)  # type: ignore[arg-type]
    p.video("black.mkv", at=0, until=seconds)
    return p


def compiled(p: Project, root: Path) -> Plan:
    return compile_project(p, root)


def test_flash_and_click_stay_together_for_ten_minutes(tmp_path: Path) -> None:
    fps = Fraction(30000, 1001)  # the rate at which small rounding errors add up
    flat(tmp_path / "black.mkv", (0, 0, 0), "bgr0", 130)
    flat(tmp_path / "white.mkv", (255, 255, 255), "bgr0", 10)
    write(tmp_path / "tick.wav", ticks([0], 0.1))
    p = Project(size=SIZE, fps=fps)
    shot = Fraction(120) / fps
    moments = [i * shot + 60 / fps for i in range(150)]
    for i, moment in enumerate(moments):
        p.video("black.mkv", at=float(i * shot), until=float((i + 1) * shot), name=f"b{i}")
        p.video("white.mkv", at=float(moment), until=float(moment + 2 / fps), z=1, name=f"w{i}")
        p.audio("tick.wav", at=float(moment))
    plan = compiled(p, tmp_path)
    assert plan.frames / fps > 600
    render(plan, tmp_path / "out.mp4", workers=1)

    flashes = []
    with av.open(str(tmp_path / "out.mp4")) as container:
        dark = True
        for frame in container.decode(video=0):
            bright = frame.to_ndarray(format="gray")[80, 48] > 128
            if bright and dark:
                flashes.append(frame.time)
            dark = not bright
    clicks = starts(read(tmp_path / "out.mp4"))
    assert len(flashes) == len(clicks) == 150
    apart = np.abs(np.array(flashes) - np.array(clicks))
    assert apart.max() < 0.001  # half a frame would be 0.0167


@pytest.mark.parametrize("bpm", [93.7, 120, 128])
def test_beats_land_on_a_click_track(tmp_path: Path, bpm: float) -> None:
    times = [0.21 + i * 60 / bpm for i in range(int(29.7 * bpm / 60))]
    write(tmp_path / "clicks.wav", ticks(times, 30))
    p = Project()
    beat = p.audio("clicks.wav").beats()
    assert abs(len(beat) - len(times)) <= 1
    found = np.array(beat[: len(times) - 1])
    assert np.abs(found - times[: found.size]).max() < 0.004
    # The same beats, when the song starts later in the file and in the video.
    moved = p.audio("clicks.wav", at=2.0, start=10.0).beats()
    expected = [time - 8 for time in times if time >= 10]
    assert np.abs(np.array(moved[:20]) - expected[:20]).max() < 0.004


def drums(bpm: float, seconds: float) -> tuple[np.ndarray, list[float]]:
    """Kick on one, softer kick on three, snare on two and four, hats between."""
    t = np.arange(RATE // 4) / RATE
    kick = np.sin(2 * np.pi * np.cumsum(50 + 100 * np.exp(-t * 30)) / RATE) * np.exp(-t * 14)
    snare = (RNG.standard_normal(t.size) * 0.4 + np.sin(1194 * t) * 0.4) * np.exp(-t * 22)
    hat = np.diff(RNG.standard_normal(t.size + 1)) * 0.15 * np.exp(-t * 90)
    out = np.zeros((1, round(seconds * RATE)), np.float32)
    gap = 60 / bpm
    times = [0.4 + i * gap for i in range(int((seconds - 1) / gap))]
    for i, time in enumerate(times):
        hits = [(time, [kick * 1.2, snare * 0.8, kick * 0.7, snare * 0.8][i % 4])]
        for at, part in [*hits, (time, hat), (time + gap / 2, hat)]:
            first = round(at * RATE)
            out[0, first : first + part.size] += part
    return out * 0.5, times


def test_drums_give_beats_bars_hits_and_levels(tmp_path: Path) -> None:
    sound, times = drums(110, 24)
    write(tmp_path / "drums.wav", sound)
    p = Project()
    song = p.audio("drums.wav")
    assert np.abs(np.array(song.beats()[: len(times)]) - times).max() < 0.006
    assert np.abs(np.array(song.downbeats()[:8]) - times[:32:4]).max() < 0.006
    hits = song.hits(min_gap=0.3)
    assert min(b - a for a, b in zip(hits, hits[1:], strict=False)) >= 0.3
    assert all(min(abs(hit - time) for time in times) < 0.015 for hit in hits)
    bass = song.level("bass").map(1, 2)
    assert bass.at(times[4] + 0.03) > 1.7
    assert bass.at(times[5] - 0.02) < 1.3


def test_loud_off_beats_do_not_shift_the_grid() -> None:
    """The bass decides when something hits just as hard between the beats."""
    sound, times = drums(118, 24)
    for time in times:
        first = round((time + 30 / 118) * RATE)
        sound[0, first : first + RATE // 50] += tick()[: sound.shape[1] - first] * 0.6
    found = np.array(study(np.repeat(sound, 2, axis=0)).beats[: len(times)])
    assert np.abs(found - times).max() < 0.01


def test_noise_is_not_trusted_and_the_grid_can_be_given(tmp_path: Path) -> None:
    noise = RNG.standard_normal((2, 20 * RATE)).astype(np.float32) * 0.1
    assert study(noise).confidence < 0.6
    assert study(np.zeros((2, 5 * RATE), np.float32)).beats == []
    write(tmp_path / "noise.wav", noise)
    beat = Project().audio("noise.wav", at=1, start=2).beats(bpm=120, offset=0.21)
    assert beat[:3] == pytest.approx([1.21, 1.71, 2.21])


def test_level_drives_a_parameter(tmp_path: Path) -> None:
    sound, times = drums(110, 6)
    write(tmp_path / "drums.wav", sound)
    p = silent(tmp_path, 4)
    clip = p.layers[0]
    assert isinstance(clip, VideoClip)
    clip.scale(p.audio("drums.wav").level("bass").map(1.0, 1.5))
    layer = compiled(p, tmp_path).layers[0]
    assert isinstance(layer, VideoLayer)
    sizes = [pose.samples[0][0] for pose in layer.poses]
    hit = round(times[4] * 30) + 1
    assert sizes[hit] > 1.3 > sizes[hit - 3]


@pytest.mark.parametrize("codec", ["wav", "mp3", "m4a", "mkv"])
@pytest.mark.parametrize("rate", [44100, 48000])
def test_files_read_in_time(tmp_path: Path, codec: str, rate: int) -> None:
    names = {"wav": "pcm_s16le", "mp3": "libmp3lame", "m4a": "aac", "mkv": "flac"}
    if codec == "mkv":
        names["mkv"] = "aac"
    path = write(tmp_path / f"a.{codec}", ticks([0.5, 1.7], 2.5, rate), rate, names[codec])
    sound = read(path)
    assert sound.shape[0] == 2
    assert abs(sound.shape[1] / RATE - 2.5) < 0.06
    assert starts(sound) == pytest.approx([0.5, 1.7], abs=0.002)
    assert duration(path) == pytest.approx(2.5, abs=0.06)


def test_a_video_and_its_sound_share_a_clock(tmp_path: Path) -> None:
    """The sound track begins 0.3 seconds after the picture."""
    picture = make(tmp_path / "p.mp4")
    sound = write(tmp_path / "s.m4a", ticks([0.4], 1.0), codec="aac")
    with (
        av.open(str(tmp_path / "both.mkv"), "w") as out,
        av.open(str(picture)) as a,
        av.open(str(sound)) as b,
    ):
        video = out.add_stream_from_template(a.streams.video[0])
        audio = out.add_stream_from_template(b.streams.audio[0])
        for packet in a.demux(video=0):
            if packet.size:
                packet.stream = video
                out.mux(packet)
        for packet in b.demux(audio=0):
            if packet.size and packet.pts is not None and packet.dts is not None:
                packet.pts += round(0.3 * RATE)
                packet.dts += round(0.3 * RATE)
                packet.stream = audio
                out.mux(packet)
    assert starts(read(tmp_path / "both.mkv")) == pytest.approx([0.7], abs=0.003)


def test_placement_is_exact_to_the_sample(tmp_path: Path) -> None:
    pulse = np.zeros((1, RATE), np.float32)
    pulse[0, 100] = 0.9
    write(tmp_path / "pulse.wav", pulse)
    p = silent(tmp_path)
    p.audio("pulse.wav", at=0.123456)
    p.audio("pulse.wav", at=1.0, start=0.001)
    sound = mix(compiled(p, tmp_path))
    assert sound.shape == (2, 2 * RATE)
    where = np.flatnonzero(np.abs(sound[0]) > 0.5).tolist()
    assert where == [round(0.123456 * RATE) + 100, RATE + 100 - 48]


def test_gain_fades_and_cutting_at_the_end(tmp_path: Path) -> None:
    write(tmp_path / "flat.wav", np.full((2, 5 * RATE), 0.5, np.float32))
    p = silent(tmp_path)
    p.audio("flat.wav", gain=-6.0206).fade(in_=0.5, out=0.5)
    sound = mix(compiled(p, tmp_path))[0]
    assert sound[RATE] == pytest.approx(0.25, abs=1e-3)
    assert sound[0] == pytest.approx(0, abs=1e-3)
    assert sound[-1] == pytest.approx(0, abs=1e-3)  # fades to the end of the video
    assert sound[RATE // 4] == pytest.approx(0.125, abs=2e-3)


def test_ducking(tmp_path: Path) -> None:
    write(tmp_path / "flat.wav", np.full((2, 5 * RATE), 0.5, np.float32))
    voice = np.zeros((1, 5 * RATE), np.float32)
    voice[0, 2 * RATE : 3 * RATE] = np.sin(np.arange(RATE) * 0.05) * 1e-1
    write(tmp_path / "voice.wav", voice)
    p = silent(tmp_path, 5)
    song = p.audio("flat.wav")
    song.duck(under=p.audio("voice.wav", gain=-80), amount=-20)
    sound = mix(compiled(p, tmp_path))[0]
    assert sound[RATE] == pytest.approx(0.5, abs=1e-3)
    assert sound[2 * RATE + 100] == pytest.approx(0.05, abs=0.02)  # already down as it begins
    assert sound[RATE * 5 // 2] == pytest.approx(0.05, abs=2e-3)
    assert sound[4 * RATE] == pytest.approx(0.5, abs=1e-3)


def test_loudness_matches_the_standard() -> None:
    t = np.arange(20 * RATE) / RATE
    tone = np.sin(2 * np.pi * 997 * t).astype(np.float32)
    both = np.stack([tone, tone])
    assert measure(both * 10 ** (-23 / 20)) == pytest.approx(-23, abs=0.1)  # EBU Tech 3341
    assert measure(both * 0) == -np.inf
    between = np.sin(2 * np.pi * 12000 * t[:RATE] + np.pi / 4).astype(np.float32)
    assert np.abs(between).max() < 0.72  # samples miss the peak
    assert true_peak(np.stack([between, between])) == pytest.approx(0, abs=0.35)


def test_mix_reaches_its_target_without_clipping(tmp_path: Path) -> None:
    sound, _ = drums(120, 10)
    for scale in (0.02, 0.5):
        done = normalise(np.repeat(sound, 2, axis=0) * np.float32(scale), -14)
        assert measure(done) == pytest.approx(-14, abs=0.7)
        assert true_peak(done) <= -1
    spiky = np.repeat(sound, 2, axis=0) * np.float32(0.1)
    spiky[:, RATE] = 1.5  # one sample that hardly counts towards loudness
    ready = spiky * np.float32(10 ** ((-14 - measure(spiky)) / 20))
    assert true_peak(normalise(ready, -14)) <= -1  # on target already, but still limited
    write(tmp_path / "drums.wav", sound)
    p = silent(tmp_path, 8, loudness=-16)
    p.audio("drums.wav")
    render(compiled(p, tmp_path), tmp_path / "out.mp4", workers=1)
    final = read(tmp_path / "out.mp4")
    assert measure(final) == pytest.approx(-16, abs=0.7)
    assert true_peak(final) <= -0.7  # AAC moves peaks a little


@pytest.mark.parametrize("name", SOUNDS)
def test_effects(tmp_path: Path, name: str) -> None:
    sound, peak = make_sound(name, SOUNDS[name])
    assert np.isfinite(sound).all()
    assert np.abs(sound).max() == pytest.approx(0.5)
    assert abs(sound.mean()) < 0.02
    make_sound.cache_clear()
    assert (make_sound(name, SOUNDS[name])[0] == sound).all()
    p = silent(tmp_path, 4)
    p.sfx(name, at=2.5)
    p.sfx(name, at=0.01, anchor="start")
    mixed = mix(compiled(p, tmp_path))
    first = round(2.5 * RATE) - peak
    part = sound[:, : 4 * RATE - first]
    assert np.allclose(mixed[:, first : first + part.shape[1]][:, -100:], part[:, -100:], atol=1e-6)


def test_sound_changes_do_not_render_video(tmp_path: Path) -> None:
    write(tmp_path / "a.wav", ticks([0.5], 2))
    p = silent(tmp_path)
    assert render(compiled(p, tmp_path), tmp_path / "out.mp4", workers=1).rendered == 1
    with av.open(str(tmp_path / "out.mp4")) as container:
        assert not container.streams.audio  # nothing asked for sound
    for gain in (0, -6):
        p = silent(tmp_path)
        p.audio("a.wav", gain=gain)
        assert render(compiled(p, tmp_path), tmp_path / "out.mp4", workers=1).rendered == 0
    with av.open(str(tmp_path / "out.mp4")) as container:
        track = container.streams.audio[0].codec_context
        assert (track.name, track.sample_rate, track.layout.name) == ("aac", 48000, "stereo")
        pictures = container.streams.video[0]
        assert pictures.start_time == 0
    assert read(tmp_path / "out.mp4").shape[1] / RATE == pytest.approx(2, abs=0.03)


def test_long_mixes_stay_within_memory(tmp_path: Path) -> None:
    write(tmp_path / "a.wav", ticks([0.5], 60))
    p = silent(tmp_path, 10)
    p.audio("a.wav")
    plan = compiled(p, tmp_path)
    tracemalloc.start()
    normalise(mix(plan), -14)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < 200 * 1024**2


def test_mistakes_are_explained(tmp_path: Path) -> None:
    write(tmp_path / "a.wav", ticks([0.5, 1.0, 1.5, 2.0, 2.5], 3))
    make(tmp_path / "mute.mp4")

    def fail(action: object) -> CaiError:
        assert callable(action)
        with pytest.raises(CaiError) as caught:
            action()
        assert caught.value.location and caught.value.location.startswith("test_sound.py")
        return caught.value

    p = silent(tmp_path)
    assert fail(lambda: p.sfx("woosh", at=1)).fix == 'use "whoosh"'
    assert "There is no [99]" in fail(lambda: p.audio("a.wav").beats()[99]).message
    assert fail(lambda: p.audio("none.wav").beats()).code == "E001"
    assert fail(lambda: p.audio("a.wav").level("bas")).fix == 'use "bass"'

    def built(path: str, **options: float) -> object:
        q = silent(tmp_path)
        q.audio(path, **options)
        return lambda: compiled(q, tmp_path)

    late = fail(built("a.wav", at=0.5, until=1.9, start=2))
    assert (late.code, late.fix) == ("E002", "until=1.500, or leave until out")
    assert "0.400s past" in late.message
    assert "no audio track" in fail(built("mute.mp4")).message
