"""Join segments by copying their packets. Nothing is decoded or encoded here."""

from collections.abc import Iterator
from contextlib import nullcontext
from fractions import Fraction
from heapq import merge
from pathlib import Path

import av
from av.audio.stream import AudioStream
from av.container import InputContainer
from av.packet import Packet
from av.video.stream import VideoStream

from cai.errors import CaiError
from cai.files import complete


def join(
    path: Path, segments: list[tuple[Path, int]], fps: Fraction, sound: Path | None = None
) -> None:
    """Write one MP4 from segment files, each given with the frame count it must hold."""
    with (
        complete(path) as partial,
        av.open(str(partial), "w", format="mp4", options={"movflags": "+faststart"}) as output,
        av.open(str(sound)) if sound else nullcontext() as audio,
    ):
        with av.open(str(segments[0][0])) as first:
            stream = output.add_stream_from_template(first.streams.video[0])
        streams = [_pictures(segments, fps, stream)]
        if audio:
            track = output.add_stream_from_template(audio.streams.audio[0])
            streams.append(_sound(audio, track))
        # In time order, so that a player never has to look far ahead for either.
        for _, packet in merge(*streams, key=lambda item: item[0]):
            output.mux(packet)


def _pictures(
    segments: list[tuple[Path, int]], fps: Fraction, stream: VideoStream
) -> Iterator[tuple[Fraction, Packet]]:
    offset = 0
    for file, length in segments:
        with av.open(str(file)) as container:
            source = container.streams.video[0]
            if source.codec_context.extradata != stream.codec_context.extradata:
                raise _damaged(file, "its encoder settings differ from the first segment")
            count = 0
            for packet in container.demux(source):
                if packet.size == 0 or packet.pts is None or packet.dts is None:
                    continue
                ticks = Fraction(packet.time_base.numerator, packet.time_base.denominator) * fps
                packet.pts = round(packet.pts * ticks) + offset
                packet.dts = round(packet.dts * ticks) + offset
                packet.duration = 1
                packet.time_base = 1 / fps
                packet.stream = stream
                yield packet.dts / fps, packet
                count += 1
        if count != length:
            raise _damaged(file, f"it holds {count} frames instead of {length}")
        offset += length


def _sound(container: InputContainer, stream: AudioStream) -> Iterator[tuple[Fraction, Packet]]:
    for packet in container.demux(audio=0):
        if packet.size and packet.dts is not None:
            base = Fraction(packet.time_base.numerator, packet.time_base.denominator)
            packet.stream = stream
            yield packet.dts * base, packet


def _damaged(file: Path, reason: str) -> CaiError:
    file.unlink(missing_ok=True)
    return CaiError(
        "E009",
        f"A cached segment was damaged: {reason}.",
        fix="render again; the damaged segment has been removed",
    )
