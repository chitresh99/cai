"""Read what a media file contains, including the time of every frame."""

import hashlib
import pickle
from fractions import Fraction
from pathlib import Path

from cai.engine import cache
from cai.errors import CaiError
from cai.files import complete
from cai.media.files import require
from cai.plan import Source

_HDR = (16, 18)  # AVCOL_TRC_SMPTE2084 and AVCOL_TRC_ARIB_STD_B67


def probe(path: Path) -> Source:
    """Describe a video, from the cache when the file has not changed."""
    require(path)
    identity = cache.identify(path)
    key = hashlib.sha256(f"{identity}|{cache.engine_version()}".encode()).hexdigest()
    entry = cache.entry("probe", key, ".pickle")
    if cache.find(entry):
        return pickle.loads(entry.read_bytes())

    from av.error import FFmpegError

    try:
        source = _read(path, identity)
    except FFmpegError as error:
        raise _unreadable(path, str(error)) from error
    with complete(entry) as partial:
        partial.write_bytes(pickle.dumps(source))
    return source


def _unreadable(path: Path, reason: str) -> CaiError:
    return CaiError(
        "E001",
        f"{path.name} cannot be read as video: {reason}.",
        fix="check that the file plays, or export it again as H.264 MP4",
    )


def _read(path: Path, identity: str) -> Source:
    """Read every packet, but decode only the first frame."""
    import av

    with av.open(str(path)) as container:
        if not container.streams.video:
            raise _unreadable(path, "it has no video track")
        stream = container.streams.video[0]
        pts: set[int] = set()
        keyframes: set[int] = set()
        ends: dict[int, int] = {}
        for packet in container.demux(stream):
            if packet.size == 0 or packet.is_discard:
                continue
            if packet.pts is None:
                raise _unreadable(path, "its frames have no timestamps")
            pts.add(packet.pts)
            ends[packet.pts] = packet.pts + (packet.duration or 0)
            if packet.is_keyframe:
                keyframes.add(packet.pts)
        if not pts:
            raise _unreadable(path, "it has no frames")
        time_base = stream.time_base
        if time_base is None:
            raise _unreadable(path, "it has no time base")

    # A fresh container, because some formats cannot seek back after the last packet.
    with av.open(str(path)) as container:
        frame = next(container.decode(video=0), None)
        if frame is None:
            raise _unreadable(path, "no frame decodes")
        if frame.color_trc in _HDR:
            raise CaiError(
                "E001",
                f"{path.name} is HDR, which cai cannot convert yet.",
                fix="export it as SDR (BT.709) first",
            )
        aspect = container.streams.video[0].sample_aspect_ratio
        rotation = frame.rotation % 360
        width, height = frame.width, frame.height
        opaque = not any(part.is_alpha for part in frame.format.components)

    if rotation % 90:
        raise _unreadable(path, f"it is rotated by {rotation} degrees")
    pixel_aspect = Fraction(aspect.numerator, aspect.denominator) if aspect else Fraction(1)
    if rotation in (90, 270):
        width, height, pixel_aspect = height, width, 1 / pixel_aspect
    order = sorted(pts)
    end = ends[order[-1]]
    if end == order[-1]:  # no duration stored, so assume it lasts as long as the one before
        end += order[-1] - order[-2] if len(order) > 1 else 1
    return Source(
        path=str(path),
        identity=identity,
        width=width,
        height=height,
        rotation=rotation,
        pixel_aspect=pixel_aspect,
        opaque=opaque,
        time_base=Fraction(time_base.numerator, time_base.denominator),
        pts=tuple(order),
        keyframes=tuple(sorted(keyframes)) or (order[0],),
        end=end,
    )
