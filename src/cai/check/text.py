"""Checks on text: where it is, for how long, and whether it stands out."""

import math
from dataclasses import replace

import cv2
import numpy as np

from cai.check.finding import Finding
from cai.engine.render import FrameRenderer
from cai.plan import Matrix, Plan, Pose, Sprite, TextLayer
from cai.project import Project
from cai.text.clip import TextClip
from cai.text.raster import raster
from cai.text.split import clusters
from cai.timing import to_seconds

_SHORT = 540  # pixels on the shorter side of the frames that contrast is measured on
_CONTRAST = 1.8  # the ratio WCAG defines, where 1 is no difference and 21 is black on white
_LOST = 0.35  # of the outline of the letters
_TOUCHING = 0.003  # of the height, which nobody would see
_BLINK, _LETTER = 0.12, 0.035  # seconds to notice text, and to read each letter of it


def text(plan: Plan, project: Project) -> list[Finding]:
    clips = {clip.name: clip for clip in project.layers if isinstance(clip, TextClip)}
    layers = [layer for layer in plan.layers if isinstance(layer, TextLayer)]
    found: list[Finding] = []
    for layer in layers:
        found += _place(plan, project, layer, clips[layer.name])
        if not clips[layer.name].spoken:  # captions go as fast as the voice
            found += _time(plan, layer, clips[layer.name])
    return found + _contrasts(plan, [(layer, clips[layer.name]) for layer in layers])


def _letters(layer: TextLayer, clip: TextClip) -> set[int]:
    """The sprites that are the letters themselves, not their shadow, outline or box."""
    return {
        i
        for i, sprite in enumerate(layer.sprites)
        if sprite.font and sprite.color in clip.inks and not sprite.blur and sprite.paint == "fill"
    }


def _shown(layer: TextLayer, letters: set[int]) -> list[float]:
    """How much of the text can be seen on each of its frames, from 0 to 1."""
    amounts: list[float] = []
    for stamps, pose in zip(layer.stamps, layer.poses, strict=True):
        seen = (
            stamp.opacity * len(layer.sprites[stamp.sprite].text)
            for stamp in stamps
            if stamp.sprite in letters
        )
        amounts.append(sum(seen) * pose.opacity)
    most = max(amounts, default=0)
    return [amount / most if most else 0.0 for amount in amounts]


# W102


def _place(plan: Plan, project: Project, layer: TextLayer, clip: TextClip) -> list[Finding]:
    letters = _letters(layer, clip)
    shown = _shown(layer, letters)
    clear = [i for i, amount in enumerate(shown) if amount > 0.5]
    if not clear:
        return []
    width, height = plan.size
    above, below, sides = project.safe_area
    left, top, right, bottom = sides * width, above * height, width * (1 - sides), height
    bottom -= below * height
    boxes: dict[Sprite, tuple[float, float, float, float] | None] = {}
    outside: list[tuple[float, float, float, float]] = []
    for i in clear:
        box = _box(layer, i, letters, boxes)
        if box:
            over = left - box[0], top - box[1], box[2] - right, box[3] - bottom
            outside.append(tuple(max(0.0, side) for side in over))  # type: ignore[arg-type]
    bad = [over for over in outside if max(over) > _TOUCHING * height]
    if len(bad) * 2 < len(outside) or not bad:
        return []  # only passing through
    over = sorted(bad, key=sum)[len(bad) // 2]
    names = ("left", "top", "right", "bottom")
    said = ", ".join(
        f"{amount:.0f} px past the {side}"
        for side, amount in zip(names, over, strict=True)
        if amount >= 1
    )
    fixes: list[str] = []
    if over[0] >= 1 and over[2] >= 1:
        fixes.append(f"make it narrower, such as .fit(width={math.floor(right - left)})")
    elif max(over[0], over[2]) >= 1:
        fixes.append(f"add {math.ceil(over[0]) - math.ceil(over[2])} to dx in place()")
    if over[1] >= 1 and over[3] >= 1:
        fixes.append("make it smaller")
    elif max(over[1], over[3]) >= 1:
        fixes.append(f"add {math.ceil(over[1]) - math.ceil(over[3])} to dy in place()")
    message = f"The text is outside the safe area: {said}."
    time = to_seconds(layer.first + clear[0], plan.fps)
    return [Finding("W102", message, " and ".join(fixes), clip.location, layer.name, time)]


def _box(
    layer: TextLayer,
    i: int,
    letters: set[int],
    boxes: dict[Sprite, tuple[float, float, float, float] | None],
) -> tuple[float, float, float, float] | None:
    """Around the letters on one frame, in pixels of the output."""
    points: list[tuple[float, float]] = []
    for stamp in layer.stamps[i]:
        sprite = layer.sprites[stamp.sprite]
        if stamp.sprite not in letters or stamp.opacity < 0.1:
            continue
        if sprite not in boxes:
            drawn = raster(sprite, 0.5)
            boxes[sprite] = drawn and (
                drawn.x / drawn.detail,
                drawn.y / drawn.detail,
                (drawn.x + drawn.image.shape[1]) / drawn.detail,
                (drawn.y + drawn.image.shape[0]) / drawn.detail,
            )
        box = boxes[sprite]
        if box:
            corners = [(x, y) for x in (box[0], box[2]) for y in (box[1], box[3])]
            points += [_move(layer.poses[i].samples[0], _move(stamp.matrix, c)) for c in corners]
    if not points:
        return None
    across, down = zip(*points, strict=True)
    return min(across), min(down), max(across), max(down)


def _move(matrix: Matrix, point: tuple[float, float]) -> tuple[float, float]:
    a, b, c, d, e, f = matrix
    x, y = point
    return a * x + b * y + c, d * x + e * y + f


# W103


def _time(plan: Plan, layer: TextLayer, clip: TextClip) -> list[Finding]:
    clear = sum(amount > 0.5 for amount in _shown(layer, _letters(layer, clip)))
    letters = sum(bool(letter.strip()) for letter in clusters(clip.text))
    need = math.ceil((_BLINK + _LETTER * letters) * plan.fps - 1e-6)
    if clear >= need:
        return []
    longer = to_seconds(layer.end + need - clear, plan.fps)
    return [
        Finding(
            "W103",
            f"It can be read for {to_seconds(clear, plan.fps):.2f}s, but {letters} letters need "
            f"about {to_seconds(need, plan.fps):.2f}s.",
            f"until={math.ceil(longer * 1000) / 1000:.3f}, or use fewer words",
            clip.location,
            layer.name,
            to_seconds(layer.first, plan.fps),
        )
    ]


# W104


def _contrasts(plan: Plan, layers: list[tuple[TextLayer, TextClip]]) -> list[Finding]:
    scale = min(1.0, _SHORT / min(plan.size))
    size = round(plan.size[0] * scale / 2) * 2, round(plan.size[1] * scale / 2) * 2
    found: list[Finding] = []
    with FrameRenderer(plan, size) as renderer:
        for layer, clip in sorted(layers, key=lambda pair: pair[0].first):
            letters = _letters(layer, clip)
            shown = _shown(layer, letters)
            clear = [i for i, amount in enumerate(shown) if amount > 0.9]
            if not clear:
                continue
            # One clear moment is enough, so the others are looked at only if it is not.
            for at in (0.5, 0.8, 0.2):
                index = layer.first + clear[int(at * (len(clear) - 1))]
                share, bright = _lost(renderer, layer, letters, index, clip)
                if share <= _LOST:
                    break
            else:
                outline = "#000000" if bright else "#FFFFFF"
                wide = max(4, round(clip.size * 0.05))
                found.append(
                    Finding(
                        "W104",
                        f"{share:.0%} of the edges of the letters hardly stand out from what is "
                        "behind them.",
                        f'.stroke("{outline}", {wide}), a .box(...), or another colour',
                        clip.location,
                        layer.name,
                        to_seconds(index, plan.fps),
                    )
                )
    return found


def _lost(
    renderer: FrameRenderer, layer: TextLayer, letters: set[int], index: int, clip: TextClip
) -> tuple[float, bool]:
    """The share of the letters' edges with too little contrast, and whether they are bright."""
    i = index - layer.first
    stamps = tuple(stamp for stamp in layer.stamps[i] if stamp.sprite in letters)
    pose: Pose = layer.poses[i]
    only = replace(
        layer, first=index, end=index + 1, stamps=(stamps,), poses=(replace(pose, opacity=1),)
    )
    mask = renderer.alone(only, index)[:, :, 3]
    x, y, width, height = cv2.boundingRect(mask)
    if not width:
        return 0.0, True
    reach = max(2, round(clip.size * renderer.size[0] / renderer.plan.size[0] * 0.04))
    pad = reach * 6
    rows = slice(max(0, y - pad), y + height + pad)
    columns = slice(max(0, x - pad), x + width + pad)
    image, mask = renderer.frame(index)[rows, columns, :3], mask[rows, columns]
    light = _luminance(image)
    inside = (mask > 240).astype(np.float32)
    some = (mask > 8).astype(np.uint8)
    # Skip the pixels that are partly letter, then take a band as wide as an outline would be.
    near = cv2.dilate(some, np.ones((3, 3), np.uint8))
    band = cv2.dilate(near, np.ones((2 * reach + 1, 2 * reach + 1), np.uint8)) - near
    window = (6 * reach + 1, 6 * reach + 1)
    letter = _average(light, inside, window)
    around = _average(light, band.astype(np.float32), window)
    edge = (band > 0) & (letter >= 0) & (around >= 0)
    if not edge.any():
        return 0.0, True
    one, other = letter[edge], around[edge]
    ratio = (np.maximum(one, other) + 0.05) / (np.minimum(one, other) + 0.05)
    return float(np.mean(ratio < _CONTRAST)), bool(np.median(one) > 0.18)


def _luminance(image: np.ndarray) -> np.ndarray:
    share = image.astype(np.float32) / 255
    linear = np.where(share <= 0.04045, share / 12.92, ((share + 0.055) / 1.055) ** 2.4)
    return (linear @ np.array([0.0722, 0.7152, 0.2126], np.float32)).astype(np.float32)


def _average(values: np.ndarray, weight: np.ndarray, window: tuple[int, int]) -> np.ndarray:
    """The local mean where `weight` is set, or -1 where nothing near is."""
    total = cv2.blur(values * weight, window)
    count = cv2.blur(weight, window)
    return np.where(count > 1e-4, total / np.maximum(count, 1e-4), -1)
