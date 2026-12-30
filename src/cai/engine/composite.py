"""Place source frames on the output frame."""

import math
from fractions import Fraction

import cv2
import numpy as np

from cai.engine.pool import FramePool
from cai.engine.still import Still
from cai.plan import AdjustLayer, CutLayer, Layer, Matrix, Pose, mask_of


def draw(
    canvas: np.ndarray,
    image: np.ndarray,
    fit: str,
    pixel_aspect: Fraction,
    opaque: bool,
    pool: FramePool,
) -> None:
    """Fit `image` to `canvas` and draw it over what is already there."""
    height, width = canvas.shape[:2]
    if fit == "blur_fill":
        small = _backdrop(canvas, image, pixel_aspect, pool)
        _over(canvas, small, opaque, pool)
    if fit == "cover":
        image = _cover(image, width, height, pixel_aspect)
    elif fit != "stretch":
        canvas = _contain(canvas, image, pixel_aspect)
    _over(canvas, image, opaque, pool)


def _backdrop(
    canvas: np.ndarray, image: np.ndarray, pixel_aspect: Fraction, pool: FramePool
) -> np.ndarray:
    """The image filling the frame, blurred, at quarter size."""
    height, width = canvas.shape[:2]
    small = pool.get("small", max(1, height // 4), max(1, width // 4), 4)
    _resize(_cover(image, width, height, pixel_aspect), small)
    cv2.GaussianBlur(small, (0, 0), max(1.0, width / 108), dst=small)
    return small


def draw_posed(
    canvas: np.ndarray,
    image: np.ndarray,
    pose: Pose,
    scale: tuple[float, float],
    pixel_aspect: Fraction,
    fit: str,
    fills: bool,
    opaque: bool,
    pool: FramePool,
    still: Still | None = None,
) -> None:
    """Draw `image` where its pose puts it. `scale` is the canvas size over the project size.

    `fills` says the result hides the whole canvas, so there is nothing to blend with. `still`
    is the same image when it never changes, with its smaller copies.
    """
    height, width = canvas.shape[:2]
    if fit == "blur_fill":
        backdrop = _backdrop(canvas, image, pixel_aspect, pool)
        if pose.opacity < 1:
            cv2.convertScaleAbs(backdrop, dst=backdrop, alpha=pose.opacity)
        _over(canvas, backdrop, opaque and pose.opacity == 1, pool)
        fills = False  # the picture on top of it does not
    image, shrink = _shrink(image, pose, scale, pool, still)
    matrices = [_to_canvas(matrix, scale, shrink) for matrix in pose.samples]
    spread = pose.spread * max(scale)
    if fills:
        border = cv2.BORDER_REFLECT if pose.mirror else cv2.BORDER_REPLICATE
        warp(image, matrices, spread, canvas, border, pool)
        return
    window = pose.window
    endless = pose.mirror or (window is not None and window.full)
    area = (0, 0, width, height) if endless else _bounds(image, matrices, width, height)
    corners = np.array(window.corners) * scale if window else None
    if area and corners is not None:
        area = _within(area, corners)
    if area is None:
        return
    left, top, right, bottom = area
    part = pool.get("part", height, width, 4)[: bottom - top, : right - left]
    for matrix in matrices:
        matrix[:, 2] -= (left, top)
    outside = cv2.BORDER_REPLICATE if endless else cv2.BORDER_CONSTANT
    border = cv2.BORDER_REFLECT if pose.mirror else outside
    warp(image, matrices, spread, part, border, pool, (height, width))
    if window and corners is not None and not window.upright:
        _trim(part, corners - (left, top), (height, width), pool)
    if pose.opacity < 1:
        cv2.convertScaleAbs(part, dst=part, alpha=pose.opacity)
    over(canvas[top:bottom, left:right], part, canvas, pool)


def _within(
    area: tuple[int, int, int, int], corners: np.ndarray
) -> tuple[int, int, int, int] | None:
    """The part of an area inside a window. Upright edges are put on whole pixels, so that two
    windows that share one never leave a gap."""
    left, top = np.floor(corners.min(axis=0) + 0.5).astype(int)
    right, bottom = np.floor(corners.max(axis=0) + 0.5).astype(int)
    left, top = max(area[0], int(left)), max(area[1], int(top))
    right, bottom = min(area[2], int(right)), min(area[3], int(bottom))
    return (left, top, right, bottom) if left < right and top < bottom else None


def _trim(part: np.ndarray, corners: np.ndarray, whole: tuple[int, int], pool: FramePool) -> None:
    """Clear what is outside a window with slanted sides."""
    height, width = part.shape[:2]
    edge = pool.get("edge", *whole)[:height, :width]
    edge[:] = 0
    points = np.rint((corners - 0.5) * 16).astype(np.int32)
    cv2.fillConvexPoly(edge, points, (255,), cv2.LINE_AA, 4)
    four = pool.get("behind", *whole, 4)[:height, :width]
    cv2.merge([edge] * 4, four)
    cv2.multiply(part, four, dst=part, scale=1 / 255)


def draw_sprite(
    canvas: np.ndarray,
    image: np.ndarray,
    matrices: list[np.ndarray],
    spread: float,
    opacity: float,
    pool: FramePool,
) -> None:
    """Draw a premultiplied image that covers a small part of the canvas."""
    height, width = canvas.shape[:2]
    area = _bounds(image, matrices, width, height)
    if area is None:
        return
    left, top, right, bottom = area
    part = pool.get("part", height, width, 4)[: bottom - top, : right - left]
    for matrix in matrices:
        matrix[:, 2] -= (left, top)
    # Whole-pixel moves come out of this exact, so text at rest is as sharp as it was drawn.
    warp(image, matrices, spread, part, cv2.BORDER_CONSTANT, pool, (height, width))
    if opacity < 1:
        cv2.convertScaleAbs(part, dst=part, alpha=opacity)
    over(canvas[top:bottom, left:right], part, canvas, pool)


def _to_canvas(
    matrix: Matrix, scale: tuple[float, float], shrink: tuple[float, float]
) -> np.ndarray:
    """From edges-at-zero coordinates to the pixel-centre coordinates OpenCV uses."""
    a, b, c, d, e, f = matrix
    a, b, d, e = a * shrink[0], b * shrink[1], d * shrink[0], e * shrink[1]
    c += (a + b) / 2
    f += (d + e) / 2
    x, y = scale
    return np.array([[a * x, b * x, c * x - 0.5], [d * y, e * y, f * y - 0.5]])


def _shrink(
    image: np.ndarray,
    pose: Pose,
    scale: tuple[float, float],
    pool: FramePool,
    still: Still | None = None,
) -> tuple[np.ndarray, tuple[float, float]]:
    """Halve an image that will be drawn at half size or less, so fine detail does not flicker."""
    a, b, _, d, e, _ = pose.samples[0]
    drawn = math.sqrt(abs(a * e - b * d) * scale[0] * scale[1])
    rows, columns = image.shape[:2]
    small, level = image, 0
    while drawn <= 0.5001 and min(rows, columns) >> level > 2:
        level, drawn = level + 1, drawn * 2
        if still is None:
            high, wide = small.shape[0] // 2, small.shape[1] // 2
            half = pool.get(f"half-{level}", high, wide, 4)
            cv2.resize(small, (wide, high), dst=half, interpolation=cv2.INTER_AREA)
            small = half
    if still:
        small = still.at(level)
    return small, (columns / small.shape[1], rows / small.shape[0])


def _bounds(
    image: np.ndarray, matrices: list[np.ndarray], width: int, height: int
) -> tuple[int, int, int, int] | None:
    """The part of the canvas the image touches in any sample."""
    rows, columns = image.shape[:2]
    corners = np.array([[-1, columns, -1, columns], [-1, -1, rows, rows], [1, 1, 1, 1]])
    points = np.concatenate([matrix @ corners for matrix in matrices], axis=1)
    left, top = np.floor(points.min(axis=1)).astype(int)
    right, bottom = np.ceil(points.max(axis=1)).astype(int) + 1
    left, top, right, bottom = max(left, 0), max(top, 0), min(right, width), min(bottom, height)
    return (left, top, right, bottom) if left < right and top < bottom else None


def warp(
    image: np.ndarray,
    matrices: list[np.ndarray],
    spread: float,
    out: np.ndarray,
    border: int,
    pool: FramePool,
    whole: tuple[int, int] | None = None,
) -> None:
    """Resample once, or average several samples for motion blur."""
    height, width = out.shape[:2]
    if len(matrices) == 1:
        cv2.warpAffine(image, matrices[0], (width, height), dst=out, borderMode=border)
        return
    first, last = matrices[0], matrices[-1]
    across, down = np.abs(last[:, 2] - first[:, 2])
    straight = np.allclose(first[:, :2], last[:, :2], atol=1e-9) and min(across, down) < 0.5
    if straight and border != cv2.BORDER_CONSTANT:  # a box blur along the way is exact enough
        middle = (first + last) / 2
        cv2.warpAffine(image, middle, (width, height), dst=out, borderMode=border)
        size = (max(1, min(round(across), 2 * width - 1)), max(1, min(round(down), 2 * height - 1)))
        cv2.blur(out, size, dst=out, borderType=cv2.BORDER_REFLECT)
        return
    # Long blurs hide detail, so half size looks the same and costs a quarter.
    part = 2 if spread > 64 and min(height, width) > 64 else 1
    size = (width // part, height // part)
    zoom = np.array([[size[0] / width], [size[1] / height]])
    whole = whole or (height, width)
    sample = pool.get("sample", *whole, 4)[: size[1], : size[0]]
    total = pool.get("total", *whole, 4, kind=np.float32)[: size[1], : size[0]]
    total[:] = 0
    for matrix in matrices:
        moved = matrix.copy()
        moved[:, 2] += 0.5
        moved *= zoom
        moved[:, 2] -= 0.5
        cv2.warpAffine(image, moved, size, dst=sample, borderMode=border)
        cv2.accumulate(sample, total)
    cv2.convertScaleAbs(total, dst=sample, alpha=1 / len(matrices))
    _resize(sample, out)


def _cover(image: np.ndarray, width: int, height: int, pixel_aspect: Fraction) -> np.ndarray:
    """The centred part of `image` with the shape of the output."""
    rows, columns = image.shape[:2]
    wanted = Fraction(width, height) / pixel_aspect  # in source pixels
    if Fraction(columns, rows) > wanted:
        keep = max(1, round(rows * wanted))
        left = (columns - keep) // 2
        return image[:, left : left + keep]
    keep = max(1, round(columns / wanted))
    top = (rows - keep) // 2
    return image[top : top + keep]


def _contain(canvas: np.ndarray, image: np.ndarray, pixel_aspect: Fraction) -> np.ndarray:
    """The centred part of `canvas` with the shape of the image."""
    height, width = canvas.shape[:2]
    shape = Fraction(image.shape[1], image.shape[0]) * pixel_aspect
    if shape > Fraction(width, height):
        keep = max(1, round(width / shape))
        top = (height - keep) // 2
        return canvas[top : top + keep]
    keep = max(1, round(height * shape))
    left = (width - keep) // 2
    return canvas[:, left : left + keep]


def _resize(image: np.ndarray, out: np.ndarray) -> None:
    height, width = out.shape[:2]
    if image.shape == out.shape:
        np.copyto(out, image)
        return
    smaller = image.shape[0] > height or image.shape[1] > width
    method = cv2.INTER_AREA if smaller else cv2.INTER_LINEAR
    cv2.resize(image, (width, height), dst=out, interpolation=method)


def _over(area: np.ndarray, image: np.ndarray, opaque: bool, pool: FramePool) -> None:
    if opaque:
        _resize(image, area)
        return
    top = pool.get("top", *area.shape)
    _resize(image, top)
    over(area, top, area, pool)


def over(area: np.ndarray, top: np.ndarray, whole: np.ndarray, pool: FramePool) -> None:
    """Premultiplied `top` over `area`, using buffers as large as `whole`."""
    height, width = area.shape[:2]
    alpha = pool.get("alpha", *whole.shape[:2])[:height, :width]
    behind = pool.get("behind", *whole.shape)[:height, :width]
    cv2.extractChannel(top, 3, alpha)
    cv2.bitwise_not(alpha, dst=alpha)
    cv2.merge([alpha] * 4, behind)
    cv2.multiply(area, behind, dst=behind, scale=1 / 255)
    cv2.add(top, behind, dst=area)


def plain(layer: Layer, index: int) -> bool:
    """Whether a layer can be drawn straight onto the canvas."""
    if isinstance(layer, (AdjustLayer, CutLayer)) or layer.blend != "normal" or mask_of(layer):
        return False
    return not any(fx.active(index) for fx in layer.fx)
