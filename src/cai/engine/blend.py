"""Lay one whole picture over another."""

import cv2
import numpy as np

from cai.engine.composite import over
from cai.engine.pool import FramePool

_BRIGHT = 140  # out of 255: above this, black stands out more


def straighten(image: np.ndarray, out: np.ndarray, pool: FramePool) -> None:
    """Undo premultiplied alpha."""
    cv2.divide(image, _alpha(image, pool, image.shape), dst=out, scale=255)


def _alpha(image: np.ndarray, pool: FramePool, whole: tuple[int, ...]) -> np.ndarray:
    """The alpha of an image in all four channels."""
    height, width = image.shape[:2]
    single = pool.get("one", *whole[:2])[:height, :width]
    four = pool.get("weight", *whole)[:height, :width]
    cv2.extractChannel(image, 3, single)
    cv2.cvtColor(single, cv2.COLOR_GRAY2BGRA, dst=four)
    return four


def blend(canvas: np.ndarray, image: np.ndarray, mode: str, pool: FramePool) -> None:
    """Draw premultiplied `image` over an opaque canvas."""
    alpha = pool.get("one", *canvas.shape[:2])  # a slice would be copied to new memory
    left, top, width, height = cv2.boundingRect(cv2.extractChannel(image, 3, alpha))
    if not width:
        return
    area = canvas[top : top + height, left : left + width]
    image = image[top : top + height, left : left + width]
    if mode == "normal":
        over(area, image, canvas, pool)
        return
    mixed = pool.get("mixed", *canvas.shape)[:height, :width]
    if mode == "add":
        cv2.add(area, image, dst=area)
    elif mode == "screen":  # a + b - ab
        cv2.multiply(area, image, dst=mixed, scale=1 / 255)
        cv2.subtract(area, mixed, dst=mixed)
        cv2.add(mixed, image, dst=area)
    elif mode == "lighten":
        cv2.max(area, image, dst=area)
    elif mode == "difference":
        cv2.absdiff(area, image, dst=area)
    elif mode == "contrast":  # the shape of the layer in black or white, whichever can be seen
        shape = alpha[top : top + height, left : left + width]
        blue, green, red = cv2.mean(area, mask=shape)[:3]
        cv2.cvtColor(shape, cv2.COLOR_GRAY2BGRA, dst=mixed)
        if 0.0722 * blue + 0.7152 * green + 0.2126 * red > _BRIGHT:
            mixed[:] = 0
        cv2.insertChannel(shape, mixed, 3)
        over(area, mixed, canvas, pool)
    else:
        # What the other modes give where the image is solid, then let it through by its alpha.
        solid = pool.get("solid", *canvas.shape)[:height, :width]
        cv2.divide(image, _alpha(image, pool, canvas.shape), dst=solid, scale=255)
        if mode == "multiply":
            cv2.multiply(area, solid, dst=mixed, scale=1 / 255)
        elif mode == "darken":
            cv2.min(area, solid, dst=mixed)
        else:
            _overlay(area, solid, mixed, pool, canvas.shape)
        cv2.multiply(mixed, _alpha(image, pool, canvas.shape), dst=mixed, scale=1 / 255)
        cv2.mixChannels([image], [mixed], [3, 3])
        over(area, mixed, canvas, pool)
    area[:, :, 3] = 255


def _overlay(
    area: np.ndarray, top: np.ndarray, out: np.ndarray, pool: FramePool, shape: tuple[int, ...]
) -> None:
    """Multiply the dark parts beneath and screen the light ones."""
    height, width = area.shape[:2]
    light = pool.get("light", *shape)[:height, :width]
    mask = pool.get("mask", *shape)[:height, :width]
    cv2.multiply(area, top, dst=out, scale=2 / 255)
    cv2.bitwise_not(area, dst=light)
    cv2.bitwise_not(top, dst=mask)
    cv2.multiply(light, mask, dst=light, scale=2 / 255)
    cv2.bitwise_not(light, dst=light)
    cv2.threshold(area, 127, 255, cv2.THRESH_BINARY, dst=mask)
    cv2.bitwise_and(light, mask, dst=light)
    cv2.bitwise_not(mask, dst=mask)
    cv2.bitwise_and(out, mask, dst=out)
    cv2.bitwise_or(out, light, dst=out)
