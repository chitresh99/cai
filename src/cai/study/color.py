"""The colours of a video, and which built-in look they are closest to."""

from functools import cache

import cv2
import numpy as np

from cai.looks.colors import run
from cai.looks.names import LOOKS

_WEIGHTS = np.array([0.0722, 0.7152, 0.2126])


def palette(thumbs: np.ndarray, count: int = 5) -> list[dict[str, object]]:
    """The main colours, with the share of the picture each one covers."""
    pixels = thumbs[:: max(1, len(thumbs) // 200)].reshape(-1, 3).astype(np.float32)
    lab = cv2.cvtColor(pixels[None] / 255, cv2.COLOR_BGR2Lab)[0]
    cv2.setRNGSeed(1)
    stop = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
    count = min(count, len(np.unique(lab.round(), axis=0)))
    _, labels, centres = cv2.kmeans(lab, count, None, stop, 3, cv2.KMEANS_PP_CENTERS)  # type: ignore[call-overload]
    colors = cv2.cvtColor(np.asarray(centres, np.float32)[None], cv2.COLOR_Lab2BGR)[0]
    shares = np.bincount(labels.ravel(), minlength=count) / labels.size
    made: list[dict[str, object]] = []
    for i in np.argsort(-shares):
        blue, green, red = np.clip(np.rint(colors[i] * 255), 0, 255).astype(int)
        made.append({"color": f"#{red:02X}{green:02X}{blue:02X}", "share": round(shares[i], 3)})
    return made


def signature(pixels: np.ndarray) -> dict[str, float]:
    """A few numbers for BGR pixels, from 0 to 1, that describe a grade."""
    colors = pixels.reshape(-1, 3).astype(np.float64)
    if colors.max() > 1.5:
        colors = colors / 255
    light = colors @ _WEIGHTS
    low, high = np.percentile(light, (5, 95))
    dark, bright = light <= np.percentile(light, 33), light >= np.percentile(light, 67)

    def tint(part: np.ndarray) -> tuple[float, float]:
        blue, green, red = colors[part].mean(axis=0)
        return float(red - blue), float(green - (red + blue) / 2)

    (dark_warm, dark_green), (bright_warm, bright_green) = tint(dark), tint(bright)
    return {
        "contrast": float(high - low),
        "saturation": float((colors.max(axis=1) - colors.min(axis=1)).mean()),
        "black_level": float(np.percentile(light, 1)),
        "warmth": float((colors[:, 2] - colors[:, 0]).mean()),
        "dark_warmth": dark_warm,
        "dark_green": dark_green,
        "bright_warmth": bright_warm,
        "bright_green": bright_green,
    }


_SCALE = {
    "contrast": 0.25, "saturation": 0.12, "black_level": 0.1, "warmth": 0.12, "dark_warmth": 0.1,
    "dark_green": 0.05, "bright_warmth": 0.12, "bright_green": 0.05,
}  # fmt: skip


@cache
def _looks() -> dict[str, dict[str, float]]:
    """What each look does to an ordinary picture: many greys, some skin, sky, leaves and red."""
    ramp = np.linspace(0.03, 0.95, 24)
    tints = np.array([[1, 1, 1], [1, 1, 1], [1, 1, 1], [1.25, 1, 0.8], [0.8, 1, 1.25],
                      [0.9, 1.12, 0.75], [1.4, 0.8, 0.75]])  # fmt: skip
    chart = np.clip(ramp[:, None, None] * tints[None], 0, 1).astype(np.float32)  # RGB
    made = {"none": signature(chart[..., ::-1])}
    for name in LOOKS:
        made[name] = signature(
            np.clip(run(((name, (("strength", 1.0),)),), chart), 0, 1)[..., ::-1]
        )
    return made


def closest_look(found: dict[str, float]) -> str:
    """The built-in look whose result is most like this. "none" if that is no look at all."""

    def distance(name: str) -> float:
        other = _looks()[name]
        return sum(((found[key] - other[key]) / size) ** 2 for key, size in _SCALE.items())

    return min(_looks(), key=distance)
