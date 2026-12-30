"""A wall of photographs that spells a word, and a mark that stays where it is."""

from pathlib import Path

import cv2
import numpy as np
import skia

from cai import ease
from cai.engine.drawing import Frame
from cai.generate.tools import colors as listed
from cai.generate.tools import ink, write
from cai.media.sheet import ACROSS, TILE
from cai.registry import Album, AtLeastOne, FontName, Picture, Positive, Unit, generator

_SMOOTH = skia.SamplingOptions(skia.FilterMode.kLinear, skia.MipmapMode.kLinear)
_HEAVY = 900  # the weight of the letters, for a font that has weights
_MOMENTS = 6  # of an open shutter, so that small pictures rushing by do not flicker


def _tiles(files: str, upright: bool) -> list[skia.Image]:
    sheet = cv2.imread(files, cv2.IMREAD_COLOR)
    assert sheet is not None
    wide, high = TILE[::-1] if upright else TILE
    found: list[skia.Image] = []
    for top in range(0, sheet.shape[0], high):
        for column in range(ACROSS):
            part = sheet[top : top + high, column * wide : (column + 1) * wide]
            if part.max() > 24:  # the last row can be short
                found.append(_image(part))
    order = np.random.default_rng(4).permutation(len(found))
    return [found[i] for i in order]


def _image(pixels: np.ndarray) -> skia.Image:
    four = np.full((*pixels.shape[:2], 4), 255, np.uint8)
    four[:, :, :3] = pixels[:, :, :3]
    return skia.Image.fromarray(four, colorType=skia.kBGRA_8888_ColorType, copy=True)


def _word(text: str, side: int, font: str) -> np.ndarray:
    """How much of each tile the text covers, from 0 to 1."""
    from cai.text.fonts import cap_height, measure, resolve

    face = resolve(font, 100, _HEAVY, None, Path())
    fine = 8
    # The wall has the shape of the frame, so the letters may be as tall as it allows.
    across = side * fine * 0.86 / (measure(text, face, 100) / 100)
    tall = min(1.7, side * fine * 0.6 / (cap_height(face, 100) / 100 * across))
    surface = skia.Surface(side * fine, side * fine)
    with surface as canvas:
        canvas.translate(side * fine / 2, side * fine / 2)
        canvas.scale(1, tall)
        write(canvas, text, 0, 0, across, font, ink(skia.ColorWHITE), _HEAVY)
    alpha = surface.makeImageSnapshot().toarray()[:, :, 3]
    small = cv2.resize(alpha, (side, side), interpolation=cv2.INTER_AREA)
    return np.asarray(small, np.float32) / 255


@generator("photo_wall", opaque=True)
def photo_wall(
    canvas: skia.Canvas,
    frame: Frame,
    files: Album = "",
    hero: Picture = "",
    text: str = "2026",
    land: Positive = 2.25,
    across: Positive = 73,
    upright: bool = False,
    glow: str = "#FFF2E0",
    font: FontName = "Inter",
) -> None:
    """Pull back from one photograph to hundreds, until together they spell `text`.

    `files` is a folder, or pictures with commas between. `hero` is the one it starts on, and it
    takes `land` seconds. A wall for upright video needs upright=True.
    """
    side = max(9, round(across))
    tiles = frame.ctx.keep(("tiles", files, upright), lambda: _tiles(files, upright))
    lit = frame.ctx.keep(("word", text, side, font), lambda: _word(text, side, font))
    middle = side // 2
    rows, columns = np.nonzero(lit > 0.95 * lit.max())
    near = int(np.argmin(np.abs(rows - middle) + np.abs(columns - middle)))
    start = int(rows[near]), int(columns[near])  # one that belongs to the word
    first = frame.ctx.keep(("hero", hero), lambda: _hero(hero)) if hero else tiles[0]
    time = frame.time
    moving = 0 < time < land
    wall = _Wall(frame.size, tiles, first, lit, start, listed(glow)[0])
    made_of = "wall", files, hero, text, side, upright, font
    wall.sheets = frame.ctx.keep(made_of, wall.sheet)
    wall.room = frame.ctx.scratch(), frame.ctx.scratch()
    if not moving:
        wall.draw(canvas, frame.pixels, _progress(time, land))
        return
    total = frame.ctx.scratch(4, kind=np.float32)
    part = frame.ctx.scratch()
    total[:] = 0
    for i in range(_MOMENTS):
        moment = skia.Canvas(
            part, colorType=skia.kBGRA_8888_ColorType, alphaType=skia.kPremul_AlphaType
        )
        moment.scale(part.shape[1] / frame.size[0], part.shape[0] / frame.size[1])
        wall.draw(moment, part, _progress(time + i / _MOMENTS / frame.fps, land))
        cv2.accumulate(part, total)
    cv2.convertScaleAbs(total, dst=frame.pixels, alpha=1 / _MOMENTS)
    _calm(frame, time / land)


def _progress(time: float, land: float) -> float:
    share = min(1.0, max(0.0, time / land)) if land else 1.0
    return share**3 * (share * (6 * share - 15) + 10)


def _calm(frame: Frame, share: float) -> None:
    """Less contrast at full speed, when hundreds of pictures pass in a second."""
    amount = 0.6 * ease.in_out_cubic(min(1.0, share / 0.18))
    amount *= ease.in_out_cubic(min(1.0, (1 - share) / 0.22))
    if amount < 0.01:
        return
    small, wide = frame.ctx.scratch(divide=8), frame.ctx.scratch()
    cv2.resize(frame.pixels, small.shape[1::-1], dst=small, interpolation=cv2.INTER_AREA)
    cv2.GaussianBlur(small, (0, 0), max(1.0, small.shape[1] / 17), dst=small)
    cv2.resize(small, wide.shape[1::-1], dst=wide, interpolation=cv2.INTER_LINEAR)
    cv2.addWeighted(frame.pixels, 1 - amount, wide, amount, 0, dst=frame.pixels)


def _hero(path: str) -> skia.Image:
    image = cv2.imread(path, cv2.IMREAD_COLOR)
    assert image is not None
    if image.shape[1] > 2700:
        high = round(image.shape[0] * 2600 / image.shape[1])
        image = cv2.resize(image, (2600, high), interpolation=cv2.INTER_AREA)
    return _image(np.asarray(image))


class _Wall:
    def __init__(
        self,
        size: tuple[int, int],
        tiles: list[skia.Image],
        hero: skia.Image,
        lit: np.ndarray,
        start: tuple[int, int],
        glow: skia.Color,
    ) -> None:
        self.size, self.tiles, self.hero, self.lit = size, tiles, hero, lit
        self.start, self.glow, self.side = start, glow, len(lit)
        self.sheets: tuple[np.ndarray, ...] = ()
        self.room: tuple[np.ndarray, ...] = ()  # two frames to work in

    def _image(self, row: int, column: int) -> skia.Image:
        if (row, column) == self.start:
            return self.hero
        return self.tiles[(row * 31 + column * 7) % len(self.tiles)]

    def sheet(self) -> tuple[np.ndarray, ...]:
        """The whole wall as one picture and the lit word alone, then both at half size.

        Thousands of small tiles take far longer to draw one by one.
        """
        side, (width, height) = self.side, self.size
        wide, high = max(8, round(2 * width / side)), max(8, round(2 * height / side))
        every, word = (np.zeros((high * side, wide * side, 4), np.uint8) for _ in range(2))
        kinds = {"colorType": skia.kBGRA_8888_ColorType, "alphaType": skia.kPremul_AlphaType}
        one, other = skia.Canvas(every, **kinds), skia.Canvas(word, **kinds)
        one.clear(skia.ColorBLACK)
        other.clear(skia.ColorBLACK)
        for row in range(side):
            for column in range(side):
                image, light = self._image(row, column), float(self.lit[row, column])
                box = skia.Rect.MakeXYWH(column * wide, row * high, wide * 0.97, high * 0.97)
                part = _filling(image, wide / high)
                one.drawImageRect(image, part, box, _SMOOTH, skia.Paint(AntiAlias=True))
                if light > 0.004:
                    other.drawImageRect(image, part, box, _SMOOTH, _toned(min(0.9, light)))
                if light > 0.3:
                    other.drawRect(box, self._shine(light))
        size = every.shape[1] // 2, every.shape[0] // 2
        halves = [cv2.resize(one, size, interpolation=cv2.INTER_AREA) for one in (every, word)]
        return every, word, np.asarray(halves[0]), np.asarray(halves[1])

    def _shine(self, amount: float) -> skia.Paint:
        paint = skia.Paint(Color=self.glow, BlendMode=skia.BlendMode.kPlus)
        paint.setAlphaf(0.26 * amount)
        return paint

    def _far(self, out: np.ndarray, x: float, y: float, zoom: float, dim: float) -> None:
        """The wall from a distance, looking at tile (x, y)."""
        height, width = out.shape[:2]
        half = 2 if width * zoom * self.side <= self.sheets[0].shape[1] * 0.51 else 0
        every, word = self.sheets[half], self.sheets[half + 1]
        across = width * zoom * self.side / every.shape[1]
        down = height * zoom * self.side / every.shape[0]
        left, top = width * (0.5 - x * zoom), height * (0.5 - y * zoom)
        matrix = np.array(
            [[across, 0, left + across / 2 - 0.5], [0, down, top + down / 2 - 0.5]], np.float64
        )
        one, other = self.room
        for image, to in ((every, one), (word, other)):
            cv2.warpAffine(image, matrix, (width, height), dst=to, flags=cv2.INTER_LINEAR)
        cv2.addWeighted(one, 1 - 0.9 * dim, other, dim, 0, dst=out)
        cv2.rectangle(one, (0, 0), (width, height), (0, 0, 0, 255), -1)
        cv2.mixChannels([one], [out], [3, 3])

    def draw(self, canvas: skia.Canvas, out: np.ndarray, share: float) -> None:
        """The wall, where 0 is one photograph and 1 is all of it."""
        side, (width, height) = self.side, self.size
        zoom = (1 / side) ** share  # the width of a tile, in frames
        moved = (1 - zoom) / (1 - 1 / side)
        x = self.start[1] + 0.5 + (side / 2 - self.start[1] - 0.5) * moved
        y = self.start[0] + 0.5 + (side / 2 - self.start[0] - 0.5) * moved
        wide, high = width * zoom, height * zoom
        gap = 1.0 if zoom > 0.98 else 0.97
        dim = _progress(share - 0.35, 0.5)
        reach = 0.5 / zoom
        canvas.clear(skia.ColorBLACK)
        if self.sheets and wide < 3.5 * width / side:
            self._far(out, x, y, zoom, dim)
            return
        for row in range(max(0, int(y - reach) - 1), min(side, int(y + reach) + 2)):
            for column in range(max(0, int(x - reach) - 1), min(side, int(x + reach) + 2)):
                box = skia.Rect.MakeXYWH(
                    width / 2 + (column - x) * wide,
                    height / 2 + (row - y) * high,
                    wide * gap,
                    high * gap,
                )
                image = self._image(row, column)
                word = float(self.lit[row, column])
                light = 1 - dim * (0.9 - min(0.9, word))
                paint = _toned(light)
                canvas.drawImageRect(image, _filling(image, wide / high), box, _SMOOTH, paint)
                if dim > 0 and word > 0.3:  # lift the word above the pictures that make it
                    canvas.drawRect(box, self._shine(dim * word))


def _toned(light: float) -> skia.Paint:
    """Paint that makes a picture darker."""
    paint = skia.Paint(AntiAlias=True)
    if light < 0.99:
        grey = round(255 * max(0.0, light))
        tone = skia.Color(grey, grey, grey)
        paint.setColorFilter(skia.ColorFilters.Blend(tone, skia.BlendMode.kModulate))
    return paint


def _filling(image: skia.Image, shape: float) -> skia.Rect:
    """The middle of a picture with the shape of a tile."""
    wide, high = image.width(), image.height()
    across, down = min(wide, high * shape), min(high, wide / shape)
    return skia.Rect.MakeXYWH((wide - across) / 2, (high - down) / 2, across, down)


@generator("photo_rush", opaque=True)
def photo_rush(
    canvas: skia.Canvas,
    frame: Frame,
    strip: Picture = "",
    columns: AtLeastOne = 4,
    travel: float = 5000,
    settle: bool = True,
    sideways: bool = False,
    gap: Positive = 10,
    offset: float = 0,
    shutter: Unit = 0.5,
    color: str = "#000000",
) -> None:
    """Columns of photographs that rush past, every other one the opposite way.

    `strip` is one tall picture made of many. They go `travel` pixels, and brake hard if they
    `settle`. `sideways` lays the columns down as rows. The blur is that of a real shutter.
    """
    width, height = frame.pixels.shape[1::-1]
    if sideways:
        width, height = height, width
    scale, count = frame.pixels.shape[1] / frame.size[0], max(1, round(columns))
    wide = width / count
    inner = max(2, round(wide - gap * scale))

    def make() -> np.ndarray:
        image = cv2.imread(strip, cv2.IMREAD_COLOR)
        assert image is not None
        size = inner, max(2, round(image.shape[0] * inner / image.shape[1]))
        image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        return np.asarray(cv2.cvtColor(image, cv2.COLOR_BGR2BGRA))

    def gone(moment: float) -> float:
        share = min(1.0, max(0.0, moment))
        braked = 0.98 * (1 - (1 - share) ** 4) + 0.02 * share  # it never quite stands still
        return travel * scale * (braked if settle else share)

    whole = frame.ctx.keep(("rush", strip, inner), make)
    now, step = frame.progress, frame.ctx.step
    smear = round(abs(gone(now + step) - gone(now)) * shutter)
    ground = listed(color)[0]
    out = frame.pixels
    out[:] = (skia.ColorGetB(ground), skia.ColorGetG(ground), skia.ColorGetR(ground), 255)
    long = whole.shape[0]
    for column in range(count):
        way = 1 if column % 2 else -1
        first = round(way * gone(now) + offset * scale + column * long * 0.37) % long
        # Only as much of the strip as is seen while the shutter is open.
        rows = np.arange(first, first + height + smear) % long
        part = whole[rows]
        if smear > 1:
            part = cv2.blur(part, (1, smear), borderType=cv2.BORDER_REPLICATE)
        part = part[smear // 2 : smear // 2 + height]
        left = round(column * wide + gap * scale / 2)
        right = min(width, left + inner)
        if sideways:
            out[left:right, :] = cv2.transpose(part[:, : right - left])
        else:
            out[:, left:right] = part[:, : right - left]


@generator("mark")
def mark(
    canvas: skia.Canvas,
    frame: Frame,
    text: str = "26",
    radius: Positive = 38,
    line: Positive = 4.5,
    x: float = 0,
    y: float = 0,
    color: str = "#FFFFFF",
    font: FontName = "Inter",
) -> None:
    """A few letters in a ring, to hold the eye while everything behind them changes.

    Use it with blend("contrast"), so that it is black or white, whichever can be seen.
    """
    from cai.text.fonts import measure, resolve

    shade = listed(color)[0]
    middle = frame.size[0] / 2 + x, frame.size[1] / 2 + y
    canvas.drawCircle(*middle, radius, ink(shade, line))
    wide = measure(text, resolve(font, 100, _HEAVY, None, Path()), 100) / 100
    size = min(radius * 1.1 / wide, radius)
    write(canvas, text, *middle, size, font, ink(shade), _HEAVY)
