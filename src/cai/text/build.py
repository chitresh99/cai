"""Turn a TextClip into a TextLayer: which sprites exist, and where each is on every frame."""

import math
from bisect import bisect_right
from dataclasses import dataclass, replace
from fractions import Fraction
from pathlib import Path

from cai.engine.cache import key_of
from cai.errors import CaiError
from cai.plan import Font, Sprite, Stamp, TextLayer
from cai.pose import poses
from cai.text import split
from cai.text.animate import LOOKS, REST, Look, Unit
from cai.text.clip import Animation, TextClip
from cai.text.fonts import measure, require_glyphs, resolve
from cai.text.layout import Block, Piece, arrange, pieces
from cai.text.names import STAGGER
from cai.text.raster import raster
from cai.text.typed import PLATE, TYPED_LEAD, Bar, typed
from cai.timing import to_frame

_RED, _CYAN = (60, 40, 255, 255), (255, 230, 0, 255)  # BGRA
_BLUR_STEPS = 50  # to a text size, so that a blur needs only a few sprites


def build(
    clip: TextClip,
    span: tuple[int, int],
    size: tuple[int, int],
    fps: Fraction,
    seed: int,
    root: Path,
) -> TextLayer:
    try:
        return _Builder(clip, span, fps, seed, root).layer(size, fps)
    except CaiError as error:
        error.location = error.location or clip.location
        raise


@dataclass(frozen=True)
class _Phase:
    """An entrance or an exit, in frames."""

    animation: Animation
    units: int
    length: int  # for one unit
    delays: tuple[int, ...]

    @property
    def total(self) -> int:
        return self.length + self.delays[-1]


class _Builder:
    def __init__(
        self, clip: TextClip, span: tuple[int, int], fps: Fraction, seed: int, root: Path
    ) -> None:
        self.clip, self.fps, self.root = clip, float(fps), root
        self.rate = fps
        self.first, self.end = span
        self.count = self.end - self.first
        self.seed = f"{seed}/{clip.name}"
        if clip.track and split.connected(clip.text):
            raise CaiError(
                "E007", "Tracking would pull joined letters apart.", fix="leave tracking out"
            )
        if clip.spoken and (clip.enter or clip.leave):
            raise CaiError(
                "E007",
                "Captions already move with the voice, so they cannot be animated as well.",
                fix='choose another style, such as p.captions(words, style="minimal")',
            )
        faces = [self._face(i) for i in range(self.count)]
        self.fonts = list(dict.fromkeys(faces))
        self.shown = [self.fonts.index(face) for face in faces]
        require_glyphs(self.fonts[0], clip.text)
        self.blocks: list[Block] = arrange(clip, self.fonts)
        self.size = self.blocks[0].size
        self.track = clip.track * self.size
        self.sprites: dict[Sprite, int] = {}
        self._pieces: dict[tuple[int, str], list[Piece]] = {}
        self._resting: dict[int, tuple[Stamp, ...]] = {}
        self.panel = self._panel()

    def _face(self, frame: int) -> Font:
        """The font on a frame. Moving axes go in small steps, which share their sprites."""
        values: list[float | None] = []
        for label in ("weight", "width"):
            found = self.clip.curves.get(label)
            value = found.at(frame / self.fps) if found else None
            if value is not None and found and len(set(found.values)) > 1:
                value = min(max(found.values), max(min(found.values), round(value / 5) * 5))
            values.append(value)
        return resolve(self.clip.font, self.clip.size, values[0], values[1], self.root)

    def layer(self, size: tuple[int, int], fps: Fraction) -> TextLayer:
        clip = self.clip
        enter = self._phase(clip.enter)
        leave = self._phase(clip.leave, clip.enter)
        busy = (enter.total if enter else 0) + (leave.total if leave else 0)
        if busy > self.count:
            raise CaiError(
                "E007",
                f'"{clip.name}" is on screen for {self.count / self.fps:.2f}s, but its animations '
                f"take {busy / self.fps:.2f}s.",
                fix="leave stagger out to have it fitted, or use a shorter duration",
            )
        stamps = tuple(self._frame(i, enter, leave) for i in range(self.count))
        block = self.blocks[0]
        shape = block.width, block.height, Fraction(1)
        placed, _ = poses(clip, shape, size, fps, int(self.seed.split("/")[0]))
        sprites = tuple(self.sprites)
        return TextLayer(
            name=clip.name,
            first=self.first,
            end=self.end,
            identity=key_of(sprites),
            sprites=sprites,
            stamps=stamps,
            poses=placed,
        )

    def _phase(self, animation: Animation | None, before: Animation | None = None) -> _Phase | None:
        if animation is None:
            return None
        if before and before.name == "wave" and animation.by != before.by:
            animation = replace(animation, by=before.by)  # the letters are still moving
        units = self._units(0, animation.by)[-1].order + 1
        length = max(1, round(animation.duration * self.fps))
        stagger = animation.stagger
        if stagger is None:
            room = max(0.0, self.count * 0.45 - length) / self.fps
            stagger = min(STAGGER[animation.by], room / max(1, units - 1))
        delays = tuple(math.floor(i * stagger * self.fps + 1e-6) for i in range(units))
        return _Phase(animation, units, length, delays)

    def _units(self, font: int, by: str) -> list[Piece]:
        if (font, by) not in self._pieces:
            made = pieces(self.blocks[font], self.fonts[font], self.track, by)
            self._pieces[font, by] = made
        return self._pieces[font, by]

    # One frame.

    def _frame(self, i: int, enter: _Phase | None, leave: _Phase | None) -> tuple[Stamp, ...]:
        font = self.shown[i]
        if self.clip.spoken:
            return self._said(font, i)
        started = self.count - leave.total if leave else self.count
        waving = enter is not None and enter.animation.name == "wave"
        if leave and i >= started:
            looks = [self._leaving(leave, order, i, started) for order in range(leave.units)]
            if enter and waving:
                moves = [self._arriving(enter, order, i) for order in range(enter.units)]
                looks = [
                    replace(a, y=a.y + b.y) if a and b else a
                    for a, b in zip(looks, moves, strict=True)
                ]
            return self._stamps(font, leave.animation.by, looks, i)
        if enter and (waving or i < enter.total - 1):
            looks = [self._arriving(enter, order, i) for order in range(enter.units)]
            return self._stamps(font, enter.animation.by, looks, i)
        if font not in self._resting:
            # At rest whole lines are drawn, shaped as one.
            looks: list[Look | None] = [REST] * len(self.blocks[font].lines)
            self._resting[font] = self._stamps(font, "line", looks, i)
        return self._resting[font]

    def _said(self, font: int, i: int) -> tuple[Stamp, ...]:
        """A caption: every word looks as it does at this moment of the sentence."""
        spoken = self.clip.spoken
        assert spoken is not None
        starts = [to_frame(time, self.rate) - self.first for time in spoken.starts]
        now = max(0, bisect_right(starts, i) - 1)
        age = (i - starts[now]) / self.fps
        units = self._units(font, "word")
        if spoken.style == "typed":
            return self._typed(font, units, starts, i)
        looks = [spoken.look(order, now, age) for order in range(len(units))]
        said = looks[now]
        if spoken.style == "pop" and said and said.wide > 1:
            # The others on its line make room, or it would touch them.
            line, middle = units[now].y, units[now].pivot[0]
            wide = self._width(units[now].text, self.fonts[font])
            room = wide * (said.wide - 1) / 2 / self.size
            for order, unit in enumerate(units):
                if order != now and unit.y == line:
                    looks[order] = Look(x=room if unit.pivot[0] > middle else -room)
        stamps = self._stamps(font, "word", looks, i)
        if spoken.style != "box":
            return stamps
        word, size = units[now], self.size
        wide = self._width(word.text, self.fonts[font]) + 0.2 * size
        cap = 2 * (word.y - word.pivot[1])
        box = round(wide), round(cap + 0.44 * size), 0.16 * size
        panel = Sprite(None, "", 0, 0, spoken.highlight, "fill", box=box)
        place = 1.0, 0.0, word.pivot[0] - box[0] / 2, 0.0, 1.0, word.pivot[1] - box[1] / 2
        index = self.sprites.setdefault(panel, len(self.sprites))
        return (Stamp(index, place, 1.0), *stamps)

    def _typed(self, font: int, units: list[Piece], starts: list[int], i: int) -> tuple[Stamp, ...]:
        """The words said so far, and a block where the next one is about to be."""
        spoken = self.clip.spoken
        assert spoken is not None
        wide = [self._width(unit.text, self.fonts[font]) for unit in units]
        lines = typed(units, wide, starts, i, round(TYPED_LEAD * self.fps), self.size)
        looks: list[Look | None] = [None] * len(units)
        boxes: list[tuple[Bar, tuple[int, int, int, int]]] = []
        for line in lines:
            for order in line.said:
                looks[order] = Look(x=line.shift / self.size)
            boxes.append((line.plate, PLATE))
            boxes += [(bar, self.clip.color) for bar in line.corners]
            boxes += [(bar, spoken.highlight) for bar in line.block]
        under = [
            Stamp(self.sprites.setdefault(sprite, len(self.sprites)), (1, 0, x, 0, 1, y), 1.0)
            for (x, y, w, h), color in boxes
            for sprite in (Sprite(None, "", 0, 0, color, "fill", box=(w, h, 0.0)),)
        ]
        return (*under, *self._stamps(font, "word", looks, i))

    def _arriving(self, phase: _Phase, order: int, frame: int) -> Look | None:
        done = frame + 1 - phase.delays[order]
        if done <= 0:
            return None
        unit = Unit(order, frame, self.fps, self.seed)
        return LOOKS[phase.animation.name](min(1.0, done / phase.length), unit)

    def _leaving(self, phase: _Phase, order: int, frame: int, started: int) -> Look | None:
        done = frame - started - phase.delays[order]
        if done < 0:
            return REST
        if done >= phase.length:
            return None
        name = phase.animation.name
        if name == "type":
            return None
        left = 1 - (done + 1) / (phase.length + 1)
        look = LOOKS[name](left, Unit(order, frame, self.fps, self.seed))
        if name == "wave":
            return replace(look, y=0)
        return replace(look, x=-look.x, y=-look.y)  # onwards, not back the way it came

    def _stamps(
        self, font: int, by: str, looks: list[Look | None], frame: int
    ) -> tuple[Stamp, ...]:
        """Every unit's shadow, then every outline, then every letter, so none covers another."""
        clip = self.clip
        layers: list[list[Stamp]] = [[], [], []]
        units = self._units(font, by)
        for piece in units:
            look = looks[piece.order]
            if look is None or look.opacity <= 0 or not piece.text.strip():
                continue
            text = (
                self._scrambled(piece, units, self.fonts[font], frame)
                if look.scrambled
                else piece.text
            )
            base = self._sprite(text, font, look.color or clip.color, look.blur)
            if clip.line:
                base = replace(base, paint="stroke", line=clip.line)
            solid = look.opacity * look.fill
            line = clip.outline[1] * 2 if clip.outline else 0.0
            if clip.shade:
                shade = clip.shade
                kind = "both" if line else "fill"
                blur = math.hypot(shade.blur / 2, base.blur)
                sprite = replace(base, color=shade.color, paint=kind, line=line, blur=blur)
                offset = shade.dx, shade.dy
                layers[0].append(self._stamp(sprite, piece, look, solid, offset))
            if clip.outline:
                sprite = replace(base, color=clip.outline[0], paint="stroke", line=line)
                layers[1].append(self._stamp(sprite, piece, look, solid))
            if look.fill < 1:
                thin = replace(base, paint="stroke", line=max(1.5, self.size * 0.02))
                layers[2].append(self._stamp(thin, piece, look, look.opacity * (1 - look.fill)))
            for tint, side in ((_RED, -1), (_CYAN, 1)) if look.split else ():
                offset = side * look.split * self.size, 0.0
                ghost = replace(base, color=tint)
                layers[2].append(self._stamp(ghost, piece, look, solid * 0.75, offset))
            if look.fill > 0:
                layers[2].append(self._stamp(base, piece, look, solid))
        behind = self._panel_stamps(by, looks) if self.panel else []
        return (*behind, *layers[0], *layers[1], *layers[2])

    def _sprite(
        self, text: str, font: int, color: tuple[int, int, int, int], blur: float
    ) -> Sprite:
        soft = round(blur * _BLUR_STEPS) / _BLUR_STEPS * self.size
        return Sprite(self.fonts[font], text, self.size, self.track, color, "fill", blur=soft)

    def _stamp(
        self,
        sprite: Sprite,
        piece: Piece,
        look: Look,
        opacity: float,
        offset: tuple[float, float] = (0, 0),
    ) -> Stamp:
        x = piece.x
        if (
            sprite.font and sprite.text != piece.text
        ):  # a stand-in is centred where the letter will be
            x += (self._width(piece.text, sprite.font) - self._width(sprite.text, sprite.font)) / 2
        whole = math.floor(x + 1e-6)
        sprite = replace(sprite, shift=max(0.0, round((x - whole) * 4) / 4))
        across, down = piece.pivot
        moved = across + look.x * self.size + offset[0], down + look.y * self.size + offset[1]
        matrix = (
            look.wide,
            0.0,
            moved[0] + look.wide * (whole - across),
            0.0,
            look.tall,
            moved[1] + look.tall * (piece.y - down),
        )
        return Stamp(self.sprites.setdefault(sprite, len(self.sprites)), matrix, opacity)

    def _width(self, text: str, font: Font) -> float:
        return measure(text, font, self.size, self.track)

    def _scrambled(self, piece: Piece, units: list[Piece], font: Font, frame: int) -> str:
        """Its own letters shuffled, or for a single letter, another one of about its width.

        Either way only glyphs the font has, in this script, appear.
        """
        chance = Unit(piece.order, frame, self.fps, self.seed).random("letter")
        letters = [] if split.joined(piece.text) else split.clusters(piece.text)
        solid = [letter for letter in letters if letter.strip()]
        if len(solid) > 1:
            chance.shuffle(solid)
            return "".join(solid.pop() if letter.strip() else letter for letter in letters)
        others = {unit.text for unit in units if unit.text.strip()} - {piece.text}
        if not others:
            return piece.text
        wide = self._width(piece.text, font)
        near = sorted(others, key=lambda text: (abs(self._width(text, font) - wide), text))
        return chance.choice(near[: max(3, len(near) // 2)])

    # The panel behind the text.

    def _panel(self) -> tuple[Sprite, float, float] | None:
        """The box's sprite and corner: around the letters as drawn, plus padding."""
        box = self.clip.panel
        if box is None:
            return None
        width, height = self.blocks[0].width, self.blocks[0].height
        top, bottom = 0.0, float(height)
        for font, block in zip(self.fonts, self.blocks, strict=True):
            for line in (block.lines[0], block.lines[-1]):
                sprite = Sprite(font, line.text, self.size, self.track, (0, 0, 0, 255), "fill")
                drawn = raster(sprite, 0.5)
                if drawn:
                    top = min(top, line.y + drawn.y / drawn.detail)
                    foot = (drawn.y + drawn.image.shape[0]) / drawn.detail
                    bottom = max(bottom, line.y + foot)
        top, bottom = math.floor(top) - box.pad[1], math.ceil(bottom) + box.pad[1]
        shape = width + 2 * box.pad[0], bottom - top, box.radius
        return Sprite(None, "", 0, 0, box.color, "fill", box=shape), -box.pad[0], top

    def _panel_stamps(self, by: str, looks: list[Look | None]) -> list[Stamp]:
        """It moves with a whole block. Behind separate units it stays put and fades."""
        assert self.panel is not None
        sprite, x, y = self.panel
        shown = [look for look in looks if look]
        if not shown:
            return []
        index = self.sprites.setdefault(sprite, len(self.sprites))
        if by != "block":
            opacity = max(look.opacity for look in shown)
            return [Stamp(index, (1, 0, x, 0, 1, y), opacity)]
        look, block = shown[0], self.blocks[0]
        across, down = block.width / 2, block.height / 2
        matrix = (
            look.wide,
            0.0,
            across + look.x * self.size + look.wide * (x - across),
            0.0,
            look.tall,
            down + look.y * self.size + look.tall * (y - down),
        )
        return [Stamp(index, matrix, look.opacity)]
