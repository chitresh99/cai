"""Turn a Plan into frames: compose layers, and run their effects."""

from collections import OrderedDict
from collections.abc import Callable, Mapping
from fractions import Fraction
from types import TracebackType
from typing import Any, Self

import cv2
import numpy as np

from cai.engine.arena import Arena
from cai.engine.blend import blend, straighten
from cai.engine.calling import call
from cai.engine.composite import draw, draw_posed, plain
from cai.engine.context import Context
from cai.engine.cutout import Cutouts
from cai.engine.drawing import on_canvas, resized
from cai.engine.pool import FramePool
from cai.engine.sprites import Sprites
from cai.engine.still import Still
from cai.looks.apply import apply_colors
from cai.media.decode import Readers
from cai.plan import (
    AdjustLayer,
    CutLayer,
    DrawLayer,
    Fx,
    Layer,
    Plan,
    TextLayer,
    VideoLayer,
    cropped,
    mask_of,
)
from cai.preview import live
from cai.registry import load

_OPEN = 256 * 1024**2  # bytes of pictures whose files stay open after they are last shown


class FrameRenderer:
    """Renders any frame of a plan, in any order."""

    def __init__(
        self,
        plan: Plan,
        size: tuple[int, int] | None = None,
        threads: int = 0,
        ready: Mapping[tuple[int, int], np.ndarray] | None = None,
    ) -> None:
        self.plan = plan
        self.size = size or plan.size
        self._scale = self.size[0] / plan.size[0], self.size[1] / plan.size[1]
        self._threads = threads  # for decoding, 0 means one per core
        self._ready = ready  # source frames that are decoded already, by source and index
        self._readers: OrderedDict[int, Readers] = OrderedDict()  # least recently used first
        self._using: set[int] = set()  # the sources of this frame
        self._stills: dict[tuple[object, ...], Still] = {}  # by source, part and colours
        self._pool = FramePool()
        self._arena = Arena()
        self._sprites = Sprites()
        self._cutouts = Cutouts(threads)
        # The last picture each generator drew, what it was given, and whether time matters to it.
        self._drawn: dict[str, tuple[object, bool, np.ndarray]] = {}
        self._background = np.array([*plan.background, 255], np.uint8).view(np.uint32)[0]
        # Earlier inputs of effects that look back, by layer, effect and frame.
        self._past: dict[tuple[str, int], dict[int, np.ndarray]] = {}
        # The last finished picture of a layer that is standing still, by layer.
        self._still: dict[str, tuple[object, np.ndarray]] = {}
        self._timeless = True  # whether the effects run so far would do the same on any frame
        self._shown: np.ndarray | None = None

    def frame(self, index: int) -> np.ndarray:
        """One BGRA frame. The array is reused by the next call."""
        if not 0 <= index < self.plan.frames:
            raise IndexError(f"frame {index} is outside 0 to {self.plan.frames - 1}")
        live.halt()
        if self._shown is not None:
            self._arena.give_back(self._shown)
            self._shown = None
        self._forget(index)
        self._using.clear()
        self._shown = self._compose(index)
        return self._shown

    def alone(self, layer: Layer, index: int) -> np.ndarray:
        """One layer by itself on nothing, before its effects. A copy."""
        image = self._base(layer, index)
        copy = image.copy()
        self._arena.give_back(image)
        return copy

    def _compose(self, index: int, below: AdjustLayer | None = None) -> np.ndarray:
        """All layers on a frame, or only those beneath an adjustment. The caller owns it."""
        layers = self.plan.visible(index)
        if below:
            names = [layer.name for layer in layers]
            layers = layers[: names.index(below.name)] if below.name in names else layers
        canvas: np.ndarray | None = None
        adjustments = [i for i, layer in enumerate(layers) if isinstance(layer, AdjustLayer)]
        if adjustments:  # it asks for everything beneath it
            adjust = layers[adjustments[-1]]
            layers = layers[adjustments[-1] + 1 :]
            canvas = self._own(*self._stage(adjust, index, len(adjust.fx)))
            if not all(fx.opaque for fx in adjust.fx if fx.active(index)):
                solid = self._blank()
                blend(solid, canvas, "normal", self._pool)
                self._arena.give_back(canvas)
                canvas = solid
        elif layers and layers[0].hides(index) and not plain(layers[0], index):
            canvas = self._own(*self._finished(layers[0], index))
            layers = layers[1:]
        elif layers and layers[0].hides(index):
            canvas = self._arena.borrow(self.size[1], self.size[0], 4)
        if canvas is None:
            canvas = self._blank()
        for layer in layers:
            if plain(layer, index):
                self._draw(canvas, layer, index)
                continue
            image, owned = self._finished(layer, index)
            blend(canvas, image, layer.blend, self._pool)
            if owned:
                self._arena.give_back(image)
        return canvas

    def _blank(self) -> np.ndarray:
        canvas = self._arena.borrow(self.size[1], self.size[0], 4)
        canvas.view(np.uint32)[:] = self._background  # a whole pixel at a time
        return canvas

    def _own(self, image: np.ndarray, owned: bool) -> np.ndarray:
        if owned:
            return image
        copy = self._arena.borrow(*image.shape)
        np.copyto(copy, image)
        return copy

    def _draw(self, canvas: np.ndarray, layer: Layer, index: int) -> None:
        """Draw a clip or text onto a canvas, before any effects."""
        if isinstance(layer, TextLayer):
            self._sprites.draw(canvas, layer, index, self._scale, self._pool)
            return
        if isinstance(layer, DrawLayer):
            image = self._drawing(layer, index)
            _, pose, fills = layer.look(index)
            if pose:
                pose = resized(pose, self._scale)
                aspect = Fraction(1)
                draw_posed(
                    canvas, image, pose, self._scale, aspect, "cover", fills, fills, self._pool
                )
            elif fills:
                np.copyto(canvas, image)
            else:
                blend(canvas, image, "normal", self._pool)
            return
        assert isinstance(layer, VideoLayer)
        source = self.plan.sources[layer.source]
        shown, fit, pose, fills, cutout, _, colors = layer.look(index)
        if self._ready is None:
            image = self._reader(layer.source).read(shown)
        else:
            image = self._ready[layer.source, shown]
        aspect, opaque = source.pixel_aspect, source.opaque and not cutout
        still = None
        if len(source.pts) == 1 and not cutout:
            still = self._stills.get((layer.source, layer.part, colors))
            if still is None:
                used = image[cropped(layer.part, image.shape[1], image.shape[0])]
                still = Still(used, colors, self._arena)
                self._stills[layer.source, layer.part, colors] = still
        if cutout:
            whole = image if self._ready is None else None
            if colors:
                image = Still(image, colors, self._arena).at(0)
            image = self._cutouts.apply(image, source, shown, whole, self._pool, cutout)
        if layer.part:
            image = image[cropped(layer.part, image.shape[1], image.shape[0])]
        if pose:
            draw_posed(
                canvas, image, pose, self._scale, aspect, fit, fills, opaque, self._pool, still
            )
        else:
            draw(canvas, still.at(0) if still else image, fit, aspect, opaque, self._pool)

    def _drawing(self, layer: DrawLayer, index: int) -> np.ndarray:
        """What code draws for a frame, where it was drawn. One that stands still is kept."""
        painter = layer.painter
        given = painter.at(index)
        kept = self._drawn.get(layer.name)
        if kept and kept[1] and kept[0] == given:
            return kept[2]
        entry = load(painter.kind, painter.name, painter.module, painter.file)
        context = self._context(painter, index, layer.fills(index))
        pixels = self._arena.borrow(self.size[1], self.size[0], 4)
        pixels[:] = 0
        run = on_canvas(entry.function, self.plan.size)
        call(self.plan.fps, layer, painter, index, context, run, pixels)
        context.finish(pixels)
        self._timeless &= context.timeless
        if kept:
            self._arena.give_back(kept[2])
        self._drawn[layer.name] = given, context.timeless, pixels
        return pixels

    def _finished(self, layer: Layer, index: int) -> tuple[np.ndarray, bool]:
        """A layer after all its effects. One that has not changed is not drawn again."""
        if isinstance(layer, (AdjustLayer, CutLayer)):
            return self._stage(layer, index, len(layer.fx))

        mask = mask_of(layer)

        def state(frame: int) -> object:
            own = layer.look(frame), [fx.at(frame) for fx in layer.fx if fx.active(frame)]
            if mask is None:
                return own
            seen = mask.first <= frame < mask.end
            effects = [fx.at(frame) for fx in mask.fx if fx.active(frame)]
            return own, seen and (mask.look(frame), effects)

        now = state(index)
        kept = self._still.get(layer.name)
        if kept and kept[0] == now:
            return kept[1], False
        before, self._timeless = self._timeless, True
        image, owned = self._whole(layer, index)
        lasting = self._timeless and owned
        self._timeless = before and self._timeless
        if lasting and index + 1 < layer.end and state(index + 1) == now:
            if kept:
                self._arena.give_back(kept[1])
            self._still[layer.name] = now, image
            return image, False
        return image, owned

    def _whole(self, layer: Layer, index: int) -> tuple[np.ndarray, bool]:
        """A layer after all its effects, where its mask lets it be seen."""
        image, owned = self._stage(layer, index, len(layer.fx))
        mask = mask_of(layer)
        if mask is None:
            return image, owned
        assert isinstance(layer, (VideoLayer, DrawLayer))
        seen = mask.first <= index < mask.end
        if not seen and layer.flip:
            return image, owned
        result = self._arena.borrow(*image.shape)
        if seen:
            shape, borrowed = self._stage(mask, index, len(mask.fx))
            single = self._arena.borrow(*image.shape[:2])
            four = self._arena.borrow(*image.shape)
            cv2.extractChannel(shape, 3, single)
            if layer.flip:
                cv2.bitwise_not(single, dst=single)
            cv2.merge([single] * 4, four)
            cv2.multiply(image, four, dst=result, scale=1 / 255)
            self._arena.give_back(single)
            self._arena.give_back(four)
            if borrowed:
                self._arena.give_back(shape)
        else:
            result[:] = 0
        if owned:
            self._arena.give_back(image)
        return result, True

    # Effects. A stage is a layer after its first `count` effects. The flag says whether the
    # caller owns the array, and so has to give it back and may write to it.

    def _base(self, layer: Layer, index: int) -> np.ndarray:
        if isinstance(layer, AdjustLayer):
            return self._compose(index, below=layer)
        if isinstance(layer, CutLayer):
            return self._cut(layer, index)
        image = self._arena.borrow(self.size[1], self.size[0], 4)
        if not layer.fills(index):
            image[:] = 0
        self._draw(image, layer, index)
        return image

    def _stage(self, layer: Layer, index: int, count: int) -> tuple[np.ndarray, bool]:
        if count == 0:
            return self._base(layer, index), True
        fx = layer.fx[count - 1]
        if not fx.active(index):
            return self._stage(layer, index, count - 1)
        solid = layer.fills(index) and all(
            other.opaque for other in layer.fx[: count - 1] if other.active(index)
        )
        if fx.kind == "color":
            first = count - 1
            while first and layer.fx[first - 1].kind == "color":
                first -= 1
            colors = [one for one in layer.fx[first:count] if one.active(index)]
            image, owned = self._stage(layer, index, first)
            steps = tuple((one.name, tuple(one.at(index).items())) for one in colors)
            return self._pointwise(image, owned, solid, steps, None)

        ring: dict[int, np.ndarray] = {}
        if fx.history:
            ring = self._look_back(layer, index, count, fx.history)
            image, owned = ring[index], False
        else:
            image, owned = self._stage(layer, index, count - 1)

        def past(age: int) -> np.ndarray:
            if not 0 <= age <= fx.history:
                raise ValueError(f"past({age}) is beyond history={fx.history}")
            return ring[max(min(ring), index - age)]

        context = self._context(fx, index, solid, past if fx.history else None)
        entry = load("effect", fx.name, fx.module, fx.file)

        def run(given: np.ndarray) -> np.ndarray:
            return call(self.plan.fps, layer, fx, index, context, entry.function, given)

        if entry.pointwise:
            result, owned = self._pointwise(image, owned, solid, None, run, context)
            self._timeless &= context.timeless
            return result, owned
        result = run(image)
        self._timeless &= context.timeless
        context.finish(result)
        if result is image:
            return image, owned
        if any(result is earlier for earlier in ring.values()):
            return result, False
        if owned:
            self._arena.give_back(image)
        return result, True

    def _pointwise(
        self,
        image: np.ndarray,
        owned: bool,
        solid: bool,
        steps: tuple[Any, ...] | None,
        run: Callable[[np.ndarray], np.ndarray] | None,
        context: Context | None = None,
    ) -> tuple[np.ndarray, bool]:
        """Change colours. See-through pictures are given their real colours meanwhile."""
        plain = image
        if not solid:
            plain = self._arena.borrow(*image.shape)
            straighten(image, plain, self._pool)
        if run and context:
            result = run(plain)
            context.finish(result)
        else:
            assert steps is not None
            result = self._arena.borrow(*image.shape)
            apply_colors(plain, steps, result, self._arena)
        final = result
        if not solid:
            single = self._arena.borrow(*image.shape[:2])
            alpha = self._arena.borrow(*image.shape)
            cv2.extractChannel(image, 3, single)
            cv2.cvtColor(single, cv2.COLOR_GRAY2BGRA, dst=alpha)
            self._arena.give_back(single)
            shown = self._arena.borrow(*image.shape)
            cv2.multiply(result, alpha, dst=shown, scale=1 / 255)
            cv2.mixChannels([image], [shown], [3, 3])
            self._arena.give_back(alpha)
            if result is not plain:
                self._arena.give_back(result)
            self._arena.give_back(plain)
            final = shown
        if final is image:
            return image, owned
        if owned:
            self._arena.give_back(image)
        return final, True

    def _context(
        self, fx: Fx, index: int, solid: bool, past: Callable[[int], np.ndarray] | None = None
    ) -> Context:
        return Context(
            self._arena,
            self.size,
            self._scale[0],
            self.plan.fps,
            index - fx.first,
            fx.end - fx.first,
            fx.seed,
            solid,
            past,
        )

    def _look_back(
        self, layer: Layer, index: int, count: int, history: int
    ) -> dict[int, np.ndarray]:
        """The effect's inputs for this frame and those before it, oldest first."""
        ring = self._past.setdefault((layer.name, count), {})
        begins = layer.start if isinstance(layer, VideoLayer) else layer.first
        wanted = range(max(begins, index - history), index + 1)
        for old in [i for i in ring if i not in wanted]:
            self._arena.give_back(ring.pop(old))
        for i in wanted:
            if i not in ring:
                ring[i] = self._own(*self._stage(layer, i, count - 1))
        return ring

    def _forget(self, index: int) -> None:
        """Give back earlier frames of layers that are over."""
        if not self._past and not self._still and not self._drawn:
            return
        showing = {layer.name for layer in self.plan.visible(index)}
        for layer in self.plan.visible(index):
            if isinstance(layer, CutLayer):
                showing |= {layer.before.name, layer.after.name}
            parts = (layer.before, layer.after) if isinstance(layer, CutLayer) else (layer,)
            showing |= {mask.name for part in parts if (mask := mask_of(part))}
        for key in [key for key in self._past if key[0] not in showing]:
            for array in self._past.pop(key).values():
                self._arena.give_back(array)
        for name in [name for name in self._still if name not in showing]:
            self._arena.give_back(self._still.pop(name)[1])
        for name in [name for name in self._drawn if name not in showing]:
            self._arena.give_back(self._drawn.pop(name)[2])

    def _cut(self, layer: CutLayer, index: int) -> np.ndarray:
        """Two clips, and the transition between them."""
        fx = layer.transition
        before = self._whole(layer.before, index)
        after = self._whole(layer.after, index)
        context = self._context(fx, index, layer.fills(index))
        entry = load("transition", fx.name, fx.module, fx.file)

        def run(a: np.ndarray, b: np.ndarray, ctx: Context, **values: Any) -> np.ndarray:
            return entry.function(a, b, ctx, **values)

        moment = (index - layer.first + 1) / (layer.end - layer.first + 1)
        result = call(self.plan.fps, layer, fx, index, context, run, before[0], after[0], t=moment)
        context.finish(result)
        if result is before[0] or result is after[0]:
            result = self._own(result, False)
        for image, owned in (before, after):
            if owned:
                self._arena.give_back(image)
        return result

    def _reader(self, source: int) -> Readers:
        self._using.add(source)
        if source not in self._readers:
            self._readers[source] = Readers(self.plan.sources[source], self._threads)
            self._close_old()
        self._readers.move_to_end(source)
        return self._readers[source]

    def _close_old(self) -> None:
        """An edit can use hundreds of photographs, and each is held in full while it is open."""

        def size(source: int) -> int:
            return 4 * self.plan.sources[source].width * self.plan.sources[source].height

        total = sum(size(source) for source in self._readers)
        for source in [one for one in self._readers if one not in self._using]:
            if total <= _OPEN:
                return
            self._readers.pop(source).close()
            for key in [key for key in self._stills if key[0] == source]:
                del self._stills[key]
            total -= size(source)

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        for reader in self._readers.values():
            reader.close()
        self._readers.clear()
        self._cutouts.close()
