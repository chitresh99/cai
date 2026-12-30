"""Frame memory that is borrowed and given back, so that nothing is allocated per frame."""

from collections import OrderedDict
from collections.abc import Callable, Hashable

import numpy as np

_KEPT = 96 * 1024**2  # bytes of prepared tables and textures


class Arena:
    """Arrays of any shape. Contents are whatever was left there, so overwrite all of it."""

    def __init__(self) -> None:
        self._free: dict[tuple[tuple[int, ...], str], list[np.ndarray]] = {}
        self._kept: OrderedDict[Hashable, object] = OrderedDict()
        self._sizes: dict[Hashable, int] = {}

    def borrow(self, *shape: int, kind: type = np.uint8) -> np.ndarray:
        free = self._free.get((shape, np.dtype(kind).str))
        return free.pop() if free else np.empty(shape, kind)

    def give_back(self, array: np.ndarray) -> None:
        free = self._free.setdefault((array.shape, array.dtype.str), [])
        assert not any(array is other for other in free), "given back twice"
        free.append(array)

    def keep[T](self, key: Hashable, make: Callable[[], T]) -> T:
        """Something that costs time to make and depends on nothing but its key."""
        if key in self._kept:
            self._kept.move_to_end(key)
            return self._kept[key]  # type: ignore[return-value]
        made = make()
        parts = made if isinstance(made, tuple) else (made,)
        self._kept[key] = made
        self._sizes[key] = sum(part.nbytes for part in parts if isinstance(part, np.ndarray))
        while sum(self._sizes.values()) > _KEPT and len(self._kept) > 1:
            old, _ = self._kept.popitem(last=False)
            del self._sizes[old]
        return made
