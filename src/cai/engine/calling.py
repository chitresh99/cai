"""Run the code of an effect, a transition or a drawing."""

from collections.abc import Callable
from fractions import Fraction

import numpy as np

from cai.engine.context import Context
from cai.errors import CaiError
from cai.plan import Fx, Layer


def call(
    fps: Fraction,
    layer: Layer,
    fx: Fx,
    index: int,
    context: Context,
    function: Callable[..., np.ndarray],
    *images: np.ndarray,
    **extra: float,
) -> np.ndarray:
    """Run an effect, and explain what went wrong if it fails."""
    values = fx.at(index)
    problem = None
    cause = None
    result = None
    try:
        result = function(*images, context, **extra, **values)
    except CaiError:
        raise
    except Exception as error:
        problem, cause = f"{type(error).__name__}: {error}", error
    shape = images[0].shape
    if problem is None and not (
        isinstance(result, np.ndarray) and result.shape == shape and result.dtype == np.uint8
    ):
        what = getattr(result, "shape", type(result).__name__)
        problem = f"it returned {what} instead of a uint8 array of {shape}"
    if problem is None:
        assert result is not None
        return result
    given = ", ".join(f"{name}={value!r}" for name, value in values.items())
    raise CaiError(
        "E010",
        f'{fx.kind.capitalize()} "{fx.name}" failed on layer "{layer.name}" at frame {index} '
        f"with {given or 'no parameters'}: {problem}",
        fix=f"correct the {fx.kind}, then try cai look --at {index / float(fps):.3f}",
        location=fx.location,
    ) from cause
