"""CaiError, and the helpers that make errors point at the edit."""

import difflib
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any

_PACKAGE = str(Path(__file__).parent)


class CaiError(Exception):
    """An error raised on purpose: a code, what is wrong, where, and how to fix it."""

    def __init__(self, code: str, message: str, *, fix: str, location: str | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.fix = fix
        self.location = location

    def __reduce__(self) -> tuple[Any, ...]:
        # Exceptions are rebuilt from their args, which cannot carry keyword arguments.
        return _rebuild, (self.code, self.message, self.fix, self.location)

    def __str__(self) -> str:
        where = f" {self.location}" if self.location else ""
        return f"{self.code}{where}\n  {self.message}\n  Fix: {self.fix}"

    def as_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "location": self.location,
            "message": self.message,
            "fix": self.fix,
        }


def _rebuild(code: str, message: str, fix: str, location: str | None) -> CaiError:
    return CaiError(code, message, fix=fix, location=location)


def caller_location() -> str | None:
    """File and line of the nearest caller outside the cai package."""
    frame = sys._getframe(1)
    while frame is not None:
        filename = frame.f_code.co_filename
        if not filename.startswith(_PACKAGE):
            return f"{Path(filename).name}:{frame.f_lineno}"
        frame = frame.f_back
    return None


def unknown_name(kind: str, name: object, known: Iterable[str]) -> CaiError:
    """E005 for a name that does not exist, suggesting the closest one that does."""
    options = sorted(known)
    close = difflib.get_close_matches(str(name), options, n=1)
    fix = f'use "{close[0]}"' if close else f"use one of {', '.join(options)}"
    return CaiError("E005", f"Unknown {kind} {name!r}.", fix=fix, location=caller_location())
