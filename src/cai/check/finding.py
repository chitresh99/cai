"""What a check found."""

from dataclasses import asdict, dataclass
from typing import Any

from cai.errors import CaiError


@dataclass(frozen=True)
class Finding:
    """A problem, where it is, and a change that solves it."""

    code: str
    message: str
    fix: str
    location: str | None = None
    layer: str | None = None
    time: float | None = None

    @property
    def error(self) -> bool:
        return self.code.startswith("E")

    def __str__(self) -> str:
        layer = f' layer "{self.layer}"' if self.layer else ""
        time = f" at {self.time:.3f}s" if self.time is not None else ""
        where = f" {self.location}" if self.location else ""
        return f"{self.code}{where}{layer}{time}\n  {self.message}\n  Fix: {self.fix}"

    def as_dict(self) -> dict[str, Any]:
        return {"level": "error" if self.error else "warning", **asdict(self)}


def from_error(error: CaiError) -> Finding:
    return Finding(error.code, error.message, error.fix, error.location)
