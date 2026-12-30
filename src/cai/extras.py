"""The optional parts: whether they are installed, and the models they need."""

import hashlib
import os
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from types import ModuleType

from cai.errors import CaiError
from cai.files import complete


@dataclass(frozen=True)
class Model:
    """A file that is fetched once, and checked against the one cai was tested with."""

    name: str
    url: str
    sha256: str


def package(module: str, extra: str) -> ModuleType:
    try:
        return import_module(module)
    except ModuleNotFoundError as error:
        raise CaiError(
            "E013",
            f"This needs the {extra} extra, which is not installed.",
            fix=f"uv sync --inexact --extra {extra}",
        ) from error


def models() -> Path:
    """~/.cache/cai/models, or the folder named by CAI_MODELS. It is never evicted."""
    return Path(os.environ.get("CAI_MODELS") or Path.home() / ".cache" / "cai" / "models")


def fetch(model: Model) -> Path:
    """The model's file, downloaded the first time."""
    path = models() / model.name
    if path.is_file():
        return path
    import sys
    from urllib.error import URLError
    from urllib.request import urlopen

    print(f"Fetching {model.name}, once", file=sys.stderr)
    try:
        with urlopen(model.url, timeout=60) as answer:
            data = answer.read()
    except (URLError, OSError) as error:
        raise unreachable(model.name, str(error)) from error
    if hashlib.sha256(data).hexdigest() != model.sha256:
        raise unreachable(model.name, "what arrived is not the file that was expected")
    with complete(path) as partial:
        partial.write_bytes(data)
    return path


def unreachable(name: str, reason: str) -> CaiError:
    return CaiError(
        "E013",
        f"The model {name} could not be fetched: {reason}.",
        fix="check the network and try again; it is downloaded only once",
    )
