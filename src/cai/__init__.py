"""cai, a video editing engine for AI agents. Public names load on first use."""

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from cai import ease
    from cai.errors import CaiError
    from cai.project import Project
    from cai.registry import effect, transition
    from cai.scenes import Card, Pic
    from cai.style import Flip, Style

__all__ = [
    "CaiError", "Card", "Flip", "Pic", "Project", "Style", "ease", "effect", "transition",
]  # fmt: skip

_HOMES = {"CaiError": "cai.errors", "Project": "cai.project"}
_HOMES |= {"effect": "cai.registry", "transition": "cai.registry"}
_HOMES |= {"Card": "cai.scenes", "Pic": "cai.scenes"}
_HOMES |= {"Flip": "cai.style", "Style": "cai.style"}


def __getattr__(name: str) -> Any:
    if name == "ease":
        return import_module("cai.ease")
    if name not in _HOMES:
        raise AttributeError(f"module 'cai' has no attribute {name!r}")
    return getattr(import_module(_HOMES[name]), name)
