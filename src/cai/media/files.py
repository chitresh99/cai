"""Finding source files."""

from pathlib import Path

from cai.errors import CaiError


def require(path: Path) -> Path:
    """The path, or an error naming the files that do exist beside it."""
    if path.is_file():
        return path
    near = sorted(p.name for p in path.parent.glob("*")) if path.parent.is_dir() else []
    fix = f"files in {path.parent.name}/: {', '.join(near[:20])}" if near else "check the path"
    raise CaiError("E001", f"There is no file at {path}.", fix=fix)
