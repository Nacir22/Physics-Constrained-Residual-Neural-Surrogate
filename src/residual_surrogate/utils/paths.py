"""Path resolution helpers.

All paths in configuration files are relative to the project root (the
directory containing ``configs/``, ``src/``, ``scripts/``). This module
resolves them consistently regardless of the current working directory the
scripts are launched from.
"""

from __future__ import annotations

from pathlib import Path


def find_project_root(start: Path | None = None) -> Path:
    """Walk upward from ``start`` until a directory containing ``configs/``
    and ``src/`` is found. Falls back to the current working directory.
    """
    current = (start or Path(__file__)).resolve()
    for candidate in [current, *current.parents]:
        if (candidate / "configs").is_dir() and (candidate / "src").is_dir():
            return candidate
    return Path.cwd()


def resolve_path(path: str | Path, root: Path | None = None) -> Path:
    """Resolve ``path`` relative to the project root if it is not absolute."""
    path = Path(path)
    if path.is_absolute():
        return path
    root = root or find_project_root()
    return (root / path).resolve()


def ensure_dir(path: str | Path) -> Path:
    """Create ``path`` (and parents) if missing and return it as a Path."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path
