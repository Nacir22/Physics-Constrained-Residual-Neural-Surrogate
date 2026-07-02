"""YAML configuration loading for the residual surrogate project.

Configuration files under ``configs/`` are plain YAML. ``training.yaml`` and
``evaluation.yaml`` both declare ``extends: default.yaml`` and only override
the sections they need; :func:`load_config` resolves this single level of
inheritance and returns a :class:`Config` object that supports both
dictionary-style and attribute-style access (``cfg["training"]["epochs"]``
or ``cfg.training.epochs``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterator, Mapping

import yaml

__all__ = ["Config", "load_config", "load_yaml_with_extends"]


class Config(Mapping[str, Any]):
    """Read-only, recursively attribute-accessible view over a config dict.

    Examples
    --------
    >>> cfg = Config({"training": {"batch_size": 128}})
    >>> cfg.training.batch_size
    128
    >>> cfg["training"]["batch_size"]
    128
    """

    def __init__(self, data: dict[str, Any]):
        self._data = data

    def __getattr__(self, name: str) -> Any:
        try:
            value = self._data[name]
        except KeyError as exc:
            raise AttributeError(
                f"Config has no field '{name}'. Available fields: "
                f"{sorted(self._data.keys())}"
            ) from exc
        return _wrap(value)

    def __getitem__(self, key: str) -> Any:
        return _wrap(self._data[key])

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"Config({self._data!r})"

    def to_dict(self) -> dict[str, Any]:
        """Return the plain (nested) ``dict`` backing this config."""
        return self._data

    def get(self, key: str, default: Any = None) -> Any:
        return _wrap(self._data.get(key, default))


def _wrap(value: Any) -> Any:
    if isinstance(value, dict):
        return Config(value)
    if isinstance(value, list):
        return [_wrap(v) for v in value]
    return value


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge ``override`` on top of ``base`` (override wins)."""
    merged = dict(base)
    for key, value in override.items():
        if key == "extends":
            continue
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_yaml_with_extends(path: str | Path) -> dict[str, Any]:
    """Load a YAML file, resolving a single-level ``extends: <file>`` key.

    The ``extends`` value is resolved relative to the directory of ``path``.
    """
    path = Path(path)
    with open(path, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}

    parent_name = data.get("extends")
    if parent_name:
        parent_path = path.parent / parent_name
        parent_data = load_yaml_with_extends(parent_path)
        data = _deep_merge(parent_data, data)

    return data


def load_config(path: str | Path) -> Config:
    """Load a project YAML configuration file into a :class:`Config`."""
    return Config(load_yaml_with_extends(path))
