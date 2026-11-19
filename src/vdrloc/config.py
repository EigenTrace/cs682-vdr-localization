"""YAML configs with command-line overrides.

A config is a plain nested dict loaded from YAML. Override any key from the CLI with dotted
``key=value`` pairs, e.g. ``--set batch_size=8 zoom.weight=0.3``. Values are parsed as YAML, so
``8`` becomes an int, ``null`` becomes None and ``[1,2]`` a list.

Every experiment writes the exact config it ran with next to its results (``config.yaml``), so a
number in the report can always be traced back to the settings that produced it.
"""

from __future__ import annotations

import copy
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path, overrides: Iterable[str] = ()) -> dict[str, Any]:
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    if not isinstance(cfg, dict):
        raise ValueError(
            f"{path}: top level of a config must be a mapping, got {type(cfg).__name__}"
        )
    return apply_overrides(cfg, overrides)


def apply_overrides(cfg: Mapping[str, Any], overrides: Iterable[str]) -> dict[str, Any]:
    """Return a copy of ``cfg`` with dotted ``key=value`` overrides applied."""
    out = copy.deepcopy(dict(cfg))
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Override {item!r} must look like key=value")
        key, raw = item.split("=", 1)
        value = yaml.safe_load(raw)
        node = out
        parts = key.strip().split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
            if not isinstance(node, dict):
                raise ValueError(f"Cannot set {key!r}: {part!r} is not a mapping")
        node[parts[-1]] = value
    return out


def save_config(cfg: Mapping[str, Any], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        yaml.safe_dump(dict(cfg), f, sort_keys=False)
