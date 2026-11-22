"""YAML configuration loading with inheritance, dotted CLI overrides and ``${ENV}`` expansion.

A config file may declare ``inherit: [relative/parent.yaml, ...]``; parents are merged first
(left to right) and the child overrides them.  Strings may reference environment variables as
``${NAME}`` or ``${NAME:-default}``; the main one is ``CLIMLAW_ROOT`` (your work directory).

Note: PyYAML parses ``1e-3`` as a *string*; write ``1.0e-3`` or ``0.001`` in YAML files.
Numeric values are nevertheless always coerced with ``float()``/``int()`` where they are used.
"""

from __future__ import annotations

import copy
import os
import re
from pathlib import Path
from typing import Any, Iterable

import yaml

_ENV = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


class ConfigError(RuntimeError):
    """Raised for malformed configuration files."""


def deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge ``override`` into a copy of ``base``."""
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _read_yaml(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ConfigError(f"{path} must contain a mapping at top level")
    return data


def _load_tree(path: Path, stack: tuple = ()) -> dict:
    path = path.resolve()
    if path in stack:
        chain = " -> ".join(str(p) for p in stack + (path,))
        raise ConfigError(f"Circular config inheritance: {chain}")
    data = _read_yaml(path)
    parents = data.pop("inherit", []) or []
    if isinstance(parents, str):
        parents = [parents]
    merged: dict = {}
    for parent in parents:
        merged = deep_merge(merged, _load_tree(path.parent / parent, stack + (path,)))
    return deep_merge(merged, data)


def expand_env(value: Any) -> Any:
    """Expand ``${VAR}`` / ``${VAR:-default}`` recursively. Unset variables without default raise."""
    if isinstance(value, str):

        def repl(match: re.Match) -> str:
            name, default = match.group(1), match.group(2)
            env = os.environ.get(name)
            if env is not None:
                return env
            if default is not None:
                return default
            raise ConfigError(
                f"Environment variable {name} is not set (needed by config value {value!r}). "
                f"Export it first, e.g.  export {name}=/path/to/your/workdir/climlaw"
            )

        return _ENV.sub(repl, value)
    if isinstance(value, dict):
        return {k: expand_env(v) for k, v in value.items()}
    if isinstance(value, list):
        return [expand_env(v) for v in value]
    return value


def get_by_dotted_key(cfg: dict, key: str, default: Any = None) -> Any:
    node: Any = cfg
    for part in key.split("."):
        if not isinstance(node, dict) or part not in node:
            return default
        node = node[part]
    return node


def set_by_dotted_key(cfg: dict, key: str, value: Any) -> None:
    parts = key.split(".")
    node = cfg
    for part in parts[:-1]:
        if part not in node or not isinstance(node[part], dict):
            node[part] = {}
        node = node[part]
    node[parts[-1]] = value


def parse_override(text: str) -> tuple[str, Any]:
    """Parse ``a.b.c=value`` (value parsed as YAML, so ``0.1``, ``true``, ``[1, 2]`` work)."""
    key, sep, raw = text.partition("=")
    if not sep or not key.strip():
        raise ConfigError(f"Override must look like key.sub=value, got {text!r}")
    return key.strip(), yaml.safe_load(raw)


def load_config(path: str | os.PathLike, overrides: Iterable[str] = (), expand: bool = True) -> dict:
    """Load a YAML config (with inheritance), apply overrides, expand environment variables."""
    path = Path(path)
    cfg = _load_tree(path)
    for override in overrides or ():
        key, value = parse_override(override)
        set_by_dotted_key(cfg, key, value)
    if expand:
        cfg = expand_env(cfg)
    cfg["_config_path"] = str(path.resolve())
    return cfg


def save_config(cfg: dict, path: str | os.PathLike) -> None:
    """Write a (fully resolved) config to YAML."""
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
