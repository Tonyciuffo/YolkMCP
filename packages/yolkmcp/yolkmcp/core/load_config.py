"""Lazy configuration loader for YolkMCP (SSoT).

Resolution precedence (never reads CWD/config.yaml):
1. Explicit path set via `configure(config_path=...)` (CLI `--config`).
2. `YOLKMCP_CONFIG` environment variable (raises FileNotFoundError if missing).
3. Editable server-root `config.yaml` (`get_server_config_path()`) if present.
4. OS user config path (`%APPDATA%/yolkmcp/config.yaml` or `~/.config/yolkmcp/config.yaml`) if present.
5. Bundled read-only `yolkmcp/data/config.default.yaml` (strict opt-in: Core tools only).

User config is deep-merged over bundled defaults so partial user files inherit all
calibrated provider/timeout settings cleanly.
"""
from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import yaml

from yolkmcp.core.install_paths import (
    BUNDLED_TEMPLATES_DIR,
    BUNDLED_WORKFLOWS_DIR,
    DEFAULT_CONFIG_PATH,
    get_server_config_path,
    get_user_config_path,
)

# Canonical bundled read-only resource directories (SSoT fallbacks)
TEMPLATES_DIR: Path = BUNDLED_TEMPLATES_DIR
WORKFLOWS_DIR: Path = BUNDLED_WORKFLOWS_DIR

_explicit_config_path: Path | None = None
_config_cache: dict[str, Any] | None = None
_config_source: Path | None = None


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge override onto a deep copy of base (dicts merge, other values replace)."""
    merged = copy.deepcopy(base)
    for key, val in override.items():
        if isinstance(val, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], val)
        else:
            merged[key] = copy.deepcopy(val)
    return merged


def _read_yaml_dict(path: Path) -> dict[str, Any]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError(f"Config file must contain a YAML mapping: {path}")
    return raw


def resolve_config_path() -> tuple[Path, bool]:
    """Return `(config_path, is_user_config)` following the strict precedence chain."""
    if _explicit_config_path is not None:
        if not _explicit_config_path.is_file():
            raise FileNotFoundError(f"Config file not found: {_explicit_config_path}")
        return _explicit_config_path, True

    env_path = (os.environ.get("YOLKMCP_CONFIG") or "").strip()
    if env_path:
        p = Path(env_path).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"YOLKMCP_CONFIG file not found: {p}")
        return p, True

    server_path = get_server_config_path()
    if server_path is not None and server_path.is_file():
        return server_path.resolve(), True

    user_path = get_user_config_path()
    if user_path.is_file():
        return user_path.resolve(), True

    return DEFAULT_CONFIG_PATH.resolve(), False


def get_config() -> dict[str, Any]:
    """Lazily load, merge, and cache the active server configuration."""
    global _config_cache, _config_source
    if _config_cache is None:
        defaults = _read_yaml_dict(DEFAULT_CONFIG_PATH)
        cfg_path, is_user = resolve_config_path()
        if is_user:
            user_cfg = _read_yaml_dict(cfg_path)
            _config_cache = _deep_merge(defaults, user_cfg)
        else:
            _config_cache = defaults
        _config_source = cfg_path
    return _config_cache


def load_config() -> dict[str, Any]:
    """Alias for `get_config()`."""
    return get_config()


def get_config_source() -> Path:
    """Return the path of the active configuration file (loading if needed)."""
    get_config()
    assert _config_source is not None
    return _config_source


def configure(config_path: str | Path | None = None) -> dict[str, Any]:
    """Set (or clear) an explicit config path and reload configuration immediately."""
    global _explicit_config_path, _config_cache, _config_source
    _explicit_config_path = Path(config_path).expanduser().resolve() if config_path else None
    _config_cache = None
    _config_source = None
    return get_config()


def reset_config() -> None:
    """Clear cached configuration and explicit path override (primarily for tests)."""
    global _explicit_config_path, _config_cache, _config_source
    _explicit_config_path = None
    _config_cache = None
    _config_source = None


def _resolve_optional_user_dir(key: str, cfg: dict[str, Any] | None = None) -> Path | None:
    """Resolve an optional `paths.<key>` user override directory, or None when unset."""
    active = cfg if cfg is not None else get_config()
    paths_cfg = active.get("paths")
    if not isinstance(paths_cfg, dict):
        return None
    raw = paths_cfg.get(key)
    if not isinstance(raw, str) or not raw.strip():
        return None
    p = Path(raw.strip()).expanduser()
    if not p.is_absolute():
        base = get_config_source().parent
        p = base / p
    return p.resolve()


def get_user_templates_dir(cfg: dict[str, Any] | None = None) -> Path | None:
    """Return the configured per-machine templates override dir, or None to use bundled only."""
    return _resolve_optional_user_dir("templates", cfg)


def get_user_workflows_dir(cfg: dict[str, Any] | None = None) -> Path | None:
    """Return the configured per-machine workflows override dir, or None to use bundled only."""
    return _resolve_optional_user_dir("workflows", cfg)
