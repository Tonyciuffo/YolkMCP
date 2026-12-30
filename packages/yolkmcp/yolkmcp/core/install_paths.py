"""Stdlib-only OS and package installation paths for YolkMCP (Layer 0 SSoT).

Owns:
- Bundled read-only data paths inside the installed `yolkmcp` package.
- Registered/discovered pack data directories for optional plugin packs.
- OS-standard user configuration and cache directories (no external dependencies).
- Protected server directory set used by `io_manager.resolve_path` confinement.
"""
from __future__ import annotations

import importlib.metadata
import os
from pathlib import Path
from typing import Any

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
BUNDLED_DATA_DIR = PACKAGE_ROOT / "data"
BUNDLED_TEMPLATES_DIR = BUNDLED_DATA_DIR / "templates"
BUNDLED_WORKFLOWS_DIR = BUNDLED_DATA_DIR / "workflows"
DEFAULT_CONFIG_PATH = BUNDLED_DATA_DIR / "config.default.yaml"

_ENTRY_POINT_GROUP = "yolkmcp.packs"
_registered_pack_data_dirs: list[Path] = []
_discovered_pack_data_dirs: tuple[Path, ...] | None = None


def _editable_repo_root() -> Path | None:
    """Return the enclosing package or monorepo root for editable checkouts."""
    parent = PACKAGE_ROOT.parent
    if (parent / "pyproject.toml").is_file():
        if parent.parent.name == "packages" and (parent.parent.parent / ".git").exists():
            return parent.parent.parent.resolve()
        return parent.resolve()
    if parent.name == "src":
        repo = parent.parent
        if (repo / "pyproject.toml").is_file() or (repo / ".git").exists():
            return repo.resolve()
    return None


def get_server_config_path() -> Path | None:
    """Return `{repo_root}/config.yaml` for editable checkouts, or None for installed wheels."""
    repo = _editable_repo_root()
    return (repo / "config.yaml") if repo is not None else None


def register_pack_data_dir(path: str | Path) -> None:
    """Register an optional pack's read-only data directory for resource resolution."""
    resolved = Path(path).resolve()
    if resolved not in _registered_pack_data_dirs:
        _registered_pack_data_dirs.append(resolved)


def reset_pack_data_dirs() -> None:
    """Clear registered and cached pack data directories (used in tests)."""
    global _discovered_pack_data_dirs
    _registered_pack_data_dirs.clear()
    _discovered_pack_data_dirs = None


def _discover_entry_point_data_dirs() -> tuple[Path, ...]:
    """Lazily inspect installed `yolkmcp.packs` entry points for declared `data_dir` paths."""
    global _discovered_pack_data_dirs
    if _discovered_pack_data_dirs is not None:
        return _discovered_pack_data_dirs

    found: list[Path] = []
    try:
        eps = importlib.metadata.entry_points(group=_ENTRY_POINT_GROUP)
    except Exception:  # noqa: BLE001 - discovery failure must not block Core startup
        _discovered_pack_data_dirs = ()
        return _discovered_pack_data_dirs

    for ep in eps:
        try:
            loaded = ep.load()
            spec = loaded() if (callable(loaded) and not hasattr(loaded, "data_dir")) else loaded
            data_dir = getattr(spec, "data_dir", None)
            if data_dir is not None:
                resolved = Path(data_dir).resolve()
                if resolved.is_dir() and resolved not in found:
                    found.append(resolved)
        except Exception:  # noqa: BLE001 - broken external plugin must not break Core
            continue

    _discovered_pack_data_dirs = tuple(found)
    return _discovered_pack_data_dirs


def get_pack_data_dirs() -> tuple[Path, ...]:
    """Return ordered unique read-only data directories provided by installed optional packs."""
    dirs: list[Path] = []
    for candidate in (*_registered_pack_data_dirs, *_discover_entry_point_data_dirs()):
        resolved = candidate.resolve()
        if resolved not in dirs:
            dirs.append(resolved)
    return tuple(dirs)


def get_user_config_dir() -> Path:
    """Return the OS-standard per-user config directory for YolkMCP."""
    if os.name == "nt":
        base = Path(os.environ.get("APPDATA") or (Path.home() / "AppData" / "Roaming"))
    else:
        base = Path(os.environ.get("XDG_CONFIG_HOME") or (Path.home() / ".config"))
    return base / "yolkmcp"


def get_user_config_path() -> Path:
    """Return the default per-user `config.yaml` path."""
    return get_user_config_dir() / "config.yaml"


def get_user_cache_dir() -> Path:
    """Return the OS-standard per-user cache directory (or `YOLKMCP_CACHE_DIR` override)."""
    env_override = (os.environ.get("YOLKMCP_CACHE_DIR") or "").strip()
    if env_override:
        return Path(env_override).expanduser().resolve()
    if os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME") or (Path.home() / ".cache"))
    return base / "yolkmcp"


def get_model_cache_dir(cfg: dict[str, Any] | None = None) -> Path:
    """Return the writable model cache directory (env -> config paths.models -> OS cache)."""
    env_override = (os.environ.get("YOLKMCP_CACHE_DIR") or "").strip()
    if env_override:
        return Path(env_override).expanduser().resolve() / "models"
    if isinstance(cfg, dict):
        paths_cfg = cfg.get("paths")
        if isinstance(paths_cfg, dict):
            raw_models = paths_cfg.get("models")
            if isinstance(raw_models, str) and raw_models.strip():
                return Path(raw_models.strip()).expanduser().resolve()
    return get_user_cache_dir() / "models"


def get_protected_server_dirs() -> tuple[Path, ...]:
    """Return directories that project-confined tools must never read/write into."""
    dirs: list[Path] = [PACKAGE_ROOT.resolve()]
    repo = _editable_repo_root()
    if repo is not None and repo not in dirs:
        dirs.append(repo)
    for data_dir in get_pack_data_dirs():
        pkg_root = data_dir.parent.resolve()
        if pkg_root not in dirs:
            dirs.append(pkg_root)
    for user_dir in (get_user_config_dir(), get_user_cache_dir()):
        resolved = user_dir.resolve()
        if resolved not in dirs:
            dirs.append(resolved)
    return tuple(dirs)
