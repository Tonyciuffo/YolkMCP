"""YolkMCP server runtime and modular pack loader.

Always loads `CORE_PACK` (3 tools: `io_read_json`, `io_write_json`, `prompt_enhance`), then
loads only the optional packs explicitly selected via CLI `--packs`, `YOLKMCP_PACKS`, or
`config.yaml` (`packs.enabled`). Heavy optional libraries are checked via `find_spec` so
deferred imports stay deferred at startup.
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import Any

from yolkmcp.core.install_paths import register_pack_data_dir
from yolkmcp.core.load_config import configure, get_config
from yolkmcp.core.mcp_instance import mcp
from yolkmcp.pack_registry import (
    CORE_PACK,
    PackSpec,
    discover_all_packs,
    missing_dependencies,
    resolve_enabled_packs,
)


def _load_pack_spec(spec: PackSpec) -> list[tuple[str, str]]:
    """Validate optional dependencies and load all modules / register hooks for a single pack."""
    missing = missing_dependencies(spec)
    if missing:
        hint = f' — install with: pip install "{spec.install_package}[{spec.extra}]"' if spec.extra else ""
        msg = f"missing required package(s): {', '.join(missing)}{hint}"
        print(f"Error loading pack '{spec.name}': {msg}", file=sys.stderr)
        return [(spec.name, msg)]

    if spec.data_dir is not None:
        register_pack_data_dir(spec.data_dir)

    failures: list[tuple[str, str]] = []
    for mod_path in spec.modules:
        try:
            importlib.import_module(mod_path)
        except Exception as exc:  # noqa: BLE001 - collect all failures for --strict reporting
            failures.append((mod_path, str(exc)))
            print(f"Error loading {mod_path}: {exc}", file=sys.stderr)

    if spec.register is not None:
        try:
            spec.register(mcp)
        except Exception as exc:  # noqa: BLE001
            failures.append((spec.name, str(exc)))
            print(f"Error registering pack '{spec.name}': {exc}", file=sys.stderr)

    return failures


def load_packs(
    enabled_packs: str | list[str] | None = None,
    *,
    cfg: dict[str, Any] | None = None,
    include_core: bool = True,
) -> list[tuple[str, str]]:
    """Load Core + explicitly enabled optional packs into the global MCP server instance.

    Returns a list of `(target, error_message)` tuples (empty on full success).
    """
    active_cfg = cfg if cfg is not None else get_config()
    pre_selected = resolve_enabled_packs(
        active_cfg,
        cli_packs=enabled_packs,
        available_names=("__all__",),
    )

    failures: list[tuple[str, str]] = []
    if include_core:
        failures.extend(_load_pack_spec(CORE_PACK))

    if not pre_selected:
        return failures

    available, discovery_errors = discover_all_packs()
    selected = resolve_enabled_packs(
        active_cfg,
        cli_packs=enabled_packs,
        available_names=tuple(available.keys()),
    )

    discovery_error_map = {name.strip().lower(): err for name, err in discovery_errors}

    for pack_name in selected:
        if pack_name in available:
            failures.extend(_load_pack_spec(available[pack_name]))
        elif pack_name in discovery_error_map:
            err = f"external pack failed discovery: {discovery_error_map[pack_name]}"
            failures.append((pack_name, err))
            print(f"Error loading pack '{pack_name}': {err}", file=sys.stderr)
        else:
            known = ", ".join(sorted(available.keys()))
            err = f"unknown pack '{pack_name}'. Available packs: {known}"
            failures.append((pack_name, err))
            print(f"Error loading pack '{pack_name}': {err}", file=sys.stderr)

    return failures


def run_server(
    *,
    strict: bool = False,
    config_path: str | Path | None = None,
    packs: str | list[str] | None = None,
) -> None:
    """Configure, load selected packs, enforce `--strict`, and run MCP over stdio."""
    if config_path is not None:
        configure(config_path)

    failures = load_packs(enabled_packs=packs)
    if failures and strict:
        names = ", ".join(name for name, _ in failures)
        print(f"Refusing to start: failed to load {names}", file=sys.stderr)
        sys.exit(1)

    mcp.run()
