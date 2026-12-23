"""Single Source of Truth for YolkMCP tool packs (Core + entry_points plugin packs).

- `core`: always loaded (3 tools, zero heavy deps: mcp + pyyaml only).
- Optional packs: discovered via `importlib.metadata.entry_points(group="yolkmcp.packs")`
  (e.g., `yolkmcp-studio` provides `media2d`, `comfyui`, `cloud`, `video`, `vision`, `docs`),
  loaded ONLY when explicitly enabled (strict opt-in).
"""
from __future__ import annotations

from dataclasses import dataclass
import importlib.metadata
import importlib.util
import os
from pathlib import Path
from typing import Any, Callable

ENTRY_POINT_GROUP = "yolkmcp.packs"


@dataclass(frozen=True)
class PackSpec:
    """Declarative descriptor for a Core or external YolkMCP tool pack."""

    name: str
    description: str
    modules: tuple[str, ...] = ()
    register: Callable[[Any], None] | None = None
    requires: tuple[str, ...] = ()
    extra: str = ""
    builtin: bool = False
    data_dir: Path | None = None
    install_package: str = "yolkmcp"


CORE_PACK = PackSpec(
    name="core",
    description="Confined JSON I/O and prompt enhancement (always active).",
    modules=(
        "yolkmcp.packs.core.io_json",
        "yolkmcp.packs.core.prompt_enhance",
    ),
    requires=(),
    extra="",
    builtin=True,
)

BUILTIN_PACKS: dict[str, PackSpec] = {}
BUILTIN_PACK_NAMES: tuple[str, ...] = tuple(BUILTIN_PACKS.keys())


def _coerce_entry_point_pack(ep_name: str, obj: Any) -> PackSpec:
    """Normalize an entry_point target into a PackSpec."""
    if isinstance(obj, PackSpec):
        return obj
    if callable(obj):
        import inspect

        sig = inspect.signature(obj)
        required_params = [
            p
            for p in sig.parameters.values()
            if p.default is inspect.Parameter.empty
            and p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        if not required_params:
            produced = obj()
            if isinstance(produced, PackSpec):
                return produced
            raise TypeError(
                f"Entry point '{ep_name}' factory returned {type(produced).__name__}, expected PackSpec"
            )
        return PackSpec(
            name=ep_name,
            description=f"External pack '{ep_name}'",
            register=obj,
            builtin=False,
        )
    raise TypeError(
        f"Entry point '{ep_name}' must resolve to a PackSpec, factory(), or register(mcp) callable"
    )


def discover_external_packs() -> tuple[dict[str, PackSpec], list[tuple[str, str]]]:
    """Discover optional packs registered under the `yolkmcp.packs` entry_points group.

    Returns `(packs_by_name, discovery_errors)`. Never overrides reserved `core`.
    """
    discovered: dict[str, PackSpec] = {}
    errors: list[tuple[str, str]] = []
    eps = importlib.metadata.entry_points(group=ENTRY_POINT_GROUP)
    for ep in eps:
        name = ep.name.strip().lower()
        if not name or name == "core" or name in BUILTIN_PACKS:
            errors.append((ep.name, f"cannot override reserved pack name '{name}'"))
            continue
        try:
            loaded = ep.load()
            spec = _coerce_entry_point_pack(name, loaded)
            discovered[name] = spec
        except Exception as exc:  # noqa: BLE001 - broken external plugin must not crash discovery
            errors.append((ep.name, str(exc)))
    return discovered, errors


def discover_all_packs() -> tuple[dict[str, PackSpec], list[tuple[str, str]]]:
    """Return all optional packs (built-in + external `entry_points`), excluding always-on `core`."""
    packs = dict(BUILTIN_PACKS)
    external, errors = discover_external_packs()
    packs.update(external)
    return packs, errors


def missing_dependencies(spec: PackSpec) -> list[str]:
    """Check `spec.requires` using `find_spec` without eagerly importing heavy libraries."""
    missing: list[str] = []
    for mod_name in spec.requires:
        if importlib.util.find_spec(mod_name) is None:
            missing.append(mod_name)
    return missing


def parse_pack_selection(
    raw: str | list[str] | tuple[str, ...] | None,
    available_names: tuple[str, ...] | list[str] | None = None,
) -> list[str]:
    """Parse pack selection from CLI `--packs`, `YOLKMCP_PACKS`, or `config.yaml`.

    Supports `"all"` (expands to `available_names` or `BUILTIN_PACK_NAMES`), `"none"` / `""` /
    `None` / `[]` (strict opt-in: Core only), comma-separated strings, or YAML lists.
    Deduplicates while preserving order and strips `"core"` (always active).
    """
    if raw is None:
        return []
    if isinstance(raw, str):
        items = [part.strip().lower() for part in raw.split(",") if part.strip()]
    elif isinstance(raw, (list, tuple)):
        items = [str(item).strip().lower() for item in raw if str(item).strip()]
    else:
        raise ValueError(f"Invalid packs specification: expected list or string, got {type(raw).__name__}")

    if not items or items == ["none"]:
        return []

    expand_all = tuple(available_names) if available_names is not None else BUILTIN_PACK_NAMES
    out: list[str] = []
    for item in items:
        if item == "all":
            for name in expand_all:
                if name not in out:
                    out.append(name)
        elif item in ("core", "none"):
            continue
        elif item not in out:
            out.append(item)
    return out


def resolve_enabled_packs(
    cfg: dict[str, Any],
    *,
    cli_packs: str | list[str] | None = None,
    available_names: tuple[str, ...] | list[str] | None = None,
) -> list[str]:
    """Resolve active optional pack names: CLI `--packs` -> `YOLKMCP_PACKS` -> `config.yaml`."""
    if cli_packs is not None:
        return parse_pack_selection(cli_packs, available_names=available_names)

    env_raw = os.environ.get("YOLKMCP_PACKS")
    if env_raw is not None and env_raw.strip() != "":
        return parse_pack_selection(env_raw, available_names=available_names)

    packs_cfg = cfg.get("packs") if isinstance(cfg, dict) else None
    if not isinstance(packs_cfg, dict):
        return []
    return parse_pack_selection(packs_cfg.get("enabled"), available_names=available_names)
