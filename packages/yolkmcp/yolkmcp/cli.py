"""Command-line interface for YolkMCP (`yolkmcp serve | init | packs`)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

from yolkmcp import __version__
from yolkmcp.core.load_config import configure, get_config, get_config_source
from yolkmcp.core.install_paths import DEFAULT_CONFIG_PATH, get_server_config_path, get_user_config_path
from yolkmcp.pack_registry import (
    CORE_PACK,
    discover_all_packs,
    missing_dependencies,
    resolve_enabled_packs,
)
from yolkmcp.server import run_server


def _render_init_config(enable_installed: bool) -> tuple[str, list[str]]:
    """Build user config text from bundled default, optionally uncommenting installed packs."""
    raw = DEFAULT_CONFIG_PATH.read_text(encoding="utf-8")
    available, _ = discover_all_packs()
    installed_builtin = [
        name for name, spec in available.items() if not missing_dependencies(spec)
    ]
    if not enable_installed or not installed_builtin:
        return raw, installed_builtin

    lines: list[str] = []
    for line in raw.splitlines():
        m = re.match(r"^(\s*)#\s*-\s*([a-z0-9_-]+)(.*)$", line)
        if m and m.group(2) in installed_builtin:
            lines.append(f"{m.group(1)}- {m.group(2)}{m.group(3)}")
        else:
            lines.append(line)
    return "\n".join(lines) + "\n", installed_builtin


def _cmd_init(args: argparse.Namespace) -> int:
    default_path = get_server_config_path() or get_user_config_path()
    target = Path(args.config).expanduser().resolve() if args.config else default_path.resolve()
    if target.exists() and not args.force:
        print(
            f"Config file already exists: {target}\n"
            "Pass --force to overwrite it.",
            file=sys.stderr,
        )
        return 1

    content, installed = _render_init_config(enable_installed=bool(args.enable_installed))
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")

    print(f"Created YolkMCP config: {target}")
    if args.enable_installed and installed:
        print(f"Enabled installed packs: {', '.join(installed)}")
    else:
        print("Strict opt-in active: only Core tools (3) are enabled by default.")
        if installed:
            print(f"Installed optional packs ready to uncomment: {', '.join(installed)}")
        print("Uncomment desired packs in config.yaml, or pass `--packs all` / `--packs <list>` to `yolkmcp serve`.")
    return 0


def _cmd_packs(args: argparse.Namespace) -> int:
    if args.config:
        configure(args.config)
    cfg = get_config()
    cfg_source = get_config_source()
    available, discovery_errors = discover_all_packs()
    enabled = set(
        resolve_enabled_packs(
            cfg,
            cli_packs=args.packs,
            available_names=tuple(available.keys()),
        )
    )

    rows = [
        {
            "name": CORE_PACK.name,
            "builtin": True,
            "enabled": True,
            "ready": True,
            "missing": [],
            "extra": "",
            "description": CORE_PACK.description,
        }
    ]
    for name, spec in available.items():
        missing = missing_dependencies(spec)
        rows.append(
            {
                "name": name,
                "builtin": spec.builtin,
                "enabled": name in enabled,
                "ready": not missing,
                "missing": missing,
                "extra": spec.extra,
                "description": spec.description,
            }
        )

    if args.json:
        payload = {
            "version": __version__,
            "config_source": str(cfg_source),
            "packs": rows,
            "discovery_errors": [{"name": n, "error": e} for n, e in discovery_errors],
        }
        print(json.dumps(payload, indent=2))
        return 0

    print(f"YolkMCP v{__version__} | config: {cfg_source}")
    print(f"{'PACK':<12} {'SOURCE':<9} {'STATE':<10} {'DEPS':<24} DESCRIPTION")
    for row in rows:
        source = "builtin" if row["builtin"] else "plugin"
        state = "always" if row["name"] == "core" else ("enabled" if row["enabled"] else "disabled")
        if row["ready"]:
            deps = "ready"
        else:
            deps = f"missing: {','.join(row['missing'])}"
        print(f"{row['name']:<12} {source:<9} {state:<10} {deps:<24} {row['description']}")

    if discovery_errors:
        print("\nExternal pack discovery errors:", file=sys.stderr)
        for name, err in discovery_errors:
            print(f"  - {name}: {err}", file=sys.stderr)
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    run_server(
        strict=bool(args.strict),
        config_path=args.config,
        packs=args.packs,
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="yolkmcp",
        description="YolkMCP — Modular MCP server for AAA CGI and media production.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_serve = sub.add_parser("serve", help="Start the YolkMCP MCP server over stdio.")
    p_serve.add_argument(
        "--strict",
        action="store_true",
        help="Fail fast (exit 1) if any enabled pack or tool module fails to load.",
    )
    p_serve.add_argument(
        "--config",
        default=None,
        help="Path to a custom config.yaml (overrides YOLKMCP_CONFIG and OS user config).",
    )
    p_serve.add_argument(
        "--packs",
        default=None,
        help="Comma-separated optional packs to enable (e.g. 'media2d,comfyui', 'all', or 'none').",
    )
    p_serve.set_defaults(func=_cmd_serve)

    p_init = sub.add_parser("init", help="Create a per-user config.yaml outside site-packages.")
    p_init.add_argument(
        "--config",
        default=None,
        help="Destination config.yaml path (defaults to OS user config dir).",
    )
    p_init.add_argument(
        "--force",
        action="store_true",
        help="Overwrite an existing config.yaml.",
    )
    p_init.add_argument(
        "--enable-installed",
        action="store_true",
        help="Automatically uncomment built-in packs whose dependencies are already installed.",
    )
    p_init.set_defaults(func=_cmd_init)

    p_packs = sub.add_parser("packs", help="List available packs, dependency status, and active selection.")
    p_packs.add_argument("--config", default=None, help="Path to a custom config.yaml.")
    p_packs.add_argument(
        "--packs",
        default=None,
        help="Preview pack selection override (e.g. 'all', 'docs,cloud').",
    )
    p_packs.add_argument("--json", action="store_true", help="Emit machine-readable JSON output.")
    p_packs.set_defaults(func=_cmd_packs)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
