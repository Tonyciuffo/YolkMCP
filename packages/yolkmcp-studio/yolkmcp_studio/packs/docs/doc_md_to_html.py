from pathlib import Path
from yolkmcp_studio.core.asset_registry import get_asset_config, parse_asset_filename
from yolkmcp.core.errors import tool_error
from yolkmcp.core.io_manager import resolve_path, resolve_project_root, resolve_template_path
from yolkmcp.core.mcp_instance import mcp
from yolkmcp_studio.core.html_parser import build_html, collect_generation_warnings


@mcp.tool()
def doc_md_to_html(
    source_path: str,
    project_root: str,
    template_path: str = "",
    destination_path: str = "",
    asset_type: str = "char",
    sync_md: bool = True,
) -> str:
    """Paginate a Markdown (.md) exchange sheet into styled HTML (MD -> HTML), syncing images and .seed values.

    Uses ASSET_REGISTRY HTML templates ('char', 'loc', 'prop', 'sb') when template_path='' and refuses sheetless types.

    Args:
        source_path: Markdown sheet path inside project_root.
        project_root: Project root path. REQUIRED.
        template_path: Optional HTML template path (empty=registry default).
        destination_path: Output HTML path inside project_root (empty=return HTML string).
        asset_type: 'char', 'loc', 'prop', or 'sb'.
        sync_md: Sync empty image tags and .seed sidecars into source .md before pagination.
    """
    try:
        project_root_path = resolve_project_root(project_root)
        resolved_source = str(resolve_path(source_path, project_root_path))
    except ValueError as e:
        return tool_error(str(e))

    try:
        config = get_asset_config(asset_type)
    except KeyError:
        return tool_error(f"unknown asset_type: '{asset_type}'")

    if not template_path and not config.get("html_template"):
        return tool_error(f"asset_type '{asset_type}' is sheetless and has no HTML template")

    synced_md = False
    if sync_md:
        from yolkmcp_studio.core.sheet_io import sync_sheet_media_md

        parsed_type, asset_name, _ = parse_asset_filename(resolved_source)
        if parsed_type == asset_type and asset_name:
            try:
                src_file = Path(resolved_source)
                before_md = src_file.read_text(encoding="utf-8") if src_file.is_file() else None
                did_sync = sync_sheet_media_md(project_root_path, asset_type, asset_name)
                after_md = src_file.read_text(encoding="utf-8") if src_file.is_file() else None
                synced_md = bool(did_sync and before_md is not None and after_md != before_md)
            except Exception:
                pass

    try:
        with open(resolved_source, "r", encoding="utf-8") as f:
            md_text = f.read()
    except FileNotFoundError:
        return tool_error(f"source file not found: {resolved_source}")
    except Exception as e:
        return tool_error(str(e))

    target_template = template_path or config["html_template"]
    try:
        resolved_template = str(resolve_template_path(target_template, project_root=project_root_path))
    except FileNotFoundError:
        return tool_error(f"template not found: {target_template}")
    except ValueError as e:
        return tool_error(str(e))

    if not Path(resolved_template).exists() or Path(resolved_template).is_dir():
        return tool_error(f"template not found: {resolved_template}")

    try:
        html = build_html(md_text, resolved_template, asset_type, project_root=project_root_path)
    except Exception as e:
        return tool_error(str(e))

    warnings = collect_generation_warnings(md_text, html, asset_type)
    warn = " | ".join(warnings)

    if destination_path:
        try:
            resolved_dest = str(resolve_path(destination_path, project_root_path))
        except ValueError as e:
            return tool_error(str(e))
        Path(resolved_dest).parent.mkdir(parents=True, exist_ok=True)
        with open(resolved_dest, "w", encoding="utf-8") as f:
            f.write(html)
        out = f"{resolved_dest}\n[WARNING] {warn}" if warnings else resolved_dest
        if synced_md:
            return f"Synced media/seeds into {Path(resolved_source).name}\n{out}"
        return out
    out_html = f"<!-- [WARNING] {warn} -->\n{html}" if warnings else html
    if synced_md:
        return f"<!-- Synced media/seeds into {Path(resolved_source).name} -->\n{out_html}"
    return out_html
