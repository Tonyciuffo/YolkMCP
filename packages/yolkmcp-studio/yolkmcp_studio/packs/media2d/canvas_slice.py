from __future__ import annotations

from pathlib import Path

from PIL import Image

from yolkmcp_studio.core.asset_registry import parse_asset_filename
from yolkmcp.core.errors import tool_error
from yolkmcp_studio.core.canvas_grid import grid_slice_image
from yolkmcp_studio.core.sheet_io import build_path
from yolkmcp.core.io_manager import (
    copy_seed_sidecar,
    normalize_posix,
    resolve_path,
    resolve_project_root,
)
from yolkmcp.core.mcp_instance import mcp

_ASSET_PREFIXES = ("char", "prop", "loc", "sb", "stk", "vid", "img")


@mcp.tool()
def canvas_slice(
    source_path: str,
    project_root: str,
    cols: int = 2,
    rows: int = 2,
    views: str = "",
    name: str = "",
) -> str:
    """Slice an NxM grid/strip into row-major cell files, propagating .seed lineage.

    Prefixed images (or explicit name) route into wip/; unprefixed slice beside source_path.

    Args:
        source_path: Input grid/strip path inside project_root.
        project_root: Project root path. REQUIRED.
        cols: Grid columns.
        rows: Grid rows.
        views: Optional row-major CSV view names (empty skipped, e.g. ',,body_rear_r'; default q1..qN).
        name: Optional asset name override (routes to wip/).
    """
    try:
        project_root_path = resolve_project_root(project_root)
        source = resolve_path(source_path, str(project_root_path), is_file=True)
    except (ValueError, FileNotFoundError, Exception) as e:
        return tool_error(str(e))

    cols = max(1, cols)
    rows = max(1, rows)

    parsed_type, parsed_name, _parsed_view = parse_asset_filename(source.name)
    has_asset_prefix = any(source.stem.startswith(f"{pfx}_") for pfx in _ASSET_PREFIXES)
    eff_name = name.strip().lower() if name and name.strip() else parsed_name

    mapping: dict[str, str] = {}
    if views and views.strip():
        parts = [p.strip() for p in views.split(",")]
        for idx, view_name in enumerate(parts):
            if view_name:
                mapping[f"q{idx + 1}"] = view_name
    else:
        mapping = {f"q{i + 1}": f"q{i + 1}" for i in range(cols * rows)}

    use_wip_naming = has_asset_prefix or bool(name and name.strip())
    output_paths: dict[str, Path] = {}
    try:
        for q_key, view_name in mapping.items():
            if use_wip_naming:
                output_paths[q_key] = Path(build_path(eff_name, view_name, parsed_type, project_root_path))
            else:
                output_paths[q_key] = source.parent / f"{source.stem}_{view_name}.png"
    except ValueError as e:
        return tool_error(str(e))

    try:
        saved = grid_slice_image(source, output_paths, cols=cols, rows=rows)
    except Exception as e:
        return tool_error(f"Canvas slicing failed: {e}")

    dest_dims: dict[str, tuple[int, int]] = {}
    for dest in saved.values():
        with Image.open(dest) as im:
            bw, bh = im.size
        dest_dims[str(dest)] = (bw, bh)
        copy_seed_sidecar(
            source,
            dest,
            tool="canvas_slice",
            lineage_prefix="grid",
            extra={"width": bw, "height": bh},
            project_root=project_root_path,
        )

    header = f"4-views canvas sliced ({len(saved)} views):" if len(saved) == 4 else f"Canvas sliced ({len(saved)} views):"
    lines = [header]
    for q_key, dest_file in saved.items():
        view_label = mapping.get(q_key, q_key)
        bw, bh = dest_dims[str(dest_file)]
        lines.append(f"- [{q_key.upper()}] {view_label}: {normalize_posix(dest_file)} ({bw}x{bh})")
    return "\n".join(lines)
