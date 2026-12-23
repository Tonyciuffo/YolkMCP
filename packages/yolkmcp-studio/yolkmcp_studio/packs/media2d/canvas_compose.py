from __future__ import annotations

from PIL import Image

from yolkmcp.core.errors import tool_error
from yolkmcp_studio.core.canvas_grid import grid_compose_canvas
from yolkmcp.core.io_manager import (
    copy_seed_sidecar,
    normalize_posix,
    resolve_path,
    resolve_project_root,
    split_paths,
)
from yolkmcp.core.mcp_instance import mcp


@mcp.tool()
def canvas_compose(
    destination_path: str,
    project_root: str,
    references: list[str] | str = "",
    cols: int = 2,
    rows: int = 2,
    cell_width: int = 0,
    cell_height: int = 0,
    background: str = "grey",
) -> str:
    """Compose an NxM grid canvas placing references in row-major cells (q1..qN) on background.

    Args:
        destination_path: Output image path inside project_root.
        project_root: Project root path. REQUIRED.
        references: Reference paths (list or CSV) for row-major cells.
        cols: Grid columns.
        rows: Grid rows.
        cell_width: Cell width px (0=first ref, else 1024).
        cell_height: Cell height px (0=first ref, else 1024).
        background: Fill: 'grey', 'studio', 'white', 'black', 'sky', or hex.
    """
    try:
        project_root_path = resolve_project_root(project_root)
        dest = resolve_path(destination_path, str(project_root_path))
    except (ValueError, Exception) as e:
        return tool_error(str(e))

    raw_list = split_paths(references)

    resolved_refs = []
    for ref_str in raw_list:
        try:
            resolved_p = resolve_path(ref_str, str(project_root_path), is_file=True)
            resolved_refs.append(resolved_p)
        except Exception as e:
            return tool_error(f"Invalid reference path '{ref_str}': {e}")

    cell_size = (cell_width, cell_height) if cell_width > 0 and cell_height > 0 else None

    try:
        saved_path = grid_compose_canvas(
            references=resolved_refs,
            destination_path=dest,
            cols=cols,
            rows=rows,
            cell_size=cell_size,
            background=background,
        )
    except Exception as e:
        return tool_error(f"Canvas composition failed: {e}")

    with Image.open(saved_path) as im:
        w, h = im.size

    if resolved_refs:
        copy_seed_sidecar(
            resolved_refs[0],
            saved_path,
            tool="canvas_compose",
            engine="pillow",
            extra={"width": w, "height": h},
            project_root=project_root_path,
        )

    populated_count = min(len(resolved_refs), cols * rows)
    empty_count = max(0, (cols * rows) - populated_count)
    dest_rel = normalize_posix(saved_path.relative_to(project_root_path))
    return (
        f"Canvas composed: {dest_rel} ({w}x{h})\n"
        f"Grid: {cols}x{rows} ({populated_count} populated, {empty_count} awaiting generation)\n"
        f"Background: {background}"
    )
