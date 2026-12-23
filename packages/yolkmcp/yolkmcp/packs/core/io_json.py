"""Confined surgical JSON I/O tools for MCP server.
Core logic and path confinement live in yolkmcp.core.json_io and yolkmcp.core.io_manager.
"""
import json

from yolkmcp.core.errors import tool_error
from yolkmcp.core.json_io import (
    extract_json_keys,
    merge_json_file,
    read_json_or_template,
    summarize_json_schema,
    write_json_file,
)
from yolkmcp.core.mcp_instance import mcp


@mcp.tool()
def io_read_json(
    source_path: str,
    project_root: str,
    keys: str = "",
    list_keys: bool = False,
) -> str:
    """Read a JSON file inside project_root (or read-only template) with optional key filter or schema summary.

    Args:
        source_path: JSON path inside project_root or template name (e.g. 'seed_template.json').
        project_root: Project root path. REQUIRED.
        keys: Optional CSV keys/dot-paths (e.g. 'engine,seed,resolution,bulk.pose').
        list_keys: Return lightweight key-structure summary instead of values.
    """
    try:
        data = read_json_or_template(source_path, project_root)
        if keys and keys.strip():
            data = extract_json_keys(data, keys)
        if list_keys:
            data = summarize_json_schema(data)
        return json.dumps(data, ensure_ascii=False, indent=2)
    except Exception as e:
        return tool_error(f"io_read_json failed: {e}")


@mcp.tool()
def io_write_json(
    destination_path: str,
    data: dict,
    project_root: str,
    merge: bool = False,
) -> str:
    """Write or deep-merge a dict as formatted JSON inside project_root.

    Args:
        destination_path: Output JSON path inside project_root.
        data: Dict to write or patch (dot-notation supported when merge=True).
        project_root: Project root path. REQUIRED.
        merge: Deep-merge dicts into existing JSON (lists replace; creates {} if absent).
    """
    try:
        if merge:
            p = merge_json_file(destination_path, data, project_root)
            return f"JSON merged into: {p}"
        p = write_json_file(destination_path, data, project_root)
        return f"JSON written to: {p}"
    except Exception as e:
        return tool_error(f"io_write_json failed: {e}")
