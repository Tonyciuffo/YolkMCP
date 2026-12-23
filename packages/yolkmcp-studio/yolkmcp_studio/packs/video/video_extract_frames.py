"""Full-resolution PNG frame extractor dispatcher for video deliverables."""
from __future__ import annotations

import json

from yolkmcp.core.errors import tool_error
from yolkmcp.core.io_manager import resolve_path, resolve_project_root
from yolkmcp.core.mcp_instance import mcp
from yolkmcp_studio.core.video_utils import extract_video_frames


@mcp.tool()
def video_extract_frames(
    source_path: str,
    project_root: str,
    frame: int = -1,
    step: int = 0,
    count: int = 4,
    output_dir: str = "tmp",
) -> str:
    """Extract exact, strided, or equidistant full-res PNG frames from a video -> JSON.

    Args:
        source_path: Input video path inside project_root.
        project_root: Project root path. REQUIRED.
        frame: Exact 0-based frame index (-1=off).
        step: Extract every Nth frame (0=use count).
        count: Equidistant frames (0=metadata only).
        output_dir: Output folder inside project_root.
    """
    try:
        project_root_path = resolve_project_root(project_root)
        source = resolve_path(source_path, str(project_root_path))
        dest_dir = resolve_path(output_dir, str(project_root_path))
    except ValueError as e:
        return tool_error(str(e))

    if frame < -1:
        return tool_error(f"frame must be >= 0 (or -1 to disable), got {frame}")
    if step < 0:
        return tool_error(f"step must be >= 0, got {step}")
    if count < 0:
        return tool_error(f"count must be >= 0, got {count}")
    if not source.is_file():
        return tool_error(f"Video file not found: {source}")

    try:
        payload = extract_video_frames(
            source,
            dest_dir,
            project_root_path,
            frame=frame,
            step=step,
            count=count,
        )
        return json.dumps(payload, indent=2)
    except ValueError as e:
        return tool_error(str(e))
    except Exception as e:
        return tool_error(f"Video frame extraction failed: {e}")
