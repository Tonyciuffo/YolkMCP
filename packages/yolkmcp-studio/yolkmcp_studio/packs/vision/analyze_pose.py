"""Read-only human pose landmark, rotation angle, and YuNet face-count measurement via MediaPipe Pose."""
from __future__ import annotations

import json

from yolkmcp_studio.core.pose_detector import analyze_pose_image
from yolkmcp.core.errors import tool_error
from yolkmcp.core.io_manager import resolve_project_root
from yolkmcp_studio.core.image_io import resolve_project_image
from yolkmcp.core.mcp_instance import mcp


@mcp.tool()
def analyze_pose(source_path: str, project_root: str) -> str:
    """Measure human pose landmarks, yaw/pitch, CW turntable degrees (0=front, 90=left, 180=back, 270=right), and YuNet face count (read-only) -> JSON.

    Args:
        source_path: Image path, URL, base64, or data URI.
        project_root: Project root path. REQUIRED.
    """
    try:
        project_root_path = resolve_project_root(project_root)
    except ValueError as e:
        return tool_error(str(e))
    try:
        image = resolve_project_image(source_path, project_root_path)
    except Exception as e:
        return tool_error(f"Image resolution failed: {e}")

    try:
        return json.dumps(analyze_pose_image(image))
    except Exception as e:
        return tool_error(f"Pose analysis failed: {e}")
