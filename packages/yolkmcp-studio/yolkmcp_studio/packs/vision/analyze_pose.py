"""Read-only human pose landmark, rotation angle, and YuNet face-count measurement via MediaPipe Pose."""
from __future__ import annotations

import json
import math

from yolkmcp_studio.core.pose_detector import analyze_pose_image
from yolkmcp.core.errors import tool_error
from yolkmcp.core.io_manager import record_sidecar_qa, resolve_project_root
from yolkmcp_studio.core.image_io import resolve_project_image
from yolkmcp.core.mcp_instance import mcp


@mcp.tool()
def analyze_pose(source_path: str, project_root: str, target_deg: float | None = None) -> str:
    """Measure pose landmarks, yaw/pitch, CW turntable deg (0=front, 90=left, 180=back, 270=right), and face count -> JSON.

    Args:
        source_path: Image path, URL, base64, or data URI.
        project_root: Project root path. REQUIRED.
        target_deg: Expected CW deg (0..360); adds signed delta_deg.
    """
    if target_deg is not None and (isinstance(target_deg, bool) or not math.isfinite(target_deg)):
        return tool_error("target_deg must be a finite number.")
    try:
        project_root_path = resolve_project_root(project_root)
    except ValueError as e:
        return tool_error(str(e))
    try:
        image = resolve_project_image(source_path, project_root_path)
    except Exception as e:
        return tool_error(f"Image resolution failed: {e}")

    try:
        res = analyze_pose_image(image, target_deg=target_deg)
        qa_pose = {
            "estimated_turntable_deg": res["angles"]["estimated_turntable_deg"],
            "turntable_source": res["angles"]["turntable_source"],
            "target_deg": res["angles"].get("target_deg"),
            "delta_deg": res["angles"].get("delta_deg"),
            "yunet_faces": res["yunet_faces"],
        }
        if "note" in res:
            qa_pose["note"] = res["note"]
        record_sidecar_qa(source_path, project_root_path, "pose", qa_pose)
        return json.dumps(res)
    except Exception as e:
        return tool_error(f"Pose analysis failed: {e}")
