from __future__ import annotations

import json

from yolkmcp.core.errors import tool_error
from yolkmcp.core.io_manager import normalize_posix, record_sidecar_qa, resolve_path, resolve_project_root
from yolkmcp.core.mcp_instance import mcp
from yolkmcp_studio.core.video_utils import analyze_sequence_cadence, probe_video_info


@mcp.tool()
def analyze_video(source_path: str, project_root: str) -> str:
    """Analyze video metadata, inter-frame cadence, drops/duplicates, and loop_closure (read-only) -> JSON.

    Args:
        source_path: Input video path inside project_root.
        project_root: Project root path. REQUIRED.
    """
    try:
        project_root_path = resolve_project_root(project_root)
        source = resolve_path(source_path, str(project_root_path), is_file=True)
    except FileNotFoundError:
        return tool_error(f"Video file not found: {source_path}")
    except ValueError as e:
        return tool_error(str(e))

    info = probe_video_info(source)
    cadence = analyze_sequence_cadence(source)
    if "error" in cadence:
        return tool_error(str(cadence["error"]))

    width = int(info.get("width") or cadence.get("width") or 0)
    height = int(info.get("height") or cadence.get("height") or 0)
    frame_count = int(info.get("frames") or cadence.get("total_frames") or 0)
    fps = float(info.get("fps") or cadence.get("fps") or 0.0)
    if frame_count <= 0 or width <= 0 or height <= 0:
        return tool_error(f"Invalid or unreadable video stream: {source_path}")

    duration_s = round(frame_count / fps, 3) if fps > 0 else 0.0
    aspect_ratio = round(width / height, 3) if height > 0 else 0.0
    record_sidecar_qa(
        source_path,
        project_root_path,
        "video",
        {
            "motion_spike_peak": cadence.get("motion_spike_peak"),
            "gap_count": cadence.get("gap_count"),
            "duplicate_count": cadence.get("duplicate_count"),
            "seam_ncc": (cadence.get("loop_closure") or {}).get("seam_ncc"),
        },
    )

    return json.dumps({
        "status": "success",
        "source_path": normalize_posix(source.relative_to(project_root_path)),
        "metadata": {
            "width": width,
            "height": height,
            "fps": round(fps, 3),
            "frame_count": frame_count,
            "duration_s": duration_s,
            "file_size_bytes": source.stat().st_size,
            "aspect_ratio": aspect_ratio,
        },
        "cadence": cadence,
    }, indent=2)
