from __future__ import annotations

import json
from pathlib import Path

from yolkmcp.core.errors import tool_error
from yolkmcp.core.io_manager import (
    copy_seed_sidecar,
    normalize_posix,
    read_seed_sidecar,
    resolve_path,
    resolve_project_root,
)
from yolkmcp.core.mcp_instance import mcp
from yolkmcp_studio.core.video_utils import conform_video_stream


@mcp.tool()
def video_conform(
    source_path: str,
    destination_path: str,
    project_root: str,
    mode: str = "remux",
    target_fps: int = 0,
    color_matrix: str = "",
    trim_last: bool = False,
    reverse: bool = False,
    flip: str = "",
    strip_count: int = 8,
) -> str:
    """Conform video stream (remux, encode, interpolate) or render contact strip PNG -> JSON.

    'remux'=stream-copy; 'encode'=libx264 reverse/trim_last/flip/fps/bt709;
    'interpolate'=minterpolate; 'strip'=equidistant contact strip PNG.

    Args:
        source_path: Input video path.
        destination_path: Output video/PNG path.
        project_root: Project root path. REQUIRED.
        mode: 'remux', 'encode', 'interpolate', or 'strip'.
        target_fps: Target fps (0=source).
        color_matrix: ''/'preserve'/'none' or 'bt709'.
        trim_last: Drop closing frame N+1->N ('encode' only).
        reverse: Reverse frames/audio ('encode'/'interpolate').
        flip: '', 'h', 'v', or 'hv' ('encode'/'interpolate').
        strip_count: Tile count for mode='strip'.
    """
    try:
        project_root_path = resolve_project_root(project_root)
        source = resolve_path(source_path, str(project_root_path), is_file=True)
        destination = resolve_path(destination_path, str(project_root_path))
    except FileNotFoundError:
        return tool_error(f"source video not found: {source_path}")
    except ValueError as e:
        return tool_error(str(e))

    try:
        report = conform_video_stream(
            source_path=source,
            destination_path=destination,
            mode=mode,
            target_fps=target_fps,
            color_matrix=color_matrix,
            trim_last=trim_last,
            reverse=reverse,
            flip=flip,
            strip_count=strip_count,
        )
    except Exception as e:
        return tool_error(f"video conform failed: {e}")

    resolved_mode = report.get("mode_used", mode)
    if resolved_mode != "strip":
        out_info = report.get("output_info") or {}
        src_engine = read_seed_sidecar(source).get("engine") or "ffmpeg"
        copy_seed_sidecar(
            source,
            destination,
            tool="video_conform",
            engine=src_engine,
            project_root=project_root_path,
            extra={
                "mode": resolved_mode,
                "frames": int(out_info.get("frames") or 0),
                "fps": float(out_info.get("fps") or 0.0),
                "width": int(out_info.get("width") or 0),
                "height": int(out_info.get("height") or 0),
                "color_matrix": report.get("color_matrix", ""),
                "trim_last": bool(report.get("trim_last", False)),
                "reversed": bool(report.get("reversed", reverse)),
                "flipped": report.get("flipped", ""),
            },
        )

    report["source_path"] = normalize_posix(source.relative_to(project_root_path))
    report["output_path"] = normalize_posix(Path(report["output_path"]).relative_to(project_root_path))
    return json.dumps(report, indent=2)
