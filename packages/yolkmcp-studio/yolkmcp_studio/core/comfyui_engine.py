"""ComfyUI execution engine, workflow helpers, and reference utilities.

Single owner of the ComfyUI submission loop, rate limiting, reference resolution & upload,
workflow JSON loading, and seed resolution.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random
from typing import Any
import urllib.error

from yolkmcp_studio.core import comfyui_client
from yolkmcp.core.errors import tool_error
from yolkmcp.core.io_manager import resolve_path, resolve_workflow_path
from yolkmcp.core.load_config import WORKFLOWS_DIR, get_config
from yolkmcp.core.source_utils import classify_media_extension, probe_video_info_ffprobe


# ==========================================
# 1. REFERENCE UTILITIES
# ==========================================
def resolve_reference(reference: str, project_root: str | Path) -> str:
    """Validate and upload a confined local reference image to ComfyUI. Returns ComfyUI filename."""
    path = resolve_path(reference, str(project_root), is_file=True)
    return comfyui_client.upload_image(path)


def _probe_ref_dimensions(path: Path, media_kind: str) -> tuple[int, int]:
    """Read (width, height) from image/video headers; fail-open to (0, 0) on stub/unreadable files."""
    try:
        if media_kind == "video":
            try:
                from yolkmcp_studio.core.video_utils import probe_video_info
                info = probe_video_info(path)
            except ImportError:
                info = probe_video_info_ffprobe(path)
            return int(info.get("width") or 0), int(info.get("height") or 0)
        from PIL import Image
        with Image.open(path) as im:
            return int(im.size[0]), int(im.size[1])
    except Exception:  # noqa: BLE001
        return 0, 0


def check_render_limits(
    cfg: dict | None,
    asset_type: str,
    metadata: dict[str, Any] | None,
) -> str | None:
    """Return a concise error reason when planned output exceeds `comfyui.limits`, else None."""
    params = metadata.get("params") if isinstance(metadata, dict) else None
    if not isinstance(params, dict):
        return None
    limits = comfyui_client.resolve_render_limits(cfg)
    try:
        w = int(params.get("width") or 0)
        h = int(params.get("height") or 0)
    except (TypeError, ValueError):
        w, h = 0, 0
    planned = w * h

    if asset_type == "image":
        cap = limits["max_image_pixels"]
        if cap > 0 and planned > cap:
            return (
                f"Requested image size {w}x{h} ({planned / 1e6:.2f} MP) exceeds "
                f"comfyui.limits.max_image_pixels ({cap / 1e6:.2f} MP). "
                "Resize with image_transform or tile via canvas_slice."
            )
    elif asset_type == "video":
        cap_px = limits["max_video_pixels"]
        if cap_px > 0 and planned > cap_px:
            return (
                f"Requested video resolution {w}x{h} ({planned / 1e6:.2f} MP) exceeds "
                f"comfyui.limits.max_video_pixels ({cap_px / 1e6:.2f} MP)."
            )
        dur = params.get("duration")
        cap_sec = limits["max_video_seconds"]
        if (
            cap_sec > 0
            and isinstance(dur, (int, float))
            and not isinstance(dur, bool)
            and dur > cap_sec
        ):
            return (
                f"Requested video duration {dur}s exceeds "
                f"comfyui.limits.max_video_seconds ({cap_sec}s)."
            )
    return None


def upload_references(
    references: list[str] | tuple[str, ...] | str,
    project_root: str | Path,
    resolver: Any = None,
    *,
    allow_video: bool = False,
) -> tuple[list[str] | None, str | None]:
    """Health check ComfyUI, validate media type & ref pixel limit, and upload reference(s).

    Returns:
        (uploaded_filenames_list, None) on success, or (None, error_message) on failure.
    """
    if not comfyui_client.is_healthy():
        return None, tool_error("ComfyUI is not reachable. Check if it is running.")
    from yolkmcp.core.io_manager import split_paths
    ref_list = split_paths(references) if isinstance(references, str) else list(references)
    max_ref_px = comfyui_client.resolve_render_limits().get("max_ref_pixels", 0)
    custom_resolver = resolver is not None and resolver is not resolve_reference
    uploaded = []
    for ref in ref_list:
        media_kind = classify_media_extension(ref)
        if media_kind == "video" and not allow_video:
            return None, tool_error(
                f"Reference '{ref}' is a video file; this tool accepts image references only."
            )
        if media_kind == "audio":
            return None, tool_error(
                f"Reference '{ref}' is an audio file; audio references are not supported on this tool."
            )
        try:
            if custom_resolver:
                uploaded.append(resolver(ref, project_root))
                continue
            path = resolve_path(ref, str(project_root), is_file=True)
            if max_ref_px > 0:
                rw, rh = _probe_ref_dimensions(path, media_kind)
                if rw * rh > max_ref_px:
                    hint = "video_conform" if media_kind == "video" else "image_transform"
                    return None, tool_error(
                        f"Reference '{ref}' is {rw}x{rh} ({rw * rh / 1e6:.2f} MP), exceeding "
                        f"comfyui.limits.max_ref_pixels ({max_ref_px / 1e6:.2f} MP). "
                        f"Conform it first with {hint}."
                    )
            uploaded.append(comfyui_client.upload_image(path))
        except FileNotFoundError as e:
            msg = str(e) if str(e) else str(ref)
            return None, tool_error(f"Reference not found: {msg}")
        except Exception as e:  # noqa: BLE001
            return None, tool_error(f"Reference upload failed: {e}")
    return uploaded, None


# ==========================================
# 2. WORKFLOW & PARAMETER HELPERS
# ==========================================
def load_workflow(
    filename: str,
    workflows_dir: Path | None = None,
    required_nodes: dict[str, str] | None = None,
    project_root: str | Path | None = None,
) -> dict:
    """Load an API-format ComfyUI workflow JSON template, optionally validating required nodes."""
    try:
        path = resolve_workflow_path(
            filename, project_root=project_root, workflows_dir=workflows_dir
        )
    except FileNotFoundError as e:
        raise ValueError(str(e)) from e
    try:
        with open(path, "r", encoding="utf-8") as f:
            workflow = json.load(f)
    except json.JSONDecodeError as e:
        raise ValueError(f"workflow template is not valid JSON: {e}")

    if required_nodes:
        for node_id, class_type in required_nodes.items():
            node = workflow.get(node_id)
            if node is None:
                raise ValueError(f"workflow is missing node {node_id} ({class_type})")
            if node.get("class_type") != class_type:
                raise ValueError(
                    f"workflow node {node_id} is {node.get('class_type')!r}, "
                    f"expected {class_type!r}"
                )
    return workflow


def workflow_fingerprint(
    filename: str,
    workflows_dir: Path | None = None,
    project_root: str | Path | None = None,
) -> dict[str, str]:
    """Return workflow filename and 12-char SHA-256 hex fingerprint (or file only if missing)."""
    try:
        path = resolve_workflow_path(
            filename, project_root=project_root, workflows_dir=workflows_dir
        )
    except FileNotFoundError:
        return {"file": filename}
    digest = hashlib.sha256(path.read_bytes()).hexdigest()[:12]
    return {"file": filename, "sha256": digest}


_REPRO_METADATA_KEYS = ("prompt", "workflow", "references", "params")


def _clean_repro_metadata(metadata: dict[str, Any] | None) -> dict[str, Any] | None:
    """Keep only non-empty reproducibility keys for .seed sidecar persistence."""
    if not metadata:
        return None
    cleaned: dict[str, Any] = {}
    for key in _REPRO_METADATA_KEYS:
        val = metadata.get(key)
        if val is None or val == "" or val == [] or val == {}:
            continue
        cleaned[key] = val
    return cleaned or None


def resolve_seed(seed: int) -> int:
    """Return `seed` when explicit, or a random 15-digit seed when `seed == -1`."""
    return seed if seed != -1 else random.randint(1, 1000000000000000)


def with_seed(message: str, seed: int | None) -> str:
    """Carry the seed on a render message, whatever the render went on to do."""
    return f"{message} (Seed: {seed})" if seed is not None else message


def write_seed_sidecar(
    destination_path: str | Path,
    seed: int | None,
    tool: str = "",
    metadata: dict[str, Any] | None = None,
    reset_qa: bool = False,
) -> Path | None:
    """Write the seed and optional reproducibility metadata beside the media in the .seed JSON sidecar."""
    extra = _clean_repro_metadata(metadata)
    if seed is None and not extra:
        return None
    from yolkmcp.core.io_manager import write_seed_sidecar_json
    return write_seed_sidecar_json(
        destination_path, seed=seed, engine="comfyui", tool=tool, cost=0.0, extra=extra, reset_qa=reset_qa
    )


def _planned_job_pixels(metadata: dict[str, Any] | None) -> int:
    """Return planned `width * height` from `metadata['params']`, or 0 when absent/invalid."""
    if not isinstance(metadata, dict):
        return 0
    params = metadata.get("params")
    if not isinstance(params, dict):
        return 0
    try:
        return int(params.get("width") or 0) * int(params.get("height") or 0)
    except (TypeError, ValueError):
        return 0


# ==========================================
# 3. EXECUTION ENGINE
# ==========================================
def execute_comfy_workflow(
    workflow: dict,
    destination_path: str,
    seed: int | None = None,
    asset_type: str = "image",
    tool: str = "",
    metadata: dict[str, Any] | None = None,
) -> str:
    """Submit workflow, poll for result, and download output asset to `destination_path`."""
    from yolkmcp_studio.core.edit_comfyui_workflow import validate_workflow_links
    dangling = validate_workflow_links(workflow)
    if dangling:
        return with_seed(
            tool_error(f"Workflow graph has dangling links: {', '.join(dangling)}"), seed
        )

    active_cfg = get_config()
    limit_err = check_render_limits(active_cfg, asset_type, metadata)
    if limit_err:
        return with_seed(tool_error(limit_err), seed)

    write_seed_sidecar(destination_path, seed, tool=tool, metadata=metadata, reset_qa=True)

    if not comfyui_client.is_healthy():
        return with_seed(
            tool_error("ComfyUI is not reachable. Check if it is running."), seed
        )

    max_concurrent = active_cfg.get("comfyui", {}).get("max_concurrent", 1)
    try:
        qs = comfyui_client.queue_status()
        if len(qs.get("running", [])) >= max_concurrent:
            return with_seed(
                tool_error(
                    "ComfyUI engine is currently busy with an active job. "
                    "Wait for the active render to complete before submitting a new one."
                ),
                seed,
            )
    except urllib.error.URLError as e:
        return with_seed(
            tool_error(f"ComfyUI queue probe failed: {type(e).__name__}: {e}"), seed
        )

    heavy_min_pixels = comfyui_client.resolve_heavy_min_pixels(active_cfg)
    planned_pixels = _planned_job_pixels(metadata)
    handoff = comfyui_client.resolve_peer_handoff(active_cfg)
    peer_state = {"unloaded": False, "slot_saved": False}
    if handoff is not None and comfyui_client.should_unload_for_job(
        handoff["policy"], asset_type, planned_pixels, heavy_min_pixels
    ):
        peer_state = comfyui_client.peer_release_vram(handoff)

    try:
        prompt_id = comfyui_client.submit_workflow(workflow)
    except urllib.error.URLError as e:
        if handoff is not None and peer_state["unloaded"] and peer_state["slot_saved"]:
            comfyui_client.peer_restore_vram(handoff)
        return with_seed(
            tool_error(f"ComfyUI submit failed: {type(e).__name__}: {e}"), seed
        )

    w, h = 0, 0
    timed_out = False
    try:
        image_info = comfyui_client.poll_result(prompt_id, asset_type=asset_type)
        comfyui_client.download_image(image_info, destination_path)
        dim_suffix = ""
        if asset_type == "image":
            from yolkmcp.core.io_manager import write_seed_sidecar_json
            from yolkmcp_studio.core.image_io import measure_image_stats
            stats = measure_image_stats(destination_path)
            if stats is not None:
                w, h = stats["width"], stats["height"]
                write_seed_sidecar_json(
                    destination_path,
                    extra={
                        "width": w,
                        "height": h,
                        "qa": {"image": {"luma": stats["luma"], "std": stats["std"]}},
                    },
                )
                dim_suffix = f" ({w}x{h}, luma={stats['luma']}, std={stats['std']})"
                if stats["flat"]:
                    dim_suffix += " [WARN: flat/blank output]"
        elif asset_type == "video":
            from yolkmcp.core.io_manager import write_seed_sidecar_json
            try:
                from yolkmcp_studio.core.video_utils import probe_video_info
                video_info = probe_video_info(destination_path)
            except ImportError:
                video_info = probe_video_info_ffprobe(destination_path)
            w, h = int(video_info["width"]), int(video_info["height"])
            frames = int(video_info.get("frames") or 0)
            fps = float(video_info.get("fps") or 0.0)
            telemetry = {k: v for k, v in video_info.items() if v > 0}
            if telemetry:
                write_seed_sidecar_json(destination_path, extra=telemetry)
            if w > 0 and h > 0:
                if frames > 0 and fps > 0:
                    dim_suffix = f" ({w}x{h}, {frames}f @ {fps:g}fps)"
                else:
                    dim_suffix = f" ({w}x{h})"
            dest_p = Path(destination_path)
            if dest_p.is_file() and (frames <= 0 or w <= 0 or h <= 0 or dest_p.stat().st_size < 1024):
                dim_suffix += " [WARN: empty/truncated video stream]"
        return with_seed(f"Render completed. Saved to: {destination_path}{dim_suffix}", seed)
    except TimeoutError as e:
        timed_out = True
        return with_seed(tool_error(str(e)), seed)
    except RuntimeError as e:
        return with_seed(tool_error(str(e)), seed)
    except urllib.error.URLError as e:
        return with_seed(
            tool_error(f"ComfyUI download failed: {type(e).__name__}: {e}"), seed
        )
    finally:
        if not timed_out:
            policy = comfyui_client.resolve_unload_policy(active_cfg)
            job_pixels = (w * h) or planned_pixels
            if peer_state["unloaded"] or comfyui_client.should_unload_for_job(
                policy, asset_type, job_pixels, heavy_min_pixels
            ):
                comfyui_client.free_memory()
            if handoff is not None and peer_state["unloaded"] and peer_state["slot_saved"]:
                comfyui_client.peer_restore_vram(handoff)
