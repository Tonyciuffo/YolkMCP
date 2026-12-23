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
from yolkmcp.core.source_utils import probe_video_info_ffprobe


# ==========================================
# 1. REFERENCE UTILITIES
# ==========================================
def resolve_reference(reference: str, project_root: str | Path) -> str:
    """Validate and upload a confined local reference image to ComfyUI. Returns ComfyUI filename."""
    path = resolve_path(reference, str(project_root), is_file=True)
    return comfyui_client.upload_image(path)


def upload_references(
    references: list[str] | tuple[str, ...] | str,
    project_root: str | Path,
    resolver: Any = None,
) -> tuple[list[str] | None, str | None]:
    """Health check ComfyUI and upload reference image(s).

    Returns:
        (uploaded_filenames_list, None) on success, or (None, error_message) on failure.
    """
    if not comfyui_client.is_healthy():
        return None, tool_error("ComfyUI is not reachable. Check if it is running.")
    from yolkmcp.core.io_manager import split_paths
    ref_list = split_paths(references) if isinstance(references, str) else list(references)
    resolve_fn = resolver or resolve_reference
    uploaded = []
    for ref in ref_list:
        try:
            uploaded.append(resolve_fn(ref, project_root))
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
) -> Path | None:
    """Write the seed and optional reproducibility metadata beside the media in the .seed JSON sidecar."""
    extra = _clean_repro_metadata(metadata)
    if seed is None and not extra:
        return None
    from yolkmcp.core.io_manager import write_seed_sidecar_json
    return write_seed_sidecar_json(
        destination_path, seed=seed, engine="comfyui", tool=tool, cost=0.0, extra=extra
    )


def _measure_media_dimensions(path: str | Path, asset_type: str) -> tuple[int, int]:
    """Return factual (width, height) pixels for an image or video on disk, else (0, 0)."""
    p = Path(path)
    if not p.is_file():
        return 0, 0
    try:
        if asset_type == "video":
            from yolkmcp_studio.core.video_utils import probe_video_dimensions
            return probe_video_dimensions(p)
        from PIL import Image
        with Image.open(p) as im:
            w, h = im.size
        return (int(w), int(h)) if w > 0 and h > 0 else (0, 0)
    except Exception:
        return 0, 0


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

    write_seed_sidecar(destination_path, seed, tool=tool, metadata=metadata)

    if not comfyui_client.is_healthy():
        return with_seed(
            tool_error("ComfyUI is not reachable. Check if it is running."), seed
        )

    active_cfg = get_config()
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

    try:
        prompt_id = comfyui_client.submit_workflow(workflow)
    except urllib.error.URLError as e:
        return with_seed(
            tool_error(f"ComfyUI submit failed: {type(e).__name__}: {e}"), seed
        )

    try:
        image_info = comfyui_client.poll_result(prompt_id, asset_type=asset_type)
        comfyui_client.download_image(image_info, destination_path)
        w, h = 0, 0
        dim_suffix = ""
        if asset_type == "image":
            from yolkmcp.core.io_manager import write_seed_sidecar_json
            w, h = _measure_media_dimensions(destination_path, asset_type)
            if w > 0 and h > 0:
                write_seed_sidecar_json(destination_path, extra={"width": w, "height": h})
                dim_suffix = f" ({w}x{h})"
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
        else:
            w, h = _measure_media_dimensions(destination_path, asset_type)
            dim_suffix = f" ({w}x{h})" if w > 0 and h > 0 else ""
        return with_seed(f"Render completed. Saved to: {destination_path}{dim_suffix}", seed)
    except (TimeoutError, RuntimeError) as e:
        return with_seed(tool_error(str(e)), seed)
    except urllib.error.URLError as e:
        return with_seed(
            tool_error(f"ComfyUI download failed: {type(e).__name__}: {e}"), seed
        )
    finally:
        policy = comfyui_client.resolve_unload_policy(active_cfg)
        if policy == "always" or (policy == "video" and asset_type == "video"):
            comfyui_client.free_memory()
