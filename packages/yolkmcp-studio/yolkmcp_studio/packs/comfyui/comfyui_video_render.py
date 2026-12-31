"""MCP tool dispatchers for local ComfyUI video rendering (LTX-2.5 & MiniMax H3)."""
from __future__ import annotations

from pathlib import Path

from yolkmcp_studio.core.asset_checker import check_prompt
from yolkmcp_studio.core.asset_registry import resolve_registry_size
from yolkmcp_studio.core.comfyui_engine import (
    check_render_limits,
    execute_comfy_workflow,
    load_workflow,
    resolve_seed,
    upload_references,
    workflow_fingerprint,
)
from yolkmcp_studio.core.edit_comfyui_workflow import (
    MINIMAX_MAX_IMAGES,
    MINIMAX_MAX_VIDEOS,
    align_minimax_frames,
    edit_ltx25_a2v_workflow,
    edit_ltx25_keyframes_workflow,
    edit_minimax_a2v_workflow,
    edit_minimax_keyframes_workflow,
    prepare_keyframe_schedule,
    resolve_ltx_guide_strengths,
)
from yolkmcp.core.errors import tool_error
from yolkmcp.core.io_manager import normalize_reference_paths, resolve_project_root, split_paths
from yolkmcp.core.source_utils import classify_media_extension
from yolkmcp_studio.core.sheet_io import build_path
from yolkmcp.core.mcp_instance import mcp

ASSET_TYPE = "vid"


def _validate_video_preflight(
    prompt: str, name: str, project_root: str, view: str, width: int, height: int, duration: int, frame_rate: int
) -> tuple[tuple[Path, str, str, int, int] | None, str | None]:
    """Validate project root, prompt, dimensions, cadence, and destination path."""
    try:
        project_root_path = resolve_project_root(project_root)
    except ValueError as e:
        return None, tool_error(str(e))
    if not prompt or not prompt.strip():
        return None, tool_error("prompt is required.")
    err = check_prompt(prompt)
    if err:
        return None, tool_error(err)
    width, height = resolve_registry_size(ASSET_TYPE, view, width, height)
    if width < 32 or height < 32:
        return None, tool_error(f"width and height must be >= 32 (received {width}x{height})")
    if duration <= 0 or frame_rate <= 0:
        return None, tool_error(
            f"duration and frame_rate must be positive integers "
            f"(received duration={duration}, frame_rate={frame_rate})"
        )
    limit_err = check_render_limits(
        None, "video", {"params": {"width": width, "height": height, "duration": duration}}
    )
    if limit_err:
        return None, tool_error(limit_err)
    try:
        destination_path = build_path(name, view, ASSET_TYPE, project_root_path)
    except ValueError as e:
        return None, tool_error(str(e))
    return (project_root_path, destination_path, prompt.strip(), width, height), None


def _video_metadata(
    prompt: str, workflow_file: str, references: list[str], project_root: Path, params: dict
) -> dict:
    """Build structured provenance metadata for local video .seed sidecars."""
    return {
        "prompt": prompt,
        "workflow": workflow_fingerprint(workflow_file, project_root=project_root),
        "references": normalize_reference_paths(references, project_root),
        "params": params,
    }


@mcp.tool()
def render_video_comfyui_ltx25_a2v(
    prompt: str,
    name: str,
    project_root: str,
    references: list[str] | str = "",
    width: int = 0,
    height: int = 0,
    duration: int = 5,
    frame_rate: int = 24,
    seed: int = -1,
    view: str = "",
    two_pass: bool = True,
) -> str:
    """Render T2V or 1-frame I2V via ComfyUI LTX-2.5 -> wip/vid_{name}_{view}.mp4.

    Parallel route (a2v_ltx_2.5.json): 0 refs=T2V, 1 ref=I2V; for First+Last/keyframes use render_video_comfyui_ltx25_keyframes.

    Args:
        prompt: Motion/scene description.
        name: Asset name.
        project_root: Project root path. REQUIRED.
        references: Optional 1 start image (empty=T2V).
        width: Width px (0=registry).
        height: Height px (0=registry).
        duration: Seconds.
        frame_rate: FPS.
        seed: Seed (-1=random).
        view: View suffix.
        two_pass: True=2-pass x2; False=half-res draft.
    """
    pre, err = _validate_video_preflight(prompt, name, project_root, view, width, height, duration, frame_rate)
    if err or pre is None:
        return err or tool_error("Validation failed.")
    project_root_path, destination_path, prompt, width, height = pre

    ref_list = split_paths(references)
    if len(ref_list) > 1:
        return tool_error(
            f"render_video_comfyui_ltx25_a2v accepts 0 or 1 reference (received {len(ref_list)}). "
            "Use render_video_comfyui_ltx25_keyframes for First+Last or multi-keyframe shots."
        )
    uploaded_image = ""
    if ref_list:
        uploaded_refs, err = upload_references(ref_list[:1], project_root_path)
        if err:
            return err
        uploaded_image = uploaded_refs[0]

    try:
        workflow = load_workflow("a2v_ltx_2.5.json", project_root=project_root_path)
    except Exception as e:  # noqa: BLE001
        return tool_error(f"Failed to load workflow template a2v_ltx_2.5.json: {e}")

    actual_seed = resolve_seed(seed)
    edit_ltx25_a2v_workflow(
        workflow, prompt=prompt, width=width, height=height, duration=duration, frame_rate=frame_rate,
        seed=actual_seed, two_pass=two_pass, uploaded_image=uploaded_image,
        filename_prefix=Path(destination_path).stem,
    )
    meta = _video_metadata(prompt, "a2v_ltx_2.5.json", ref_list[:1], project_root_path, {
        "width": width, "height": height, "duration": duration, "frame_rate": frame_rate,
        "view": view, "two_pass": two_pass,
    })
    return execute_comfy_workflow(
        workflow, destination_path, actual_seed, asset_type="video",
        tool="render_video_comfyui_ltx25_a2v", metadata=meta,
    )


@mcp.tool()
def render_video_comfyui_ltx25_keyframes(
    prompt: str,
    name: str,
    references: list[str] | str,
    project_root: str,
    frame_positions: list[int] | None = None,
    strengths: list[float] | None = None,
    loop: bool = False,
    width: int = 0,
    height: int = 0,
    duration: int = 5,
    frame_rate: int = 24,
    seed: int = -1,
    view: str = "",
    two_pass: bool = True,
) -> str:
    """Render timeline-series keyframes via ComfyUI LTX-2.5 -> wip/vid_{name}_{view}.mp4.

    Series route (keyframes_ltx_2.5.json): First+Last/2..8 keyframes (loop=False) or 360° loop (loop=True);
    auto strengths 1.0, mid 0.65, end 0.85 (loop) / 1.0. For T2V/1-ref use render_video_comfyui_ltx25_a2v.

    Args:
        prompt: Motion/scene description.
        name: Asset name.
        references: 2..8 keyframes (max 7 if loop=True).
        project_root: Project root path. REQUIRED.
        frame_positions: Strictly increasing 0-based indices (auto if None).
        strengths: 0..1 per-station weights (auto if None).
        loop: Close onto references[0].
        width: Width px (0=registry).
        height: Height px (0=registry).
        duration: Seconds.
        frame_rate: FPS.
        seed: Seed (-1=random).
        view: View suffix.
        two_pass: True=2-pass x2; False=half-res draft.
    """
    pre, err = _validate_video_preflight(prompt, name, project_root, view, width, height, duration, frame_rate)
    if err or pre is None:
        return err or tool_error("Validation failed.")
    project_root_path, destination_path, prompt, width, height = pre

    ref_list = split_paths(references)
    refs, positions, closed_by_caller, sched_err = prepare_keyframe_schedule(
        ref_list, frame_positions, loop, duration * frame_rate + 1
    )
    if sched_err:
        return tool_error(sched_err)
    station_strengths, str_err = resolve_ltx_guide_strengths(ref_list, len(refs), strengths, loop)
    if str_err:
        return tool_error(str_err)

    upload_list = list(ref_list[:-1]) if closed_by_caller else list(ref_list)
    uploaded_refs, err = upload_references(upload_list, project_root_path)
    if err:
        return err
    if loop:
        uploaded_refs.append(uploaded_refs[0])

    try:
        workflow = load_workflow("keyframes_ltx_2.5.json", project_root=project_root_path)
    except Exception as e:  # noqa: BLE001
        return tool_error(f"Failed to load workflow template keyframes_ltx_2.5.json: {e}")

    actual_seed = resolve_seed(seed)
    edit_ltx25_keyframes_workflow(
        workflow, prompt=prompt, width=width, height=height, duration=duration, frame_rate=frame_rate,
        seed=actual_seed, two_pass=two_pass, uploaded_refs=uploaded_refs, positions=positions,
        strengths=station_strengths, filename_prefix=Path(destination_path).stem,
    )
    meta = _video_metadata(prompt, "keyframes_ltx_2.5.json", ref_list, project_root_path, {
        "width": width, "height": height, "duration": duration, "frame_rate": frame_rate,
        "loop": loop, "frame_positions": positions, "strengths": station_strengths,
        "view": view, "two_pass": two_pass,
    })
    return execute_comfy_workflow(
        workflow, destination_path, actual_seed, asset_type="video",
        tool="render_video_comfyui_ltx25_keyframes", metadata=meta,
    )


@mcp.tool()
def render_video_comfyui_minimax_a2v(
    prompt: str,
    name: str,
    project_root: str,
    references: list[str] | str = "",
    width: int = 0,
    height: int = 0,
    duration: int = 5,
    frame_rate: int = 24,
    seed: int = -1,
    view: str = "",
    two_pass: bool = True,
) -> str:
    """Render T2V or R2V via MiniMax H3 -> wip/vid_{name}_{view}.mp4.

    Parallel route (a2v_minimax_h3.json): 0=T2V; <Picture 1..N> (max 9), <Video 1..3> (max 3),
    1-based per type, 17k+5f. Keyframes: render_video_comfyui_minimax_keyframes.

    Args:
        prompt: Brief (<Picture 1..N>/<Video 1..3>).
        name: Asset name.
        project_root: Project root path. REQUIRED.
        references: 0..9 images / 0..3 videos.
        width: Width px (0=registry).
        height: Height px (0=registry).
        duration: Seconds.
        frame_rate: FPS.
        seed: Seed (-1=random).
        view: View suffix.
        two_pass: True=2-pass; False=Pass1+upscaler.
    """
    pre, err = _validate_video_preflight(prompt, name, project_root, view, width, height, duration, frame_rate)
    if err or pre is None:
        return err or tool_error("Validation failed.")
    project_root_path, destination_path, prompt, width, height = pre

    ref_list = split_paths(references)
    vid_count = sum(1 for r in ref_list if classify_media_extension(r) == "video")
    img_count = len(ref_list) - vid_count
    if img_count > MINIMAX_MAX_IMAGES:
        return tool_error(
            f"render_video_comfyui_minimax_a2v accepts at most {MINIMAX_MAX_IMAGES} image references "
            f"(received {img_count})."
        )
    if vid_count > MINIMAX_MAX_VIDEOS:
        return tool_error(
            f"render_video_comfyui_minimax_a2v accepts at most {MINIMAX_MAX_VIDEOS} video references "
            f"(received {vid_count})."
        )
    uploaded_refs: list[str] = []
    if ref_list:
        uploaded_refs, err = upload_references(ref_list, project_root_path, allow_video=True)
        if err:
            return err

    try:
        workflow = load_workflow("a2v_minimax_h3.json", project_root=project_root_path)
    except Exception as e:  # noqa: BLE001
        return tool_error(f"Failed to load workflow template a2v_minimax_h3.json: {e}")

    actual_seed = resolve_seed(seed)
    frame_count = align_minimax_frames(duration * frame_rate)
    edit_minimax_a2v_workflow(
        workflow, prompt=prompt, width=width, height=height, frame_rate=frame_rate,
        frame_count=frame_count, seed=actual_seed, two_pass=two_pass, uploaded_refs=uploaded_refs,
        filename_prefix=Path(destination_path).stem,
    )
    meta = _video_metadata(prompt, "a2v_minimax_h3.json", ref_list, project_root_path, {
        "width": width, "height": height, "duration": duration, "frame_rate": frame_rate,
        "frame_count": frame_count, "view": view, "two_pass": two_pass,
    })
    return execute_comfy_workflow(
        workflow, destination_path, actual_seed, asset_type="video",
        tool="render_video_comfyui_minimax_a2v", metadata=meta,
    )


@mcp.tool()
def render_video_comfyui_minimax_keyframes(
    prompt: str,
    name: str,
    references: list[str] | str,
    project_root: str,
    frame_positions: list[int] | None = None,
    loop: bool = False,
    width: int = 0,
    height: int = 0,
    duration: int = 5,
    frame_rate: int = 24,
    seed: int = -1,
    view: str = "",
    two_pass: bool = True,
) -> str:
    """Render timeline-series keyframes via ComfyUI MiniMax H3 -> wip/vid_{name}_{view}.mp4.

    Series route (keyframes_minimax_h3.json): 2 refs=First+Last, 3..8/loop add guides (17k+5f).
    For parallel R2V use render_video_comfyui_minimax_a2v.

    Args:
        prompt: Motion/transition brief.
        name: Asset name.
        references: 2..8 keyframes (max 7 if loop=True).
        project_root: Project root path. REQUIRED.
        frame_positions: Strictly increasing 0-based indices (auto if None).
        loop: Close onto references[0].
        width: Width px (0=registry).
        height: Height px (0=registry).
        duration: Seconds (snapped to 17k+5f).
        frame_rate: FPS (24 native).
        seed: Seed (-1=random).
        view: View suffix.
        two_pass: True=2-pass; False=Pass1+3D upscaler HD.
    """
    pre, err = _validate_video_preflight(prompt, name, project_root, view, width, height, duration, frame_rate)
    if err or pre is None:
        return err or tool_error("Validation failed.")
    project_root_path, destination_path, prompt, width, height = pre

    ref_list = split_paths(references)
    frame_count = align_minimax_frames(duration * frame_rate)
    _refs, positions, closed_by_caller, sched_err = prepare_keyframe_schedule(
        ref_list, frame_positions, loop, frame_count
    )
    if sched_err:
        return tool_error(sched_err)

    upload_list = list(ref_list[:-1]) if closed_by_caller else list(ref_list)
    uploaded_refs, err = upload_references(upload_list, project_root_path)
    if err:
        return err
    if loop:
        uploaded_refs.append(uploaded_refs[0])

    try:
        workflow = load_workflow("keyframes_minimax_h3.json", project_root=project_root_path)
    except Exception as e:  # noqa: BLE001
        return tool_error(f"Failed to load workflow template keyframes_minimax_h3.json: {e}")

    actual_seed = resolve_seed(seed)
    edit_minimax_keyframes_workflow(
        workflow, prompt=prompt, width=width, height=height, frame_rate=frame_rate,
        frame_count=frame_count, seed=actual_seed, two_pass=two_pass, uploaded_refs=uploaded_refs,
        positions=positions, filename_prefix=Path(destination_path).stem,
    )
    meta = _video_metadata(prompt, "keyframes_minimax_h3.json", ref_list, project_root_path, {
        "width": width, "height": height, "duration": duration, "frame_rate": frame_rate,
        "frame_count": frame_count, "view": view, "two_pass": two_pass,
        "loop": loop, "frame_positions": positions,
    })
    return execute_comfy_workflow(
        workflow, destination_path, actual_seed, asset_type="video",
        tool="render_video_comfyui_minimax_keyframes", metadata=meta,
    )
