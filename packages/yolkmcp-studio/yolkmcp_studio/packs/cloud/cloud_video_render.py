"""MCP tool wrappers for multi-provider cloud video rendering (MiniMax H3 & Seedance 2.5)."""
from __future__ import annotations

from yolkmcp_studio.core.asset_checker import check_prompt
from yolkmcp_studio.core.cloud_engine import (
    execute_cloud_video_job,
    get_cloud_client,
    validate_multimodal_refs,
)
from yolkmcp_studio.core.cloud_client import (
    MINIMAX_MAX_AUDIOS,
    MINIMAX_MAX_IMAGES,
    MINIMAX_MAX_TOTAL,
    MINIMAX_MAX_VIDEOS,
    SEEDANCE_DURATION_MAX,
    SEEDANCE_DURATION_MIN,
    SEEDANCE_MAX_AUDIOS,
    SEEDANCE_MAX_IMAGES,
    SEEDANCE_MAX_TOTAL,
    SEEDANCE_MAX_VIDEOS,
    SEEDANCE_REF_MAX_PX,
    SEEDANCE_REF_MIN_PX,
    SEEDANCE_TASKS,
)
from yolkmcp.core.errors import tool_error
from yolkmcp.core.io_manager import normalize_reference_paths, resolve_project_root, split_paths
from yolkmcp.core.mcp_instance import mcp


@mcp.tool()
def render_video_cloud_minimax(
    prompt: str,
    name: str,
    project_root: str,
    references: list[str] | str = "",
    resolution: str = "768P",
    duration: int = 5,
    view: str = "",
    provider: str = "atlascloud",
    prediction_id: str = "",
    force: bool = False,
) -> str:
    """Render video via Cloud MiniMax H3 -> wip/vid_{name}_{view}.mp4.

    0 refs=T2V; 1..2 img=I2V/[first,last]; vid/aud or 3..9 img=R2V. Guarded by .prediction.

    Args:
        prompt: Motion/scene brief.
        name: Asset name.
        project_root: Project root path. REQUIRED.
        references: 0..12 paths/URLs/data URIs (max 9 img, 3 vid, 3 aud).
        resolution: '480P', '768P', '2K' (+ AtlasCloud '*-esr').
        duration: Seconds (4..15; Higgsfield 2K: 5..15).
        view: View suffix.
        provider: 'atlascloud' or 'higgsfield'.
        prediction_id: Resume job without re-billing.
        force: Bypass .prediction/overwrite guard.
    """
    try:
        project_root_path = resolve_project_root(project_root)
        client = get_cloud_client(provider)
    except ValueError as e:
        return tool_error(str(e))
    provider_key = client.ENGINE_NAME

    prediction_id = (prediction_id or "").strip()
    if not prediction_id:
        if not prompt or not prompt.strip():
            return tool_error("prompt is required.")
        err = check_prompt(prompt)
        if err:
            return tool_error(err)
        prompt = prompt.strip()

    ref_list = split_paths(references)
    items, ref_err = validate_multimodal_refs(
        ref_list, project_root_path, check_image_size=False,
        max_images=MINIMAX_MAX_IMAGES, max_videos=MINIMAX_MAX_VIDEOS,
        max_audios=MINIMAX_MAX_AUDIOS, max_total=MINIMAX_MAX_TOTAL, require_visual=True,
    )
    if ref_err:
        return tool_error(ref_err)

    try:
        model, payload = client.build_minimax_request(
            prompt=prompt, items=items, resolution=resolution,
            duration=duration, project_root=project_root_path,
        )
    except ValueError as e:
        return tool_error(str(e))

    settings = (
        f"provider={provider_key}, model={model}, resolution={resolution}, "
        f"duration={duration}s, references={len(ref_list)}"
    )
    extra_meta = {
        "prompt": prompt, "model": model,
        "references": normalize_reference_paths(ref_list, project_root_path),
        "params": {"provider": provider_key, "resolution": resolution, "duration": duration, "view": view},
    }
    return execute_cloud_video_job(
        payload=payload, name=name, view=view, project_root=project_root_path,
        prediction_id=prediction_id, force=force, settings_summary=settings,
        tool="render_video_cloud_minimax", extra_meta=extra_meta, provider=provider_key,
    )


@mcp.tool()
def render_video_cloud_seedance_r2v(
    prompt: str,
    name: str,
    references: list[str] | str,
    project_root: str,
    resolution: str = "720p",
    duration: int = 8,
    ratio: str = "",
    task: str = "auto",
    view: str = "",
    generate_audio: bool = True,
    return_last_frame: bool = True,
    provider: str = "atlascloud",
    draft: bool = False,
    draft_id: str = "",
    prediction_id: str = "",
    force: bool = False,
) -> str:
    """Render reference/edit/extend/draft video via Cloud Seedance 2.5 -> wip/vid_{name}_{view}.mp4.

    Cite @Image1/@Video1/@Audio1 (img 300..6000 px). Guarded by .prediction.

    Args:
        prompt: Brief citing @Image/@Video/@Audio (optional with draft_id/prediction_id).
        name: Asset name.
        references: 1..50 paths/URLs/data URIs (max 30 img, 10 vid, 10 aud; empty with draft_id).
        project_root: Project root path. REQUIRED.
        resolution: '480p', '720p', '1080p' (finalize: '1080p', AtlasCloud '4k').
        duration: Seconds (4..30; 0=edit inheriting duration/ratio).
        ratio: Aspect ratio (ignored in edit/extend).
        task: 'auto' (0->edit, vid+4..30s->extend, else reference), 'reference', 'edit', 'extend'.
        view: View suffix.
        generate_audio: Request audio track.
        return_last_frame: Save wip/img_{name}_lastframe[_{view}].png.
        provider: 'atlascloud' or 'higgsfield'.
        draft: 480p draft returning 7d draft_id.
        draft_id: Finalize 480p draft at '1080p' (AtlasCloud '4k').
        prediction_id: Resume job without re-billing.
        force: Bypass .prediction/overwrite guard.
    """
    try:
        project_root_path = resolve_project_root(project_root)
        client = get_cloud_client(provider)
    except ValueError as e:
        return tool_error(str(e))
    provider_key = client.ENGINE_NAME

    draft_id = (draft_id or "").strip()
    prediction_id = (prediction_id or "").strip()
    if draft and draft_id:
        return tool_error("pass either draft=True (create 480p draft) or draft_id='...' (finalize draft), not both.")

    if draft_id:
        target_res = (resolution or "1080p").strip()
        try:
            model, payload = client.build_seedance_request(
                prompt="", items=[], resolution=target_res, duration=0, ratio="",
                resolved_task="finalize", generate_audio=generate_audio,
                return_last_frame=return_last_frame, draft=False, draft_id=draft_id,
                project_root=project_root_path,
            )
        except ValueError as e:
            return tool_error(str(e))
        settings = f"provider={provider_key}, model={model}, task=finalize, draft_id={draft_id}, resolution={target_res}"
        extra_meta: dict[str, object] = {
            "model": model,
            "params": {
                "provider": provider_key, "task": "finalize", "draft_id": draft_id,
                "resolution": target_res, "return_last_frame": return_last_frame, "view": view,
            },
        }
    else:
        if not prediction_id:
            if not prompt or not prompt.strip():
                return tool_error("prompt is required.")
            err = check_prompt(prompt)
            if err:
                return tool_error(err)
            prompt = prompt.strip()

        task_mode = (task or "auto").strip().lower()
        if task_mode not in SEEDANCE_TASKS:
            return tool_error(f"unknown task '{task}'. Valid: {', '.join(SEEDANCE_TASKS)}")

        is_dur_zero = isinstance(duration, int) and not isinstance(duration, bool) and duration == 0
        if not isinstance(duration, int) or isinstance(duration, bool) or (
            not is_dur_zero and not (SEEDANCE_DURATION_MIN <= duration <= SEEDANCE_DURATION_MAX)
        ):
            return tool_error(
                f"duration must be an integer {SEEDANCE_DURATION_MIN}-{SEEDANCE_DURATION_MAX} "
                f"(or 0 for video-edit), got {duration}."
            )

        refs = split_paths(references)
        if not refs:
            return tool_error("references is empty; this route needs at least one reference.")

        items, ref_err = validate_multimodal_refs(
            refs, project_root_path, check_image_size=True,
            max_images=SEEDANCE_MAX_IMAGES, max_videos=SEEDANCE_MAX_VIDEOS,
            max_audios=SEEDANCE_MAX_AUDIOS, max_total=SEEDANCE_MAX_TOTAL,
            min_px=SEEDANCE_REF_MIN_PX, max_px=SEEDANCE_REF_MAX_PX,
        )
        if ref_err:
            return tool_error(ref_err)

        has_video = any(k == "video" for k, _, _ in items)
        resolved_task = (
            ("edit" if is_dur_zero else ("extend" if has_video else "reference"))
            if task_mode == "auto" else task_mode
        )
        if resolved_task in ("edit", "extend") and not has_video:
            return tool_error(f"task='{resolved_task}' requires at least one video reference (.mp4/.mov/.m4v/.webm).")
        if resolved_task in ("extend", "reference") and is_dur_zero:
            return tool_error(
                f"duration=0 is only valid for video-edit; pass duration "
                f"{SEEDANCE_DURATION_MIN}-{SEEDANCE_DURATION_MAX} for task='{resolved_task}'."
            )

        try:
            model, payload = client.build_seedance_request(
                prompt=prompt, items=items, resolution=resolution, duration=duration,
                ratio=ratio, resolved_task=resolved_task, generate_audio=generate_audio,
                return_last_frame=return_last_frame, draft=draft, draft_id="",
                project_root=project_root_path,
            )
        except ValueError as e:
            return tool_error(str(e))

        effective_res = "480p" if draft else resolution
        effective_dur = 0 if resolved_task == "edit" else duration
        dur_label = "source (video-edit)" if resolved_task == "edit" else f"{duration}s"
        ratio_label = "source" if resolved_task in ("edit", "extend") else (ratio or "adaptive")
        draft_suffix = ", draft=True" if draft else ""
        settings = (
            f"provider={provider_key}, model={model}, task={resolved_task}, "
            f"resolution={effective_res}, duration={dur_label}, ratio={ratio_label}, "
            f"references={len(refs)}, generate_audio={generate_audio}{draft_suffix}"
        )
        params: dict[str, object] = {
            "provider": provider_key, "task": resolved_task, "resolution": effective_res,
            "duration": effective_dur, "ratio": ratio_label, "generate_audio": generate_audio,
            "return_last_frame": return_last_frame, "view": view,
        }
        if draft:
            params["draft"] = True
        extra_meta = {
            "prompt": prompt, "model": model,
            "references": normalize_reference_paths(refs, project_root_path), "params": params,
        }

    return execute_cloud_video_job(
        payload=payload, name=name, view=view, project_root=project_root_path,
        prediction_id=prediction_id, force=force, settings_summary=settings,
        collect_last_frame=return_last_frame, tool="render_video_cloud_seedance_r2v",
        extra_meta=extra_meta, provider=provider_key, is_draft=draft,
    )
