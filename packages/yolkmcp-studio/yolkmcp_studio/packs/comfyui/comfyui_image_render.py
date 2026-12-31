from __future__ import annotations

from pathlib import Path

from yolkmcp_studio.core import comfyui_client
from yolkmcp_studio.core.asset_checker import check_prompt
from yolkmcp_studio.core.sheet_io import build_path
from yolkmcp_studio.core.asset_registry import resolve_registry_size
from yolkmcp_studio.core.comfyui_engine import (
    check_render_limits,
    execute_comfy_workflow,
    load_workflow,
    resolve_reference,
    resolve_seed,
    upload_references,
    workflow_fingerprint,
)
from yolkmcp_studio.core.edit_comfyui_workflow import edit_flux3_workflow, edit_krea2_workflow
from yolkmcp.core.errors import tool_error
from yolkmcp.core.io_manager import (
    normalize_reference_paths,
    resolve_project_root,
    split_paths,
)
from yolkmcp.core.mcp_instance import mcp


@mcp.tool()
def render_image_comfyui_flux3(
    prompt: str,
    name: str,
    project_root: str,
    references: list[str] | str = "",
    view: str = "",
    asset_type: str = "img",
    width: int = 0,
    height: int = 0,
    seed: int = -1,
    steps: int = 16,
    cfg: float = 1.0,
    use_distilled: bool = True,
) -> str:
    """Render T2I or 0..N-ref R2I via ComfyUI FLUX 3 Klein -> wip/{asset_type}_{name}_{view}.png.

    Args:
        prompt: Image prompt. REQUIRED.
        name: Asset name.
        project_root: Project root path. REQUIRED.
        references: 0..N ref paths (empty=T2I).
        view: View suffix.
        asset_type: 'img', 'char', 'loc', 'prop', or 'sb'.
        width: Width px (0=registry).
        height: Height px (0=registry).
        seed: Seed (-1=random).
        steps: Sampling steps.
        cfg: Guidance scale.
        use_distilled: True=GGUF Q4_K_M; False=Base nvfp4.
    """
    try:
        project_root_path = resolve_project_root(project_root)
        destination_path = build_path(name, view, asset_type, project_root_path)
    except Exception as e:
        return tool_error(f"Path resolution failed: {e}")

    if not prompt or not prompt.strip():
        return tool_error("prompt is required.")
    reason = check_prompt(prompt)
    if reason:
        return tool_error(reason)
    prompt = prompt.strip()

    try:
        width, height = resolve_registry_size(asset_type, view, width, height)
    except KeyError as e:
        return tool_error(str(e.args[0] if e.args else e))
    limit_err = check_render_limits(None, "image", {"params": {"width": width, "height": height}})
    if limit_err:
        return tool_error(limit_err)

    if not comfyui_client.is_healthy():
        return tool_error("ComfyUI is not reachable. Check if it is running.")

    ref_list = split_paths(references)
    uploaded_refs: list[str] = []
    if ref_list:
        uploaded_refs, err = upload_references(ref_list, project_root_path, resolver=resolve_reference)
        if err:
            return err

    actual_seed = resolve_seed(seed)
    workflow = edit_flux3_workflow(
        load_workflow("a2i_flux3.json", project_root=project_root_path),
        prompt=prompt,
        width=width,
        height=height,
        seed=actual_seed,
        steps=steps,
        cfg=cfg,
        use_distilled=use_distilled,
        uploaded_refs=uploaded_refs,
        filename_prefix=Path(destination_path).stem,
    )
    metadata = {
        "prompt": prompt,
        "workflow": workflow_fingerprint("a2i_flux3.json", project_root=project_root_path),
        "references": normalize_reference_paths(ref_list, project_root_path),
        "params": {
            "width": width,
            "height": height,
            "steps": steps,
            "cfg": cfg,
            "use_distilled": use_distilled,
            "asset_type": asset_type,
            "view": view,
        },
    }
    return execute_comfy_workflow(
        workflow, destination_path, actual_seed, tool="render_image_comfyui_flux3", metadata=metadata
    )


@mcp.tool()
def render_image_comfyui_krea2(
    prompt: str,
    name: str,
    project_root: str,
    references: list[str] | str = "",
    view: str = "",
    asset_type: str = "img",
    width: int = 0,
    height: int = 0,
    seed: int = -1,
    steps: int = 8,
    cfg: float = 1.0,
    rebalance: bool = False,
) -> str:
    """Render T2I or 1-ref R2I via ComfyUI Krea2 Turbo -> wip/{asset_type}_{name}_{view}.png.

    Args:
        prompt: Image prompt. REQUIRED.
        name: Asset name.
        project_root: Project root path. REQUIRED.
        references: Optional single ref path (empty=T2I).
        view: View suffix.
        asset_type: 'img', 'char', 'loc', 'prop', or 'sb'.
        width: Width px (0=registry).
        height: Height px (0=registry).
        seed: Seed (-1=random).
        steps: Sampling steps.
        cfg: Guidance scale.
        rebalance: Enable positive conditioning rebalance.
    """
    try:
        project_root_path = resolve_project_root(project_root)
        destination_path = build_path(name, view, asset_type, project_root_path)
    except ValueError as e:
        return tool_error(str(e))

    if not prompt or not prompt.strip():
        return tool_error("prompt is required.")
    reason = check_prompt(prompt)
    if reason:
        return tool_error(reason)
    prompt = prompt.strip()

    try:
        width, height = resolve_registry_size(asset_type, view, width, height)
    except KeyError as e:
        return tool_error(str(e.args[0] if e.args else e))
    limit_err = check_render_limits(None, "image", {"params": {"width": width, "height": height}})
    if limit_err:
        return tool_error(limit_err)

    ref_list = split_paths(references)
    if len(ref_list) > 1:
        return tool_error(
            f"render_image_comfyui_krea2 accepts 0 or 1 reference (received {len(ref_list)}). "
            "Use render_image_comfyui_flux3 or canvas_compose for multi-reference renders."
        )
    uploaded_ref = ""
    if ref_list:
        uploaded_refs, err = upload_references(ref_list, project_root_path, resolver=resolve_reference)
        if err:
            return err
        uploaded_ref = uploaded_refs[0]

    actual_seed = resolve_seed(seed)
    workflow = edit_krea2_workflow(
        load_workflow("a2i_krea2.json", project_root=project_root_path),
        prompt=prompt,
        width=width,
        height=height,
        seed=actual_seed,
        steps=steps,
        cfg=cfg,
        rebalance=rebalance,
        uploaded_ref=uploaded_ref,
        filename_prefix=Path(destination_path).stem,
    )
    metadata = {
        "prompt": prompt,
        "workflow": workflow_fingerprint("a2i_krea2.json", project_root=project_root_path),
        "references": normalize_reference_paths(ref_list, project_root_path),
        "params": {
            "width": width,
            "height": height,
            "steps": steps,
            "cfg": cfg,
            "rebalance": rebalance,
            "asset_type": asset_type,
            "view": view,
        },
    }
    return execute_comfy_workflow(
        workflow, destination_path, actual_seed, tool="render_image_comfyui_krea2", metadata=metadata
    )
