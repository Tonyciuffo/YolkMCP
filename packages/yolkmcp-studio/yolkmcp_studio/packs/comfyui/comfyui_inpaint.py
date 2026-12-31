"""Canvas-native masked inpainting via ComfyUI FLUX 3 Klein -> wip/{asset_type}_{name}[_{view}].png."""
from __future__ import annotations

from pathlib import Path

from yolkmcp_studio.core import comfyui_client
from yolkmcp_studio.core.asset_checker import check_prompt
from yolkmcp_studio.core.comfyui_engine import (
    check_render_limits,
    execute_comfy_workflow,
    load_workflow,
    resolve_reference,
    resolve_seed,
    upload_references,
    workflow_fingerprint,
)
from yolkmcp_studio.core.edit_comfyui_workflow import edit_flux3_inpaint_workflow
from yolkmcp.core.errors import tool_error
from yolkmcp_studio.core.sheet_io import build_path
from yolkmcp_studio.core.image_compose_ops import crop_image_to_size, prepare_inpaint_inputs
from yolkmcp_studio.core.image_io import measure_image_stats
from yolkmcp.core.io_manager import (
    normalize_reference_paths,
    resolve_path,
    resolve_project_root,
    split_paths,
    write_seed_sidecar_json,
)
from yolkmcp.core.mcp_instance import mcp

TEMPLATE_NAME = "inpaint_flux3.json"


@mcp.tool()
def render_image_comfyui_inpaint(
    source_path: str,
    prompt: str,
    name: str,
    project_root: str,
    mask_box: str = "",
    mask_path: str = "",
    references: list[str] | str = "",
    feather_px: int = 16,
    denoise: float = 1.0,
    view: str = "",
    asset_type: str = "img",
    seed: int = -1,
    steps: int = 16,
    cfg: float = 1.0,
    use_distilled: bool = True,
) -> str:
    """Inpaint masked region at native resolution via FLUX 3 Klein -> wip/{asset_type}_{name}_{view}.png.

    Preserves unmasked pixels; for outpainting, expand canvas onto 'grey' via image_compose then inpaint the added margin.

    Args:
        source_path: Base image path. REQUIRED.
        prompt: Inpaint prompt. REQUIRED.
        name: Asset name.
        project_root: Project root path. REQUIRED.
        mask_box: 'l,t,r,b' in px or 0..1 (exclusive with mask_path).
        mask_path: Grayscale PNG mask, white=edit (exclusive with mask_box).
        references: Optional 0..N identity/material refs.
        feather_px: Edge feather px (0=hard).
        denoise: Strength 0.0..1.0.
        view: View suffix.
        asset_type: 'img', 'char', 'loc', 'prop', or 'sb'.
        seed: Seed (-1=random).
        steps: Sampling steps.
        cfg: Guidance scale.
        use_distilled: True=GGUF; False=Base nvfp4.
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

    if not (0.0 < denoise <= 1.0):
        return tool_error(f"denoise must be in (0.0, 1.0], got {denoise}")

    try:
        resolved_src = resolve_path(source_path, str(project_root_path), is_file=True)
        resolved_mask = (
            resolve_path(mask_path, str(project_root_path), is_file=True)
            if mask_path and mask_path.strip()
            else None
        )
    except Exception as e:
        return tool_error(f"Input path resolution failed: {e}")

    try:
        prep = prepare_inpaint_inputs(resolved_src, mask_box=mask_box, mask_path=resolved_mask, feather_px=feather_px)
    except Exception as e:
        return tool_error(str(e))
    orig_w, orig_h = prep["orig_size"]
    pad_w, pad_h = prep["padded_size"]
    limit_err = check_render_limits(None, "image", {"params": {"width": orig_w, "height": orig_h}})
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

    try:
        uploaded_base = comfyui_client.upload_image_bytes(
            prep["base_bytes"], filename=f"{resolved_src.stem}_base.png"
        )
        uploaded_mask = comfyui_client.upload_image_bytes(
            prep["mask_bytes"], filename=f"{resolved_src.stem}_mask.png"
        )
    except Exception as e:
        return tool_error(f"Base/mask upload failed: {e}")

    actual_seed = resolve_seed(seed)
    workflow = edit_flux3_inpaint_workflow(
        load_workflow(TEMPLATE_NAME, project_root=project_root_path),
        prompt=prompt,
        width=pad_w,
        height=pad_h,
        seed=actual_seed,
        steps=steps,
        cfg=cfg,
        denoise=denoise,
        use_distilled=use_distilled,
        uploaded_base=uploaded_base,
        uploaded_mask=uploaded_mask,
        uploaded_refs=uploaded_refs,
        filename_prefix=Path(destination_path).stem,
    )
    metadata = {
        "prompt": prompt,
        "workflow": workflow_fingerprint(TEMPLATE_NAME, project_root=project_root_path),
        "references": normalize_reference_paths([source_path, *ref_list], project_root_path),
        "params": {
            "width": orig_w,
            "height": orig_h,
            "steps": steps,
            "cfg": cfg,
            "denoise": denoise,
            "feather_px": feather_px,
            "mask_box": mask_box.strip(),
            "mask_path": mask_path.strip(),
            "mask_coverage_pct": prep["mask_coverage_pct"],
            "use_distilled": use_distilled,
            "asset_type": asset_type,
            "view": view,
        },
    }
    result = execute_comfy_workflow(
        workflow, destination_path, actual_seed, tool="render_image_comfyui_inpaint", metadata=metadata
    )
    if result.startswith("Error:"):
        return result

    if prep["padded"] and Path(destination_path).is_file():
        crop_image_to_size(Path(destination_path), orig_w, orig_h)
        stats = measure_image_stats(destination_path)
        crop_extra = {"width": orig_w, "height": orig_h}
        if stats is not None: crop_extra["qa"] = {"image": {"luma": stats["luma"], "std": stats["std"]}}
        write_seed_sidecar_json(destination_path, extra=crop_extra)
        result = result.replace(f"({pad_w}x{pad_h}", f"({orig_w}x{orig_h}")

    mask_label = f"box {prep['mask_box_px']}" if prep["mask_box_px"] is not None else f"file {mask_path.strip()}"
    return f"{result}\nMask: {prep['mask_coverage_pct']}% ({mask_label}), feather={feather_px}px, denoise={denoise}"
