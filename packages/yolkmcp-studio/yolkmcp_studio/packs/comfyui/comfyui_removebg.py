"""Cut a subject out of its background locally via ComfyUI -> wip/stk_{name}[_{view}].png.

Wraps workflows/remBG_simple.json: node 2 (`RemBGSession+`) owns model and compute provider
as JSON SSoT, and node 6 (`InvertMask`) preserves correct alpha polarity through `SaveImageWithAlpha`.
"""
from pathlib import Path

from yolkmcp_studio.core import comfyui_engine
from yolkmcp.core.errors import tool_error
from yolkmcp_studio.core.sheet_io import build_path
from yolkmcp.core.io_manager import (
    copy_seed_sidecar,
    normalize_reference_paths,
    resolve_path,
    resolve_project_root,
)
from yolkmcp.core.mcp_instance import mcp

WORKFLOWS_DIR: Path | None = None

ASSET_TYPE = "stk"
TEMPLATE_NAME = "remBG_simple.json"

NODE_LOAD_IMAGE = "1"
NODE_SESSION = "2"
NODE_REMOVE = "4"
NODE_SAVE = "5"
NODE_INVERT = "6"

REQUIRED_NODES = {
    NODE_LOAD_IMAGE: "LoadImage",
    NODE_SESSION: "RemBGSession+",
    NODE_REMOVE: "ImageRemoveBackground+",
    NODE_SAVE: "SaveImageWithAlpha",
    NODE_INVERT: "InvertMask",
}


def _load_workflow(project_root: Path | None = None) -> dict:
    """Read the remBG template and verify the node map via comfyui_engine."""
    return comfyui_engine.load_workflow(
        TEMPLATE_NAME,
        workflows_dir=WORKFLOWS_DIR,
        required_nodes=REQUIRED_NODES,
        project_root=project_root,
    )


@mcp.tool()
def render_image_comfyui_removebg(
    source_path: str,
    name: str,
    project_root: str,
    view: str = "",
) -> str:
    """Remove image background locally via ComfyUI -> wip/stk_{name}_{view}.png (transparent RGBA).

    Preserves workflows/remBG_simple.json session settings (model/providers as JSON SSoT)
    and propagates .seed provenance to the output without mutating the source sidecar.

    Args:
        source_path: Input image path inside project_root.
        name: Asset name -> wip/stk_{name}[_{view}].png.
        project_root: Project root path. REQUIRED.
        view: Optional view identifier appended to filename.
    """
    try:
        project_root_path = resolve_project_root(project_root)
    except ValueError as e:
        return tool_error(str(e))

    try:
        workflow = _load_workflow(project_root=project_root_path)
    except ValueError as e:
        return tool_error(str(e))

    uploaded_refs, err = comfyui_engine.upload_references([source_path], project_root_path)
    if err:
        return err
    uploaded = uploaded_refs[0]

    try:
        destination_path = build_path(name, view, ASSET_TYPE, project_root_path)
    except Exception as e:
        return tool_error(str(e))

    workflow[NODE_LOAD_IMAGE]["inputs"]["image"] = uploaded
    workflow[NODE_SAVE]["inputs"]["filename_prefix"] = Path(destination_path).stem

    session_inputs = workflow.get(NODE_SESSION, {}).get("inputs", {})
    model_name = session_inputs.get("model", "")
    provider_name = session_inputs.get("providers", "")
    metadata = {
        "workflow": comfyui_engine.workflow_fingerprint(
            TEMPLATE_NAME, workflows_dir=WORKFLOWS_DIR, project_root=project_root_path
        ),
        "references": normalize_reference_paths([source_path], project_root_path),
        "params": {
            "model": model_name,
            "providers": provider_name,
            "view": view,
        },
    }

    result = comfyui_engine.execute_comfy_workflow(
        workflow,
        destination_path,
        seed=None,
        asset_type="image",
        tool="render_image_comfyui_removebg",
        metadata=metadata,
    )
    if result.startswith("Error:"):
        return result

    resolved_src = resolve_path(source_path, str(project_root_path), is_file=True)
    dest_file = Path(destination_path)
    w, h = 0, 0
    alpha_line = ""
    cleaned = None
    if dest_file.is_file():
        import numpy as np
        from PIL import Image
        from yolkmcp_studio.core.image_transform_ops import ALPHA_THRESHOLD, decontaminate_rgba_edges

        with Image.open(dest_file) as out_im:
            w, h = out_im.size
            if "A" in out_im.getbands():
                out_im.load()
                alpha_arr = np.array(out_im.getchannel("A"))
                fg_mask = alpha_arr > ALPHA_THRESHOLD
                cov_pct = round(float(fg_mask.mean()) * 100.0, 1)
                ys, xs = np.nonzero(fg_mask)
                if len(ys) > 0 and len(xs) > 0:
                    bbox = [
                        round(float(xs.min()) / w, 4),
                        round(float(ys.min()) / h, 4),
                        round(float(xs.max() + 1) / w, 4),
                        round(float(ys.max() + 1) / h, 4),
                    ]
                else:
                    bbox = []
                alpha_line = f"\nAlpha coverage: {cov_pct}% | Alpha bbox: {bbox}"
                candidate = decontaminate_rgba_edges(out_im)
                if candidate is not out_im:
                    cleaned = candidate
        if cleaned is not None:
            cleaned.save(dest_file, format="PNG")

    copy_seed_sidecar(
        resolved_src,
        destination_path,
        tool="render_image_comfyui_removebg",
        engine="comfyui",
        extra={"width": w, "height": h} if w > 0 and h > 0 else None,
        project_root=project_root_path,
    )

    return f"{result}\nModel: {model_name}\nProvider: {provider_name}{alpha_line}"
