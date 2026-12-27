from __future__ import annotations

from PIL import Image

from yolkmcp.core.errors import tool_error
from yolkmcp_studio.core.image_transform_ops import transform_image_file
from yolkmcp.core.io_manager import copy_seed_sidecar, resolve_path, resolve_project_root
from yolkmcp.core.mcp_instance import mcp

_VALID_FLIPS = {"", "h", "v", "hv", "vh"}


@mcp.tool()
def image_transform(
    source_path: str,
    destination_path: str,
    project_root: str,
    crop_box: str = "",
    flip: str = "",
    rotate_deg: float = 0.0,
    scale: float = 1.0,
    target_height: int = 0,
) -> str:
    """Apply 2D RGBA image transforms (crop, height normalize, flip, rotate, scale) preserving alpha.

    Args:
        source_path: Input image path inside project_root.
        destination_path: Output PNG path inside project_root.
        project_root: Project root path. REQUIRED.
        crop_box: 'l,t,r,b' (px/0..1) or RGBA '@primary[+margin%]'.
        flip: '', 'h', 'v', or 'hv'.
        rotate_deg: CCW rotation degrees.
        scale: Uniform scale (>0).
        target_height: Target height px (0=off).
    """
    try:
        project_root_path = resolve_project_root(project_root)
    except ValueError as e:
        return tool_error(str(e))

    flip_norm = (flip or "").strip().lower()
    if flip_norm not in _VALID_FLIPS:
        return tool_error(f"Unsupported flip '{flip}'. Expected '', 'h', 'v', or 'hv'.")
    if scale <= 0.0:
        return tool_error(f"scale must be > 0, got {scale}")
    if target_height < 0:
        return tool_error(f"target_height must be >= 0, got {target_height}")

    try:
        source = resolve_path(source_path, str(project_root_path), is_file=True)
    except FileNotFoundError:
        return tool_error(f"source not found: {resolve_path(source_path, str(project_root_path))}")
    except ValueError as e:
        return tool_error(str(e))

    try:
        destination = resolve_path(destination_path, str(project_root_path))
    except ValueError as e:
        return tool_error(str(e))

    crop_tuple = None
    if crop_box and crop_box.strip():
        clean_box = crop_box.strip()
        if clean_box.startswith("@"):
            try:
                with Image.open(source) as src_im:
                    sw, sh = src_im.size
            except Exception as e:
                return tool_error(f"could not read image: {e}")
            from yolkmcp_studio.core.bbox_utils import resolve_crop_box_selector
            resolved = resolve_crop_box_selector(clean_box, source, sw, sh)
            if resolved is None:
                return tool_error(
                    f"could not resolve symbolic crop_box selector '{crop_box}': "
                    "symbolic selectors require an RGBA image with transparency "
                    "(pass explicit 'left,top,right,bottom' coordinates for opaque RGB images)"
                )
            crop_tuple = resolved
        else:
            from yolkmcp_studio.core.bbox_utils import parse_box_coords

            try:
                crop_tuple = parse_box_coords(clean_box)
            except ValueError as e:
                return tool_error(
                    f"crop_box must be '@selector' or 4 numbers: 'left,top,right,bottom' ({e})"
                )

    try:
        had_alpha, (src_w, src_h), (out_w, out_h) = transform_image_file(
            source=source,
            destination=destination,
            crop_box=crop_tuple,
            target_height=target_height,
            flip=flip_norm,
            rotate_deg=rotate_deg,
            scale=scale,
        )
    except Exception as e:
        return tool_error(f"could not transform image: {e}")

    transform_params: dict = {}
    if crop_tuple is not None:
        transform_params["crop_box"] = crop_box.strip()
    if flip_norm:
        transform_params["flip"] = flip_norm
    if rotate_deg != 0.0:
        transform_params["rotate_deg"] = rotate_deg
    if scale != 1.0:
        transform_params["scale"] = scale
    if target_height > 0:
        transform_params["target_height"] = target_height

    extra: dict = {"width": out_w, "height": out_h}
    if transform_params:
        extra["params"] = transform_params

    copy_seed_sidecar(
        source,
        destination,
        tool="image_transform",
        extra=extra,
        project_root=project_root_path,
    )

    notes = []
    if had_alpha:
        notes.append("alpha preserved")
    if crop_tuple is not None:
        notes.append("cropped")
    if target_height > 0:
        notes.append(f"target_height: {target_height}px")
    if flip_norm:
        notes.append(f"flip: {flip_norm}")
    if rotate_deg != 0.0:
        notes.append(f"rotate: {rotate_deg}°")
    if scale != 1.0:
        notes.append(f"scale: {scale}")

    note_str = "; ".join(notes) if notes else "identity pass"
    return (
        f"Image transformed: {destination}\n"
        f"Source: {source.name} {src_w}x{src_h}\n"
        f"Output: {destination.name} {out_w}x{out_h}\n"
        f"Note: {note_str}"
    )
