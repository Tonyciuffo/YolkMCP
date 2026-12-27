from __future__ import annotations

from PIL import Image

from yolkmcp.core.errors import tool_error
from yolkmcp_studio.core.image_compose_ops import compose_image_file, parse_background
from yolkmcp.core.io_manager import copy_seed_sidecar, resolve_path, resolve_project_root
from yolkmcp.core.mcp_instance import mcp


@mcp.tool()
def image_compose(
    source_path: str,
    destination_path: str,
    project_root: str,
    background: str = "grey",
    offset_x: int = 0,
    offset_y: int = 0,
    width: int = 0,
    height: int = 0,
    ground_y: int = 0,
    contact_shadow: bool = False,
    mask_path: str = "",
    feather_px: int = 0,
    placement_box: str = "",
) -> str:
    """Composite foreground over backdrop/base image (A over B): use placement_box for exact 'l,t,r,b' placement, or ground_y/offset from center.

    Args:
        source_path: Foreground image path.
        destination_path: Output PNG path.
        project_root: Project root path. REQUIRED.
        background: Color ('grey','studio','white','black','sky','#hex') or base image path.
        offset_x: Shift px from center (not top-left; use placement_box for exact coords).
        offset_y: Shift px from center (not top-left; use placement_box for exact coords).
        width: Canvas width px (0=match).
        height: Canvas height px (0=match).
        ground_y: Ground baseline Y px (0=centered).
        contact_shadow: Soft elliptical floor shadow.
        mask_path: Grayscale mask path multiplied with alpha.
        feather_px: Edge alpha feather px (>=0; smooth ramp on interior seams, 100% opaque inside).
        placement_box: Target 'l,t,r,b' (px/0..1) on canvas; fits fg uniformly (pre-crop RGBA via image_transform '@primary' to fill subject bounds) and feathers interior seams.
    """
    try:
        project_root_path = resolve_project_root(project_root)
    except ValueError as e:
        return tool_error(str(e))

    if feather_px < 0:
        return tool_error(f"feather_px must be >= 0, got {feather_px}")

    clean_box = placement_box.strip() if placement_box else ""
    if clean_box and (ground_y > 0 or offset_x != 0 or offset_y != 0):
        return tool_error("placement_box cannot be combined with ground_y, offset_x, or offset_y")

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

    resolved_mask = None
    if mask_path and mask_path.strip():
        try:
            resolved_mask = resolve_path(mask_path, str(project_root_path), is_file=True)
        except FileNotFoundError:
            return tool_error(f"mask not found: {resolve_path(mask_path, str(project_root_path))}")
        except ValueError as e:
            return tool_error(f"invalid mask_path: {e}")

    bg_arg: str | tuple[int, int, int] | Image.Image
    bg_label = background
    try:
        colour = parse_background(background)
        bg_arg = "studio" if background.strip().lower() == "studio" else colour
    except ValueError:
        try:
            bg_path = resolve_path(background, str(project_root_path), is_file=True)
        except FileNotFoundError:
            return tool_error(
                f"background '{background}' is neither a known color/hex nor an existing file inside project_root"
            )
        except ValueError as e:
            return tool_error(f"invalid background '{background}': {e}")
        try:
            with Image.open(bg_path) as bg_im:
                bg_im.load()
                bg_arg = bg_im.copy()
            bg_label = bg_path.name
        except Exception as e:
            return tool_error(f"could not read background image '{background}': {e}")

    diagnostics: dict = {}
    try:
        had_alpha, (src_w, src_h), (out_w, out_h) = compose_image_file(
            source=source,
            destination=destination,
            background=bg_arg,
            offset_x=offset_x,
            offset_y=offset_y,
            canvas_width=width,
            canvas_height=height,
            ground_y=ground_y,
            contact_shadow=contact_shadow,
            mask_path=resolved_mask,
            feather_px=feather_px,
            placement_box=clean_box or None,
            diagnostics=diagnostics,
        )
    except Exception as e:
        return tool_error(f"could not compose image: {e}")

    compose_params: dict = {"background": bg_label}
    if diagnostics.get("placement_box_px"):
        compose_params["placement_box"] = diagnostics["placement_box_px"]
    if diagnostics.get("placed_at"):
        compose_params["placed_at"] = diagnostics["placed_at"]
    if diagnostics.get("placed_size"):
        compose_params["placed_size"] = diagnostics["placed_size"]
    if ground_y > 0:
        compose_params["ground_y"] = ground_y
    if offset_x != 0 or offset_y != 0:
        compose_params["offset"] = [offset_x, offset_y]
    if feather_px > 0:
        compose_params["feather_px"] = feather_px
    if contact_shadow:
        compose_params["contact_shadow"] = True
    if resolved_mask is not None:
        compose_params["mask"] = resolved_mask.name

    copy_seed_sidecar(
        source,
        destination,
        tool="image_compose",
        extra={"width": out_w, "height": out_h, "params": compose_params},
        project_root=project_root_path,
    )

    notes = []
    if had_alpha:
        notes.append(f"alpha composited onto {bg_label}")
    if diagnostics.get("placement_box_px"):
        notes.append(f"placement_box: {diagnostics['placement_box_px']}")
    if diagnostics.get("box_fit"):
        notes.append(f"box_fit: {diagnostics['box_fit']}")
    if resolved_mask is not None:
        notes.append(f"mask: {resolved_mask.name}")
    if feather_px > 0:
        notes.append(f"feather_px: {feather_px}")
    if ground_y > 0:
        notes.append(f"ground_y: {ground_y}px")
    clipped_top = int(diagnostics.get("clipped_top_px", 0))
    if ground_y > 0 and clipped_top > 0:
        notes.append(f"subject clipped top edge by {clipped_top} px")
    if contact_shadow:
        notes.append("contact_shadow: enabled")
    if offset_x != 0 or offset_y != 0:
        notes.append(f"offset: ({offset_x}, {offset_y})")

    placed_line = ""
    if diagnostics.get("placed_at") and diagnostics.get("placed_size"):
        px, py = diagnostics["placed_at"]
        pw, ph = diagnostics["placed_size"]
        placed_line = f"Placed: ({px}, {py}) {pw}x{ph}\n"

    note_str = "; ".join(notes) if notes else f"composited onto {bg_label}"
    return (
        f"Image composed: {destination}\n"
        f"Source: {source.name} {src_w}x{src_h}\n"
        f"Output: {destination.name} {out_w}x{out_h}\n"
        f"{placed_line}"
        f"Background: {bg_label}\n"
        f"Note: {note_str}"
    )
