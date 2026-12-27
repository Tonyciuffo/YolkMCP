"""Exact, pure, in-memory RGBA alpha-channel bounding box measurement.

Single owner of unified `l,t,r,b` box coordinate parsing (`parse_box_coords`,
`parse_box_to_px`), alpha-channel connected-component silhouette measurement,
contact ground baseline calculation, and symbolic RGBA crop selector resolution.
Never performs RGB heuristics, GrabCut segmentation, or .seed sidecar I/O.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from yolkmcp_studio.core.image_io import has_transparency
from yolkmcp_studio.core.image_transform_ops import ALPHA_THRESHOLD


def parse_box_coords(
    box: str | tuple[float, float, float, float] | list[float],
) -> tuple[float, float, float, float]:
    """Parse a 4-value `'left,top,right,bottom'` string or 4-tuple/list into finite floats."""
    if isinstance(box, str):
        tokens = [p.strip() for p in box.split(",") if p.strip()]
        if len(tokens) != 4:
            raise ValueError("expected 4 comma-separated numbers 'left,top,right,bottom'")
        raw: list[Any] = tokens
    elif isinstance(box, (tuple, list)) and len(box) == 4:
        raw = list(box)
    else:
        raise ValueError("expected 4 comma-separated numbers 'left,top,right,bottom'")

    coords: list[float] = []
    for item in raw:
        if isinstance(item, bool):
            raise ValueError("expected 4 comma-separated numbers 'left,top,right,bottom'")
        try:
            val = float(item)
        except (TypeError, ValueError) as e:
            raise ValueError("expected 4 comma-separated numbers 'left,top,right,bottom'") from e
        if not math.isfinite(val):
            raise ValueError("expected 4 comma-separated numbers 'left,top,right,bottom'")
        coords.append(val)
    return (coords[0], coords[1], coords[2], coords[3])


def parse_box_to_px(
    box: str | tuple[float, float, float, float] | list[float],
    width: int,
    height: int,
    *,
    clamp: bool = False,
) -> tuple[int, int, int, int]:
    """Resolve pixel or normalized (0..1) `[l, t, r, b]` box coordinates to integer pixel bounds."""
    if width <= 0 or height <= 0:
        raise ValueError(f"canvas dimensions must be positive, got {width}x{height}")
    l, t, r, b = parse_box_coords(box)
    if all(0.0 <= v <= 1.0 for v in (l, t, r, b)):
        l_px, t_px = int(round(l * width)), int(round(t * height))
        r_px, b_px = int(round(r * width)), int(round(b * height))
    else:
        l_px, t_px, r_px, b_px = int(round(l)), int(round(t)), int(round(r)), int(round(b))
    if clamp:
        l_px = max(0, min(width, l_px))
        t_px = max(0, min(height, t_px))
        r_px = max(0, min(width, r_px))
        b_px = max(0, min(height, b_px))
    if r_px <= l_px or b_px <= t_px:
        raise ValueError(f"box produces empty or inverted region: ({l_px}, {t_px}, {r_px}, {b_px})")
    return (l_px, t_px, r_px, b_px)


def format_subject_bounds(
    ymin: int, xmin: int, ymax: int, xmax: int, w: int, h: int, fg_ratio: float = 0.0
) -> dict:
    """Format standard subject bounding box, margins, and normalized ratios."""
    sub_h = max(0, ymax - ymin + 1) if (ymax >= ymin and (ymin or ymax)) else 0
    sub_w = max(0, xmax - xmin + 1) if (xmax >= xmin and (xmin or xmax)) else 0
    left_px = xmin if sub_w > 0 else 0
    top_px = ymin if sub_h > 0 else 0
    right_px = xmin + sub_w if sub_w > 0 else 0
    bottom_px = ymin + sub_h if sub_h > 0 else 0
    top_m = ymin
    bot_m = max(0, h - 1 - ymax) if h else 0
    left_m = xmin
    right_m = max(0, w - 1 - xmax) if w else 0
    return {
        "box_format": "[ymin, xmin, ymax, xmax]",
        "box": [ymin, xmin, ymax, xmax],
        "box_dict": {"ymin": ymin, "xmin": xmin, "ymax": ymax, "xmax": xmax},
        "bbox_px": [left_px, top_px, right_px, bottom_px],
        "bbox_norm": [
            round(left_px / w, 4),
            round(top_px / h, 4),
            round(right_px / w, 4),
            round(bottom_px / h, 4),
        ] if (w and h) else [0.0, 0.0, 0.0, 0.0],
        "margins_px": {
            "top": top_m,
            "bottom": bot_m,
            "left": left_m,
            "right": right_m,
        },
        "normalized": {
            "top_margin": round(top_m / h, 4) if h else 0.0,
            "bottom_margin": round(bot_m / h, 4) if h else 0.0,
            "left_margin": round(left_m / w, 4) if w else 0.0,
            "right_margin": round(right_m / w, 4) if w else 0.0,
            "height_ratio": round(sub_h / h, 4) if h else 0.0,
            "width_ratio": round(sub_w / w, 4) if w else 0.0,
        },
        "subject_ratio": round(fg_ratio, 4),
    }


def measure_alpha_boxes(img_rgba: Image.Image) -> list[dict[str, Any]]:
    """Measure bounding boxes of connected components in an RGBA image."""
    alpha = np.array(img_rgba.getchannel("A"))
    mask = (alpha > ALPHA_THRESHOLD).astype(np.uint8)
    if not np.any(mask):
        return []

    w, h = img_rgba.size
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)

    # Sort components by area descending (skipping background label 0)
    indices = sorted(
        [i for i in range(1, num_labels) if stats[i, cv2.CC_STAT_AREA] >= 32],
        key=lambda i: stats[i, cv2.CC_STAT_AREA],
        reverse=True,
    )
    if not indices:
        return []

    objects = []
    rgb = np.array(img_rgba.convert("RGB"))
    luma = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    for rank, idx in enumerate(indices):
        left = int(stats[idx, cv2.CC_STAT_LEFT])
        top = int(stats[idx, cv2.CC_STAT_TOP])
        width = int(stats[idx, cv2.CC_STAT_WIDTH])
        height = int(stats[idx, cv2.CC_STAT_HEIGHT])
        area = int(stats[idx, cv2.CC_STAT_AREA])
        right = left + width
        bottom = top + height

        comp_mask = (labels == idx)
        # Shadow-proof contact calculation: hard dark + high alpha in bottom band
        bottom_band = max(top, bottom - max(6, int(height * 0.25)))
        contact_region = comp_mask.copy()
        contact_region[:bottom_band, :] = False
        hard_contact = contact_region & (alpha > 128) & (luma < 55)

        contact_ys = np.nonzero(hard_contact)[0]
        contact_y = int(contact_ys.max()) if len(contact_ys) else bottom

        obj_id = f"subject_{rank}"
        role = "primary" if rank == 0 else f"secondary_{rank}"

        objects.append({
            "id": obj_id,
            "label": "subject",
            "role": role,
            "area_px": area,
            "bbox_px": [left, top, right, bottom],
            "bbox_norm": [
                round(left / w, 4),
                round(top / h, 4),
                round(right / w, 4),
                round(bottom / h, 4),
            ],
            "center_px": [int(round(centroids[idx][0])), int(round(centroids[idx][1]))],
            "size_px": [width, height],
            "ground_y_px": bottom,
            "contact_y_px": contact_y,
            "margins_px": {
                "left": left,
                "top": top,
                "right": max(0, w - right),
                "bottom": max(0, h - bottom),
            },
        })

    return objects


def extract_image_boxes(image_path: str | Path) -> dict[str, Any]:
    """Extract exact RGBA alpha-channel silhouette bounding boxes in memory (read-only)."""
    path = Path(image_path)
    with Image.open(path) as opened:
        opened.load()
        w, h = opened.size
        objects: list[dict[str, Any]] = []
        source_type = "none"

        if has_transparency(opened):
            rgba_im = opened if opened.mode == "RGBA" else opened.convert("RGBA")
            min_a, max_a = rgba_im.getchannel("A").getextrema()
            if min_a < 255 and max_a > ALPHA_THRESHOLD:
                alpha_boxes = measure_alpha_boxes(rgba_im)
                if alpha_boxes:
                    source_type = "alpha_mask"
                    objects = alpha_boxes

    primary_id = objects[0]["id"] if objects else ""
    return {
        "image": str(path.name),
        "width": w,
        "height": h,
        "source": source_type,
        "primary_subject": primary_id,
        "objects": objects,
    }


def resolve_crop_box_selector(
    selector: str, image_path: Path, canvas_w: int, canvas_h: int
) -> tuple[float, float, float, float] | None:
    """Resolve a symbolic RGBA selector (e.g. '@primary', '@subject+15%', or object id/role) to (l, t, r, b)."""
    clean = selector.strip()
    if not clean.startswith("@"):
        return None

    path = Path(image_path)
    if not path.is_file():
        return None
    try:
        box_data = extract_image_boxes(path)
    except Exception:
        return None

    objects = box_data.get("objects")
    if not objects:
        return None

    # Parse optional margin (e.g. '@primary+15%' -> selector 'primary', margin 0.15)
    expr = clean.lstrip("@")
    margin_ratio = 0.0
    if "+" in expr:
        base_label, _, margin_str = expr.partition("+")
        base_label = base_label.strip()
        margin_clean = margin_str.strip().rstrip("%")
        try:
            margin_ratio = float(margin_clean) / (100.0 if "%" in margin_str else 1.0)
        except ValueError:
            margin_ratio = 0.0
    else:
        base_label = expr.strip()

    target_obj = None
    if base_label in ("primary", "subject"):
        target_obj = objects[0]
    else:
        for obj in objects:
            if obj.get("label") == base_label or obj.get("id") == base_label or obj.get("role") == base_label:
                target_obj = obj
                break

    if not target_obj:
        return None

    left, top, right, bottom = target_obj["bbox_px"]
    w = right - left
    h = bottom - top

    if margin_ratio > 0.0:
        pad_x = int(round(w * margin_ratio))
        pad_y = int(round(h * margin_ratio))
        # Allow expanding outside boundaries so image_transform can pad out-of-bounds edges
        left = left - pad_x
        top = top - pad_y
        right = right + pad_x
        bottom = bottom + pad_y

    return (float(left), float(top), float(right), float(bottom))
