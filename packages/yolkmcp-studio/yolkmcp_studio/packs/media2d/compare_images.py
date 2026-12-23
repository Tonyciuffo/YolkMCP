import json
from pathlib import Path

import cv2
import numpy as np

from yolkmcp_studio.core.bbox_utils import parse_box_to_px
from yolkmcp.core.errors import tool_error
from yolkmcp_studio.core.image_io import SOURCE_PATH_OR_BASE64, classify_source
from yolkmcp_studio.core.image_transform_ops import calculate_ncc
from yolkmcp.core.io_manager import resolve_path, resolve_project_root
from yolkmcp_studio.core.image_io import resolve_project_image
from yolkmcp.core.mcp_instance import mcp


def _crop_region(
    img, box: str | tuple[float, float, float, float]
) -> tuple[object, list[int]]:
    """Crop PIL image to normalized (0..1) or pixel (l, t, r, b) box, clamped to bounds."""
    l_px, t_px, r_px, b_px = parse_box_to_px(box, img.width, img.height, clamp=True)
    return img.crop((l_px, t_px, r_px, b_px)), [l_px, t_px, r_px, b_px]


def _resolve_local_source(source: str, project_root: Path, label: str) -> Path:
    """Resolve source as a confined local file for symbolic @region box lookups."""
    if classify_source(source) != SOURCE_PATH_OR_BASE64:
        raise ValueError(f"symbolic region requires local files inside project_root ({label} is not a local file)")
    try:
        return resolve_path(source, str(project_root), is_file=True)
    except (FileNotFoundError, ValueError) as e:
        raise ValueError(f"symbolic region requires an existing local file for {label}: {e}") from e


@mcp.tool()
def compare_images(
    source_a: str,
    source_b: str,
    project_root: str,
    sample_size: int = 256,
    region: str = "",
) -> str:
    """Compare two images by structural NCC (1.0=identical) and luma/RGB MAD -> JSON.

    Args:
        source_a: First image (path, URL, base64, or data URI).
        source_b: Second image (path, URL, base64, or data URI).
        project_root: Project root path. REQUIRED.
        sample_size: Comparison width px (>=8).
        region: Optional 'l,t,r,b' (px/0..1) or RGBA '@primary[+margin%]'.
    """
    try:
        project_root_path = resolve_project_root(project_root)
    except ValueError as e:
        return tool_error(str(e))

    try:
        img_a = resolve_project_image(source_a, project_root_path)
        img_b = resolve_project_image(source_b, project_root_path)
    except Exception as e:
        return tool_error(f"Image resolution failed: {e}")

    if sample_size < 8:
        return tool_error("sample_size must be at least 8")

    clean_region = (region or "").strip()
    crop_boxes: dict[str, list[int]] | None = None
    if clean_region:
        if clean_region.startswith("@"):
            from yolkmcp_studio.core.bbox_utils import resolve_crop_box_selector

            try:
                path_a = _resolve_local_source(source_a, project_root_path, "source_a")
                path_b = _resolve_local_source(source_b, project_root_path, "source_b")
            except ValueError as e:
                return tool_error(str(e))

            box_a = resolve_crop_box_selector(clean_region, path_a, img_a.width, img_a.height)
            if box_a is None:
                return tool_error(
                    f"Could not resolve symbolic region '{clean_region}' on source_a ({path_a.name}): "
                    "symbolic selectors require an RGBA image with transparency "
                    "(pass explicit 'left,top,right,bottom' coordinates for opaque RGB images)"
                )
            box_b = resolve_crop_box_selector(clean_region, path_b, img_b.width, img_b.height)
            if box_b is None:
                return tool_error(
                    f"Could not resolve symbolic region '{clean_region}' on source_b ({path_b.name}): "
                    "symbolic selectors require an RGBA image with transparency "
                    "(pass explicit 'left,top,right,bottom' coordinates for opaque RGB images)"
                )
            try:
                img_a, px_a = _crop_region(img_a, box_a)
                img_b, px_b = _crop_region(img_b, box_b)
            except ValueError as e:
                return tool_error(str(e))
            crop_boxes = {"a": px_a, "b": px_b}
        else:
            try:
                img_a, px_a = _crop_region(img_a, clean_region)
                img_b, px_b = _crop_region(img_b, clean_region)
            except ValueError as e:
                return tool_error(
                    f"region must be '@selector' or 4 numbers 'left,top,right,bottom': {e}"
                )
            crop_boxes = {"a": px_a, "b": px_b}

    try:
        array_a = np.array(img_a)
        array_b = np.array(img_b)

        def resized(array):
            height = max(1, round(array.shape[0] * sample_size / array.shape[1]))
            return cv2.resize(array, (sample_size, height), interpolation=cv2.INTER_AREA)

        size_a, size_b = img_a.size, img_b.size
        resized_a, resized_b = resized(array_a), resized(array_b)
        target = min(resized_a.shape[0], resized_b.shape[0])
        resized_a, resized_b = resized_a[:target], resized_b[:target]

        gray_a = cv2.cvtColor(resized_a, cv2.COLOR_RGB2GRAY)
        gray_b = cv2.cvtColor(resized_b, cv2.COLOR_RGB2GRAY)

        mad_luma = float(np.mean(cv2.absdiff(gray_a, gray_b)))
        mad_rgb = float(np.mean(cv2.absdiff(resized_a, resized_b).astype(np.float32)))

        ncc = calculate_ncc(gray_a, gray_b)

        payload = {
            "status": "success",
            "sample_size": sample_size,
            "same_size": size_a == size_b,
            "dimensions": {"a": f"{size_a[0]}x{size_a[1]}", "b": f"{size_b[0]}x{size_b[1]}"},
            "ncc": ncc,
            "mad_luma": round(mad_luma, 2),
            "mad_rgb": round(mad_rgb, 2),
            "luminance": {
                "a": {"mean": round(float(gray_a.mean()), 2), "stddev": round(float(gray_a.std()), 2)},
                "b": {"mean": round(float(gray_b.mean()), 2), "stddev": round(float(gray_b.std()), 2)},
            },
        }
        if clean_region and crop_boxes is not None:
            payload["region"] = clean_region
            payload["crop_boxes"] = crop_boxes
        return json.dumps(payload)
    except Exception as e:
        return tool_error(f"Image comparison failed: {e}")
