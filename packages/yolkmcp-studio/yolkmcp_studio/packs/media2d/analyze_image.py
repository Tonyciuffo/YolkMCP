import json
import numpy as np
import cv2

from yolkmcp_studio.core.bbox_utils import format_subject_bounds, measure_alpha_boxes
from yolkmcp.core.errors import tool_error
from yolkmcp_studio.core.image_io import has_transparency, resolve_project_image
from yolkmcp_studio.core.image_transform_ops import ALPHA_THRESHOLD
from yolkmcp.core.io_manager import record_sidecar_qa, resolve_project_root
from yolkmcp.core.mcp_instance import mcp


@mcp.tool()
def analyze_image(source_path: str, project_root: str) -> str:
    """Measure sharpness/brightness/contrast and RGBA alpha subject_bounds (null on opaque RGB, read-only) -> JSON.

    Args:
        source_path: Image path, URL, or data URI.
        project_root: Project root path. REQUIRED.
    """
    try:
        project_root_path = resolve_project_root(project_root)
    except ValueError as e:
        return tool_error(str(e))
    try:
        image = resolve_project_image(source_path, project_root_path, preserve_alpha=True)
    except Exception as e:
        return tool_error(f"Image resolution failed: {e}")

    try:
        img_np = np.array(image)
        if img_np.ndim == 3:
            gray = cv2.cvtColor(img_np[:, :, :3], cv2.COLOR_RGB2GRAY)
        else:
            gray = img_np

        sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        mean_brightness = float(np.mean(gray))
        contrast = float(np.std(gray))

        objects_list: list[dict] = []
        if has_transparency(image):
            rgba_im = image if image.mode == "RGBA" else image.convert("RGBA")
            min_a, max_a = rgba_im.getchannel("A").getextrema()
            if min_a < 255 and max_a > ALPHA_THRESHOLD:
                objects_list = measure_alpha_boxes(rgba_im)

        if objects_list and image.width > 0 and image.height > 0:
            prim = objects_list[0]
            l, t, r, b = prim["bbox_px"]
            ymin = min(image.height - 1, max(0, int(t)))
            ymax = min(image.height - 1, max(ymin, int(b) - 1 if int(b) > int(t) else int(b)))
            xmin = min(image.width - 1, max(0, int(l)))
            xmax = min(image.width - 1, max(xmin, int(r) - 1 if int(r) > int(l) else int(r)))
            sub_h = ymax - ymin + 1
            sub_w = xmax - xmin + 1
            fg_ratio = prim.get("area_px", sub_w * sub_h) / float(image.width * image.height)
            subject_bounds = format_subject_bounds(ymin, xmin, ymax, xmax, image.width, image.height, fg_ratio)
            boxes_source = "alpha_mask"
            objects_count = len(objects_list)
        else:
            subject_bounds = None
            boxes_source = "none"
            objects_count = 0

        payload = {
            "status": "success",
            "resolution": f"{image.width}x{image.height}",
            "width": image.width,
            "height": image.height,
            "telemetry": {
                "sharpness": round(sharpness, 2),
                "mean_brightness": round(mean_brightness, 2),
                "contrast": round(contrast, 2),
            },
            "subject_bounds": subject_bounds,
            "boxes_source": boxes_source,
            "objects_count": objects_count,
        }
        if objects_count > 1:
            payload["objects"] = objects_list
        record_sidecar_qa(
            source_path,
            project_root_path,
            "image",
            {
                "luma": round(mean_brightness, 1),
                "std": round(contrast, 1),
                "sharpness": round(sharpness, 2),
            },
        )
        return json.dumps(payload)

    except Exception as e:
        return tool_error(f"Image analysis failed: {e}")
