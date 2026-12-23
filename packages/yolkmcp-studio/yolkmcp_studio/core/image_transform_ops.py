"""Pure 2D RGBA image transforms, premultiplied resize, alpha checks, and NCC similarity.

Layer-0 pixel module (no reverse dependency on image_compose_ops, image_io, or canvas_grid).
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from yolkmcp_studio.core.image_io import has_transparency

ALPHA_THRESHOLD = 16


def _alpha_weighted_cx(alpha_arr: np.ndarray) -> int:
    """Compute alpha-weighted horizontal center, ignoring faint edge noise <= ALPHA_THRESHOLD."""
    weights = np.where(alpha_arr > ALPHA_THRESHOLD, alpha_arr.astype(np.float32), 0.0)
    total_w = float(weights.sum())
    if total_w <= 0.0:
        return alpha_arr.shape[1] // 2
    x_coords = np.arange(alpha_arr.shape[1], dtype=np.float32)
    return int(round(float((weights.sum(axis=0) * x_coords).sum()) / total_w))


def _apply_explicit_crop(
    out: Image.Image,
    crop_box: tuple[float, float, float, float],
) -> Image.Image:
    """Apply explicit pixel or normalized crop_box, padding out-of-bounds edges in transparent RGBA."""
    from yolkmcp_studio.core.bbox_utils import parse_box_to_px

    w, h = out.size
    l_px, t_px, r_px, b_px = parse_box_to_px(crop_box, w, h, clamp=False)

    if l_px >= 0 and t_px >= 0 and r_px <= w and b_px <= h:
        return out.crop((l_px, t_px, r_px, b_px))

    crop_w = r_px - l_px
    crop_h = b_px - t_px
    canvas = Image.new("RGBA", (crop_w, crop_h), (0, 0, 0, 0))
    src_x0 = max(0, l_px)
    src_y0 = max(0, t_px)
    src_x1 = min(w, r_px)
    src_y1 = min(h, b_px)
    if src_x1 > src_x0 and src_y1 > src_y0:
        piece = out.crop((src_x0, src_y0, src_x1, src_y1))
        piece_rgba = piece.convert("RGBA") if piece.mode != "RGBA" else piece
        canvas.paste(piece_rgba, (src_x0 - l_px, src_y0 - t_px))
        return canvas
    return canvas


def decontaminate_rgba_edges(
    img: Image.Image,
    bleed_px: int = 3,
    solid_alpha: int = 240,
) -> Image.Image:
    """Bleed foreground RGB outward into semi-transparent/transparent fringe pixels.

    Uses pure PIL + numpy 8-connected masked 3x3 neighborhood averaging for `bleed_px`
    iterations. Solid foreground RGB pixels (`alpha >= solid_alpha`, or `alpha > ALPHA_THRESHOLD`
    as fallback when no pixel reaches `solid_alpha`) and the entire alpha channel are kept
    bit-identical. Returns `img` unchanged when not RGBA, `bleed_px <= 0`, opaque, or empty.
    """
    if img.mode != "RGBA" or bleed_px <= 0 or not has_transparency(img):
        return img

    arr = np.array(img, dtype=np.uint8)
    alpha = arr[:, :, 3]
    solid = alpha >= solid_alpha
    if not solid.any():
        solid = alpha > ALPHA_THRESHOLD
        if not solid.any():
            return img

    h, w = alpha.shape
    rgb = arr[:, :, :3].astype(np.float32)
    valid = solid.copy()

    for _ in range(bleed_px):
        padded_rgb = np.pad(
            rgb * valid[..., None],
            ((1, 1), (1, 1), (0, 0)),
            mode="constant",
            constant_values=0,
        )
        padded_w = np.pad(
            valid.astype(np.float32),
            ((1, 1), (1, 1)),
            mode="constant",
            constant_values=0,
        )
        rgb_sum = np.zeros_like(rgb)
        count = np.zeros((h, w), dtype=np.float32)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                y0 = 1 + dy
                x0 = 1 + dx
                rgb_sum += padded_rgb[y0 : y0 + h, x0 : x0 + w]
                count += padded_w[y0 : y0 + h, x0 : x0 + w]
        fill_mask = (~valid) & (count > 0)
        if not fill_mask.any():
            break
        rgb[fill_mask] = rgb_sum[fill_mask] / count[fill_mask, None]
        valid |= fill_mask

    out = arr.copy()
    rounded = np.clip(np.round(rgb), 0, 255).astype(np.uint8)
    out[~solid, :3] = rounded[~solid]
    return Image.fromarray(out, mode="RGBA")


def resize_rgba_premultiplied(img: Image.Image, size: tuple[int, int]) -> Image.Image:
    """Resize an image to `(width, height)`, premultiplying RGB by alpha on transparent inputs.

    Prevents dark/colored edge halos when scaling RGBA cutouts by filtering `(R·α, G·α, B·α, α)`
    with `INTER_AREA` (downscale) or `INTER_LANCZOS4` (upscale) and safely unpremultiplying.
    """
    target_w, target_h = max(1, int(size[0])), max(1, int(size[1]))
    if img.size == (target_w, target_h):
        return img
    if not has_transparency(img):
        return img.resize((target_w, target_h), Image.Resampling.LANCZOS)

    rgba = img.convert("RGBA") if img.mode != "RGBA" else img
    arr = np.asarray(rgba, dtype=np.float32)
    a = arr[..., 3:4] / 255.0
    premult = np.concatenate([arr[..., :3] * a, a], axis=-1)
    interp = cv2.INTER_AREA if (target_w < rgba.width and target_h < rgba.height) else cv2.INTER_LANCZOS4
    resized = cv2.resize(premult, (target_w, target_h), interpolation=interp)
    a_out = np.clip(resized[..., 3:4], 0.0, 1.0)
    rgb_out = np.where(a_out > 1e-4, resized[..., :3] / np.maximum(a_out, 1e-4), 0.0)
    out = np.concatenate(
        [np.clip(np.round(rgb_out), 0, 255), np.clip(np.round(a_out * 255.0), 0, 255)],
        axis=-1,
    ).astype(np.uint8)
    return Image.fromarray(out, mode="RGBA")


def _resize_preserving_cx(
    img: Image.Image,
    scale_factor: float,
    alpha_cx: int | None,
    exact_height: int | None = None,
) -> tuple[Image.Image, int | None]:
    """Resize image via premultiplied RGBA / LANCZOS and scale an existing alpha horizontal centroid."""
    new_w = max(1, int(round(img.width * scale_factor)))
    new_h = exact_height if exact_height is not None else max(1, int(round(img.height * scale_factor)))
    resized = resize_rgba_premultiplied(img, (new_w, new_h))
    if alpha_cx is not None:
        alpha_cx = int(round(alpha_cx * scale_factor))
    return resized, alpha_cx


def _normalize_target_height(
    out: Image.Image,
    target_height: int,
    crop_box: tuple[float, float, float, float] | None,
    has_alpha: bool,
    alpha_min: int,
) -> tuple[Image.Image, int | None]:
    """Normalize height to target_height; tight-crop cutouts when crop_box is None."""
    alpha_cx: int | None = None
    if crop_box is None and has_alpha:
        alpha_arr = np.array(out.getchannel("A"))
        active_y, active_x = np.nonzero(alpha_arr > ALPHA_THRESHOLD)
        if len(active_y) > 0 and len(active_x) > 0:
            ymin, ymax = int(active_y.min()), int(active_y.max())
            xmin, xmax = int(active_x.min()), int(active_x.max())
            subj_h = max(1, ymax - ymin + 1)
            out = out.crop((xmin, ymin, xmax + 1, ymax + 1))
            fit_scale = target_height / float(subj_h)
            if alpha_min < 250:
                crop_a = alpha_arr[ymin:ymax + 1, xmin:xmax + 1]
                alpha_cx = _alpha_weighted_cx(crop_a)
            return _resize_preserving_cx(out, fit_scale, alpha_cx)
        return out, None

    fit_scale = target_height / float(out.height)
    out, alpha_cx = _resize_preserving_cx(out, fit_scale, alpha_cx)
    if has_alpha and alpha_min < 250:
        alpha_cx = _alpha_weighted_cx(np.array(out.getchannel("A")))
    return out, alpha_cx


def transform_2d(
    img: Image.Image,
    *,
    crop_box: tuple[float, float, float, float] | None = None,
    target_height: int = 0,
    flip: str = "",
    rotate_deg: float = 0.0,
    scale: float = 1.0,
) -> tuple[Image.Image, int | None]:
    """Apply pure 2D transforms (crop, height normalization, flip, rotate, scale) in RGBA space.

    Never reads canvas dimensions or ground_y. Returns `(rgba_layer, alpha_cx)`.
    """
    out = img.convert("RGBA") if img.mode != "RGBA" else img.copy()
    alpha_extrema = out.getchannel("A").getextrema() if "A" in out.getbands() else (255, 255)
    has_alpha = alpha_extrema[0] < 255
    alpha_cx: int | None = None

    if crop_box is not None:
        if len(crop_box) != 4:
            raise ValueError(f"crop_box must have 4 values, got {len(crop_box)}")
        out = _apply_explicit_crop(out, crop_box)
        alpha_extrema = out.getchannel("A").getextrema()
        has_alpha = alpha_extrema[0] < 255

    if target_height > 0 and out.height > 0:
        out, alpha_cx = _normalize_target_height(
            out, target_height, crop_box, has_alpha, alpha_extrema[0]
        )

    flip_lower = (flip or "").strip().lower()
    if "h" in flip_lower:
        out = out.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        if alpha_cx is not None:
            alpha_cx = out.width - 1 - alpha_cx
    if "v" in flip_lower:
        out = out.transpose(Image.Transpose.FLIP_TOP_BOTTOM)

    if rotate_deg != 0.0:
        out = out.rotate(rotate_deg, resample=Image.Resampling.BICUBIC, expand=True)
        alpha_cx = None

    if scale > 0.0 and scale != 1.0:
        out, alpha_cx = _resize_preserving_cx(out, scale, alpha_cx)

    return out, alpha_cx


def transform_image_file(
    source: Path,
    destination: Path,
    *,
    crop_box: tuple[float, float, float, float] | None = None,
    target_height: int = 0,
    flip: str = "",
    rotate_deg: float = 0.0,
    scale: float = 1.0,
) -> tuple[bool, tuple[int, int], tuple[int, int]]:
    """Read an image off disk, apply pure 2D RGBA transforms, and save PNG without flattening.

    Never reads `ground_y` or canvas dimensions. Preserves `"RGBA"` PNG when the transformed
    output has transparency (`has_transparency(layer)`), otherwise saves `"RGB"` PNG.
    Returns `(had_alpha, (src_w, src_h), (out_w, out_h))`.
    """
    with Image.open(source) as opened:
        opened.load()
        src_w, src_h = opened.size
        had_alpha = has_transparency(opened)
        layer, _ = transform_2d(
            opened,
            crop_box=crop_box,
            target_height=target_height,
            flip=flip,
            rotate_deg=rotate_deg,
            scale=scale,
        )

    out_img = layer if has_transparency(layer) else layer.convert("RGB")
    dest = Path(destination)
    dest.parent.mkdir(parents=True, exist_ok=True)
    out_img.save(dest, format="PNG")
    return had_alpha, (src_w, src_h), (layer.width, layer.height)


def calculate_ncc(
    a: np.ndarray | Image.Image | None,
    b: np.ndarray | Image.Image | None,
) -> float | None:
    """Calculate Normalized Cross-Correlation (NCC) between two images or numpy arrays.

    Accepts PIL Images, 2D grayscale arrays, or 3D BGR/RGB arrays.

    Returns:
        NCC float rounded to 4 decimals, or None if invalid or sizes differ.
    """
    if a is None or b is None:
        return None
    try:
        import cv2

        if isinstance(a, Image.Image):
            a = np.array(a)
        if isinstance(b, Image.Image):
            b = np.array(b)

        g1 = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY) if a.ndim == 3 else a
        g2 = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY) if b.ndim == 3 else b

        flat_a = g1.astype(np.float32).ravel()
        flat_b = g2.astype(np.float32).ravel()
        if len(flat_a) != len(flat_b):
            return None
        if flat_a.std() > 0 and flat_b.std() > 0:
            return round(float(np.corrcoef(flat_a, flat_b)[0, 1]), 4)
        return None
    except Exception:
        return None
