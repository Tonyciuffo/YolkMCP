"""Porter-Duff A-over-B compositing, backdrops, C1 smoothstep box masks, and contact shadows.

Layer-1 compositing module depending on `asset_registry` and `image_transform_ops`.
"""
from __future__ import annotations

import io
import math
from pathlib import Path
from typing import Union

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from yolkmcp_studio.core.asset_registry import NAMED_BACKGROUNDS, NEUTRAL_BACKGROUND
from yolkmcp_studio.core.image_io import has_transparency
from yolkmcp_studio.core.image_transform_ops import ALPHA_THRESHOLD, resize_rgba_premultiplied


def make_studio_backdrop(width: int, height: int, top_luma: int = 124, bottom_luma: int = 148) -> Image.Image:
    """Create a subtle vertical luminance gradient backdrop (124 top -> 148 bottom).

    Eliminates horizontal latent tiling seams in LTX-2.5 renders caused by solid #808080.
    """
    row = np.linspace(top_luma, bottom_luma, height, dtype=np.uint8)
    gradient = np.tile(row[:, np.newaxis, np.newaxis], (1, width, 3))
    return Image.fromarray(gradient, mode="RGB")


def parse_background(value: str) -> tuple[int, int, int]:
    """Parse a background colour: #RGB, #RRGGBB, RRGGBB, or one of NAMED_BACKGROUNDS.

    Args:
        value: Colour string, with or without a leading '#', or a name.

    Returns:
        (r, g, b).

    Raises:
        ValueError: if the string is neither a hex colour nor a known name.
    """
    if not isinstance(value, str):
        raise ValueError(f"background must be a string, got {type(value).__name__}")
    text = value.strip().lower()
    if text in NAMED_BACKGROUNDS:
        return NAMED_BACKGROUNDS[text]
    digits = text.lstrip("#")
    if len(digits) == 3:
        digits = "".join(c * 2 for c in digits)
    if len(digits) != 6 or any(c not in "0123456789abcdef" for c in digits):
        raise ValueError(
            f"background '{value}' is not a hex colour or a known name "
            f"({', '.join(sorted(NAMED_BACKGROUNDS))})"
        )
    return tuple(int(digits[i:i + 2], 16) for i in (0, 2, 4))


def _make_backdrop(
    width: int,
    height: int,
    is_studio: bool,
    bg_color: tuple[int, int, int],
    transparent: bool = False,
) -> Image.Image:
    """Create an RGBA backdrop: transparent, studio gradient, or solid RGB fill."""
    if transparent:
        return Image.new("RGBA", (width, height), (0, 0, 0, 0))
    if is_studio:
        return make_studio_backdrop(width, height).convert("RGBA")
    return Image.new("RGBA", (width, height), (*bg_color, 255))


def alpha_over(
    foreground: Image.Image,
    background: Image.Image,
    dest: tuple[int, int] = (0, 0),
) -> Image.Image:
    """Composite foreground over background at dest via full Porter-Duff source-over.

    Computes alpha_o = alpha_s + alpha_b * (1 - alpha_s) using PIL alpha_composite on
    the clipped intersection rectangle so out-of-bounds offsets clip cleanly.
    """
    bg = background.convert("RGBA") if background.mode != "RGBA" else background.copy()
    fg = foreground.convert("RGBA") if foreground.mode != "RGBA" else foreground
    dx, dy = int(dest[0]), int(dest[1])
    bg_w, bg_h = bg.size
    fg_w, fg_h = fg.size

    ix0 = max(0, dx)
    iy0 = max(0, dy)
    ix1 = min(bg_w, dx + fg_w)
    iy1 = min(bg_h, dy + fg_h)
    if ix1 <= ix0 or iy1 <= iy0:
        return bg

    bg_slice = bg.crop((ix0, iy0, ix1, iy1))
    fg_slice = fg.crop((ix0 - dx, iy0 - dy, ix1 - dx, iy1 - dy))
    composed = Image.alpha_composite(bg_slice, fg_slice)
    bg.paste(composed, (ix0, iy0))
    return bg


def flatten_transparency(
    img: Image.Image,
    background: Union[str, tuple[int, int, int]] = "grey",
) -> tuple[Image.Image, bool]:
    """Composite an alpha channel onto a solid background.

    A reference carrying transparency is a trap on the render path: ComfyUI's LoadImage
    drops the fourth channel, so a cut-out subject arrives as a subject on black, which
    poisons the conditioning before the model sees it. Flattening first is the fix.

    Args:
        img: Source image in any mode.
        background: Colour to composite onto — hex string or (r, g, b).

    Returns:
        (flattened RGB image, had_transparency). An image with no alpha is returned
        untouched so a caller can report that there was nothing to do, rather than
        silently re-encoding it.
    """
    colour = parse_background(background) if isinstance(background, str) else tuple(background)
    if not has_transparency(img):
        return img.convert("RGB"), False

    rgba = img.convert("RGBA")
    bg = Image.new("RGBA", rgba.size, (*colour, 255))
    return alpha_over(rgba, bg).convert("RGB"), True


def _draw_contact_shadow(
    canvas: Image.Image,
    subject: Image.Image,
    paste_x: int,
    paste_y: int,
    has_alpha: bool,
) -> Image.Image:
    """Draw a soft elliptical contact shadow under the subject's grounded base footprint."""
    subj_h = subject.height
    if has_alpha and "A" in subject.getbands():
        alpha_arr = np.array(subject.getchannel("A"))
        active_y, _ = np.nonzero(alpha_arr > ALPHA_THRESHOLD)
        if len(active_y) == 0:
            return canvas
        ymin, ymax = int(active_y.min()), int(active_y.max())
        subj_h = max(1, ymax - ymin + 1)
        band_top = max(ymin, ymax - max(1, int(round(subj_h * 0.14))))
        band_a = alpha_arr[band_top:ymax + 1, :].astype(np.float32)
        col_w = np.where(band_a > ALPHA_THRESHOLD, band_a, 0.0).sum(axis=0)
        total_w = float(col_w.sum())
        if total_w <= 0.0:
            return canvas
        xs = np.arange(subject.width, dtype=np.float32)
        rel_cx = float((col_w * xs).sum() / total_w)
        strong = np.flatnonzero(col_w >= col_w.max() * 0.15)
        foot_w = (
            max(8, int(strong[-1] - strong[0] + 1))
            if len(strong) > 0
            else max(8, int(round(subject.width * 0.5)))
        )
        cx = paste_x + rel_cx
        foot_y = paste_y + ymax + 1
    else:
        cx = paste_x + subject.width / 2.0
        foot_w = max(8, int(round(subject.width * 0.75)))
        foot_y = paste_y + subject.height

    ew = max(12, int(round(foot_w * 0.95)))
    eh = max(6, int(round(min(subj_h * 0.08, ew * 0.25))))
    blur_radius = max(3.0, min(eh * 0.65, ew * 0.08))
    pad = int(math.ceil(blur_radius * 3.0)) + 2

    mask = Image.new("L", (ew + 2 * pad, eh + 2 * pad), 0)
    ImageDraw.Draw(mask).ellipse((pad, pad, pad + ew, pad + eh), fill=140)
    mask = mask.filter(ImageFilter.GaussianBlur(radius=blur_radius))

    shadow = Image.new("RGBA", mask.size, (16, 16, 16, 0))
    shadow.putalpha(mask)
    dest_x = int(round(cx - ew / 2.0)) - pad
    dest_y = int(round(foot_y - eh / 2.0)) - pad
    return alpha_over(shadow, canvas, (dest_x, dest_y))


def compute_canvas_placement(
    layer: Image.Image,
    *,
    canvas_width: int = 0,
    canvas_height: int = 0,
    offset_x: int = 0,
    offset_y: int = 0,
    ground_y: int = 0,
    alpha_cx: int | None = None,
) -> tuple[int, int, int, int, int]:
    """Compute `(canvas_w, canvas_h, paste_x, paste_y, clipped_top_px)` without scaling layer."""
    final_w = canvas_width if canvas_width > 0 else layer.width
    final_h = canvas_height if canvas_height > 0 else layer.height

    if ground_y > 0:
        base_x = (final_w // 2 - alpha_cx) if alpha_cx is not None else (final_w - layer.width) // 2
        paste_x = base_x + offset_x
        paste_y = ground_y - layer.height + offset_y
    else:
        base_x = (final_w // 2 - alpha_cx) if alpha_cx is not None else (final_w - layer.width) // 2
        paste_x = base_x + offset_x if canvas_width > 0 else offset_x
        paste_y = (final_h - layer.height) // 2 + offset_y if canvas_height > 0 else offset_y

    clipped_top_px = 0
    if paste_y < 0:
        vis_top = 0
        if has_transparency(layer):
            alpha_arr = np.array(layer.convert("RGBA").getchannel("A"))
            active_y, _ = np.nonzero(alpha_arr > ALPHA_THRESHOLD)
            vis_top = int(active_y.min()) if len(active_y) > 0 else layer.height
        clipped_top_px = max(0, -(paste_y + vis_top))

    return final_w, final_h, paste_x, paste_y, clipped_top_px


def make_box_mask(
    size: tuple[int, int],
    box_px: tuple[int, int, int, int],
    feather_px: int = 0,
    *,
    feather_sides: tuple[bool, bool, bool, bool] = (True, True, True, True),
) -> Image.Image:
    """Build a grayscale `'L'` rectangular mask inside `size` with C¹ smoothstep edge feathering.

    Feathers only the sides marked `True` in `feather_sides=(left, top, right, bottom)`.
    Pixels at distance `>= feather_px` from every feathered edge remain strictly `255` (100% opaque).
    """
    w, h = size
    if w <= 0 or h <= 0:
        raise ValueError(f"mask size must be positive, got {w}x{h}")
    if feather_px < 0:
        raise ValueError(f"feather_px must be >= 0, got {feather_px}")
    l, t, r, b = box_px
    l = max(0, min(w, int(l)))
    t = max(0, min(h, int(t)))
    r = max(0, min(w, int(r)))
    b = max(0, min(h, int(b)))
    if r <= l or b <= t:
        raise ValueError(f"box produces empty or inverted mask region: ({l}, {t}, {r}, {b})")

    bh, bw = b - t, r - l
    alpha = np.ones((bh, bw), dtype=np.float32)
    if feather_px > 0:
        f_l, f_t, f_r, f_b = feather_sides
        ramp = float(feather_px)
        xs = np.arange(bw, dtype=np.float32)
        ys = np.arange(bh, dtype=np.float32)
        if f_l:
            alpha = np.minimum(alpha, np.clip(xs / ramp, 0.0, 1.0)[np.newaxis, :])
        if f_r:
            alpha = np.minimum(alpha, np.clip((bw - 1 - xs) / ramp, 0.0, 1.0)[np.newaxis, :])
        if f_t:
            alpha = np.minimum(alpha, np.clip(ys / ramp, 0.0, 1.0)[:, np.newaxis])
        if f_b:
            alpha = np.minimum(alpha, np.clip((bh - 1 - ys) / ramp, 0.0, 1.0)[:, np.newaxis])
        alpha = alpha * alpha * (3.0 - 2.0 * alpha)

    out = np.zeros((h, w), dtype=np.uint8)
    out[t:b, l:r] = np.clip(np.round(alpha * 255.0), 0, 255).astype(np.uint8)
    return Image.fromarray(out, mode="L")


def _fit_in_box(
    src_w: int,
    src_h: int,
    box: tuple[int, int, int, int],
    contact_shadow: bool = False,
) -> tuple[int, int, int, int]:
    """Uniformly fit (src_w, src_h) inside box; ground to bottom edge when contact_shadow is True."""
    l_px, t_px, r_px, b_px = box
    box_w, box_h = max(1, r_px - l_px), max(1, b_px - t_px)
    scale = min(box_w / max(1, src_w), box_h / max(1, src_h))
    fit_w = min(box_w, max(1, int(round(src_w * scale))))
    fit_h = min(box_h, max(1, int(round(src_h * scale))))
    paste_x = l_px + (box_w - fit_w) // 2
    paste_y = (b_px - fit_h) if contact_shadow else (t_px + (box_h - fit_h) // 2)
    return fit_w, fit_h, paste_x, paste_y


def _resolve_canvas_geometry(
    layer: Image.Image,
    *,
    background: Union[str, tuple[int, int, int], Image.Image],
    canvas_width: int = 0,
    canvas_height: int = 0,
    offset_x: int = 0,
    offset_y: int = 0,
    ground_y: int = 0,
    alpha_cx: int | None = None,
    placement_box: str | tuple[float, float, float, float] | list[float] | None = None,
) -> tuple[int, int, int, int, tuple[int, int, int, int] | None, int]:
    """Single owner for canvas size, mutual exclusion, and placement geometry.

    Returns `(final_w, final_h, paste_x, paste_y, resolved_box, clipped_top_px)`.
    """
    has_box = placement_box is not None and (
        not isinstance(placement_box, str) or bool(placement_box.strip())
    )
    if has_box and (ground_y > 0 or offset_x != 0 or offset_y != 0):
        raise ValueError("placement_box cannot be combined with ground_y, offset_x, or offset_y")

    if isinstance(background, Image.Image):
        final_w = canvas_width if canvas_width > 0 else background.width
        final_h = canvas_height if canvas_height > 0 else background.height
    else:
        final_w = canvas_width if canvas_width > 0 else layer.width
        final_h = canvas_height if canvas_height > 0 else layer.height

    if has_box:
        from yolkmcp_studio.core.bbox_utils import parse_box_to_px

        assert placement_box is not None
        l_px, t_px, r_px, b_px = parse_box_to_px(placement_box, final_w, final_h, clamp=True)
        return final_w, final_h, l_px, t_px, (l_px, t_px, r_px, b_px), 0

    _, _, paste_x, paste_y, clipped_top = compute_canvas_placement(
        layer,
        canvas_width=final_w if isinstance(background, Image.Image) else canvas_width,
        canvas_height=final_h if isinstance(background, Image.Image) else canvas_height,
        offset_x=offset_x,
        offset_y=offset_y,
        ground_y=ground_y,
        alpha_cx=alpha_cx,
    )
    return final_w, final_h, paste_x, paste_y, None, clipped_top


def compose_onto_canvas(
    layer: Image.Image,
    *,
    canvas_width: int = 0,
    canvas_height: int = 0,
    background: Union[str, tuple[int, int, int], Image.Image] = NEUTRAL_BACKGROUND,
    offset_x: int = 0,
    offset_y: int = 0,
    ground_y: int = 0,
    alpha_cx: int | None = None,
    contact_shadow: bool = False,
    placement_box: str | tuple[float, float, float, float] | list[float] | None = None,
) -> Image.Image:
    """Place and composite an RGBA layer onto a backdrop or base Image (or exact `placement_box`)."""
    rgba_layer = layer.convert("RGBA") if layer.mode != "RGBA" else layer
    final_w, final_h, paste_x, paste_y, resolved_box, _ = _resolve_canvas_geometry(
        rgba_layer,
        background=background,
        canvas_width=canvas_width,
        canvas_height=canvas_height,
        offset_x=offset_x,
        offset_y=offset_y,
        ground_y=ground_y,
        alpha_cx=alpha_cx,
        placement_box=placement_box,
    )

    if isinstance(background, Image.Image):
        canvas = background.convert("RGBA") if background.mode != "RGBA" else background.copy()
        if canvas.size != (final_w, final_h):
            canvas = canvas.resize((final_w, final_h), Image.Resampling.LANCZOS)
    else:
        is_studio = isinstance(background, str) and background.strip().lower() == "studio"
        bg_color = parse_background(background) if isinstance(background, str) else tuple(background)
        canvas = _make_backdrop(final_w, final_h, is_studio, bg_color)

    if resolved_box is not None:
        fit_w, fit_h, paste_x, paste_y = _fit_in_box(
            rgba_layer.width, rgba_layer.height, resolved_box, contact_shadow
        )
        rgba_layer = resize_rgba_premultiplied(rgba_layer, (fit_w, fit_h))

    if contact_shadow:
        canvas = _draw_contact_shadow(
            canvas, rgba_layer, paste_x, paste_y, has_transparency(rgba_layer)
        )

    return alpha_over(rgba_layer, canvas, (paste_x, paste_y)).convert("RGB")


def _apply_mask_and_feather(
    layer: Image.Image,
    mask_path: Path | None = None,
    feather_px: int = 0,
    feather_sides: tuple[bool, bool, bool, bool] = (True, True, True, True),
) -> Image.Image:
    """Multiply foreground alpha by an optional grayscale mask and/or edge feather ramp."""
    if feather_px < 0:
        raise ValueError(f"feather_px must be >= 0, got {feather_px}")
    rgba = layer.convert("RGBA") if layer.mode != "RGBA" else layer.copy()
    if mask_path is not None:
        with Image.open(mask_path) as raw_mask:
            mask_l = raw_mask.convert("L")
        if mask_l.size != rgba.size:
            mask_l = mask_l.resize(rgba.size, Image.Resampling.LANCZOS)
        if feather_px > 0:
            mask_l = mask_l.filter(ImageFilter.GaussianBlur(radius=feather_px))
        fg_alpha = np.array(rgba.getchannel("A"), dtype=np.float32) / 255.0
        mask_arr = np.array(mask_l, dtype=np.float32) / 255.0
        combined = np.clip(np.round(fg_alpha * mask_arr * 255.0), 0, 255).astype(np.uint8)
        rgba.putalpha(Image.fromarray(combined, mode="L"))
    elif feather_px > 0:
        if has_transparency(rgba):
            blurred = rgba.getchannel("A").filter(ImageFilter.GaussianBlur(radius=feather_px))
            rgba.putalpha(blurred)
        else:
            w, h = rgba.size
            soft_mask = make_box_mask((w, h), (0, 0, w, h), feather_px=feather_px, feather_sides=feather_sides)
            rgba.putalpha(soft_mask)
    return rgba


def compose_image_file(
    source: Path,
    destination: Path,
    *,
    background: Union[str, tuple[int, int, int], Image.Image] = NEUTRAL_BACKGROUND,
    offset_x: int = 0,
    offset_y: int = 0,
    canvas_width: int = 0,
    canvas_height: int = 0,
    ground_y: int = 0,
    contact_shadow: bool = False,
    mask_path: Path | None = None,
    feather_px: int = 0,
    placement_box: str | tuple[float, float, float, float] | list[float] | None = None,
    diagnostics: dict | None = None,
) -> tuple[bool, tuple[int, int], tuple[int, int]]:
    """Read an image off disk and compose onto a backdrop or base Image (`A over B`).

    When `placement_box` is provided, fits the foreground (premultiplied RGBA resize) into the
    resolved canvas rectangle before applying `mask_path`/`feather_px` so feathering operates
    in canvas pixels and skips sides touching the canvas outer border.
    Saves PNG and returns `(had_alpha, (src_w, src_h), (out_w, out_h))`.
    """
    with Image.open(source) as opened:
        opened.load()
        src_w, src_h = opened.size
        had_alpha = has_transparency(opened)
        layer = opened.convert("RGBA") if opened.mode != "RGBA" else opened.copy()

    final_w, final_h, paste_x, paste_y, resolved_box, clipped_top = _resolve_canvas_geometry(
        layer,
        background=background,
        canvas_width=canvas_width,
        canvas_height=canvas_height,
        offset_x=offset_x,
        offset_y=offset_y,
        ground_y=ground_y,
        placement_box=placement_box,
    )

    feather_sides = (True, True, True, True)
    if resolved_box is not None:
        l_px, t_px, r_px, b_px = resolved_box
        box_w, box_h = r_px - l_px, b_px - t_px
        fit_w, fit_h, paste_x, paste_y = _fit_in_box(src_w, src_h, resolved_box, contact_shadow)
        layer = resize_rgba_premultiplied(layer, (fit_w, fit_h))
        feather_sides = (
            paste_x > 0,
            paste_y > 0,
            paste_x + fit_w < final_w,
            paste_y + fit_h < final_h,
        )
        if diagnostics is not None:
            diagnostics["placement_box_px"] = [l_px, t_px, r_px, b_px]
            if abs(fit_w - box_w) > 1 or abs(fit_h - box_h) > 1:
                if had_alpha:
                    diagnostics["box_fit"] = (
                        f"{fit_w}x{fit_h} in {box_w}x{box_h} box "
                        "(use image_transform crop_box='@primary' to fit active alpha bounds)"
                    )
                else:
                    diagnostics["box_fit"] = f"{fit_w}x{fit_h} in {box_w}x{box_h} box"
    elif isinstance(background, Image.Image):
        feather_sides = (
            paste_x > 0,
            paste_y > 0,
            paste_x + layer.width < final_w,
            paste_y + layer.height < final_h,
        )

    if mask_path is not None or feather_px != 0:
        layer = _apply_mask_and_feather(
            layer, mask_path=mask_path, feather_px=feather_px, feather_sides=feather_sides
        )

    if diagnostics is not None:
        diagnostics["placed_at"] = [paste_x, paste_y]
        diagnostics["placed_size"] = [layer.width, layer.height]
        diagnostics["clipped_top_px"] = clipped_top

    processed = compose_onto_canvas(
        layer,
        canvas_width=canvas_width,
        canvas_height=canvas_height,
        background=background,
        offset_x=offset_x,
        offset_y=offset_y,
        ground_y=ground_y,
        contact_shadow=contact_shadow,
        placement_box=resolved_box,
    )

    dest = Path(destination)
    dest.parent.mkdir(parents=True, exist_ok=True)
    processed.save(dest, format="PNG")
    return had_alpha, (src_w, src_h), (processed.width, processed.height)


def _dilate_l(arr: np.ndarray, radius: int) -> np.ndarray:
    """Separable 1D max dilation (Chebyshev radius) preserving grayscale values."""
    k = 2 * radius + 1
    padded_h = np.pad(arr, ((0, 0), (radius, radius)), mode="edge")
    h_max = np.lib.stride_tricks.sliding_window_view(padded_h, k, axis=1).max(axis=-1)
    padded_v = np.pad(h_max, ((radius, radius), (0, 0)), mode="edge")
    return np.lib.stride_tricks.sliding_window_view(padded_v, k, axis=0).max(axis=-1)


def prepare_inpaint_inputs(
    source_path: Path,
    *,
    mask_box: str = "",
    mask_path: Path | None = None,
    feather_px: int = 16,
    vae_multiple: int = 16,
) -> dict:
    """Prepare PNG byte payloads for latent-space masked inpainting with optional VAE-multiple padding.

    Accepts strictly one of `mask_box` (`'l,t,r,b'` in px or `0..1`) or `mask_path` (grayscale PNG,
    white=edit / black=keep). Flattens RGBA base plates onto neutral grey so LoadImage never sees black
    alpha dropouts, builds the feathered mask via `make_box_mask` (keeping frame-touching borders crisp),
    and edge-replicates base / zero-pads mask up to `vae_multiple` when needed.
    """
    box_str = mask_box.strip() if isinstance(mask_box, str) else ""
    if bool(box_str) == (mask_path is not None):
        raise ValueError("Provide strictly one of mask_box or mask_path (not neither, not both).")
    if feather_px < 0:
        raise ValueError(f"feather_px must be >= 0, got {feather_px}")
    if vae_multiple < 1:
        raise ValueError(f"vae_multiple must be >= 1, got {vae_multiple}")

    with Image.open(source_path) as im:
        im.load()
        if has_transparency(im):
            base_rgb = flatten_transparency(im, "grey")[0]
        else:
            base_rgb = im.convert("RGB")
    orig_w, orig_h = base_rgb.size

    mask_box_px: list[int] | None = None
    if box_str:
        from yolkmcp_studio.core.bbox_utils import parse_box_to_px

        l, t, r, b = parse_box_to_px(box_str, orig_w, orig_h, clamp=True)
        mask_box_px = [l, t, r, b]
        feather_sides = (l > 0, t > 0, r < orig_w, b < orig_h)
        mask_l = make_box_mask(
            (orig_w, orig_h), (l, t, r, b), feather_px=feather_px, feather_sides=feather_sides
        )
    else:
        assert mask_path is not None
        with Image.open(mask_path) as raw_mask:
            raw_mask.load()
            mask_l = raw_mask.convert("L")
        if mask_l.size != (orig_w, orig_h):
            mask_l = mask_l.resize((orig_w, orig_h), Image.Resampling.LANCZOS)
        if feather_px > 0:
            core = np.array(mask_l, dtype=np.uint8)
            r = max(1, int(round(feather_px / 2.0)))
            dilated = _dilate_l(core, r)
            feathered = (
                Image.fromarray(dilated, mode="L")
                .filter(ImageFilter.BoxBlur(r / 2.0))
                .filter(ImageFilter.BoxBlur(r / 2.0))
            )
            mask_l = Image.fromarray(np.maximum(core, np.array(feathered, dtype=np.uint8)), mode="L")
        if mask_l.getextrema()[1] == 0:
            raise ValueError("mask_path is completely black (no pixels selected to inpaint)")

    mask_arr = np.array(mask_l)
    mask_coverage_pct = round(float((mask_arr > 0).mean()) * 100.0, 1)

    pad_w = ((orig_w + vae_multiple - 1) // vae_multiple) * vae_multiple
    pad_h = ((orig_h + vae_multiple - 1) // vae_multiple) * vae_multiple
    padded = (pad_w, pad_h) != (orig_w, orig_h)
    if padded:
        pad_right = pad_w - orig_w
        pad_bottom = pad_h - orig_h
        base_arr = np.pad(
            np.array(base_rgb),
            ((0, pad_bottom), (0, pad_right), (0, 0)),
            mode="edge",
        )
        base_out = Image.fromarray(base_arr, mode="RGB")
        mask_padded_arr = np.pad(
            mask_arr,
            ((0, pad_bottom), (0, pad_right)),
            mode="constant",
            constant_values=0,
        )
        mask_out = Image.fromarray(mask_padded_arr, mode="L")
    else:
        base_out = base_rgb
        mask_out = mask_l

    base_buf = io.BytesIO()
    base_out.save(base_buf, format="PNG")
    mask_buf = io.BytesIO()
    mask_out.save(mask_buf, format="PNG")

    return {
        "base_bytes": base_buf.getvalue(),
        "mask_bytes": mask_buf.getvalue(),
        "orig_size": (orig_w, orig_h),
        "padded_size": (pad_w, pad_h),
        "padded": padded,
        "mask_box_px": mask_box_px,
        "mask_coverage_pct": mask_coverage_pct,
    }


def crop_image_to_size(path: Path, width: int, height: int) -> None:
    """Crop an image on disk to exact top-left `(0, 0, width, height)` dimensions if larger/different."""
    p = Path(path)
    with Image.open(p) as im:
        im.load()
        if im.size == (width, height):
            return
        cropped = im.crop((0, 0, width, height))
    cropped.save(p, format="PNG")
