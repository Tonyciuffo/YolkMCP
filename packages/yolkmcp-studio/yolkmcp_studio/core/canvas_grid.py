"""Row-major NxM grid canvas composition and slicing utilities (q1..qN).

Layer-2 module depending on `asset_registry` and `image_compose_ops`.
"""
from __future__ import annotations

from pathlib import Path
from typing import Union

from PIL import Image

from yolkmcp_studio.core.asset_registry import NEUTRAL_BACKGROUND
from yolkmcp_studio.core.image_compose_ops import flatten_transparency, parse_background


def grid_cell_boxes(
    total_width: int,
    total_height: int,
    cols: int,
    rows: int,
) -> list[tuple[str, tuple[int, int, int, int]]]:
    """Return row-major ``[("q1", (x0, y0, x1, y1)), ...]`` cell boxes (left->right, top->bottom)."""
    if total_width <= 0 or total_height <= 0:
        raise ValueError(f"Grid dimensions must be positive, got {total_width}x{total_height}")
    cols = max(1, int(cols))
    rows = max(1, int(rows))
    boxes: list[tuple[str, tuple[int, int, int, int]]] = []
    for r in range(rows):
        y0 = r * total_height // rows
        y1 = (r + 1) * total_height // rows
        for c in range(cols):
            x0 = c * total_width // cols
            x1 = (c + 1) * total_width // cols
            boxes.append((f"q{r * cols + c + 1}", (x0, y0, x1, y1)))
    return boxes


def grid_compose_canvas(
    references: Union[list[Union[str, Path]], str, Path],
    destination_path: Union[str, Path],
    cols: int = 2,
    rows: int = 2,
    cell_size: tuple[int, int] | None = None,
    background: Union[str, tuple[int, int, int]] = NEUTRAL_BACKGROUND,
) -> Path:
    """Create an NxM grid canvas placing reference images in row-major cells (left->right, top->bottom).

    Unfilled cells are left as solid background color to be generated downstream.
    Supports arbitrary cols x rows layouts such as 2x2 grids and 3x1 stripes.

    Args:
        references: List or single path of reference images to place in sequential row-major cells.
        destination_path: Path where to save the composite canvas.
        cols: Number of horizontal columns. Default 2.
        rows: Number of vertical rows. Default 2.
        cell_size: (cell_width, cell_height) for each cell. If None, derived from first ref.
        background: Fill colour for empty cells (default neutral grey 128,128,128).

    Returns:
        Resolved Path to destination_path.
    """
    dest = Path(destination_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    bg_color = parse_background(background) if isinstance(background, str) else tuple(background)
    cols = max(1, cols)
    rows = max(1, rows)

    # Convert single path or string to list
    if isinstance(references, (str, Path)):
        ref_paths = [references] if str(references).strip() else []
    else:
        ref_paths = [p for p in references if p and str(p).strip()]

    # Determine cell size
    if cell_size is not None and cell_size[0] > 0 and cell_size[1] > 0:
        cell_w, cell_h = cell_size
    elif ref_paths and Path(ref_paths[0]).is_file():
        with Image.open(ref_paths[0]) as first_im:
            cell_w, cell_h = first_im.size
    else:
        cell_w, cell_h = 1024, 1024

    total_w = cols * cell_w
    total_h = rows * cell_h
    canvas = Image.new("RGB", (total_w, total_h), bg_color)
    cells = grid_cell_boxes(total_w, total_h, cols, rows)

    for (_q_key, (x0, y0, x1, y1)), ref_p in zip(cells, ref_paths):
        p = Path(ref_p)
        if not p.is_file():
            continue
        target_w = x1 - x0
        target_h = y1 - y0
        with Image.open(p) as opened:
            opened.load()
            flat, _ = flatten_transparency(opened, bg_color)
            if (flat.width, flat.height) != (target_w, target_h):
                if flat.width * target_h == target_w * flat.height:
                    flat = flat.resize((target_w, target_h), Image.Resampling.LANCZOS)
                else:
                    target_ratio = target_w / target_h
                    curr_ratio = flat.width / flat.height
                    if curr_ratio > target_ratio:
                        new_w = max(1, min(flat.width, int(round(flat.height * target_ratio))))
                        left = max(0, (flat.width - new_w) // 2)
                        flat = flat.crop((left, 0, left + new_w, flat.height))
                    else:
                        new_h = max(1, min(flat.height, int(round(flat.width / target_ratio))))
                        top = max(0, (flat.height - new_h) // 2)
                        flat = flat.crop((0, top, flat.width, top + new_h))
                    flat = flat.resize((target_w, target_h), Image.Resampling.LANCZOS)

            canvas.paste(flat, (x0, y0))

    canvas.save(dest, format="PNG")
    return dest


def grid_slice_image(
    source_path: Union[str, Path],
    output_paths: dict[str, Union[str, Path]],
    target_quadrant_size: tuple[int, int] | None = None,
    h_slices: int = 2,
    v_slices: int = 2,
    cols: int | None = None,
    rows: int | None = None,
) -> dict[str, Path]:
    """Slice an NxM grid canvas or strip into individual cell files in row-major order.

    Cells are indexed ``q1..qN`` strictly left-to-right, top-to-bottom across all ``cols x rows``
    layouts (e.g. for 2x2: ``q1``=top-left, ``q2``=top-right, ``q3``=bottom-left, ``q4``=bottom-right).

    Args:
        source_path: The composite canvas or strip image.
        output_paths: Dict mapping cell key ("q1", "q2", "q3", "q4", ...) to output file path.
        target_quadrant_size: Desired dimensions for each sliced image (optional).
        h_slices: Horizontal slice count. Default 2.
        v_slices: Vertical slice count. Default 2.
        cols: Alias for h_slices.
        rows: Alias for v_slices.

    Returns:
        Dict mapping cell key to saved Path.
    """
    if cols is not None:
        h_slices = cols
    if rows is not None:
        v_slices = rows
    h_slices = max(1, h_slices)
    v_slices = max(1, v_slices)
    with Image.open(source_path) as img:
        img.load()
        w, h = img.size
        boxes = dict(grid_cell_boxes(w, h, h_slices, v_slices))

        saved = {}
        for q_key, out_path in output_paths.items():
            if q_key not in boxes:
                continue
            box = boxes[q_key]
            quad_img = img.crop(box)
            if target_quadrant_size is not None and quad_img.size != target_quadrant_size:
                quad_img = quad_img.resize(target_quadrant_size, Image.Resampling.LANCZOS)
            dest = Path(out_path)
            dest.parent.mkdir(parents=True, exist_ok=True)
            quad_img.save(dest, format="PNG")
            saved[q_key] = dest
        return saved
