"""Rasterize a PDF page to PNG at a chosen pixel width (height follows page aspect)."""
from __future__ import annotations

import json

from yolkmcp.core.errors import tool_error
from yolkmcp.core.io_manager import resolve_path, resolve_project_root
from yolkmcp.core.mcp_instance import mcp


@mcp.tool()
def doc_rasterize_pdf(
    source_path: str,
    destination_path: str,
    project_root: str,
    width: int = 1080,
    page: int = 1,
) -> str:
    """Rasterize one page of a PDF to PNG at the requested width in px (height follows page aspect).

    Args:
        source_path: Input PDF file path inside project_root.
        destination_path: Output PNG file path inside project_root.
        project_root: Project root path. REQUIRED.
        width: Output width in px. Default 1080.
        page: 1-based page number. Default 1.

    Returns:
        JSON string with destination, page, width, height, implied dpi, and bytes.
    """
    try:
        project_root_path = resolve_project_root(project_root)
        src = resolve_path(source_path, project_root_path)
        dest = resolve_path(destination_path, project_root_path)
    except ValueError as e:
        return tool_error(str(e))

    if not src.is_file():
        return tool_error(f"source file not found: {source_path}")
    if width <= 0:
        return tool_error(f"width must be positive, got {width}")

    try:
        import pypdfium2 as pdfium
        from PIL import Image

        doc = pdfium.PdfDocument(src)
    except Exception as e:
        return tool_error(str(e))

    try:
        if not 1 <= page <= len(doc):
            return tool_error(f"page {page} out of range, document has {len(doc)}")
        target = doc[page - 1]
        try:
            page_w, _page_h = target.get_size()
            zoom = width / page_w
            bitmap = target.render(scale=zoom)
            try:
                pil_image = bitmap.to_pil()
            finally:
                bitmap.close()
        finally:
            target.close()
        if pil_image.width != width:
            target_h = max(1, round(pil_image.height * (width / pil_image.width)))
            pil_image = pil_image.resize((width, target_h), Image.Resampling.LANCZOS)
        dest.parent.mkdir(parents=True, exist_ok=True)
        pil_image.save(dest, format="PNG")
        width_in = page_w / 72
        report = {
            "status": "success",
            "source": str(src),
            "destination": str(dest),
            "page": page,
            "width": pil_image.width,
            "height": pil_image.height,
            "dpi": round(width / width_in, 1),
            "bytes": dest.stat().st_size,
        }
    finally:
        doc.close()

    return json.dumps(report)
