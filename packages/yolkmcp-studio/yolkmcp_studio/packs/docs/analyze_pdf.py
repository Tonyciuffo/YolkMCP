"""Inspect a PDF: page count, page size, image placements/aspect ratios, and extracted text.

Reads only. Producing a PDF is doc_html_to_pdf; rasterizing is doc_rasterize_pdf.
"""
from __future__ import annotations

import json

from yolkmcp.core.errors import tool_error
from yolkmcp.core.io_manager import resolve_path, resolve_project_root
from yolkmcp.core.mcp_instance import mcp

STRETCH_TOLERANCE = 0.01


def _describe_images(doc) -> list:
    """Every image placement, with its native size and whether it kept its aspect."""
    from pypdfium2 import raw as pdfium_c

    described = []
    for pno in range(len(doc)):
        page = doc[pno]
        try:
            for obj in page.get_objects(filter=[pdfium_c.FPDF_PAGEOBJ_IMAGE]):
                src_w, src_h = obj.get_px_size()
                left, bottom, right, top = obj.get_bounds()
                drawn_w = abs(right - left)
                drawn_h = abs(top - bottom)
                drawn_aspect = drawn_w / drawn_h if drawn_h else 0.0
                src_aspect = src_w / src_h if src_h else 0.0
                described.append({
                    "page": pno + 1,
                    "drawn_pt": [round(drawn_w, 2), round(drawn_h, 2)],
                    "drawn_mm": [
                        round(drawn_w * 25.4 / 72, 2),
                        round(drawn_h * 25.4 / 72, 2),
                    ],
                    "source_px": [int(src_w), int(src_h)],
                    "source_aspect": round(src_aspect, 4),
                    "drawn_aspect": round(drawn_aspect, 4),
                    "stretched": abs(drawn_aspect - src_aspect) > STRETCH_TOLERANCE,
                })
        finally:
            page.close()
    return described


@mcp.tool()
def analyze_pdf(source_path: str, project_root: str, contains: str = "") -> str:
    """Analyze a PDF's page count, page size, image placements/aspect ratios, and extracted text.

    Args:
        source_path: Input PDF file path inside project_root.
        project_root: Project root path. REQUIRED.
        contains: Optional comma-separated terms to search in extracted text.

    Returns:
        JSON string with pages, page_size_pt, image_count, images (drawn pt/mm,
        source_px, stretched), text_chars, and optional contains map.
    """
    try:
        project_root_path = resolve_project_root(project_root)
        src = resolve_path(source_path, project_root_path)
    except ValueError as e:
        return tool_error(str(e))
    if not src.is_file():
        return tool_error(f"source file not found: {source_path}")

    try:
        import pypdfium2 as pdfium

        doc = pdfium.PdfDocument(src)
    except Exception as e:
        return tool_error(str(e))

    try:
        images = _describe_images(doc)
        text_parts = []
        for pno in range(len(doc)):
            page = doc[pno]
            textpage = page.get_textpage()
            try:
                text_parts.append(textpage.get_text_bounded())
            finally:
                textpage.close()
                page.close()
        text = "".join(text_parts)
        first_page = doc[0]
        try:
            page_w, page_h = first_page.get_size()
        finally:
            first_page.close()
        report = {
            "status": "success",
            "path": str(src),
            "pages": len(doc),
            "page_size_pt": [round(page_w, 2), round(page_h, 2)],
            "image_count": len(images),
            "images": images,
            "text_chars": len(text),
        }
        if contains:
            terms = [t.strip() for t in contains.split(",") if t.strip()]
            report["contains"] = {t: (t in text) for t in terms}
    finally:
        doc.close()

    return json.dumps(report)
