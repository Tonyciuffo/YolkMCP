"""HTML-to-PDF export dispatcher delegating path/text preflight to `yolkmcp_studio.core.html_parser`."""
from __future__ import annotations

import tempfile
from pathlib import Path

from yolkmcp.core.errors import tool_error
from yolkmcp_studio.core.html_parser import (
    find_missing_html_images,
    resolve_html_paths,
    sanitize_pdf_text,
)
from yolkmcp.core.io_manager import resolve_path, resolve_project_root
from yolkmcp.core.mcp_instance import mcp


@mcp.tool()
def doc_html_to_pdf(source_path: str, destination_path: str, project_root: str) -> str:
    """Convert an HTML file to PDF (A4 landscape, 297x210 mm).

    Args:
        source_path: Input HTML file path inside project_root.
        destination_path: Output PDF file path inside project_root.
        project_root: Project root path. REQUIRED.

    Returns:
        Status message with destination path (and placed image count or missing-image warnings).
    """
    try:
        project_root_path = resolve_project_root(project_root)
        src = resolve_path(source_path, project_root_path)
    except ValueError as e:
        return tool_error(str(e))

    try:
        with open(src, "r", encoding="utf-8") as f:
            html_content = f.read()
    except FileNotFoundError:
        return tool_error(f"source file not found: {source_path}")
    except Exception as e:
        return tool_error(str(e))

    html_dir = src.parent
    missing_images = find_missing_html_images(html_content, html_dir, project_root=project_root_path)

    try:
        dest = resolve_path(destination_path, project_root_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
    except Exception as e:
        return tool_error(str(e))

    try:
        from xhtml2pdf import pisa
        from xhtml2pdf.config.resources import ResourceAccessPolicy

        resource_policy = ResourceAccessPolicy(
            base_dir=html_dir,
            allow_local_outside_base=True,
        )
        with tempfile.TemporaryDirectory() as pdf_tmp:
            optimized_cache: dict[Path, Path] = {}
            resolved_html = resolve_html_paths(
                html_content,
                html_dir,
                project_root=project_root_path,
                optimize_dir=Path(pdf_tmp),
                optimized_cache=optimized_cache,
            )
            resolved_html = sanitize_pdf_text(resolved_html)
            with open(dest, "wb") as output_file:
                status = pisa.CreatePDF(
                    src=resolved_html,
                    dest=output_file,
                    encoding="utf-8",
                    resource_policy=resource_policy,
                )
        if status.err:
            return tool_error(f"xhtml2pdf returned error code {status.err}")
    except Exception as e:
        return tool_error(str(e))

    message = f"PDF exported: {destination_path}"
    if missing_images:
        noun = "image" if len(missing_images) == 1 else "images"
        missing_names = list(dict.fromkeys(missing_images))
        message += f" (warning: {len(missing_images)} referenced {noun} missing: {', '.join(missing_names)})"
    else:
        try:
            import pypdfium2 as pdfium
            from pypdfium2 import raw as pdfium_c

            doc = pdfium.PdfDocument(dest)
            try:
                placed = 0
                for p in range(len(doc)):
                    page = doc[p]
                    try:
                        placed += sum(1 for _ in page.get_objects(filter=[pdfium_c.FPDF_PAGEOBJ_IMAGE]))
                    finally:
                        page.close()
            finally:
                doc.close()
            noun = "image" if placed == 1 else "images"
            message += f" ({placed} {noun} placed)"
        except Exception:
            pass
    return message
